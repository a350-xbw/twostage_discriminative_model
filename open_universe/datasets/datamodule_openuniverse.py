# datamodule.py (single-GPU, multi-fs batch-by-sr)
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from torch.utils.data.dataset import Subset
from collections import defaultdict
import random
from torch.utils.data import Dataset as TorchDataset


def max_collator(batch):
    max_len = max([s[0].shape[-1] for s in batch])

    new_batch = []
    for row in batch:
        new_row = []
        for el in row:
            # 只 pad 音频: [C,T]
            if isinstance(el, torch.Tensor) and el.ndim == 2:
                off = max_len - el.shape[-1]
                if off > 0:
                    el = torch.nn.functional.pad(el, (0, off))
                new_row.append(el)
            else:
                new_row.append(el)
        new_batch.append(tuple(new_row))

    return torch.utils.data.default_collate(new_batch)



class SameSRBatchSampler(torch.utils.data.Sampler):
    """
    Batch sampler that groups samples by sampling rate.
    Ensures each batch contains only samples from the same sampling rate.
    """
    
    # ✅ 改成 set,按 split 区分
    _PRINTED_SPLITS = set()

    def __init__(self, dataset, batch_size, shuffle=True, drop_last=True, seed=0, split=""):
        """
        Args:
            dataset: PyTorch Dataset
            batch_size: batch size
            shuffle: whether to shuffle
            drop_last: whether to drop last incomplete batch
            seed: random seed
            split: split name (e.g., "train", "val") for logging
        """
        super().__init__()

        # Unwrap Lightning's Sampler wrapper if needed
        if not isinstance(dataset, TorchDataset) and hasattr(dataset, "dataset"):
            dataset = dataset.dataset

        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.split = str(split)  # ✅ 保存 split 名称
        self.epoch = 0

        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        # Unwrap Subset to get base dataset
        base_ds = dataset
        subset_indices = None
        while isinstance(base_ds, Subset):
            if subset_indices is None:
                subset_indices = list(base_ds.indices)
            else:
                subset_indices = [base_ds.indices[i] for i in subset_indices]
            base_ds = base_ds.dataset

        # Get fs_list from base dataset
        if not hasattr(base_ds, "fs_list"):
            raise RuntimeError("SameSRBatchSampler requires fs_list on dataset.")

        base_fs_list = list(map(int, base_ds.fs_list))

        # Build fs_list for current dataset (considering Subset)
        if subset_indices is None:
            fs_list = base_fs_list
        else:
            fs_list = [base_fs_list[i] for i in subset_indices]

        # Build buckets: fs -> [indices]
        buckets = defaultdict(list)
        for i, fs in enumerate(fs_list):
            buckets[int(fs)].append(i)

        self._buckets = dict(buckets)
        self._keys = sorted(self._buckets.keys())

        # ✅ 按 split 打印
        if self.split and self.split not in SameSRBatchSampler._PRINTED_SPLITS:
            counts = {k: len(v) for k, v in self._buckets.items()}
            print(
                f"[Sampler-{self.split}] batch_size={self.batch_size} | "
                f"fs_buckets={dict(sorted(counts.items()))}",
                flush=True
            )
            SameSRBatchSampler._PRINTED_SPLITS.add(self.split)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)

        keys = self._keys[:]
        if self.shuffle:
            rng.shuffle(keys)

        for fs in keys:
            idxs = self._buckets[fs][:]
            if self.shuffle:
                rng.shuffle(idxs)

            n = len(idxs)
            end = n - (n % self.batch_size) if self.drop_last else n

            for i in range(0, end, self.batch_size):
                yield idxs[i:i + self.batch_size]

    def __len__(self):
        total = 0
        for fs in self._keys:
            n = len(self._buckets[fs])
            total += (n // self.batch_size) if self.drop_last else ((n + self.batch_size - 1) // self.batch_size)
        return total


class DataModule(pl.LightningDataModule):
    """
    DataModule for multi-sampling-rate training.
    Supports batch-by-sampling-rate using SameSRBatchSampler.
    """

    def __init__(
        self,
        train,
        val,
        test,
        datasets,
        skip_test: bool = False,
    ):
        super().__init__()
        self.cfg = dict(train=train, val=val, test=test)
        self.datasets_list = datasets
        self.datasets = {}
        self._samplers = {}
        self.skip_test = bool(skip_test)

    def setup(self, *args, **kwargs):
        self._samplers = {}

        for split in ["train", "val", "test"]:
            if split == "test" and self.skip_test:
                continue
            if split not in self.cfg or self.cfg[split] is None:
                continue
            
            ds_name = self.cfg[split].dataset
            self.datasets[split] = instantiate(
                self.datasets_list[ds_name], 
                _recursive_=False
            )

    def _get_dataloader(self, split: str):
        ds = self.datasets[split]
        opts = dict(self.cfg[split].dl_opts)

        same_sr_batch = bool(opts.pop("same_sr_batch", False))
        seed = int(opts.pop("sampler_seed", 0))

        if same_sr_batch:
            batch_size = int(opts.pop("batch_size"))
            shuffle = bool(opts.pop("shuffle", split == "train"))
            drop_last = bool(opts.pop("drop_last", split == "train"))

            # ✅ 传入 split 参数
            sampler = SameSRBatchSampler(
                dataset=ds,
                batch_size=batch_size,
                shuffle=shuffle,
                drop_last=drop_last,
                seed=seed,
                split=split,  # ⭐ 关键:传入 split 名称
            )
            self._samplers[split] = sampler

            dl = torch.utils.data.DataLoader(
                ds,
                batch_sampler=sampler,
                collate_fn=max_collator,
                **opts,
            )
            
            return dl

        # Standard dataloader (no same_sr_batch)
        dl = torch.utils.data.DataLoader(ds, collate_fn=max_collator, **opts)
        return dl

    def on_train_epoch_start(self):
        s = self._samplers.get("train", None)
        if s is not None and hasattr(s, "set_epoch") and self.trainer is not None:
            s.set_epoch(self.trainer.current_epoch)

    def train_dataloader(self):
        dl = self._get_dataloader("train")
        s = self._samplers.get("train", None)
        if s is not None and hasattr(s, "set_epoch") and self.trainer is not None:
            s.set_epoch(self.trainer.current_epoch)
        return dl

    def val_dataloader(self):
        return self._get_dataloader("val")

    def test_dataloader(self):
        if "test" not in self.datasets:
            raise RuntimeError(
                "test dataset was skipped (skip_test=True), "
                "cannot call test_dataloader()"
            )
        return self._get_dataloader("test")