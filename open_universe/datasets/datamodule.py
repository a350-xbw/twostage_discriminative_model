# Copyright 2024 LY Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
A generic pytorch-lightning DataModule object configurable with Hydra

[PATCH] add "same-fs batching" via bucket BatchSampler in DataLoader
- batch_size=4, shuffle=true, drop_last=false are now handled by the sampler when same_sr_batch=True
- add optional only_fs to force single-fs training while keeping multi-fs dataset (fs still returned)

REQUIREMENT on dataset:
- dataset must expose per-index fs WITHOUT loading audio, by providing ONE of:
    1) dataset.fs_list : List[int]  (len == len(dataset))
    2) dataset.get_fs(idx) -> int
  (This should be built from meta.tsv in dataset __init__.)

Config example (Hydra):
dl_opts:
  batch_size: 4
  shuffle: true
  drop_last: false
  same_sr_batch: true
  only_fs: null        # or 16000
  sampler_seed: 0
  num_workers: 2
  pin_memory: true
"""

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate


def max_collator(batch):
    """
    Collate a bunch of multichannel signals based
    on the size of the longest sample. The samples are padded on the right.
    """
    max_len = max([s[0].shape[-1] for s in batch])

    new_batch = []
    for row in batch:
        new_row = []
        for el in row:
            if isinstance(el, torch.Tensor):
                off = max_len - el.shape[-1]
                new_row.append(torch.nn.functional.pad(el, (0, off)))
            else:
                new_row.append(el)
        new_batch.append(tuple(new_row))

    return torch.utils.data.default_collate(new_batch)


class SameFSBucketBatchSampler(torch.utils.data.Sampler):
    """
    Yield batches of indices where all samples share the same fs.

    - shuffle=True: shuffle within each fs bucket every epoch, and also shuffle bucket order
    - drop_last=False: keep last incomplete batch per fs bucket
    - only_fs: if set, only sample from that fs bucket

    NOTE: needs dataset.fs_list or dataset.get_fs(i).
    """

    def __init__(
        self,
        dataset,
        *,
        batch_size: int,
        shuffle: bool,
        drop_last: bool,
        only_fs: int | None,
        seed: int = 0,
    ):
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.only_fs = int(only_fs) if only_fs is not None else None
        self.seed = int(seed)
        self.epoch = 0

        self._fs_list = self._get_fs_list(dataset)
        self._buckets = self._build_buckets(self._fs_list)

        if self.only_fs is not None and self.only_fs not in self._buckets:
            raise RuntimeError(
                f"[BucketSampler] only_fs={self.only_fs} not present in dataset. "
                f"available_fs={sorted(self._buckets.keys())}"
            )

    @staticmethod
    def _get_fs_list(dataset):
        # preferred: precomputed list
        if hasattr(dataset, "fs_list"):
            fs_list = getattr(dataset, "fs_list")
            if fs_list is None:
                raise RuntimeError("[BucketSampler] dataset.fs_list is None")
            if len(fs_list) != len(dataset):
                raise RuntimeError(
                    f"[BucketSampler] len(dataset.fs_list)={len(fs_list)} != len(dataset)={len(dataset)}"
                )
            return [int(x) for x in fs_list]

        # alternative: callable getter (must be cheap; should NOT load audio)
        if hasattr(dataset, "get_fs") and callable(getattr(dataset, "get_fs")):
            return [int(dataset.get_fs(i)) for i in range(len(dataset))]

        raise RuntimeError(
            "[BucketSampler] Dataset must provide per-index fs without loading audio. "
            "Add dataset.fs_list (built from meta.tsv) or dataset.get_fs(i)."
        )

    @staticmethod
    def _build_buckets(fs_list):
        buckets = {}
        for i, fs in enumerate(fs_list):
            buckets.setdefault(int(fs), []).append(i)
        return buckets

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        # choose which fs buckets are active
        if self.only_fs is not None:
            fs_keys = [self.only_fs]
        else:
            fs_keys = list(self._buckets.keys())

        # bucket order
        if self.shuffle and len(fs_keys) > 1:
            perm = torch.randperm(len(fs_keys), generator=g).tolist()
            fs_keys = [fs_keys[i] for i in perm]

        for fs in fs_keys:
            idxs = self._buckets[fs]

            # shuffle within bucket
            if self.shuffle and len(idxs) > 1:
                perm = torch.randperm(len(idxs), generator=g).tolist()
                idxs = [idxs[i] for i in perm]

            # chunk into batches
            bs = self.batch_size
            n = len(idxs)
            end = n - (n % bs) if (self.drop_last and n >= bs) else n

            j = 0
            while j < end:
                batch = idxs[j : j + bs]
                if len(batch) < bs and self.drop_last:
                    break
                yield batch
                j += bs

    def __len__(self):
        # approximate length for progress bars
        if self.only_fs is not None:
            buckets = [self._buckets[self.only_fs]]
        else:
            buckets = self._buckets.values()

        total = 0
        bs = self.batch_size
        for idxs in buckets:
            n = len(idxs)
            if self.drop_last:
                total += n // bs
            else:
                total += (n + bs - 1) // bs
        return total


class DataModule(pl.LightningDataModule):
    """
    A PyTorch Lightning DataModule that can be used to train, validate and test
    """

    def __init__(self, train, val, test, datasets, skip_test: bool = False):
        super().__init__()
        self.cfg = dict(train=train, val=val, test=test)
        self.datasets_list = datasets
        self.datasets = {}
        self.skip_test = skip_test

        # keep a handle to samplers so we can set_epoch()
        self._samplers = {}

    def setup(self, *args, **kwargs):
        for split in ["train", "val", "test"]:
            if split == "test" and self.skip_test:
                continue
            ds_name = self.cfg[split].dataset
            self.datasets[split] = instantiate(self.datasets_list[ds_name], _recursive_=False)

    def on_train_epoch_start(self):
        # make sampler shuffling deterministic per epoch
        s = self._samplers.get("train", None)
        if s is not None and hasattr(s, "set_epoch"):
            s.set_epoch(int(self.trainer.current_epoch))

    def _get_dataloader(self, split):
        ds = self.datasets[split]
        dl_opts = dict(self.cfg[split].dl_opts)  # copy so we can pop

        # read our new knobs (default off)
        same_sr_batch = bool(dl_opts.pop("same_sr_batch", False))
        only_fs = dl_opts.pop("only_fs", None)
        sampler_seed = int(dl_opts.pop("sampler_seed", 0))

        # always use max_collator (as before)
        collate_fn = max_collator

        if not same_sr_batch:
            # original behavior (DataLoader handles batching & shuffle)
            return torch.utils.data.DataLoader(
                ds,
                collate_fn=collate_fn,
                **dl_opts,
            )

        # same-fs batching: sampler takes over batch_size/shuffle/drop_last
        batch_size = int(dl_opts.pop("batch_size", 1))
        shuffle = bool(dl_opts.pop("shuffle", True))
        drop_last = bool(dl_opts.pop("drop_last", False))

        sampler = SameFSBucketBatchSampler(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            only_fs=only_fs,
            seed=sampler_seed,
        )
        self._samplers[split] = sampler

        # IMPORTANT: when batch_sampler is provided, do NOT pass batch_size/shuffle/sampler/drop_last
        return torch.utils.data.DataLoader(
            ds,
            batch_sampler=sampler,
            collate_fn=collate_fn,
            **dl_opts,  # num_workers, pin_memory, etc.
        )

    def train_dataloader(self):
        return self._get_dataloader("train")

    def val_dataloader(self):
        return self._get_dataloader("val")

    def test_dataloader(self):
        return self._get_dataloader("test")
