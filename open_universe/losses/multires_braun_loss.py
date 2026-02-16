import torch
import torchaudio


class MultiResL2BraunLoss(torch.nn.Module):

    def __init__(
        self,
        window_sz=[512],
        hop_sz=None,
        eps=1e-8,
        time_domain_weight=0.5,
        scale_invariant=False,
        c=0.3,
        beta=0.3
    ):
        super().__init__()

        assert all([x % 2 == 0 for x in window_sz])
        self.window_sz = window_sz

        if hop_sz is None:
            self.hop_sz = [x // 2 for x in window_sz]
        else:
            self.hop_sz = hop_sz

        self.time_domain_weight = time_domain_weight
        self.eps = eps
        self.scale_invariant = scale_invariant
        self.stft_encoders = torch.nn.ModuleList([])
        self.c = c
        self.beta = beta

        for w, h in zip(self.window_sz, self.hop_sz):
            # with power=1, magnitude is provided directly
            stft_enc = torchaudio.transforms.Spectrogram(
                n_fft=w,
                win_length=w,
                hop_length=h,
                window_fn=torch.hann_window,
                center=True,
                normalized=False,
                onesided=True,
                pad_mode="constant",
                power=None,
            )
            self.stft_encoders.append(stft_enc)

    def forward(
        self,
        target: torch.Tensor,
        estimate: torch.Tensor,
    ):
        """forward.

        Args:
            target: (Batch, T)
            estimate: (Batch, T)
        Returns:
            loss: (Batch,)
        """
        assert target.shape == estimate.shape, (target.shape, estimate.shape)
        half_precision = (torch.float16, torch.bfloat16)
        if target.dtype in half_precision or estimate.dtype in half_precision:
            target = target.float()
            estimate = estimate.float()
        # shape bsz, samples
        if self.scale_invariant:
            scaling_factor = torch.sum(estimate * target, -1, keepdim=True) / (
                torch.sum(estimate**2, -1, keepdim=True) + self.eps
            )
        else:
            scaling_factor = 1.0

        dims = tuple(range(1, len(target.shape)))
        time_domain_loss = torch.mean(
            (estimate * scaling_factor - target)**2, dim=dims
        )

        if len(self.stft_encoders) == 0:
            return time_domain_loss.mean()
        else:
            spectral_loss = torch.zeros_like(time_domain_loss)
            for stft_enc in self.stft_encoders:
                target_spec = stft_enc(target)
                estimate_spec = stft_enc(estimate * scaling_factor)
                
                dims = tuple(range(1, len(target_spec.shape)))  # all dims but batch

                # magnitutde
                target_mag = torch.pow(abs(target_spec + 1e-16), self.c)
                estimate_mag = torch.pow(abs(estimate_spec + 1e-16), self.c)
                c_loss = [torch.mean((estimate_mag - target_mag)**2, dim=dims)]
                spectral_loss += torch.stack(c_loss, dim=0).mean(dim=0) * (1-self.beta)
                # complex

                # target_cplx = torch.mul(target_spec, torch.pow(torch.abs(target_spec + 1e-16), self.c - 1))
                # estimate_cplx = torch.mul(estimate_spec, torch.pow(torch.abs(estimate_spec + 1e-16), self.c - 1))
                # complex_loss = [torch.mean((abs(target_cplx-estimate_cplx))**2, dim=dims)]
                complex_loss = [torch.mean(torch.pow(torch.abs(
                    torch.mul(estimate_spec, torch.pow(torch.abs(estimate_spec + 1e-16), self.c - 1))
                    - torch.mul(target_spec, torch.pow(torch.abs(target_spec + 1e-16), self.c - 1))
                ), 2), dim=dims)]
                spectral_loss += torch.stack(complex_loss, dim=0).mean(dim=0) * self.beta
                
            total_loss = time_domain_loss * self.time_domain_weight + (
                1 - self.time_domain_weight
            ) * spectral_loss / len(self.stft_encoders)
            # total_loss = time_domain_loss + spectral_loss / len(self.stft_encoders)
            return total_loss.mean()

if __name__ == "__main__":
    model = MultiResL2BraunLoss(window_sz=[256, 1024, 2048], time_domain_weight=0.5)
    
    input = torch.randn(3, 32000)
    label = torch.randn(3, 32000)
    loss = model(label, input)

    print(loss)
