import torch

def si_snr_loss(preds: torch.Tensor, target: torch.Tensor, eps=1e-8) -> torch.Tensor:
    """
    Compute Scale-Invariant Signal-to-Noise Ratio (SI-SNR) Loss.
    
    Parameters:
    preds : torch.Tensor
        The estimated signals, shape (batch, channels, time)
    target : torch.Tensor
        The ground truth signals, shape (batch, channels, time)
    eps : float, optional
        Small constant to avoid division by zero, default is 1e-8
    
    Returns:
    torch.Tensor
        The SI-SNR loss value (negative SI-SNR)
    """
    preds = preds - preds.mean(dim=-1, keepdim=True)  # Zero-mean normalization
    target = target - target.mean(dim=-1, keepdim=True)
    
    target_energy = torch.sum(target ** 2, dim=-1, keepdim=True) + eps  # Energy of target
    projection = torch.sum(preds * target, dim=-1, keepdim=True) * target / target_energy  # Projection of preds onto target
    noise = preds - projection  # Residual noise
    
    si_snr = 10 * torch.log10((torch.sum(projection ** 2, dim=-1) + eps) / (torch.sum(noise ** 2, dim=-1) + eps))
    return -si_snr.mean()  # Return negative SI-SNR as loss
