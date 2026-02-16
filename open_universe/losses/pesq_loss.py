import torch
import torch.nn as nn
from torch_pesq import PesqLoss

class PESQLoss(nn.Module):
    def __init__(self, factor, sample_rate):
        super().__init__()
        self.pesq_loss = PesqLoss(factor=factor, sample_rate=sample_rate)

    def forward(self, prediction: torch.tensor, target: torch.tensor) -> torch.tensor:
        if len(prediction.shape) > 2:
            prediction = prediction.squeeze(1)
        if len(target.shape) > 2:
            target = target.squeeze(1)
        neg_pesq_loss = self.pesq_loss(target, prediction)
        neg_pesq_loss = torch.mean(neg_pesq_loss).float()
        return neg_pesq_loss
        
    def mos(self, prediction: torch.tensor, target: torch.tensor) -> torch.tensor:
        if len(prediction.shape) > 2:
            prediction = prediction.squeeze(1)
        if len(target.shape) > 2:
            target = target.squeeze(1)
        neg_pesq_loss = self.pesq_loss.mos(target, prediction)
        neg_pesq_loss = torch.mean(neg_pesq_loss).float()
        return neg_pesq_loss
