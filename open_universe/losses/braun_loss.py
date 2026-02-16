import numpy as np

import torch.nn
from torch import nn


class ComplexLossDecorator(nn.Module):
    # TODO: write test
    """
    This decorator converts feature map input (N x 2 x H x W) to complex tensor input (N x H x W).
    output is converted vice versa if output has (N x H x W) format
    """

    def __init__(self, target_module: nn.Module):
        super().__init__()
        self.target_module = target_module

    def forward(self, *input_tensors: torch.Tensor):
        converted_tensors = [
            torch.view_as_complex(torch.permute(t, (0, 2, 3, 1)).contiguous())
            for t in input_tensors
        ]
        return self.target_module.forward(*converted_tensors)


class BraunLoss(nn.Module):
    """
    This module implements the Braun-loss as described by Braund and Tashev in

    S. Braun and I. Tashev. “A Consolidated View of Loss Functions for Supervised Deep Learning-Based
    Speech Enhancement”. In: Proc. of TSP. Brno, Czech Republic, July 2021, pp. 72–76.
    """

    def __init__(self, loss_function: torch.nn.Module = torch.nn.MSELoss(), c=0.3, alpha=0.3):
        super().__init__()
        self.loss_function = loss_function
        self.c = c
        self.alpha = alpha
        
    def forward(self, prediction: torch.tensor, target: torch.tensor) -> torch.tensor:
        """
        calculated loss
        :param prediction: complex torch tensor Batch_index x Frequency_bin x Frame_index
        :param target: complex torch tensor Batch_index x Frequency_bin x Frame_index
        :return: Braun loss of output and reference
        """

        magnitude_loss = self.loss_function(
            torch.pow(torch.abs(prediction + 1e-16), self.c),
            torch.pow(torch.abs(target + 1e-16), self.c)
        )
        complex_loss = torch.mean(torch.pow(torch.abs(
            torch.mul(prediction, torch.pow(torch.abs(prediction + 1e-16), self.c - 1))
            - torch.mul(target, torch.pow(torch.abs(target + 1e-16), self.c - 1))
        ), 2))

        # magnitude_loss = self.loss_function(
        #     torch.pow(torch.abs(prediction[:,:64] + 1e-16), self.c),
        #     torch.pow(torch.abs(target[:,:64] + 1e-16), self.c)
        # )*0.3 + self.loss_function(
        #     torch.pow(torch.abs(prediction[:,64:] + 1e-16), self.c),
        #     torch.pow(torch.abs(target[:,64:] + 1e-16), self.c)
        # )*0.7
        # complex_loss = torch.mean(torch.pow(torch.abs(
        #     torch.mul(prediction[:,:64], torch.pow(torch.abs(prediction[:,:64] + 1e-16), self.c - 1))
        #     - torch.mul(target[:,:64], torch.pow(torch.abs(target[:,:64] + 1e-16), self.c - 1))
        # ), 2))*0.3 + torch.mean(torch.pow(torch.abs(
        #     torch.mul(prediction[:,64:], torch.pow(torch.abs(prediction[:,64:] + 1e-16), self.c - 1))
        #     - torch.mul(target[:,64:], torch.pow(torch.abs(target[:,64:] + 1e-16), self.c - 1))
        # ), 2))*0.7

        braun_loss = (1 - self.alpha) * magnitude_loss + self.alpha * complex_loss
        if torch.any(torch.isnan(braun_loss)):
            print("foo")
            print("bar")
            print("blah")
        return braun_loss



