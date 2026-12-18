import math

import torch
import torch.nn.functional as F

from .utils import weighted_loss


_reduction_modes = ['none', 'mean', 'sum', 'batchmean', 'flatmean']


@weighted_loss
def gaussian_nll_loss(pred, target, logstd, eps=1e-4):
    inverse_std = torch.exp(-logstd).clamp(max=1 / eps)
    diff_weighted = (pred - target) * inverse_std
    return 0.5 * (diff_weighted.square() + math.log(2 * math.pi)) + logstd


@weighted_loss
def mse_loss(pred, target):
    """Elementwise MSE loss before reduction."""
    return F.mse_loss(pred, target, reduction='none')
