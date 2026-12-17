"""Regularized Gaussian-mixture factors for the observed Remedy 1 revision."""
import torch
from torch import nn


class RegularizedMixture(nn.Module):
    def __init__(self, inputs, width, components, dropout, minimum_scale):
        super().__init__()
        self.components = components
        self.minimum_scale = minimum_scale
        self.net = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(width, 3*components))

    def forward(self, inputs):
        logits, means, raw = self.net(inputs).chunk(3, dim=-1)
        return logits, means, torch.nn.functional.softplus(raw)+self.minimum_scale
