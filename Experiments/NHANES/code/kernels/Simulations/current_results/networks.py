"""Dropout denoiser used by the current selected NHANES DDPMs."""
import numpy as np
import torch
from torch import nn

class RegularizedDenoiser(nn.Module):
    def __init__(self,dimension,width,dropout):
        super().__init__()
        self.register_buffer('frequencies',torch.exp(torch.linspace(0,np.log(1000),16)))
        layers=[];features=dimension+32
        for _ in range(3):
            layers.extend((nn.Linear(features,width),nn.SiLU(),nn.Dropout(dropout)));features=width
        layers.append(nn.Linear(width,dimension));self.net=nn.Sequential(*layers)
        for module in self.modules():
            if isinstance(module,nn.Linear):
                nn.init.xavier_uniform_(module.weight);nn.init.zeros_(module.bias)

    def forward(self,x,t):
        angles=2*torch.pi*t[:,None].float()/199*self.frequencies[None,:]
        return self.net(torch.cat((x,torch.sin(angles),torch.cos(angles)),1))
