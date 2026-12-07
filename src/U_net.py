import os 
import torch
import torch.nn as nn


def time_embedding(t,embedding_dim):
    half=embedding_dim//2
    t=t.unsqueeze(1)        
    i=torch.arange(half, device=t.device)
    i=i.unsqueeze(0)
    frequ_i=10000**(-i/half)
    angle=1000*frequ_i*t
    sinus=torch.sin(angle)
    cosinus=torch.cos(angle)
    return torch.cat([sinus,cosinus],dim=1)

class Resblock(nn.Module):
    def __init__(self,in_channels,out_channels,time_dim,num_groups=32):
        super().__init__()
        self.normalization1=nn.GroupNorm(num_groups, in_channels)
        self.activation=nn.SiLU()
        self.convolution1=nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.linear=nn.Linear(time_dim,out_channels)
        self.normalization2=nn.GroupNorm(num_groups, out_channels)
        self.convolution2=nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)

        if in_channels==out_channels:
            self.shortcut=nn.Identity()
        else :
            self.shortcut=nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self,x,time_vector):
        y=self.convolution1(self.activation(self.normalization1(x)))
        T=self.linear(self.activation(time_vector))
        T=T.unsqueeze(-1).unsqueeze(-1)
        y=y+T 
        y=self.convolution2(self.activation(self.normalization2(y))) 
        return y+self.shortcut(x)     



