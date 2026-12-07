import os 
import torch
import torch.nn as nn


def time_embedding(t,embedding_dim):
    half=embedding_dim//2
    t=t.unsqueeze(1)        
    i=torch.arange(half, device=t.device)
    i=i.unsqueeze(0)
    frequ_i=10000**(-i/half)
    sinus=torch.sin(1000*frequ_i*t)
    cosinus=torch.cos(1000*frequ_i*t)
    return torch.cat([sinus,cosinus],dim=1)


t= torch.rand(16)  
t=t.unsqueeze(1)        
i=torch.arange(64)
i=i.unsqueeze(0)
frequ_i=10000**(-i/64)
sinus=torch.sin(frequ_i*t)
print(t.shape)
print(i.shape)
print(frequ_i.shape)
print(sinus.shape)