
import numpy as np 
import torch
import torch.nn as nn



sigma_min = 0.01
def interpolate_OT(x0,x1,t):
    sigma_t = 1 - (1-sigma_min)*t
    xt = sigma_t*x0+t*x1
    return xt

def target_vector_OT(x0,x1,t):
    return x1-(1-sigma_min)*x0
