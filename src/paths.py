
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

beta_min=0.1
beta_max=20
def interpolate_VP(x0,x1,t):
    t = t.clamp(max=1 - 1e-5)
    sigma_t = torch.sqrt(1-(torch.exp(-(1/2)*(1-t)**2*(beta_max-beta_min)-beta_min*(1-t))))
    mean_t=torch.exp((-1/2)*((beta_min)*(1-t)+(1/2)*(1-t)**2*(beta_max-beta_min)))*x1
    xt= sigma_t*x0+ mean_t
    return xt

def target_vector_VP(x0, x1, t):
    t = t.clamp(max=1 - 1e-5)
    s = 1 - t                                                   # diffusion time
    T = beta_min * s + 0.5 * s**2 * (beta_max - beta_min)       # T(1-t)
    beta = beta_min + s * (beta_max - beta_min)                 # T'(1-t) = beta(1-t)
    alpha = torch.exp(-0.5 * T)                                 # alpha_{1-t}
    xt = interpolate_VP(x0, x1, t)                              # the current point x in Eq. 19
    return -(beta / 2) * (alpha**2 * xt - alpha * x1) / (1 - alpha**2)   # Eq. 19


