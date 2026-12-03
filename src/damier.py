import os 
import sys 
import numpy as np 
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from common import (sample_damier, show_points,generate,make_model_checkboard,make_optimizer,training_loop)
from paths import interpolate_OT,target_vector_OT

torch.manual_seed(42)
torch.set_num_threads(1)
device = torch.device("cpu")

# Fichiers de sauvegarde (chemins relatifs à la racine du projet)
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_PATH = os.path.join(PROJECT_DIR, "checkpoints", "fm_ot_damier.pt")
FIGURES_DIR = os.path.join(PROJECT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)
RETRAIN = "--retrain" in sys.argv  # python src/damier.py --retrain  → force un nouvel entraînement


#Construction du damier
B=1024 #taille du lot
x0 = torch.randn(B,2)
x1= sample_damier(B)
t=torch.rand(B,1)



xt=interpolate_OT(x0, x1, t)
target = target_vector_OT(x0,x1,t)

model = make_model_checkboard(device)

network_input = torch.cat([t, xt], dim=1) 
prediction = model(network_input)   
error=prediction-target
loss = error.square().sum(dim=1).mean()

learning_rate = 1e-3
optimizer = make_optimizer(model, learning_rate=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)

loss_history = training_loop(model,interpolate_OT,target_vector_OT,optimizer,CHECKPOINT_PATH,RETRAIN,num_steps=20_000, batch_size=1024, device ="cpu")





model.eval()
initial_noise = torch.randn(4000, 2)
trajectory = generate(model, initial_noise)
generated = trajectory[-1]
reference_data = sample_damier(4000)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
show_points(axes[0], initial_noise, "Bruit initial")
show_points(axes[1], reference_data, "Damier cible")
show_points(axes[2], generated, "Points générés avec FM-OT")
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "1_bruit_cible_generes.png"), dpi=150)
plt.show()

fig, axes = plt.subplots(1, 6, figsize=(16, 3))
for ax, index in zip(axes, [0, 20, 40, 60, 80, 100]):
    show_points(ax, trajectory[index], f"t = {index / 100:.1f}")
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "2_trajectoire.png"), dpi=150)
plt.show()

#plot de la loss 
plt.figure(figsize=(10, 4))
plt.plot(loss_history, alpha=0.3, label="Loss brute")

window = 200
smooth_loss = np.convolve(
    loss_history,
    np.ones(window) / window,
    mode="valid"
)

plt.plot(
    np.arange(window - 1, len(loss_history)),
    smooth_loss,
    label="Loss moyenne"
)

plt.xlabel("Itérations")
plt.ylabel("CFM Loss")
plt.title("Convergence de FM-OT")
plt.legend()
plt.grid()
plt.savefig(os.path.join(FIGURES_DIR, "3_loss.png"), dpi=150)
plt.show()