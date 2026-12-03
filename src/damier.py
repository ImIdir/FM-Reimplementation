import os 
import sys 
import numpy as np 
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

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
cases_occupee= torch.tensor([
    [column, row]
    for row in range(4)
    for column in range(4)
    if (column + row) % 2 == 0
],dtype=torch.float32)

def sample_damier(n):
    indices=torch.randint(0, len(cases_occupee),(n,))
    centrage=cases_occupee[indices]-2.0
    position_case= torch.rand(n, 2)
    return centrage + position_case

def show_points(ax, points, title, alpha=0.35):
    points = points.detach().cpu().numpy()
    ax.scatter(points[:, 0], points[:, 1], s=2, alpha=alpha, rasterized=True)
    ax.set(title=title, xlabel="x", ylabel="y", xlim=(-3, 3), ylim=(-3, 3))
    ax.set_aspect("equal")

B=1024 #taille du lot
x0 = torch.randn(B,2)
x1= sample_damier(B)
t=torch.rand(B,1)

sigma_min=0.01

def interpolate(x0,x1,t):
    sigma_t = 1 - (1-sigma_min)*t
    xt = sigma_t*x0+t*x1
    return xt
xt=interpolate(x0, x1, t)

def target_vector(x0,x1):
    return x1-(1-sigma_min)*x0

target = target_vector(x0,x1)

model = nn.Sequential(
    nn.Linear(3, 512), nn.SiLU(),
    nn.Linear(512, 512), nn.SiLU(),
    nn.Linear(512, 512), nn.SiLU(),
    nn.Linear(512, 512), nn.SiLU(),
    nn.Linear(512, 512), nn.SiLU(),
    nn.Linear(512, 2),
).to(device)

network_input = torch.cat([t, xt], dim=1) 
prediction = model(network_input)   
error=prediction-target
loss = error.square().sum(dim=1).mean()

learning_rate = 1e-3
optimizer = torch.optim.Adam(
    model.parameters(), lr=learning_rate,
    betas=(0.9, 0.999), eps=1e-8, weight_decay=0,
)

num_steps = 20_000
batch_size = 1024
loss_history = []

if os.path.exists(CHECKPOINT_PATH) and not RETRAIN:
    # Modèle déjà entraîné : on recharge les poids et l'historique de la loss.
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model"])
    loss_history = checkpoint["loss_history"]
    print(f"Modèle chargé depuis {CHECKPOINT_PATH} (pas d'entraînement)")
else:
    model.train()

    for step in range(num_steps):
        # 1. Tirer indépendamment les trois ingrédients.
        x0 = torch.randn(batch_size, 2, device=device)
        x1 = sample_damier(batch_size)
        t = torch.rand(batch_size, 1, device=device)

        # 2. Construire l'entrée et la cible de régression.
        xt = interpolate(x0, x1, t)
        target = target_vector(x0, x1)

        # 3. Prédire la vitesse et calculer la loss FM.
        prediction = model(torch.cat([t, xt], dim=1))
        loss = (prediction - target).square().sum(dim=1).mean()

        # 4. Calculer les gradients et modifier les paramètres.
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())
        if (step + 1) % 2000 == 0:
            average = sum(loss_history[-100:]) / len(loss_history[-100:])
            print(f"Mise à jour {step + 1:5d} / {num_steps} | loss moyenne : {average:.4f}")

    # Sauvegarde des poids et de l'historique de la loss.
    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    torch.save({"model": model.state_dict(), "loss_history": loss_history}, CHECKPOINT_PATH)
    print(f"Modèle sauvegardé dans {CHECKPOINT_PATH}")


# génération aec midpoint et afficher les étapes
@torch.no_grad()
def generate(model, initial_noise, steps=100):
        h = 1.0 / steps
        x = initial_noise.clone()
        trajectory = [x.clone()]

        for n in range(steps):
            t = x.new_full((len(x), 1), n * h)
            k1 = model(torch.cat([t, x], dim=1))
            midpoint = x + (h / 2) * k1
            k2 = model(torch.cat([t + h / 2, midpoint], dim=1))
            x = x + h * k2
            trajectory.append(x.clone())

        return torch.stack(trajectory)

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