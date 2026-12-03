import os 
import torch
import torch.nn as nn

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


def make_model_checkboard(device):
      """MLP de l'article (Appendix E) : entrée (t, x, y), 5 couches cachées de 512, sortie (vx, vy)."""
      return nn.Sequential(
          nn.Linear(3, 512), nn.SiLU(),
          nn.Linear(512, 512), nn.SiLU(),
          nn.Linear(512, 512), nn.SiLU(),
          nn.Linear(512, 512), nn.SiLU(),
          nn.Linear(512, 512), nn.SiLU(),
          nn.Linear(512, 2),
      ).to(device)

def make_optimizer(model, learning_rate=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0):
    """Adam avec les paramètres de l'article (Appendix E.2)."""
    return torch.optim.Adam(
        model.parameters(), lr=learning_rate, betas=betas, eps=eps, weight_decay=weight_decay)
 

def training_loop(model,interpolate,target_vector,optimizer,CHECKPOINT_PATH,RETRAIN,num_steps=20_000, batch_size=1024, device ="cpu"):
    if os.path.exists(CHECKPOINT_PATH) and not RETRAIN:
        # Modèle déjà entraîné : on recharge les poids et l'historique de la loss.
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint["model"])
        loss_history = checkpoint["loss_history"]
        print(f"Modèle chargé depuis {CHECKPOINT_PATH} (pas d'entraînement)")
    else:
        model.train()
        loss_history = []
        for step in range(num_steps):
            # 1. Tirer indépendamment les trois ingrédients.
            x0 = torch.randn(batch_size, 2, device=device)
            x1 = sample_damier(batch_size)
            t = torch.rand(batch_size, 1, device=device)

            # 2. Construire l'entrée et la cible de régression.
            xt = interpolate(x0, x1, t)
            target = target_vector(x0, x1,t)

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

    return loss_history