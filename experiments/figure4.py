"""Génère les deux panneaux de la figure 4 pour FM-VP et FM-OT."""
import argparse
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import generate, make_model_checkboard


# Chaque ligne de la figure correspond à un champ de vitesse appris.
MODEL_FILES = (
    ("FM w/ Diffusion", "fm_vp_damier.pt"),
    ("FM w/ OT", "fm_ot_damier.pt"),
)
NFE_BUDGETS = (4, 8, 10, 20)
NFE_LABELS = [f"NFE = {budget}" for budget in NFE_BUDGETS]
TIME_LABELS = ["t = 0"] + [f"t = {j}/9" for j in range(1, 9)] + ["t = 1"]


def options():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--panel", choices=("all", "left", "right"), default="all",
                        help="Produire les deux panneaux ou seulement celui qui est choisi")
    parser.add_argument("--steps", type=int, default=108,
                        help="Pas Midpoint sur [0,1] pour le panneau gauche, multiple de 9")
    parser.add_argument("--points", type=int, default=32768, help="Nombre de particules")
    parser.add_argument("--seed", type=int, default=42, help="Graine du bruit initial")
    parser.add_argument("--bins", type=int, default=72, help="Cases par axe")
    parser.add_argument("--limit", type=float, default=3., help="Demi-largeur du domaine affiché")
    parser.add_argument("--vmax", type=float, default=.30, help="Borne haute de couleur en densité")
    parser.add_argument("--batch-size", type=int, default=1024, help="Particules par lot de calcul")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"),
                        help="Périphérique d'inférence")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints",
                        help="Dossier contenant les deux checkpoints")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures",
                        help="Dossier des PNG")
    return parser


def prepare(parser, args):
    if min(args.points, args.bins, args.batch_size) < 1:
        parser.error("points, bins et batch-size doivent être positifs")
    if not all(math.isfinite(x) and x > 0 for x in (args.limit, args.vmax)):
        parser.error("limit et vmax doivent être finis et positifs")
    missing = [args.checkpoint_dir / name for _, name in MODEL_FILES
               if not (args.checkpoint_dir / name).is_file()]
    if missing:
        parser.exit(1, "Poids entraînés requis :\n" + "\n".join(map(str, missing)) + "\n")

    models = {}
    for label, name in MODEL_FILES:
        checkpoint = torch.load(args.checkpoint_dir / name, map_location="cpu", weights_only=True)
        model = make_model_checkboard("cpu")
        model.load_state_dict(checkpoint["model"], strict=True)
        models[label] = model.to(args.device).eval()

    # Un seul tirage sur CPU, indépendant de l'initialisation des MLP et du découpage en lots.
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    noise = torch.randn(args.points, 2, generator=generator, device="cpu")
    return models, noise


@torch.no_grad()
def snapshots(model, noise, steps, indices, args):
    """Réutilise Midpoint et conserve uniquement les états demandés sur CPU."""
    calls = 0

    def count_call(module, inputs, output):
        nonlocal calls
        calls += 1

    counter = model.register_forward_hook(count_call)
    chunks = []
    try:
        for batch in noise.split(args.batch_size):
            before = calls
            trajectory = generate(model, batch.to(args.device), steps=steps)
            if calls - before != 2 * steps:
                raise RuntimeError(f"Midpoint : {calls - before} appels observés pour {steps} pas")
            # L'indice 0 contient le bruit. L'indice k est l'état après k pas de taille 1/steps.
            selected = trajectory[indices].cpu()
            if not torch.isfinite(selected).all():
                raise ValueError("Des coordonnées générées sont non finies.")
            chunks.append(selected)
    finally:
        counter.remove()
    print(f"  {steps} pas, {2 * steps} NFE vérifiées par lot, {calls} appels sur {len(chunks)} lots")
    return torch.cat(chunks, dim=1)


def save_grid(rows, columns, filename, title, args):
    """rows associe à chaque modèle une suite de tenseurs [N, 2]."""
    fig, axes = plt.subplots(len(rows), len(columns), squeeze=False, layout="constrained",
                             figsize=(1.35 * len(columns) + 1.8, 1.5 * len(rows) + .9))
    edges = np.linspace(-args.limit, args.limit, args.bins + 1)
    area = (2 * args.limit / args.bins) ** 2
    norm = Normalize(vmin=0., vmax=args.vmax)
    for i, (label, panels) in enumerate(rows.items()):
        for j, points in enumerate(panels):
            ax = axes[i, j]
            xy = points.detach().cpu().numpy()
            # Chaque point représente 1/N de la masse totale, même hors de la fenêtre.
            weights = np.full(len(xy), 1. / (len(xy) * area))
            _, _, _, mesh = ax.hist2d(xy[:, 0], xy[:, 1], bins=(edges, edges),
                                      weights=weights, density=False, cmap="viridis", norm=norm)
            ax.set(aspect="equal", xticks=[], yticks=[])
            if i == 0:
                ax.set_title(columns[j], fontsize=10)
            if j == 0:
                ax.set_ylabel(label, fontsize=9)
    fig.suptitle(title)
    fig.colorbar(mesh, ax=axes.ravel().tolist(), label="Densité", extend="max", shrink=.85)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / filename
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path)


def sampling_path_panels(models, noise, args):
    # k/steps = j/9 : chaque titre correspond exactement à un état du solveur.
    indices = list(range(0, args.steps + 1, args.steps // 9))
    rows = {}
    for label, model in models.items():
        print(label)
        rows[label] = list(snapshots(model, noise, args.steps, indices, args))
    return rows


def low_nfe_panels(models, noise, args):
    rows = {}
    for label, model in models.items():
        print(label)
        panels = []
        for budget in NFE_BUDGETS:
            steps = budget // 2
            final = snapshots(model, noise, steps, [steps], args)[0]
            panels.append(final)
        rows[label] = panels
    return rows


def main():
    parser = options()
    args = parser.parse_args()
    if args.panel != "right" and (args.steps < 9 or args.steps % 9):
        parser.error("--steps doit être un multiple positif de 9 pour atteindre exactement les dix temps")

    models, noise = prepare(parser, args)
    if args.panel in ("all", "left"):
        paths = sampling_path_panels(models, noise, args)
        save_grid(paths, TIME_LABELS, "figure4_left.png", "Évolution des distributions", args)
    if args.panel in ("all", "right"):
        finals = low_nfe_panels(models, noise, args)
        save_grid(finals, NFE_LABELS, "figure4_right.png", "Génération à faible NFE", args)


if __name__ == "__main__":
    main()
