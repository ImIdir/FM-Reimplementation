# Flow Matching for Generative Modeling — Reimplementation

## Overview

This project is a PyTorch reimplementation of the paper *Flow Matching for Generative Modeling* (Lipman et al., 2023), developed as part of a Master's Machine Learning project.

The objective is to study, reproduce and evaluate Flow Matching for generative modeling.

## Current implementation

- 2D checkerboard dataset
- Gaussian conditional probability paths:
  - Optimal Transport (OT) conditional paths (Eq. 20–23)
  - Variance Preserving (VP) diffusion conditional paths (Eq. 18–19, β_min = 0.1, β_max = 20)
- Conditional Flow Matching objective
- MLP with five hidden layers of 512 neurons
- Midpoint ODE solver
- Saving and reloading of trained models
- Sampling and visualization
- Training loss visualization

Code structure:

- `src/common.py`: data, model, optimizer, training loop and generation shared by all experiments
- `src/paths.py`: OT and VP probability paths (`interpolate_*` and `target_vector_*`)
- `src/damier.py`: FM-OT on the checkerboard
- `src/checkboard_FM_VP.py`: FM-VP on the checkerboard

## Installation

```bash
pip install -r requirements.txt
```

## Training and generation

```bash
python src/damier.py             # FM-OT
python src/checkboard_FM_VP.py   # FM-VP
```

The first run trains the model and saves it in `checkpoints/`. Later runs load the saved model and only generate the figures. Add `--retrain` to train again from scratch:

```bash
python src/damier.py --retrain             # FM-OT
python src/checkboard_FM_VP.py --retrain   # FM-VP
```

Figures are saved in `figures/` (FM-OT) and `figures_vp_damier/` (FM-VP).

## Roadmap

- [x] Implement FM-OT on a 2D checkerboard
- [ ] Evaluate generated distributions
- [ ] Compare theoretical and learned marginal probability paths
- [ ] Implement and compare ODE solvers
- [x] Implement FM-Diffusion with VP probability paths
- [ ] Compare FM-OT and FM-Diffusion
- [ ] Implement a U-Net architecture
- [ ] Conduct experiments on CIFAR-10

## Reference

Lipman et al., *Flow Matching for Generative Modeling*, ICLR 2023.

[https://arxiv.org/abs/2210.02747](https://arxiv.org/abs/2210.02747)

## Project status

Work in progress.
