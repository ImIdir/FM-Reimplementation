# Flow Matching for Generative Modeling — Reimplementation

## Overview

This project is a PyTorch reimplementation of the paper *Flow Matching for Generative Modeling* (Lipman et al., 2023), developed as part of a Master's Machine Learning project.

The objective is to study, reproduce and evaluate Flow Matching for generative modeling.

## Current implementation

- 2D checkerboard dataset
- Gaussian conditional probability paths w/ the spetial case of Optimal Transport conditional paths
- Conditional Flow Matching objective
- MLP with five hidden layers of 512 neurons
- Midpoint ODE solver
- Sampling and visualization
- Training loss visualization

## Installation

```bash
pip install -r requirements.txt
```

## Training and generation

```bash
python src/damier.py
```

## Roadmap

- [x] Implement FM-OT on a 2D checkerboard
- [ ] Evaluate generated distributions
- [ ] Compare theoretical and learned marginal probability paths
- [ ] Implement and compare ODE solvers
- [ ] Implement FM-Diffusion with VP probability paths
- [ ] Compare FM-OT and FM-Diffusion
- [ ] Implement a U-Net architecture
- [ ] Conduct experiments on CIFAR-10

## Reference

Lipman et al., *Flow Matching for Generative Modeling*, ICLR 2023.

[https://arxiv.org/abs/2210.02747](https://arxiv.org/abs/2210.02747)

## Project status

Work in progress.
