# Flow Matching Reimplementation

**Status** — Work in progress.

This repository is part of my Master MLA project on reimplementing *Flow Matching for Generative Modeling*. The current milestone is a PyTorch implementation of Conditional Flow Matching with the Optimal Transport (OT) path on a synthetic 2D checkerboard.

**Paper** — Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. *Flow Matching for Generative Modeling*. ICLR 2023. [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)

## Current experiment

The target distribution is uniform over eight alternating cells in a 4 × 4 checkerboard. At every training step, the script draws Gaussian noise $x_0$, a checkerboard sample $x_1$, and a time $t$ uniformly in $[0,1]$. The model is an MLP with **five hidden layers of 512 units** and SiLU activations. It takes three scalars (time and two position coordinates) and outputs a two-dimensional velocity.

### Conditional Flow Matching objective

The OT conditional path and its target velocity follow equations (22) and (23) of the paper.

$$
x_t = \bigl[1-(1-\sigma_{\min})t\bigr]x_0 + t x_1
$$

$$
u = \frac{d x_t}{dt} = x_1 - (1-\sigma_{\min})x_0
$$

Training with Adam minimizes the mean squared Euclidean error in the predicted velocity.

$$
\mathcal{L}_{\mathrm{CFM}}(\theta) =
\mathbb{E}_{t,x_0,x_1}\left[\left\|v_\theta(t,x_t)-u\right\|_2^2\right]
$$

The path gives $x_t$ directly during training. The script uses $\sigma_{\min}=0.01$, a batch size of 1,024, a learning rate of $10^{-3}$, and 20,000 updates on CPU.

### Generation with the midpoint ODE solver

To generate samples, the script starts from fresh Gaussian noise and integrates $\dot{x}=v_\theta(t,x)$ from $t=0$ to $t=1$. It uses the explicit midpoint method with 100 fixed steps and two network evaluations per step.

$$
\begin{aligned}
k_1 &= v_\theta(t_n,x_n) \\
k_2 &= v_\theta(t_n+h/2,x_n+h k_1/2) \\
x_{n+1} &= x_n+h k_2
\end{aligned}
$$

## Installation and execution

From the repository root, create a Python environment and install the dependencies. The pinned versions match the development environment used for this experiment (Python 3.9.6 on macOS).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the checkerboard experiment with the following command. It trains on CPU and opens plots of the generated samples, their evolution over time, and the training loss.

```bash
python src/damier.py
```

## Roadmap

- Evaluate the learned distribution quantitatively, including cell coverage and the distribution within each cell.
- Compare ODE solvers at matched numbers of vector field evaluations.
- Implement Flow Matching with a variance-preserving (VP) diffusion path.
- Build a time-conditioned U-Net and extend the experiments to CIFAR-10.
