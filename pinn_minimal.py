"""
PINN Fokker-Planck minimal pour le modèle de Chiarella.

Ce que fait ce script, dans l'ordre :
  1. simule N particules du modèle avec des paramètres connus (simulation.py) ;
  2. ne garde que des "photos" du nuage à quelques instants (les données) ;
  3. entraîne un réseau p(δ, M, t) + les paramètres κ, β, σ pour que
       - p colle aux photos (loss données),
       - p respecte l'équation de Fokker-Planck (loss physique) ;
  4. affiche les paramètres appris et trace deux figures (dans resultats/).

Usage :
    python pinn_minimal.py               # κ, β, σ inconnus
    python pinn_minimal.py --fix-sigma   # σ fixé à sa vraie valeur (test de compensation κ/σ)
    python pinn_minimal.py --iters 500   # run court pour tester
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from simulation import ALPHA, BETA, GAMMA, KAPPA, SIGMA, T_OBS, N, simulate

parser = argparse.ArgumentParser()
parser.add_argument("--iters", type=int, default=15000)
parser.add_argument("--fix-sigma", action="store_true")
args = parser.parse_args()

torch.manual_seed(0)
np.random.seed(0)

# ---------------------------------------------------------------- 1. les données
snaps = simulate(N, T_OBS)
data = {t: torch.tensor(x, dtype=torch.float32) for t, x in snaps.items()}

# Domaine de calcul : la boîte qui contient toutes les données, plus une marge.
allx = np.concatenate(list(snaps.values()))
LO = torch.tensor(allx.min(0) - 0.5, dtype=torch.float32)
HI = torch.tensor(allx.max(0) + 0.5, dtype=torch.float32)
T_MAX = max(T_OBS)
VOLUME = float(torch.prod(HI - LO))

# ---------------------------------------------------------------- 2. le PINN
# Réseau de densité : (δ, M, t) -> p > 0. Entrées ramenées dans [−1, 1].
net = nn.Sequential(
    nn.Linear(3, 32), nn.Tanh(),
    nn.Linear(32, 32), nn.Tanh(),
    nn.Linear(32, 32), nn.Tanh(),
    nn.Linear(32, 32), nn.Tanh(),
    nn.Linear(32, 1),
)  # fmt: skip


def p(x, t):
    xn = 2 * (x - LO) / (HI - LO) - 1
    tn = 2 * t / T_MAX - 1
    return nn.functional.softplus(net(torch.cat([xn, tn], dim=1)))


# Paramètres inconnus, appris en log pour rester positifs. Valeurs de départ volontairement fausses.
log_kappa = torch.tensor(np.log(0.3), requires_grad=True)
log_beta = torch.tensor(np.log(0.1), requires_grad=True)
log_sigma = torch.tensor(np.log(1.0), requires_grad=True)
unknowns = [log_kappa, log_beta] + ([] if args.fix_sigma else [log_sigma])


def params():
    sigma = torch.tensor(SIGMA) if args.fix_sigma else log_sigma.exp()
    return log_kappa.exp(), log_beta.exp(), sigma


def grad(y, x):
    """Dérivée de y par rapport à x, point par point (autograd)."""
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


def pde_loss(n=2000):
    """Résidu de Fokker-Planck sur n points tirés au hasard dans le domaine."""
    kappa, beta, sigma = params()
    x = LO + (HI - LO) * torch.rand(n, 2)
    d = x[:, :1].requires_grad_(True)
    m = x[:, 1:].requires_grad_(True)
    t = (T_MAX * torch.rand(n, 1)).requires_grad_(True)
    pv = p(torch.cat([d, m], dim=1), t)

    a_d = -kappa * d + beta * torch.tanh(GAMMA * m)  # drift de δ
    a_m = ALPHA * (a_d - m)  # drift de M
    p_d, p_m = grad(pv, d), grad(pv, m)
    transport = grad(a_d * pv, d) + grad(a_m * pv, m)
    diffusion = 0.5 * sigma**2 * (grad(p_d, d) + 2 * ALPHA * grad(p_d, m) + ALPHA**2 * grad(p_m, m))
    residual = grad(pv, t) + transport - diffusion  # vaut 0 si p obéit au modèle
    return (residual**2).mean()


def data_loss(n=2000):
    """Pour chaque photo : −log p sur les particules + intégrale de p (doit valoir 1)."""
    loss = 0.0
    for t, X in data.items():
        tt = torch.full((len(X), 1), t)
        xu = LO + (HI - LO) * torch.rand(n, 2)  # points uniformes pour estimer ∫ p
        tu = torch.full((n, 1), t)
        loss = loss - torch.log(p(X, tt) + 1e-8).mean() + VOLUME * p(xu, tu).mean()
    return loss


# ---------------------------------------------------------------- 3. l'entraînement
TAU = 10.0  # poids de la physique
opt = torch.optim.Adam(list(net.parameters()) + unknowns, lr=1e-3)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=args.iters // 3, gamma=0.3)
history = []
for it in range(args.iters + 1):
    opt.zero_grad()
    loss = TAU * pde_loss() + data_loss()
    loss.backward()
    opt.step()
    sched.step()
    if it % 100 == 0:
        history.append([it, *[v.item() for v in params()]])
    if it % 1000 == 0 or it == args.iters:
        k, b, s = (v.item() for v in params())
        print(f"it {it:6d}  loss {loss.item():8.3f}  κ {k:.3f}  β {b:.3f}  σ {s:.3f}", flush=True)

# ---------------------------------------------------------------- 4. résultats
k, b, s = (v.item() for v in params())
print("\n             vrai   appris   erreur")
for name, true, learned in (("κ", KAPPA, k), ("β", BETA, b), ("σ", SIGMA, s)):
    print(f"  {name}        {true:.3f}   {learned:.3f}   {(learned - true) / true:+.1%}")

history = np.array(history)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for i, (name, true) in enumerate((("κ", KAPPA), ("β", BETA), ("σ", SIGMA))):
    (line,) = axes[0].plot(history[:, 0], history[:, i + 1], label=f"{name} appris")
    axes[0].axhline(true, color=line.get_color(), ls="--")
axes[0].set_xlabel("itération")
axes[0].set_title("Convergence (pointillés : vraies valeurs)")
axes[0].legend()

# Densité apprise à un instant JAMAIS observé (t = 1,5) contre une nouvelle simulation.
test = simulate(10000, [1.5])[1.5]
gd = torch.linspace(float(LO[0]), float(HI[0]), 150)
gm = torch.linspace(float(LO[1]), float(HI[1]), 150)
D, M = torch.meshgrid(gd, gm, indexing="ij")
with torch.no_grad():
    grid = torch.stack([D.flatten(), M.flatten()], dim=1)
    pg = p(grid, torch.full((len(grid), 1), 1.5)).reshape(150, 150)
marginal = pg.sum(1) * (gm[1] - gm[0])  # on intègre sur M pour avoir la densité de δ
axes[1].hist(test[:, 0], bins=60, density=True, color="lightgray", label="simulation")
axes[1].plot(gd, marginal, label="PINN")
axes[1].set_xlabel("δ")
axes[1].set_title("Densité de δ à t = 1,5 (non observé)")
axes[1].legend()
plt.tight_layout()
os.makedirs("resultats", exist_ok=True)
out = "resultats/resultat_sigma_fixe.png" if args.fix_sigma else "resultats/resultat.png"
plt.savefig(out, dpi=120)
print(f"\nFigure : {out}")
