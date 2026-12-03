"""Tests rapides : le simulateur est juste, et un court entraînement du PINN va dans le bon sens."""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from simulation import simulate

RACINE = Path(__file__).resolve().parents[1]


def test_simulation_ornstein_uhlenbeck():
    """Avec β = 0, δ est un Ornstein-Uhlenbeck : moyenne et variance connues exactement."""
    np.random.seed(1)
    kappa, sigma, t = 1.0, 0.5, 1.0
    d = simulate(20000, [0.0, t], kappa=kappa, beta=0.0, sigma=sigma)[t][:, 0]
    moyenne = 1.0 * np.exp(-kappa * t)
    variance = 0.3**2 * np.exp(-2 * kappa * t) + sigma**2 / (2 * kappa) * (
        1 - np.exp(-2 * kappa * t)
    )
    assert abs(d.mean() - moyenne) < 0.02
    assert abs(d.var() / variance - 1) < 0.05


def test_pinn_court(tmp_path):
    """Run court : le script tourne, la loss décroît et σ descend depuis 1 vers 0,5.

    Au début, c'est σ qui bouge le premier ; κ et β ne montent qu'après ~1000 itérations.
    """
    sortie = subprocess.run(
        [sys.executable, str(RACINE / "pinn_minimal.py"), "--iters", "200"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    losses = [float(x) for x in re.findall(r"loss\s+([\d.]+)", sortie)]
    appris = dict(re.findall(r"^\s+(κ|β|σ)\s+[\d.]+\s+([\d.]+)", sortie, flags=re.M))
    assert losses[-1] < losses[0]
    assert 0.5 < float(appris["σ"]) < 0.98  # départ à 1
    assert (tmp_path / "resultats" / "resultat.png").exists()
