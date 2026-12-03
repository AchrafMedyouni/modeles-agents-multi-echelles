"""
Modèle de Chiarella (V constant) et génération des données synthétiques.

État (δ, M), avec δ = P − V l'écart au fondamental et M la mémoire de tendance.
Le même bruit dW entre dans dδ et dM :
    dδ = (−κδ + β tanh(γM)) dt + σ dW
    dM = α(−κδ + β tanh(γM) − M) dt + ασ dW

Les données sont des "photos" du nuage de N particules à quelques instants T_OBS :
on garde les positions, pas les trajectoires.

Usage :
    python simulation.py    # trace la figure de contrôle des données (resultats/donnees.png)
"""

import numpy as np

KAPPA, BETA, SIGMA = 1.0, 0.5, 0.5  # vrais paramètres (à retrouver par le PINN)
ALPHA, GAMMA = 1.0, 2.0  # supposés connus
T_OBS = [0.0, 0.5, 1.0, 2.0, 3.0]  # instants observés
N = 2000  # particules par instant


def simulate(n, times, dt=1e-3, kappa=KAPPA, beta=BETA, sigma=SIGMA):
    """Euler-Maruyama : renvoie {t: tableau (n, 2) des états (δ, M) à l'instant t}."""
    d = np.random.normal(1.0, 0.3, n)  # départ hors équilibre : δ autour de 1
    m = np.random.normal(0.0, 0.3, n)
    snaps = {}
    for step in range(int(round(max(times) / dt)) + 1):
        t = round(step * dt, 6)
        if t in times:
            snaps[t] = np.stack([d, m], axis=1)
        dw = np.random.normal(0.0, np.sqrt(dt), n)
        a = -kappa * d + beta * np.tanh(GAMMA * m)  # drift de δ
        d, m = d + a * dt + sigma * dw, m + ALPHA * (a - m) * dt + ALPHA * sigma * dw
    return snaps


if __name__ == "__main__":
    import os

    import matplotlib.pyplot as plt

    np.random.seed(0)
    snaps = simulate(N, T_OBS)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for t, x in snaps.items():
        axes[0].scatter(x[:, 0], x[:, 1], s=2, alpha=0.4, label=f"t = {t:g}")
        axes[1].hist(x[:, 0], bins=50, density=True, histtype="step", label=f"t = {t:g}")
        print(f"t = {t:3g}   δ : moyenne {x[:, 0].mean():+.3f}  écart-type {x[:, 0].std():.3f}")
    axes[0].set_xlabel("δ")
    axes[0].set_ylabel("M")
    axes[0].set_title("Les données : nuages de particules aux instants observés")
    axes[0].legend(markerscale=5)
    axes[1].set_xlabel("δ")
    axes[1].set_title("Densité de δ : le nuage revient vers 0 et s'élargit")
    axes[1].legend()
    plt.tight_layout()
    os.makedirs("resultats", exist_ok=True)
    plt.savefig("resultats/donnees.png", dpi=120)
    print("Figure : resultats/donnees.png")
