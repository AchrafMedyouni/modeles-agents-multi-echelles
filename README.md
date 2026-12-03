# PINN Fokker-Planck pour le modèle de Chiarella (version minimale)

Projet S7 (CentraleSupélec, P15, encadrant D. Challet). On retrouve les paramètres d'un modèle
d'agents financiers à la Chiarella (Majewski, Ciliberti, Bouchaud 2018) avec un PINN sur
l'équation de Fokker-Planck (Chen, Yang, Duan, Karniadakis 2021), à partir de données
synthétiques.

## Installation

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Utilisation

```
python simulation.py                  # les données : figure resultats/donnees.png
python pinn_minimal.py --iters 500    # run court pour tester (≈ 2 min)
python pinn_minimal.py                # κ, β, σ inconnus (15 000 itérations, ≈ 45 min)
python pinn_minimal.py --fix-sigma    # σ fixé : test de la compensation κ / σ
pytest -q                             # tests (≈ 45 s)
```

## Les deux fichiers

- `simulation.py` : le modèle et ses vrais paramètres, et la simulation d'Euler-Maruyama qui
  produit les données (nuages de 2000 particules à t = 0 ; 0,5 ; 1 ; 2 ; 3).
- `pinn_minimal.py` : le PINN. Un réseau p(δ, M, t) apprend la densité ; κ, β, σ sont des
  scalaires entraînables. La loss vaut τ × (résidu de Fokker-Planck)² + (−log p sur les
  données + ∫ p). Le script affiche les paramètres appris et trace la convergence et la
  densité de δ à un instant non observé (t = 1,5).

## Résultats (15 000 itérations, seed 0)

| run | κ (vrai 1) | β (vrai 0,5) | σ (vrai 0,5) |
|---|---|---|---|
| tout inconnu | 0,820 (−18 %) | 0,512 (+2 %) | 0,431 (−14 %) |
| σ fixé | 0,947 (−5 %) | 0,434 (−13 %) | — |

κ et σ se compensent : la largeur du nuage à l'équilibre vaut environ σ²/(2κ), donc baisser
les deux ensemble change peu les données. Fixer σ ramène l'erreur sur κ à −5 %.

## Version complète

L'ancienne version (package, sweeps d'identifiabilité, terme manquant par MLP, régime
instable, données S&P 500) est conservée dans l'historique git, au tag `v-complet` :

```
git checkout v-complet
```
