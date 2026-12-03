# Projet S7 — PINN pour le modèle d'agents financiers (Chiarella)

## Contexte
Projet P15 (CentraleSupélec, encadrant D. Challet) : modèle d'agents financiers à la Chiarella / Majewski-Ciliberti-Bouchaud (2018).
Cette partie du projet : **utiliser un PINN Fokker-Planck pour identifier les paramètres du modèle** à partir de données synthétiques.

**Décision du 2026-12-03 : le dépôt est réduit à une version minimale** (deux fichiers) que l'étudiant peut comprendre et présenter. La version complète (package `pinn_chiarella`, sweeps, MLP pour le terme manquant, régime instable, S&P 500) reste dans l'historique au tag `v-complet`. Ne pas la réintroduire sans demande explicite ; toute nouvelle piste s'écrit dans le même style minimal (un script lisible, commentaires en français).

## Modèle de référence
```
dP = κ(V − P)dt + β tanh(γM)dt + σ_N dW^N
dM = −αM dt + α dP
dV = g dt + σ_V dW^V
```
Version utilisée (V constant, état (δ, M), δ = P − V, même dW dans les deux équations) :
```
dδ = (−κδ + β tanh(γM)) dt + σ dW
dM = α(−κδ + β tanh(γM) − M) dt + ασ dW
```
- κ : rappel des fondamentalistes. β : intensité des trend-followers. γ : sensibilité au signal. α : 1/horizon des TF.
- Vrais paramètres : κ = 1, β = 0,5, σ = 0,5 ; α = 1, γ = 2 supposés connus. 2000 particules observées à t = 0 ; 0,5 ; 1 ; 2 ; 3.
- Instabilité (modèle simple) : α + κ − αβγ < 0.

Références (PDF dans `docs/`, non versionnés) : Majewski et al. 2018 ; **Chen, Yang, Duan, Karniadakis 2021** (méthode) ; O'Leary et al. 2022 (SPINODE) ; Yang et al. (LDE-Net).

## Méthode
- Réseau p̃(δ, M, t) : MLP 4 × 32 tanh, sortie softplus, entrées normalisées dans [−1, 1].
- κ, β, σ : scalaires entraînables, paramétrés en log.
- L = τ·L_pde + Σ_i L_data(t_i), τ = 10. L_pde : résidu de Fokker-Planck (autograd) sur 2000 points aléatoires. L_data : −mean log p̃(X, t_i) + volume × mean p̃(uniforme, t_i).
- Bruit corrélé : diffusion ½σ²(p_δδ + 2α p_δM + α² p_MM).
- Adam lr 1e-3, StepLR (iters/3, 0,3), 15 000 itérations.

## Résultats acquis (seed 0, 15 000 itérations)
- Tout inconnu : κ 0,820 (−18 %), β 0,512 (+2 %), σ 0,431 (−14 %).
- σ fixé : κ 0,947 (−5 %), β 0,434 (−13 %).
- **κ et σ se compensent** (variance stationnaire ≈ σ²/2κ). Résultats identiques au prototype `reference/` et à la version complète.
- Avec des trajectoires à pas fin, une régression sur les incréments fait mieux que le PINN ; le PINN n'a d'intérêt que pour des observations espacées ou des distributions seules.

## Structure du dépôt
```
CLAUDE.md  README.md  requirements.txt  pyproject.toml (config pytest/ruff seulement)
simulation.py       modèle, vrais paramètres, simulateur Euler-Maruyama ; `python simulation.py` trace les données
pinn_minimal.py     le PINN (importe simulation.py), figures dans resultats/
tests/test_minimal.py
reference/          prototype pinn_chiarella.py (ne pas modifier)
docs/               articles PDF (ne pas modifier, non versionnés)
resultats/          sorties (non versionnées)
```
`data/` et `experiments/` sont d'anciennes sorties locales de la version complète, ignorées par git.

## Règles de travail
1. Toujours valider sur données synthétiques d'abord.
2. Ne pas modifier les équations du modèle (`simulation.py`) sans demander.
3. Seed fixée (0) ; paramètres de run passés en arguments de ligne de commande.
4. Figures standard : convergence des paramètres vs vraies valeurs ; densité PINN vs Monte-Carlo à un instant non observé.
5. Signaler explicitement toute paire de paramètres qui se compensent ; proposer d'en fixer un.
6. Commentaires et docstrings en français. PyTorch, CPU.
7. Ne pas lancer d'entraînements longs (> 10 min) sans prévenir. Un run complet de 15 000 itérations dure ≈ 45 min sur ce Mac (≈ 0,18 s par itération).
8. Rester simple : pas de package, pas de configs YAML, pas d'abstraction que l'étudiant ne pourrait pas expliquer.

## Commandes
```
pip install -r requirements.txt
python simulation.py
python pinn_minimal.py [--iters 500] [--fix-sigma]
pytest -q
ruff check . && ruff format .
```

## Pistes (brainstorm du 2026-12-03, aucune choisie)
- A. Telefonica, au niveau des traders : estimer directement f(δ) (linéaire, cubique, tanh), les horizons ℓ et les β, tester β_k ∝ ℓ_k^(−1.15). Données à demander à D. Challet (absentes de `data/raw/`).
- B. Calibration par inférence basée sur la simulation (`sbi`) sur l'autocorrélation des rendements (S&P 500) ; la loi a posteriori montre directement la compensation κ/σ.
- C. Régression parcimonieuse (SINDy) sur les incréments pour retrouver la formule du drift ; comparer au PINN sur les mêmes données synthétiques.
- D. Marge d'instabilité α + κ − αβγ estimée sur fenêtres glissantes (S&P 500), avant 2000 et 2008.
- E. Extension avec bascule de stratégies (Brock-Hommes) et comparaison aux faits stylisés.
- F. Niche du PINN : densités implicites des options (risque-neutre, données rarement gratuites).

## Règles git
- Conventional Commits en français : feat:, fix:, test:, docs:, refactor:, chore:.
- Un commit = un changement cohérent. Ne jamais committer si `pytest` échoue. `ruff check` et `ruff format` avant chaque commit.
- Ne jamais committer de données, de poids ni de résultats.
- Remote `origin` : https://github.com/AchrafMedyouni/modeles-agents-multi-echelles (public). Ne pousser que sur demande explicite.
