"""Compare la relaxation moyenne de plusieurs jeux de particules (réel, placebo, simulé).

Usage :
    python scripts/plot_relaxation.py --data relax_sp500_delta relax_placebo_delta \
        --out experiments/relaxation/moyennes_delta.png

Les noms sont ceux des fichiers de data/processed/ (sans extension).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pinn_chiarella.data import load_dataset
from pinn_chiarella.plotting import plot_relaxation_means

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", nargs="+", required=True, help="jeux de data/processed/")
    parser.add_argument("--out", type=Path, required=True, help="figure de sortie")
    args = parser.parse_args()
    datasets = {
        name: load_dataset(ROOT / "data" / "processed" / f"{name}.npz") for name in args.data
    }
    plot_relaxation_means(datasets, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
