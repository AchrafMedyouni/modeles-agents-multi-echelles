"""Construit un jeu de relaxations conditionnelles à partir de prix (réels ou simulés).

Usage :
    python scripts/make_relaxation.py --config configs/relax_sp500_delta.yaml

Écrit data/processed/<nom>.npz et la figure de contrôle data/processed/<nom>.png, <nom>
étant le nom du fichier de config. Les données brutes de data/raw/ ne sont jamais modifiées.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from pinn_chiarella.data import save_dataset
from pinn_chiarella.plotting import plot_synthetic_check
from pinn_chiarella.prices import (
    load_price_panel,
    normalized_prices,
    relaxation_dataset,
    simulate_price_panel,
    state_from_prices,
)
from pinn_chiarella.sde import ChiarellaParams

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="config YAML du jeu")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed, source, prep = int(config["seed"]), config["source"], config["preprocessing"]
    horizon, value_days = int(prep["trend_horizon_days"]), int(prep["value_days"])
    rng = np.random.default_rng(seed)

    true_params = None
    if source["kind"] == "simulated":
        params = ChiarellaParams(**source["model"])
        true_params = params.as_dict()
        price = simulate_price_panel(
            params, int(source["n_assets"]), int(source["n_days"]), horizon, value_days, rng
        )
        label = "prix simulés (paramètres connus)"
    else:
        _, symbols, log_price = load_price_panel(ROOT / source["path"])
        shuffle = bool(source.get("shuffle", False))
        price = normalized_prices(
            log_price,
            horizon,
            int(prep["vol_days"]),
            float(prep["clip"]),
            shuffle_rng=rng if shuffle else None,
        )
        label = f"{len(symbols)} actions" + (", rendements permutés (placebo)" if shuffle else "")

    delta, m, age = state_from_prices(price, horizon, value_days)
    relax = config["relaxation"]
    dataset, stats = relaxation_dataset(
        delta,
        m,
        age,
        horizon=horizon,
        value_days=value_days,
        lags=relax["lags_days"],
        lag_test=int(relax["lag_test_days"]),
        n_samples=int(relax["n_samples"]),
        n_test=int(relax["n_test"]),
        condition=relax["condition"],
        burn_in=int(prep["burn_in_days"]),
        test_fraction=float(relax["test_fraction"]),
        seed=seed,
        true_params=true_params,
    )

    out = ROOT / "data" / "processed" / f"{args.config.stem}.npz"
    save_dataset(dataset, out, with_paths=True)
    plot_synthetic_check(
        dataset,
        out.with_suffix(".png"),
        title=f"{args.config.stem} — {label} ; H = {horizon} j, L = {value_days} j, "
        f"condition {relax['condition']}, N = {relax['n_samples']}",
    )
    print(f"Données : {out}  (snapshots {dataset.snapshots.shape})")
    print(
        f"  état stationnaire : écart-type δ = {stats['std_delta']:.3f}, M = {stats['std_m']:.3f}, "
        f"corrélation = {stats['corr']:+.3f}, {stats['n_starts']} départs possibles"
    )
    print(f"  taux de la moyenne mobile λ = H / L = {dataset.value_rate:.6f}")
    for lag, snap in zip(relax["lags_days"], dataset.snapshots, strict=True):
        mean, std = snap.mean(axis=0), snap.std(axis=0)
        print(
            f"  {lag:>4} j  δ : {mean[0]:+.3f} ± {std[0]:.3f}    M : {mean[1]:+.3f} ± {std[1]:.3f}"
        )


if __name__ == "__main__":
    main()
