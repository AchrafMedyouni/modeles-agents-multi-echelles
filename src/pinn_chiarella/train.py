"""Boucle d'entraînement du PINN Fokker-Planck, pilotée par une config YAML.

Loss : L = τ·L_pde + Σ_i L_data(t_i). Les sorties vont dans experiments/<nom>/ :
config copiée, log JSON (toutes les `log_every` itérations : losses, paramètres, masse totale
de p̃ aux instants observés) et poids du modèle.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from pinn_chiarella.data import SnapshotDataset, load_dataset
from pinn_chiarella.losses import LOG_EPS, data_loss, pde_loss, sample_uniform
from pinn_chiarella.models import ChiarellaPINN, build_model
from pinn_chiarella.sde import fundamental_demand

# Le log est réécrit sur disque à cette fréquence (en nombre d'enregistrements).
FLUSH_EVERY = 10


@dataclass
class TrainResult:
    """Résultat d'un entraînement.

    Attributs :
        model : modèle entraîné.
        log : contenu du log JSON (vraies valeurs, valeurs initiales, historique, durée…).
        dataset : données utilisées.
        out_dir : dossier de sortie de l'expérience.
    """

    model: ChiarellaPINN
    log: dict[str, Any]
    dataset: SnapshotDataset
    out_dir: Path


def resolve_device(name: str) -> torch.device:
    """Convertit le champ `device` de la config ('cpu', 'cuda', 'auto'…) en device PyTorch."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def data_domain(snapshots: np.ndarray, margin: float) -> tuple[np.ndarray, np.ndarray]:
    """Bornes (lo, hi) du domaine en (δ, M) : étendue des données, élargie de `margin`."""
    points = snapshots.reshape(-1, snapshots.shape[-1])
    return points.min(axis=0) - margin, points.max(axis=0) + margin


def demand_profile(model: ChiarellaPINN, dataset: SnapshotDataset, n: int = 200) -> dict[str, Any]:
    """Demande des fondamentalistes apprise (et vraie si connue) sur une grille du domaine de δ.

    Renvoie la grille, f apprise, la zone couverte par les données (percentiles 1 et 99 de δ)
    et, si les vrais paramètres sont connus, la vraie f, l'erreur quadratique moyenne dans la
    zone et le gain de f apprise (projection sur la vraie f : ⟨f, f_vraie⟩ / ⟨f_vraie, f_vraie⟩ ;
    1 si le rappel est retrouvé, < 1 s'il est sous-estimé).
    """
    density = model.density
    grid = torch.linspace(float(density.lo[0]), float(density.hi[0]), n, device=density.lo.device)
    with torch.no_grad():
        learned = model.demand(grid.unsqueeze(1)).squeeze(1).cpu().numpy()
    grid_np = grid.cpu().numpy()
    d_lo, d_hi = np.percentile(dataset.snapshots[:, :, 0], [1, 99])
    profile: dict[str, Any] = {
        "delta": grid_np.tolist(),
        "learned": learned.tolist(),
        "true": None,
        "data_range": [float(d_lo), float(d_hi)],
        "rmse_data_range": None,
        "gain_data_range": None,
    }
    truth = dataset.true_params
    if "kappa" in truth:
        true = fundamental_demand(grid_np, truth["kappa"], truth.get("kappa3", 0.0))
        inside = (grid_np >= d_lo) & (grid_np <= d_hi)
        profile["true"] = true.tolist()
        profile["rmse_data_range"] = float(np.sqrt(np.mean((learned - true)[inside] ** 2)))
        profile["gain_data_range"] = float(
            np.sum((learned * true)[inside]) / np.sum(true[inside] ** 2)
        )
    return profile


def test_nll(model: ChiarellaPINN, dataset: SnapshotDataset, device: torch.device) -> float:
    """Log-vraisemblance négative moyenne du snapshot de test (instant non observé) sous p̃.

    Plus elle est basse, mieux la densité apprise prédit l'instant non observé. Elle ne se
    compare qu'entre runs partageant le même snapshot de test.
    """
    x = torch.tensor(dataset.test_snapshot, dtype=torch.float32, device=device)
    t = torch.full((x.shape[0], 1), dataset.t_test, device=device)
    with torch.no_grad():
        return float(-torch.log(model.density(x, t) + LOG_EPS).mean())


def train(
    config: dict[str, Any],
    data_path: Path,
    out_dir: Path,
    iterations: int | None = None,
    verbose: bool = True,
    extra_log: dict[str, Any] | None = None,
) -> TrainResult:
    """Entraîne le PINN décrit par `config` sur le jeu de données `data_path`.

    Arguments :
        config : config de l'expérience (sections `model` et `training`, `seed`, `device`).
        data_path : fichier .npz écrit par scripts/make_synthetic.py ou make_relaxation.py.
        out_dir : dossier de sortie (créé si besoin).
        iterations : remplace `training.iterations` (runs courts, tests).
        verbose : affiche l'avancement toutes les 1000 itérations.
        extra_log : champs ajoutés tels quels au log (par exemple le cas d'un sweep).
    """
    cfg_model, cfg_train = config["model"], config["training"]
    seed = int(config["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_device(config.get("device", "cpu"))

    dataset = load_dataset(data_path)
    lo_np, hi_np = data_domain(dataset.snapshots, float(cfg_model.get("margin", 0.5)))
    lo = torch.tensor(lo_np, dtype=torch.float32, device=device)
    hi = torch.tensor(hi_np, dtype=torch.float32, device=device)
    snapshots = torch.tensor(dataset.snapshots, dtype=torch.float32, device=device)
    t_obs = torch.tensor(dataset.t_obs, dtype=torch.float32, device=device)
    t_max = float(dataset.t_obs.max())

    lam = float(cfg_model["fixed"].get("lam", 0.0))
    if not np.isclose(lam, dataset.value_rate, rtol=1e-3, atol=1e-9):
        raise ValueError(
            f"model.fixed.lam = {lam:g} ne correspond pas au taux de la moyenne mobile V des "
            f"données ({dataset.value_rate:g})."
        )
    model = build_model(cfg_model, lo, hi, t_max).to(device)
    n_iter = int(cfg_train["iterations"] if iterations is None else iterations)
    tau = float(cfg_train["tau"])
    n_col, n_int = int(cfg_train["n_collocation"]), int(cfg_train["n_integral"])
    log_every = int(cfg_train.get("log_every", 100))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg_train["lr"]))
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(cfg_train.get("lr_step") or max(1, n_iter // 3)),
        gamma=float(cfg_train.get("lr_decay", 0.3)),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    initial = model.params.trainable_values()
    log: dict[str, Any] = {
        **(extra_log or {}),
        "seed": seed,
        "data": str(data_path),
        "n_samples": int(dataset.snapshots.shape[1]),
        "iterations": n_iter,
        "tau": tau,
        "true": {name: dataset.true_params.get(name) for name in initial},
        "initial": initial,
        "fixed": model.params.fixed,
        "domain": {"lo": lo_np.tolist(), "hi": hi_np.tolist(), "t_max": t_max},
        "t_obs": dataset.t_obs.tolist(),
        "history": [],
    }

    start = time.perf_counter()
    for it in range(n_iter + 1):
        optimizer.zero_grad()
        x_col = sample_uniform(lo, hi, n_col)
        t_col = t_max * torch.rand(n_col, 1, device=device)
        l_pde = pde_loss(
            model.density, model.drift, model.params["sigma"], model.params["alpha"], x_col, t_col
        )
        l_data = data_loss(model.density, snapshots, t_obs, lo, hi, n_int)
        loss = tau * l_pde + l_data
        loss.backward()
        optimizer.step()
        scheduler.step()

        if it % log_every == 0:
            record = {
                "it": it,
                "L_pde": l_pde.item(),
                "L_data": l_data.item(),
                "loss": loss.item(),
                **model.params.trainable_values(),
                "mass": [model.density.total_mass(t) for t in dataset.t_obs],
            }
            log["history"].append(record)
            log["duration_s"] = time.perf_counter() - start
            if len(log["history"]) % FLUSH_EVERY == 0:
                _write_log(log, out_dir)
            if verbose and it % (10 * log_every) == 0:
                print(json.dumps(record), f"{log['duration_s']:.0f}s", flush=True)

    log["duration_s"] = time.perf_counter() - start
    log["final"] = model.params.trainable_values()
    log["final_mass"] = [model.density.total_mass(t) for t in dataset.t_obs]
    log["demand"] = demand_profile(model, dataset)
    log["test_nll"] = test_nll(model, dataset, device)
    _write_log(log, out_dir)
    torch.save(model.state_dict(), out_dir / "model.pt")
    return TrainResult(model=model, log=log, dataset=dataset, out_dir=out_dir)


def _write_log(log: dict[str, Any], out_dir: Path) -> None:
    """Écrit le log JSON de l'expérience."""
    (out_dir / "log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


def load_run(out_dir: Path, root: Path) -> tuple[ChiarellaPINN, SnapshotDataset]:
    """Recharge le modèle entraîné et les données d'un run terminé.

    Arguments :
        out_dir : dossier du run (contient config.yaml et model.pt).
        root : racine du dépôt (le champ `data` de la config lui est relatif).
    """
    config = yaml.safe_load((out_dir / "config.yaml").read_text(encoding="utf-8"))
    dataset = load_dataset(root / config["data"])
    lo, hi = data_domain(dataset.snapshots, float(config["model"].get("margin", 0.5)))
    model = build_model(
        config["model"],
        torch.tensor(lo, dtype=torch.float32),
        torch.tensor(hi, dtype=torch.float32),
        float(dataset.t_obs.max()),
    )
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location="cpu"))
    return model.eval(), dataset
