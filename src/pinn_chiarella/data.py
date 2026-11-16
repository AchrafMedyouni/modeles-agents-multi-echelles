"""Jeux de données en snapshots : génération synthétique, sauvegarde et rechargement."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pinn_chiarella.sde import (
    ChiarellaParams,
    InitialState,
    observation_steps,
    sample_initial_state,
    simulate,
)

# Pas de temps (en unités de temps) entre deux points des trajectoires de contrôle.
PATH_RESOLUTION = 0.01


@dataclass(frozen=True)
class SnapshotDataset:
    """Jeu de données : nuages de particules (δ, M) observés à quelques instants.

    Synthétique (simulé par sde.py, vrais paramètres connus) ou réel (construit à partir de
    prix par prices.py, sans vrais paramètres).

    Attributs :
        snapshots : tableau (len(t_obs), N, 2), état (δ, M) aux instants observés.
        t_obs : instants observés.
        test_snapshot : tableau (n_test, 2), état à t_test (simulation indépendante).
        t_test : instant non observé, réservé à la validation.
        true_params : vrais paramètres du modèle (vide pour des données réelles).
        seed : graine utilisée.
        dt : pas de temps de la simulation.
        paths : tableau (len(t_paths), N, 2), trajectoires des mêmes particules que
            `snapshots`, sur une grille fine (figure de contrôle uniquement ; absent d'un
            jeu rechargé depuis le disque).
        t_paths : instants de `paths`.
        value_rate : taux λ de la moyenne mobile qui sert de valeur fondamentale V
            (0 si V est constant, cas des jeux synthétiques de sde.py).
    """

    snapshots: np.ndarray
    t_obs: np.ndarray
    test_snapshot: np.ndarray
    t_test: float
    true_params: dict[str, float]
    seed: int
    dt: float
    paths: np.ndarray | None = None
    t_paths: np.ndarray | None = None
    value_rate: float = 0.0


def simulate_test_particles(config: dict[str, Any], times: Sequence[float]) -> np.ndarray:
    """Simule les particules de test (indépendantes des données d'entraînement) à des instants.

    Ce sont les mêmes particules que le snapshot de test du jeu : même graine, même flux
    aléatoire. Sert à comparer la densité apprise à un Monte-Carlo à n'importe quel instant.

    Renvoie :
        Un tableau (len(times), n_test, 2).
    """
    params = ChiarellaParams(**config["model"])
    sim = config["simulation"]
    init = InitialState(**sim.get("init", {}))
    rng_test = np.random.default_rng(np.random.SeedSequence(int(config["seed"])).spawn(2)[1])
    x0_test = sample_initial_state(int(sim["n_test"]), init, rng_test)
    return simulate(params, x0_test, times, float(sim["dt"]), rng_test)


def generate_synthetic(config: dict[str, Any]) -> SnapshotDataset:
    """Simule le jeu de données synthétique décrit par une config (voir configs/).

    Les snapshots d'entraînement et le snapshot de test viennent de deux simulations
    indépendantes, toutes deux déterminées par la graine de la config.
    """
    params = ChiarellaParams(**config["model"])
    sim = config["simulation"]
    seed, dt = int(config["seed"]), float(sim["dt"])
    init = InitialState(**sim.get("init", {}))
    t_obs = np.asarray(sim["t_obs"], dtype=float)
    t_test = float(sim["t_test"])
    rng_train = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])

    # Une seule simulation, enregistrée sur une grille fine contenant les instants observés.
    obs_steps = observation_steps(t_obs, dt)
    stride = max(1, round(PATH_RESOLUTION / dt))
    path_steps = np.union1d(np.arange(0, obs_steps[-1] + 1, stride), obs_steps)
    x0 = sample_initial_state(int(sim["n_samples"]), init, rng_train)
    paths = simulate(params, x0, path_steps * dt, dt, rng_train)

    test_snapshot = simulate_test_particles(config, [t_test])[0]

    return SnapshotDataset(
        snapshots=paths[np.searchsorted(path_steps, obs_steps)],
        t_obs=t_obs,
        test_snapshot=test_snapshot,
        t_test=t_test,
        true_params=params.as_dict(),
        seed=seed,
        dt=dt,
        paths=paths,
        t_paths=path_steps * dt,
    )


def save_dataset(dataset: SnapshotDataset, path: Path, with_paths: bool = False) -> None:
    """Sauvegarde le jeu de données en .npz.

    Les trajectoires de contrôle ne sont écrites que si `with_paths` est vrai.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if with_paths and dataset.paths is not None:
        extra = {"paths": dataset.paths, "t_paths": dataset.t_paths}
    np.savez_compressed(
        path,
        snapshots=dataset.snapshots,
        t_obs=dataset.t_obs,
        test_snapshot=dataset.test_snapshot,
        t_test=dataset.t_test,
        seed=dataset.seed,
        dt=dataset.dt,
        value_rate=dataset.value_rate,
        **extra,
        **{f"true_{name}": value for name, value in dataset.true_params.items()},
    )


def load_dataset(path: Path) -> SnapshotDataset:
    """Recharge un jeu de données écrit par `save_dataset`."""
    with np.load(path) as npz:
        return SnapshotDataset(
            snapshots=npz["snapshots"],
            t_obs=npz["t_obs"],
            test_snapshot=npz["test_snapshot"],
            t_test=float(npz["t_test"]),
            true_params={k[5:]: float(npz[k]) for k in npz.files if k.startswith("true_")},
            seed=int(npz["seed"]),
            dt=float(npz["dt"]),
            value_rate=float(npz["value_rate"]) if "value_rate" in npz.files else 0.0,
            paths=npz["paths"] if "paths" in npz.files else None,
            t_paths=npz["t_paths"] if "t_paths" in npz.files else None,
        )
