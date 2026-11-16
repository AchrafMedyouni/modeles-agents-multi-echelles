"""Des prix aux particules : état (δ, M) reconstruit à partir de séries de prix.

Hypothèses de travail pour les données réelles (une action = un actif) :

- on retire le facteur de marché (rendement moyen du jour) : le bruit restant est supposé
  propre à chaque action, comme l'exige l'équation de Fokker-Planck ;
- chaque rendement est divisé par la volatilité récente de l'action : toutes les actions
  sont supposées suivre le même modèle dans ces unités, avec σ de l'ordre de 1 ;
- l'unité de temps est l'horizon H des suiveurs de tendance, donc α = 1 ;
- la valeur fondamentale V, non observée, est remplacée par une moyenne mobile exponentielle
  du prix sur L jours. Alors dV = λ(P − V)dt avec λ = H / L par unité de temps, et
  δ = P − V suit le drift du modèle diminué de λδ (voir models.ChiarellaPINN.drift).

Les particules sont des « relaxations conditionnelles » : des couples (actif, date de départ)
tirés avec un poids qui favorise un état initial hors équilibre, puis suivis à plusieurs
horizons. Le nuage part ainsi d'un état inhabituel et revient vers l'équilibre.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from pinn_chiarella.data import SnapshotDataset
from pinn_chiarella.sde import ChiarellaParams, drift


def load_price_panel(path: Path) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Charge un fichier parquet (symbol, date, adj_close) en panel de log-prix.

    Renvoie :
        (dates (T,), symboles (n), log-prix (T, n)). NaN hors de la période de cotation de
        chaque action ; les jours manquants à l'intérieur sont remplis par le dernier prix.
    """
    import pandas as pd

    frame = pd.read_parquet(path, columns=["symbol", "date", "adj_close"])
    wide = frame.pivot(index="date", columns="symbol", values="adj_close").sort_index()
    wide = wide.ffill().where(wide.bfill().notna())
    return wide.index.to_numpy(), list(wide.columns), np.log(wide.to_numpy(dtype=float))


def normalized_prices(
    log_price: np.ndarray,
    horizon: int,
    vol_days: int = 120,
    clip: float = 8.0,
    shuffle_rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Prix normalisés : rendements hors marché, divisés par la volatilité récente, cumulés.

    Arguments :
        log_price : log-prix (T, n), NaN hors cotation.
        horizon : horizon H des suiveurs de tendance, en jours (unité de temps du modèle).
        vol_days : horizon, en jours, de la volatilité mobile (connue la veille).
        clip : écrêtage des rendements normalisés, en écarts-types.
        shuffle_rng : si fourni, les rendements de chaque action sont permutés dans le temps
            (placebo : même distribution, plus aucune dépendance temporelle).

    Renvoie :
        Le prix normalisé (T, n), NaN tant que la volatilité n'est pas estimée. Ses
        accroissements quotidiens ont une variance 1 / H : variance 1 par unité de temps.
    """
    n_days, n_assets = log_price.shape
    ret = np.full_like(log_price, np.nan)
    ret[1:] = np.diff(log_price, axis=0)
    counts = np.sum(np.isfinite(ret), axis=1)
    market = np.where(counts > 0, np.nansum(ret, axis=1) / np.maximum(counts, 1), 0.0)
    resid = ret - market[:, None]

    # Variance mobile : moyenne courante pendant les vol_days premiers jours, puis exponentielle.
    z = np.full_like(resid, np.nan)
    var = np.zeros(n_assets)
    seen = np.zeros(n_assets)
    for t in range(n_days):
        ok = np.isfinite(resid[t])
        ready = ok & (seen >= vol_days)
        z[t, ready] = resid[t, ready] / np.sqrt(var[ready])
        seen[ok] += 1
        weight = np.maximum(1.0 / vol_days, 1.0 / np.maximum(seen[ok], 1.0))
        var[ok] += weight * (resid[t, ok] ** 2 - var[ok])

    z = np.clip(z, -clip, clip)
    z /= np.nanstd(z)
    if shuffle_rng is not None:
        for i in range(n_assets):
            ok = np.isfinite(z[:, i])
            z[ok, i] = shuffle_rng.permutation(z[ok, i])
    price = np.nancumsum(z, axis=0) / np.sqrt(horizon)
    return np.where(np.isfinite(z), price, np.nan)


def state_from_prices(
    price: np.ndarray, horizon: int, value_days: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruit l'état (δ, M) à partir de prix normalisés.

    Par jour, avec ΔP l'accroissement du prix :
        M ← (1 − 1/H) M + ΔP          (schéma d'Euler de dM = −M dt + dP, pas 1/H, α = 1)
        V ← V + (P − V) / L           (moyenne mobile exponentielle sur L jours)
        δ = P − V

    Arguments :
        price : prix normalisés (T, n), NaN avant le début de chaque actif.
        horizon : H, en jours. value_days : L, en jours.

    Renvoie :
        (δ (T, n), M (T, n), âge (T, n)) : l'âge est le nombre de jours depuis le premier prix
        de l'actif (−1 avant), pour écarter la période de rodage de V.
    """
    n_days, n_assets = price.shape
    delta = np.full_like(price, np.nan)
    m = np.full_like(price, np.nan)
    age = np.full(price.shape, -1, dtype=int)
    value = np.zeros(n_assets)
    trend = np.zeros(n_assets)
    last = np.zeros(n_assets)
    started = np.zeros(n_assets, dtype=bool)
    days = np.zeros(n_assets, dtype=int)
    for t in range(n_days):
        ok = np.isfinite(price[t])
        new = ok & ~started
        value[new], last[new], trend[new] = price[t, new], price[t, new], 0.0
        old = ok & started
        trend[old] = (1.0 - 1.0 / horizon) * trend[old] + (price[t, old] - last[old])
        value[old] += (price[t, old] - value[old]) / value_days
        days[old] += 1
        last[ok] = price[t, ok]
        started |= ok
        delta[t, ok], m[t, ok], age[t, ok] = price[t, ok] - value[ok], trend[ok], days[ok]
    return delta, m, age


def simulate_price_panel(
    params: ChiarellaParams,
    n_assets: int,
    n_days: int,
    horizon: int,
    value_days: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simule des prix journaliers sous l'hypothèse « V = moyenne mobile du prix ».

    Le prix suit les équations de sde.py (drift du modèle évalué en δ = P − V et M), avec un
    pas d'un jour, soit 1 / H unité de temps ; V et M sont mis à jour comme dans
    `state_from_prices`. Sert à valider toute la chaîne de traitement sur des paramètres connus.

    Renvoie :
        Les prix (n_days, n_assets), déjà en unités du modèle.
    """
    dt = 1.0 / horizon
    price = np.zeros((n_days, n_assets))
    p, value, trend = np.zeros(n_assets), np.zeros(n_assets), np.zeros(n_assets)
    for t in range(1, n_days):
        a_price, _ = drift(
            p - value,
            trend,
            kappa=params.kappa,
            kappa3=params.kappa3,
            beta=params.beta,
            alpha=params.alpha,
            gamma=params.gamma,
        )
        step = a_price * dt + params.sigma * rng.normal(0.0, np.sqrt(dt), n_assets)
        p = p + step
        trend = (1.0 - 1.0 / horizon) * trend + step
        value = value + (p - value) / value_days
        price[t] = p
    return price


def relaxation_dataset(
    delta: np.ndarray,
    m: np.ndarray,
    age: np.ndarray,
    *,
    horizon: int,
    value_days: int,
    lags: Sequence[int],
    lag_test: int,
    n_samples: int,
    n_test: int,
    condition: Mapping[str, float],
    burn_in: int,
    test_fraction: float,
    seed: int,
    true_params: Mapping[str, float] | None = None,
) -> tuple[SnapshotDataset, dict[str, float]]:
    """Construit les nuages de relaxation conditionnelle à partir de l'état (δ, M).

    Chaque particule est un couple (actif, date de départ) tiré avec un poids gaussien sur son
    état initial, puis observé `lags` jours plus tard. Les particules de test viennent
    d'actifs tenus à l'écart de l'entraînement.

    Arguments :
        delta, m, age : sorties de `state_from_prices`.
        horizon, value_days : H et L, en jours.
        lags : horizons d'observation, en jours (croissants, commençant à 0).
        lag_test : horizon du snapshot de test, absent de `lags`.
        n_samples, n_test : nombre de particules d'entraînement et de test.
        condition : poids sur l'état initial, en écarts-types stationnaires : `delta_center`,
            `delta_width` et/ou `m_center`, `m_width`.
        burn_in : âge minimal, en jours, d'un actif à la date de départ (rodage de V).
        test_fraction : part des actifs réservée au test.
        seed : graine du tirage.
        true_params : vrais paramètres si les prix sont simulés.

    Renvoie :
        (jeu de données, statistiques stationnaires de l'état : écarts-types et corrélation).
    """
    rng = np.random.default_rng(seed)
    n_days, n_assets = delta.shape
    max_lag = max(*lags, lag_test)
    start_ok = np.zeros(delta.shape, dtype=bool)
    start_ok[: n_days - max_lag] = (age[: n_days - max_lag] >= burn_in) & np.isfinite(
        delta[max_lag:]
    )
    is_test_asset = rng.permutation(n_assets) < round(test_fraction * n_assets)

    d0, m0 = delta[start_ok], m[start_ok]
    stats = {
        "std_delta": float(d0.std()),
        "std_m": float(m0.std()),
        "corr": float(np.corrcoef(d0, m0)[0, 1]),
        "n_starts": int(d0.size),
    }

    log_w = np.zeros(delta.shape)
    for name, values, std in (("delta", delta, stats["std_delta"]), ("m", m, stats["std_m"])):
        if f"{name}_center" in condition:
            center, width = condition[f"{name}_center"] * std, condition[f"{name}_width"] * std
            log_w -= 0.5 * ((values - center) / width) ** 2
    weights = np.where(start_ok, np.exp(np.where(start_ok, log_w, -np.inf)), 0.0)

    def draw(asset_mask: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        w = (weights * asset_mask[None, :]).ravel()
        picks = rng.choice(w.size, size=n, replace=False, p=w / w.sum())
        return np.unravel_index(picks, delta.shape)

    t0, asset = draw(~is_test_asset, n_samples)
    offsets = np.arange(max(lags) + 1)
    paths = np.stack(
        [delta[t0[None, :] + offsets[:, None], asset], m[t0[None, :] + offsets[:, None], asset]],
        axis=2,
    )
    t0_test, asset_test = draw(is_test_asset, n_test)
    test = np.stack(
        [delta[t0_test + lag_test, asset_test], m[t0_test + lag_test, asset_test]], axis=1
    )
    dataset = SnapshotDataset(
        snapshots=paths[np.asarray(lags)],
        t_obs=np.asarray(lags, dtype=float) / horizon,
        test_snapshot=test,
        t_test=lag_test / horizon,
        true_params=dict(true_params or {}),
        seed=seed,
        dt=1.0 / horizon,
        paths=paths,
        t_paths=offsets / horizon,
        value_rate=horizon / value_days,
    )
    return dataset, stats
