"""Tests de la chaîne « des prix aux particules » et du drift à valeur V mobile."""

import numpy as np
import pytest
import torch

from pinn_chiarella.models import ChiarellaPINN, DensityNet, PhysicalParams
from pinn_chiarella.prices import (
    normalized_prices,
    relaxation_dataset,
    simulate_price_panel,
    state_from_prices,
)
from pinn_chiarella.sde import ChiarellaParams

H, L = 20, 100
WALK = ChiarellaParams(kappa=0.0, kappa3=0.0, beta=0.0, sigma=1.0, alpha=1.0, gamma=1.0)


def panel(params: ChiarellaParams, seed: int = 0) -> np.ndarray:
    return simulate_price_panel(params, 200, 3000, H, L, np.random.default_rng(seed))


def test_marche_aleatoire_ecarts_types_stationnaires():
    # Sans rappel ni tendance : δ et M sont des processus d'Ornstein-Uhlenbeck de taux λ et 1,
    # de variances σ²/(2λ) et σ²/2.
    delta, m, age = state_from_prices(panel(WALK), H, L)
    ok = age >= 5 * L
    lam = H / L
    assert delta[ok].std() == pytest.approx(np.sqrt(1 / (2 * lam)), rel=0.1)
    assert m[ok].std() == pytest.approx(np.sqrt(0.5), rel=0.05)


def test_le_rappel_resserre_delta():
    rappel = ChiarellaParams(kappa=1.0, kappa3=0.0, beta=0.0, sigma=1.0, alpha=1.0, gamma=1.0)
    d_walk, _, age = state_from_prices(panel(WALK), H, L)
    d_rappel, _, _ = state_from_prices(panel(rappel), H, L)
    ok = age >= 5 * L
    assert d_rappel[ok].std() < 0.6 * d_walk[ok].std()


def test_prix_normalises_et_placebo():
    rng = np.random.default_rng(0)
    n_days, n_assets = 1500, 30
    market = rng.normal(0, 0.01, (n_days, 1))
    vol = rng.uniform(0.01, 0.03, n_assets)
    log_price = np.cumsum(market + vol * rng.normal(size=(n_days, n_assets)), axis=0)
    log_price[:200, :5] = np.nan  # actifs cotés plus tard

    price = normalized_prices(log_price, H, vol_days=60)
    steps = np.diff(price, axis=0)
    assert np.isnan(price[:260, 0]).all() and np.isfinite(price[400:, 0]).all()
    assert np.nanvar(steps) == pytest.approx(1 / H, rel=0.05)
    # Facteur de marché retiré : les accroissements ne sont plus corrélés entre actifs.
    corr = np.corrcoef(steps[400:].T)
    assert abs(corr[np.triu_indices(n_assets, 1)].mean()) < 0.05

    placebo = normalized_prices(log_price, H, vol_days=60, shuffle_rng=np.random.default_rng(1))
    # Mêmes rendements (y compris le premier, que np.diff ne voit pas), dans un autre ordre.
    real, fake = (np.diff(x[np.isfinite(x[:, 7]), 7], prepend=0.0) for x in (price, placebo))
    assert np.allclose(np.sort(fake), np.sort(real))
    assert not np.allclose(fake, real)


def test_jeu_de_relaxation():
    delta, m, age = state_from_prices(panel(WALK), H, L)
    kwargs = dict(
        horizon=H,
        value_days=L,
        lags=[0, 5, 20, 40],
        lag_test=10,
        n_samples=500,
        n_test=300,
        condition={"delta_center": 1.5, "delta_width": 0.5},
        burn_in=3 * L,
        test_fraction=0.2,
        seed=0,
    )
    data, stats = relaxation_dataset(delta, m, age, **kwargs)
    again, _ = relaxation_dataset(delta, m, age, **kwargs)
    assert data.snapshots.shape == (4, 500, 2) and data.test_snapshot.shape == (300, 2)
    assert np.array_equal(data.snapshots, again.snapshots)
    assert np.allclose(data.t_obs, [0, 0.25, 1, 2]) and data.t_test == 0.5
    assert data.value_rate == H / L and data.true_params == {}
    assert np.array_equal(data.paths[[0, 5, 20, 40]], data.snapshots)
    # La condition place le nuage initial hors équilibre, puis il revient vers 0.
    mean_delta = data.snapshots[:, :, 0].mean(axis=1)
    assert mean_delta[0] > stats["std_delta"]
    assert mean_delta[-1] < mean_delta[0]


def test_drift_avec_valeur_mobile_et_parametres_signes():
    def model(lam: float | None) -> ChiarellaPINN:
        fixed = {"kappa3": 0.0, "alpha": 1.0, "gamma": 1.0}
        if lam is not None:
            fixed["lam"] = lam
        params = PhysicalParams({"kappa": 0.5, "beta": -0.2, "sigma": 1.0}, fixed, signed=["beta"])
        return ChiarellaPINN(DensityNet(torch.zeros(2), torch.ones(2), 1.0), params)

    delta, m = torch.randn(10, 1), torch.randn(10, 1)
    a_delta, a_m = model(None).drift(delta, m)
    b_delta, b_m = model(0.3).drift(delta, m)
    assert torch.allclose(b_delta, a_delta - 0.3 * delta)
    assert torch.allclose(b_m, a_m)
    assert model(None).params.trainable_values()["beta"] == pytest.approx(-0.2)
    with pytest.raises(ValueError):
        PhysicalParams({"kappa": -0.5}, {})
