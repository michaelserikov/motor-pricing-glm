import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from motorpricing import cann
from motorpricing.model import CATEGORICAL, NUMERIC


def policies(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"VehPower": rng.integers(4, 12, n), "VehAge": rng.integers(0, 20, n), "DrivAge": rng.integers(18, 85, n),
                      "BonusMalus": rng.integers(50, 150, n), "Density": rng.integers(10, 8000, n),
                      "Area": rng.choice(list("ABC"), n), "VehBrand": rng.choice(["B1", "B2"], n),
                      "VehGas": rng.choice(["Diesel", "Regular"], n), "Region": rng.choice(["R1", "R2", "R3"], n),
                      "Exposure": rng.uniform(0.2, 1.0, n)})
    # claims depend on driver age non-linearly, which a log-linear GLM in raw age cannot follow
    rate = 0.08 * np.exp(0.8 * np.exp(-((d["DrivAge"] - 22) / 10.0) ** 2))
    d["ClaimNb"] = rng.poisson(rate * d["Exposure"])
    return d, rate


def test_prepare_shapes_and_unseen_levels_map_to_zero():
    d, _ = policies()
    levels, (idx, num), [(idx2, num2)] = cann.prepare(d, d.assign(Area="Z"))
    assert idx.shape == (len(d), len(CATEGORICAL)) and num.shape == (len(d), len(NUMERIC))
    assert abs(num.mean()) < 1e-5
    assert (idx2[:, CATEGORICAL.index("Area")] == 0).all()


def test_poisson_deviance_matches_sklearn_and_zero_at_the_data():
    from sklearn.metrics import mean_poisson_deviance
    y = np.array([0, 1, 2, 0, 3.0])
    mu = np.array([0.2, 0.9, 2.5, 0.1, 2.0])
    assert cann.poisson_deviance(y, mu) == pytest.approx(mean_poisson_deviance(y, mu))
    assert cann.poisson_deviance(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == pytest.approx(0.0)


def test_network_starts_at_the_glm_and_improves_on_it():
    d, rate = policies()
    tr, va, te = d.iloc[:2000], d.iloc[2000:2500], d.iloc[2500:]
    levels, (i_tr, n_tr), [(i_va, n_va), (i_te, n_te)] = cann.prepare(tr, va, te)
    glm_off = lambda x: np.full(len(x), np.log(tr["ClaimNb"].sum() / tr["Exposure"].sum()))   # a constant "GLM"
    kw = dict(levels=levels, train_in=(i_tr, n_tr), val_in=(i_va, n_va), test_in=(i_te, n_te),
              y_train=tr["ClaimNb"].to_numpy(float), offset_train=glm_off(tr), w_train=tr["Exposure"].to_numpy(float),
              y_val=va["ClaimNb"].to_numpy(float), offset_val=glm_off(va), w_val=va["Exposure"].to_numpy(float),
              offset_test=glm_off(te))
    zero_epoch = cann.Config(max_epochs=1, lr=1e-12)
    p0, _ = cann.fit_predict(**kw, cfg=zero_epoch, seed=0)
    assert np.allclose(p0, np.exp(glm_off(te)), rtol=1e-6)          # zero last layer: prediction equals the GLM
    p, info = cann.fit_predict(**kw, cfg=cann.Config(max_epochs=60, patience=10, batch=512), seed=0)
    truth = rate.iloc[2500:].to_numpy()
    err_glm = np.mean((np.exp(glm_off(te)) - truth) ** 2)
    err_cann = np.mean((p - truth) ** 2)
    assert err_cann < err_glm and info["epochs"] >= 1
