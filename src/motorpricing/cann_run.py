"""v0.2: CANN against the Poisson GLM and gradient boosting on the same split as run.py.

    python -m motorpricing.cann_run       # needs torch; about 10 minutes on a laptop CPU
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_poisson_deviance
from sklearn.model_selection import train_test_split

from . import cann
from . import model as m
from .run import SEED

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (0, 1, 2, 3, 4)


def metrics(name: str, f_te, p, w_te, null) -> dict:
    dev = mean_poisson_deviance(f_te, p, sample_weight=w_te)
    return {"model": name, "poisson_deviance": dev, "d2": 1 - dev / mean_poisson_deviance(f_te, null, sample_weight=w_te),
            "gini": m.lorenz_gini(f_te, p, w_te), "predicted_claims": float((p * w_te).sum())}


def main() -> dict:
    out, figs = ROOT / "results", ROOT / "figures"
    out.mkdir(exist_ok=True)
    figs.mkdir(exist_ok=True)
    pol, _ = m.load(ROOT / "data")
    train, test = train_test_split(pol, test_size=0.2, random_state=SEED)
    w_tr, w_te = train["Exposure"].to_numpy(), test["Exposure"].to_numpy()
    f_tr, f_te = (train["ClaimNb"] / train["Exposure"]).to_numpy(), (test["ClaimNb"] / test["Exposure"]).to_numpy()
    glm = m.glm("poisson").fit(train, f_tr, poissonregressor__sample_weight=w_tr)
    gbm = m.gbm("poisson", SEED).fit(m.gbm_features(train), f_tr, sample_weight=w_tr)
    null = np.full(len(test), np.average(f_tr, weights=w_tr))
    p_glm, p_gbm = glm.predict(test), gbm.predict(m.gbm_features(test))
    rows = [metrics("Portfolio mean", f_te, null, w_te, null), metrics("Poisson GLM", f_te, p_glm, w_te, null),
            metrics("Gradient boosting", f_te, p_gbm, w_te, null)]

    tr, va = train_test_split(train, test_size=0.15, random_state=SEED + 1)
    levels, (i_tr, n_tr), ((i_va, n_va), (i_te, n_te)) = cann.prepare(tr, va, test)
    off = lambda x: np.log(glm.predict(x))
    args = dict(levels=levels, train_in=(i_tr, n_tr), val_in=(i_va, n_va), test_in=(i_te, n_te),
                y_train=tr["ClaimNb"].to_numpy(float), offset_train=off(tr), w_train=tr["Exposure"].to_numpy(float),
                y_val=va["ClaimNb"].to_numpy(float), offset_val=off(va), w_val=va["Exposure"].to_numpy(float), offset_test=off(test))
    preds = {"cann": [], "plain": []}
    seed_rows = []
    for s in SEEDS:
        for key, skip in (("cann", True), ("plain", False)):
            p, info = cann.fit_predict(**args, seed=s, glm_skip=skip)
            preds[key].append(p)
            row = metrics(f"{'CANN' if skip else 'Plain network'}, seed {s}", f_te, p, w_te, null)
            seed_rows.append({**row, **info, "kind": key, "seed": s})
            print(row, info, flush=True)
    pd.DataFrame(seed_rows).to_csv(out / "cann_seeds.csv", index=False, float_format="%.5f")
    p_cann, p_plain = np.mean(preds["cann"], axis=0), np.mean(preds["plain"], axis=0)
    rows += [metrics("Plain network, ensemble of 5", f_te, p_plain, w_te, null), metrics("CANN, ensemble of 5", f_te, p_cann, w_te, null)]
    freq = pd.DataFrame(rows)
    freq.to_csv(out / "cann_frequency.csv", index=False, float_format="%.5f")

    # calibration by decile of the CANN prediction and double lift against the GLM
    order = np.argsort(p_cann, kind="stable")
    cw = np.cumsum(w_te[order]) / w_te.sum()
    g = np.minimum((cw * 10).astype(int), 9)
    dec = pd.DataFrame({"g": g, "obs": (f_te * w_te)[order], "cann": (p_cann * w_te)[order], "glm": (p_glm * w_te)[order]}).groupby("g").sum()
    dec.to_csv(out / "cann_calibration.csv", float_format="%.3f")
    ratio = p_cann / p_glm
    order = np.argsort(ratio, kind="stable")
    cw = np.cumsum(w_te[order]) / w_te.sum()
    g = np.minimum((cw * 10).astype(int), 9)
    dl = pd.DataFrame({"g": g, "obs": (f_te * w_te)[order], "cann": (p_cann * w_te)[order], "glm": (p_glm * w_te)[order]}).groupby("g").sum()
    dl.to_csv(out / "cann_double_lift.csv", float_format="%.3f")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot(dec.index + 1, dec["obs"] / dec["obs"].sum(), "o-", label="observed")
    ax[0].plot(dec.index + 1, dec["cann"] / dec["obs"].sum(), "s--", label="CANN")
    ax[0].set_xlabel("decile of the CANN prediction")
    ax[0].set_ylabel("share of claims")
    ax[0].legend()
    ax[1].plot(dl.index + 1, dl["obs"] / dl["glm"], "o-", label="observed / GLM")
    ax[1].plot(dl.index + 1, dl["cann"] / dl["glm"], "s--", label="CANN / GLM")
    ax[1].axhline(1.0, color="k", lw=0.6)
    ax[1].set_xlabel("decile of CANN / GLM")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(figs / "cann.png", dpi=150)
    plt.close(fig)
    summary = {"seeds": list(SEEDS), "gini_cann_mean": float(pd.DataFrame(seed_rows).query("kind == 'cann'")["gini"].mean()),
               "gini_cann_sd": float(pd.DataFrame(seed_rows).query("kind == 'cann'")["gini"].std()),
               "gini_plain_mean": float(pd.DataFrame(seed_rows).query("kind == 'plain'")["gini"].mean()),
               "gini_plain_sd": float(pd.DataFrame(seed_rows).query("kind == 'plain'")["gini"].std())}
    (out / "cann_summary.json").write_text(json.dumps(summary, indent=2))
    print(freq.round(4).to_string(), summary)
    return summary


if __name__ == "__main__":
    main()
