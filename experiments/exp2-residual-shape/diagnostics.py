"""Exp 2, follow-up checks for the report.

1. SAME-SAMPLE REFERENCE. The embedding models are trained on the Exp 1 sample (e.g. 7,813
   training sites), the baseline on 136,326 sites, so their ROC-AUCs are not comparable.
   Here logistic regression on one-hot core sequence (15 bp, as in the baseline) and the PWM
   score are trained on the SAME sites as the embedding models. Paired test: A - S.

2. WHY DOES RESIDUAL SHAPE ALONE (model D) PREDICT BINDING, YET ADD NOTHING TO THE EMBEDDINGS?
   a. Probe error by class: probe R^2 and mean |residual| on bound vs unbound test sites.
   b. Residual magnitude only (M): logistic regression on the 13 per-feature mean |residual|
      values. If M ~ D, D works through HOW WRONG the probe is, not through specific shape values.
   c. Residual vs sequence: how much of the residual a linear model on one-hot sequence
      (core +/- 7 bp) explains on test; correlation of D's score with the PWM score; and
      sequence vs sequence + residual (S+R - S).

Same layer, features, cross-fitted residuals and split as residual_shape.py / nonlinear_check.py.

Outputs (experiments/exp2-residual-shape/results/<model_tag>/):
  diagnostics_models.csv, diagnostics_deltas.csv, diagnostics_by_class.csv

Usage (from the repo root, after Exp 1's embed.py):
  python experiments/exp2-residual-shape/diagnostics.py --model-tag hyenadna-medium-160k-seqlen-hf --layer 2
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nonlinear_check as nc  # noqa: E402  (same features as the robustness check)
import residual_shape as rs  # noqa: E402

ds = rs.ds
CORE = ds.CORE


def onehot(seqs):
    lut = {b: i for i, b in enumerate("ACGT")}
    X = np.zeros((len(seqs), len(seqs[0]), 4), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s):
            if ch in lut:
                X[i, j, lut[ch]] = 1
    return X


def pwm_score(core_onehot):
    """Log-odds PWM score, best of both strands (same formula as baseline/log_reg_baseline.py)."""
    log_odds = np.log2(((ds.load_pwm() + 0.01) / 1.04) / 0.25).T          # (15, 4)
    fwd = (core_onehot * log_odds).sum(axis=(1, 2))
    rev = (core_onehot[:, ::-1, ::-1] * log_odds).sum(axis=(1, 2))
    return np.maximum(fwd, rev)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-tag", default="hyenadna-medium-160k-seqlen-hf")
    ap.add_argument("--data", type=Path, default=rs.EXP1_CACHE / "probe_data.npz")
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--pca", type=int, default=256)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="default: results/<model_tag>/")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    sets, y, tr, va, te = nc.build_features(args, rng)
    emb = sets["A  embeddings"]
    k = emb.shape[1]
    shape = sets["B  embeddings + shape"][:, k:]
    resid = sets["C  embeddings + residual shape"][:, k:]
    pred = shape - resid

    d = np.load(args.data)
    n, context = len(y), int(d["context"])
    windows = list(d["windows"][:n])
    base_names, step_names = list(d["base_names"]), list(d["step_names"])
    nb = CORE * len(base_names)                                              # base part of the flat layout

    core = onehot([w[context:context + CORE] for w in windows])               # (n, 15, 4)
    seq29 = onehot([w[context - 7:context + CORE + 7] for w in windows]).reshape(n, -1)
    seq = core.reshape(n, -1)
    pwm = pwm_score(core)[:, None]

    # per-feature mean |residual| (13 values per site)
    abs_b = np.abs(resid[:, :nb]).reshape(n, CORE, len(base_names)).mean(axis=1)
    abs_s = np.abs(resid[:, nb:]).reshape(n, CORE - 1, len(step_names)).mean(axis=1)
    magnitude = np.hstack([abs_b, abs_s])

    models = {
        "A  embeddings": emb,
        "S  sequence (one-hot core, same sites)": seq,
        "P  PWM score (same sites)": pwm,
        "D  residual shape only": resid,
        "M  residual magnitude only (13 features)": magnitude,
        "S+R sequence + residual shape": np.hstack([seq, resid]),
    }
    rows, preds = [], {}
    for name, X in models.items():
        val_auc, c, model = rs.fit_logreg(X, y, tr, va)
        p = model.predict_proba(X[te])[:, 1]
        preds[name] = p
        rows.append({"model": name, "C": c, "roc_auc": roc_auc_score(y[te], p),
                     "pr_auc": average_precision_score(y[te], p)})
    boots = rs.bootstrap(y[te], preds, args.n_boot, rng)
    res = pd.DataFrame(rows)
    res["roc_auc_lo"] = [np.percentile(boots[m], 2.5) for m in res["model"]]
    res["roc_auc_hi"] = [np.percentile(boots[m], 97.5) for m in res["model"]]

    names = list(models)
    deltas = []
    for x, ref in [(names[0], names[1]), (names[5], names[1]), (names[3], names[4])]:
        diff = boots[x] - boots[ref]
        deltas.append({"comparison": f"{x.split()[0]} - {ref.split()[0]}",
                       "delta_roc_auc": roc_auc_score(y[te], preds[x]) - roc_auc_score(y[te], preds[ref]),
                       "ci_lo": np.percentile(diff, 2.5), "ci_hi": np.percentile(diff, 97.5),
                       "p_one_sided": float(np.mean(diff <= 0))})
    deltas = pd.DataFrame(deltas)

    # 2a. probe quality by class (test sites)
    feat = base_names + step_names
    by_class = []
    for lab, cls in [(1, "bound"), (0, "unbound")]:
        m = te & (y == lab)
        r2 = r2_score(shape[m], pred[m], multioutput="raw_values")
        r2_feat = np.concatenate([r2[:nb].reshape(CORE, -1).mean(0), r2[nb:].reshape(CORE - 1, -1).mean(0)])
        by_class.append({"class": cls, "n_sites": int(m.sum()), "mean_probe_r2": float(r2_feat.mean()),
                         "mean_abs_residual": float(magnitude[m].mean()),
                         **{f"r2_{f}": float(v) for f, v in zip(feat, r2_feat)}})
    by_class = pd.DataFrame(by_class)

    # 2c. how much of the residual does sequence explain? correlation of D with the PWM score
    xs = StandardScaler().fit(seq29[tr])
    ridge = RidgeCV(alphas=np.logspace(-1, 5, 7)).fit(xs.transform(seq29[tr]), resid[tr])
    r2_resid_seq = r2_score(resid[te], ridge.predict(xs.transform(seq29[te])), multioutput="variance_weighted")
    rho = spearmanr(preds["D  residual shape only"], pwm[te, 0]).correlation

    out = args.out or HERE / "results" / args.model_tag
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "diagnostics_models.csv", index=False)
    deltas.to_csv(out / "diagnostics_deltas.csv", index=False)
    by_class.assign(r2_residual_from_sequence=r2_resid_seq, spearman_D_vs_pwm=rho).to_csv(
        out / "diagnostics_by_class.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"\n1-2b. Models (test {', '.join(sorted(ds.TEST_CHROMS))}, {te.sum()} sites):")
    print(res[["model", "C", "roc_auc", "roc_auc_lo", "roc_auc_hi", "pr_auc"]].round(3).to_string(index=False))
    print("\nPaired differences:")
    print(deltas.round(4).to_string(index=False))
    print("\n2a. Probe quality by class (test):")
    print(by_class[["class", "n_sites", "mean_probe_r2", "mean_abs_residual"]].round(3).to_string(index=False))
    print(f"\n2c. Residual explained by one-hot sequence (core +/- 7 bp), test R^2 = {r2_resid_seq:.3f}")
    print(f"    Spearman correlation of D's score with the PWM score (test) = {rho:.3f}")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
