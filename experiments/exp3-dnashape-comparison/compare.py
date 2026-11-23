"""Experiment 3: pentamer DNAshape (2013 lookup table) vs Deep DNAshape (2024) for CTCF binding.

Same sites, split and model as the baseline (ctcf_dataset.py; logistic regression, C picked on
validation). Features are standardized, because pentamer values are in physical units (Angstrom,
degrees) and Deep DNAshape values are normalized, so the same C would mean different penalties.
Shape over the 15 bp core (as in the main data): MGW, ProT at 15 positions; Roll, HelT at 14 steps.

Comparisons (test chr6 + chr7, paired bootstrap 95% CIs):
  - the 4 shared features (MGW, ProT, Roll, HelT): pentamer vs Deep DNAshape, alone and with the PWM score
  - Deep DNAshape: 13 features vs 4
  - on top of the 29 bp sequence (the redundancy question of Experiment 6)
Also: correlation per feature between the two shape sources.

Usage (from the repo root):  python experiments/exp3-dnashape-comparison/compare.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))
import ctcf_dataset as ds  # noqa: E402
import pentamer_shape as ps  # noqa: E402

RESULTS = HERE / "results"
C_GRID = [0.01, 0.1, 1.0, 10.0]
N_BOOT = 1000
FOUR = {"MGW": "mgw", "ProT": "prot", "Roll": "roll", "HelT": "helt"}


def pwm_score(seqs):
    """Log-odds score (log2 p / 0.25, pseudocount 0.01) of the 15 bp core, motif orientation."""
    pwm = ds.load_pwm()
    lo = np.log2((pwm + 0.01) / 1.04 / 0.25)
    idx = {c: i for i, c in enumerate("ACGT")}
    return np.array([sum(lo[idx[c], j] for j, c in enumerate(s[ds.FLANK:ds.FLANK + ds.CORE])) for s in seqs])


def one_hot(seqs):
    lut = np.full(256, -1, dtype=np.int64)
    for i, b in enumerate("ACGT"):
        lut[ord(b)] = i
    idx = np.stack([lut[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])
    out = np.zeros(idx.shape + (4,), dtype=np.float32)
    r, c = np.nonzero(idx >= 0)
    out[r, c, idx[r, c]] = 1.0
    return out.reshape(len(seqs), -1)


def pentamer_core(seqs, table):
    """{feature: (N, 15 or 14)} pentamer shape over the core, in the main data's positions."""
    out = {}
    for f in FOUR:
        rows = np.stack([ps.shape(s, table, f) for s in seqs])
        n = ds.CORE - 1 if f in ps.STEP else ds.CORE
        out[f] = rows[:, ds.FLANK:ds.FLANK + n]                 # bases 8-22 / steps 8-21 of the 29 bp
        assert not np.isnan(out[f]).any()
    return out


def fit_predict(X, y, tr, va, te):
    X = StandardScaler().fit(X[tr]).transform(X)
    best = None
    for c in C_GRID:
        m = LogisticRegression(C=c, max_iter=3000).fit(X[tr], y[tr])
        auc = roc_auc_score(y[va], m.predict_proba(X[va])[:, 1])
        if best is None or auc > best[0]:
            best = (auc, c, m)
    return best[2].predict_proba(X[te])[:, 1], best[1]


def paired(y, pa, pb, rng):
    d = roc_auc_score(y, pa) - roc_auc_score(y, pb)
    vals = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        vals.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return d, lo, hi


def main():
    warnings.filterwarnings("ignore")
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    ps.test()
    df = ds.load_sites(shapes=True)
    y = df["label"].to_numpy()
    split = ds.split_of(df["chrom"])
    tr, va, te = split == "train", split == "val", split == "test"
    seqs = df["sequence"].tolist()

    pent = pentamer_core(seqs, ps.load_table())
    deep4 = {f: df[[f"{p}_{j + 1}" for j in range(pent[f].shape[1])]].to_numpy() for f, p in FOUR.items()}
    corr = pd.DataFrame([{"feature": f, "pearson_r": np.corrcoef(pent[f].ravel(), deep4[f].ravel())[0, 1],
                          "pentamer_mean": pent[f].mean(), "deep_mean": deep4[f].mean()} for f in FOUR])
    corr.to_csv(RESULTS / "correlation.csv", index=False)
    print(corr.round(3).to_string(index=False), flush=True)

    P4 = np.hstack(list(pent.values()))
    D4 = np.hstack(list(deep4.values()))
    D13 = df[ds.shape_columns(df)].to_numpy()
    pwm = pwm_score(seqs)[:, None]
    seq29 = one_hot(seqs)
    feats = {
        "pentamer 4": P4, "deep 4": D4, "deep 13": D13,
        "pwm": pwm, "pwm + pentamer 4": np.hstack([pwm, P4]), "pwm + deep 4": np.hstack([pwm, D4]),
        "pwm + deep 13": np.hstack([pwm, D13]),
        "seq29": seq29, "seq29 + pentamer 4": np.hstack([seq29, P4]), "seq29 + deep 4": np.hstack([seq29, D4]),
        "seq29 + deep 13": np.hstack([seq29, D13]),
    }
    preds, rows = {}, []
    for name, X in feats.items():
        p, c = fit_predict(X, y, tr, va, te)
        preds[name] = p
        rows.append({"model": name, "n_features": X.shape[1], "C": c, "test_roc_auc": roc_auc_score(y[te], p),
                     "test_pr_auc": average_precision_score(y[te], p), "test_accuracy": accuracy_score(y[te], p >= 0.5)})
        print(f"  {name:20s} ROC-AUC {rows[-1]['test_roc_auc']:.4f}  PR-AUC {rows[-1]['test_pr_auc']:.4f}  "
              f"acc {rows[-1]['test_accuracy']:.4f}", flush=True)
    models = pd.DataFrame(rows)
    models.to_csv(RESULTS / "models.csv", index=False)

    pairs = [("deep 4", "pentamer 4", "Deep vs pentamer DNAshape, 4 shared features, shape only"),
             ("pwm + deep 4", "pwm + pentamer 4", "Deep vs pentamer, with the PWM score"),
             ("pwm + pentamer 4", "pwm", "Pentamer shape added to the PWM score"),
             ("pwm + deep 4", "pwm", "Deep DNAshape (4) added to the PWM score"),
             ("deep 13", "deep 4", "Deep DNAshape: 13 features vs 4"),
             ("seq29 + pentamer 4", "seq29", "Pentamer shape on top of 29 bp sequence"),
             ("seq29 + deep 13", "seq29", "Deep DNAshape (13) on top of 29 bp sequence")]
    deltas = []
    for a, b, q in pairs:
        d, lo, hi = paired(y[te], preds[a], preds[b], rng)
        deltas.append({"question": q, "a": a, "b": b, "delta_roc_auc": d, "ci_lo": lo, "ci_hi": hi})
    deltas = pd.DataFrame(deltas)
    deltas.to_csv(RESULTS / "deltas.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n", models.round(4).to_string(index=False))
    print("\n", deltas.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
