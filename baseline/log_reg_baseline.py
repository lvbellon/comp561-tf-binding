"""Baseline classifiers for CTCF bound vs unbound sites (script version of the baseline).

Same sites, negatives and chromosome split as log_reg1_baseline.ipynb (via ctcf_dataset.py),
plus what the notebook does not have:
  - a PWM-score baseline (no training): how far does the motif alone get?
  - ROC-AUC and PR-AUC with 95% bootstrap confidence intervals (accuracy too)
  - regularization strength C picked on the validation chromosomes
  - features read by column NAME, and both classes checked to have identical columns

Models: PWM score alone, and logistic regression on sequence, shape, PWM + shape,
sequence + shape. The 'score' column is never used (it would leak the label); the PWM
score is recomputed the same way for both classes (log-odds).

Usage (from the repo root):  python baseline/log_reg_baseline.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ctcf_dataset as ds  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "baseline_results.csv"
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]   # 100 added: best C was at the old edge (10)
N_BOOT = 1000
SEED = 0


def one_hot(seqs):
    """(N, L, 4) one-hot in A, C, G, T order; N or other letters -> all zeros."""
    lut = np.full(256, -1, dtype=np.int64)
    for i, b in enumerate("ACGT"):
        lut[ord(b)] = i
    idx = np.stack([lut[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])
    out = np.zeros(idx.shape + (4,), dtype=np.float32)
    rows, cols = np.nonzero(idx >= 0)
    out[rows, cols, idx[rows, cols]] = 1.0
    return out


def build_features(df, shape_cols, pwm):
    core = one_hot(df["sequence"].tolist())[:, ds.FLANK:ds.FLANK + ds.CORE, :]   # (N, 15, 4)
    log_odds = np.log2(((pwm + 0.01) / (1 + 0.04)) / 0.25).T                     # (15, 4)
    fwd = (core * log_odds).sum(axis=(1, 2))
    rev = (core[:, ::-1, ::-1] * log_odds).sum(axis=(1, 2))                      # reverse complement
    pwm_score = np.maximum(fwd, rev)
    shape = df[shape_cols].to_numpy(dtype=np.float32)
    seq = core.reshape(len(df), -1)
    return {
        "sequence": seq,
        "shape": shape,
        "pwm+shape": np.column_stack([pwm_score, shape]),
        "sequence+shape": np.column_stack([seq, shape]),
    }, pwm_score


def bootstrap_ci(y, p, metric, rng):
    n, vals = len(y), []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if y[i].min() != y[i].max():
            vals.append(metric(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])


def evaluate(name, y, p, rng, best_c=None):
    roc, pr = roc_auc_score(y, p), average_precision_score(y, p)
    roc_lo, roc_hi = bootstrap_ci(y, p, roc_auc_score, rng)
    pr_lo, pr_hi = bootstrap_ci(y, p, average_precision_score, rng)
    acc = accuracy_score(y, p >= 0.5) if best_c is not None else np.nan
    return {"model": name, "C": best_c, "roc_auc": roc, "roc_auc_lo": roc_lo, "roc_auc_hi": roc_hi,
            "pr_auc": pr, "pr_auc_lo": pr_lo, "pr_auc_hi": pr_hi, "accuracy": acc}


def main():
    rng = np.random.default_rng(SEED)
    df = ds.load_sites(shapes=True)
    shape_cols = ds.shape_columns(df)
    feats, pwm_score = build_features(df, shape_cols, ds.load_pwm())

    y = df["label"].to_numpy()
    split = ds.split_of(df["chrom"])
    for s in ["train", "val", "test"]:
        m = split == s
        print(f"{s:5s}: {m.sum():7d} sites, {y[m].sum():7d} positive ({y[m].mean():.1%})")
    tr, va, te = split == "train", split == "val", split == "test"
    print(f"PR-AUC of a random classifier on test = positive fraction = {y[te].mean():.3f}\n")

    results = [evaluate("PWM score (no training)", y[te], pwm_score[te], rng)]
    for name, X in feats.items():
        best_c, best_auc, best_model = None, -1, None
        for c in C_GRID:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))
            model.fit(X[tr], y[tr])
            auc = roc_auc_score(y[va], model.predict_proba(X[va])[:, 1])
            if auc > best_auc:
                best_c, best_auc, best_model = c, auc, model
        results.append(evaluate(f"LogReg: {name}", y[te], best_model.predict_proba(X[te])[:, 1], rng, best_c))
        print(f"done: {name} (best C = {best_c}, val ROC-AUC = {best_auc:.3f})")

    res = pd.DataFrame(results)
    res.to_csv(RESULTS_FILE, index=False)
    pd.set_option("display.width", 200)
    print("\nTest set (held-out chromosomes: " + ", ".join(sorted(ds.TEST_CHROMS)) + ")")
    print(res.round(3).to_string(index=False))
    print(f"\nSaved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
