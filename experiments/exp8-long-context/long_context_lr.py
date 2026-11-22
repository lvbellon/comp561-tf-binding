"""Experiment 8, step 2 (CPU): does sequence context beyond the 29 bp window explain binding?

Logistic regression, C picked on validation (features standardized: k-mer frequencies are not on the
scale of one-hot values). For each flank size F (bp on each side of the 15 bp core):
  seq29 + context F : one-hot of the 29 bp window + k-mer frequencies (k = 1..4) of the left and right
                      context between 8 and F bp from the core (i.e. outside the 29 bp), kept separate
  context F only    : the k-mer frequencies alone (no core), how much the context knows by itself
F = 7 is the 29 bp window itself (= seq29, no context). k-mer frequencies capture composition
(GC, CpG, repeats) but not position; the CNN notebook (step 3) uses position too.
Reference row: seq29 + shape (core), the best shape model from the baseline.

Paired bootstrap 95% CIs on test (chr6, chr7): (seq29 + context F) - seq29.

Usage (from the repo root, after make_long_windows.py):
  python experiments/exp8-long-context/long_context_lr.py
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import ctcf_dataset as ds  # noqa: E402

DATA = ROOT / "colab" / "exp8" / "exp8_windows.npz"
RESULTS = HERE / "results"
FLANKS = [7, 25, 50, 100, 250, 500]
KS = [1, 2, 3, 4]
C_GRID = [0.01, 0.1, 1.0]
N_BOOT = 1000


def kmer_freq(codes, k):
    """(N, 4**k) k-mer frequencies of each row (k-mers containing N are skipped)."""
    n, w = codes.shape
    out = np.zeros((n, 4 ** k), dtype=np.float32)
    for s in range(0, n, 10000):
        c = codes[s:s + 10000].astype(np.int64)
        idx = np.zeros((len(c), w - k + 1), dtype=np.int64)
        bad = np.zeros_like(idx, dtype=bool)
        for j in range(k):
            part = c[:, j:w - k + 1 + j]
            idx = idx * 4 + np.minimum(part, 3)
            bad |= part == 4
        rows = np.repeat(np.arange(len(c)), idx.shape[1])
        cnt = np.bincount((rows * 4 ** k + idx.ravel())[~bad.ravel()], minlength=len(c) * 4 ** k)
        cnt = cnt.reshape(len(c), 4 ** k).astype(np.float32)
        out[s:s + 10000] = cnt / np.maximum(cnt.sum(1, keepdims=True), 1)
    return out


def context(seq, flank_max, f):
    """k-mer frequencies of the left and right context 8..f bp from the core (outside the 29 bp)."""
    core0 = flank_max                                     # core start in the window
    left = seq[:, core0 - f:core0 - ds.FLANK]
    right = seq[:, core0 + ds.CORE + ds.FLANK:core0 + ds.CORE + f]
    return np.hstack([kmer_freq(left, k) for k in KS] + [kmer_freq(right, k) for k in KS])


def one_hot(codes):
    out = np.zeros(codes.shape + (4,), dtype=np.float32)
    r, c = np.nonzero(codes < 4)
    out[r, c, codes[r, c]] = 1.0
    return out.reshape(len(codes), -1)


def fit_predict(X, y, tr, va, te):
    sc = StandardScaler().fit(X[tr])
    X = sc.transform(X).astype(np.float32)
    best = None
    for c in C_GRID:
        m = LogisticRegression(C=c, max_iter=3000).fit(X[tr], y[tr])
        auc = roc_auc_score(y[va], m.predict_proba(X[va])[:, 1])
        if best is None or auc > best[0]:
            best = (auc, c, m)
    return best[2].predict_proba(X[te])[:, 1], best[0], best[1]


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
    d = np.load(DATA, allow_pickle=True)
    seq, y, split, fm = d["seq"], d["y"].astype(int), d["split"], int(d["flank_max"])
    tr, va, te = split == "train", split == "val", split == "test"

    # same sites and order as ctcf_dataset (checked), for the shape reference row
    df = ds.load_sites(shapes=True)
    assert (df["chrom"].to_numpy() == d["chrom"]).all() and (df["start"].to_numpy() == d["start"]).all()
    shape = df[ds.shape_columns(df)].to_numpy(np.float32)

    seq29 = one_hot(seq[:, fm - ds.FLANK:fm + ds.CORE + ds.FLANK])
    def feature_sets():            # built one at a time (all together would need ~3 GB)
        yield "seq29", seq29
        yield "seq29 + shape (core)", np.hstack([seq29, shape])
        for f in FLANKS[1:]:
            ctx = context(seq, fm, f)
            yield f"context {f} only", ctx
            yield f"seq29 + context {f}", np.hstack([seq29, ctx])

    preds, rows = {}, []
    for name, X in feature_sets():
        t = time.time()
        p, val_auc, c = fit_predict(X, y, tr, va, te)
        preds[name] = p
        rows.append({"model": name, "n_features": X.shape[1], "C": c, "val_roc_auc": val_auc,
                     "test_roc_auc": roc_auc_score(y[te], p), "test_pr_auc": average_precision_score(y[te], p),
                     "test_accuracy": accuracy_score(y[te], p >= 0.5)})
        print(f"  {name:24s} test ROC-AUC {rows[-1]['test_roc_auc']:.4f}  acc {rows[-1]['test_accuracy']:.4f}"
              f"  ({time.time() - t:.0f} s)", flush=True)
    models = pd.DataFrame(rows)
    models.to_csv(RESULTS / "lr_models.csv", index=False)

    deltas = []
    for name in ["seq29 + shape (core)"] + [f"seq29 + context {f}" for f in FLANKS[1:]]:
        dd, lo, hi = paired(y[te], preds[name], preds["seq29"], rng)
        deltas.append({"model": name, "minus": "seq29", "delta_roc_auc": dd, "ci_lo": lo, "ci_hi": hi})
    deltas = pd.DataFrame(deltas)
    deltas.to_csv(RESULTS / "lr_deltas.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n", models.round(4).to_string(index=False))
    print("\n", deltas.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
