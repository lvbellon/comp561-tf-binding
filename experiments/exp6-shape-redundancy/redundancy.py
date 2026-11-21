"""Experiment 6: is DNA shape redundant with sequence? Four checks with logistic regression.

Same sites, negatives and chromosome split as baseline/log_reg_baseline.py (via ctcf_dataset.py).

  1. Fair comparison : sequence on the full 29 bp (core + 7 bp flanks), because Deep DNAshape
                       computes the core's shape from the flanks too.
  2. Neighbours      : one-hot + dinucleotide + trinucleotide features (each pair / triple of
                       neighbouring bases at each position). Does that match shape?
  3. Learning curve  : train on 0.5% ... 100% of training sites. Does shape help with little data?
  4. Hard cases      : test sites split by PWM score (low / middle / high third). Is the shape
                       gain larger where the motif is weak?

All models: sklearn LogisticRegression, C picked on the validation chromosomes. Sequence
features are sparse 0/1 columns; shape values are used as they are (checks/baseline_ablation.py
shows scaling makes no difference). Differences between models: paired bootstrap 95% CIs on
the test chromosomes (chr6, chr7).

Usage (from the repo root):  python experiments/exp6-shape-redundancy/redundancy.py [--skip-curve]
(--skip-curve skips check 3, the slow part, and keeps the existing learning-curve files)
"""
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baseline"))
import ctcf_dataset as ds  # noqa: E402
from log_reg_baseline import build_features  # noqa: E402  (for the PWM score)

RESULTS = HERE / "results"
C_GRID = [0.01, 0.1, 1.0, 10.0]
N_BOOT = 1000
SEED = 0
FRACTIONS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
N_REPEATS = 3            # random training subsets per fraction (1 for the full set)


# ---------------------------------------------------------------- features
def kmer_onehot(seqs, k):
    """Sparse positional k-mer one-hot: column = position * 4^k + k-mer code. N -> no column."""
    lut = np.full(256, -1, dtype=np.int64)
    for i, b in enumerate("ACGT"):
        lut[ord(b)] = i
    idx = np.stack([lut[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])   # (N, L)
    n, length = idx.shape
    n_pos = length - k + 1
    code = np.zeros((n, n_pos), dtype=np.int64)
    valid = np.ones((n, n_pos), dtype=bool)
    for j in range(k):
        part = idx[:, j:j + n_pos]
        valid &= part >= 0
        code = code * 4 + np.where(part >= 0, part, 0)
    cols = np.arange(n_pos) * 4 ** k + code
    rows = np.repeat(np.arange(n), n_pos).reshape(n, n_pos)
    return sp.csr_matrix((np.ones(valid.sum(), dtype=np.float32), (rows[valid], cols[valid])),
                         shape=(n, n_pos * 4 ** k))


def feature_sets(df, shape_cols):
    full = df["sequence"].tolist()
    core = [s[ds.FLANK:ds.FLANK + ds.CORE] for s in full]
    shape = sp.csr_matrix(df[shape_cols].to_numpy(dtype=np.float32))
    s_core, s_full = kmer_onehot(core, 1), kmer_onehot(full, 1)
    di, tri = kmer_onehot(full, 2), kmer_onehot(full, 3)
    h = lambda *m: sp.hstack(m, format="csr")  # noqa: E731
    return {
        "seq core (15 bp)": s_core,
        "seq full (29 bp)": s_full,
        "shape": shape,
        "seq core + shape": h(s_core, shape),
        "seq full + shape": h(s_full, shape),
        "seq full + di": h(s_full, di),
        "seq full + di + tri": h(s_full, di, tri),
        "seq full + di + tri + shape": h(s_full, di, tri, shape),
    }


# ---------------------------------------------------------------- models
def fit_best(X, y, tr, va):
    """Logistic regression with C picked on validation ROC-AUC."""
    best = None
    for c in C_GRID:
        m = LogisticRegression(C=c, max_iter=3000).fit(X[tr], y[tr])
        auc = roc_auc_score(y[va], m.predict_proba(X[va])[:, 1])
        if best is None or auc > best[0]:
            best = (auc, c, m)
    return best[2], best[1]


def paired_delta(y, p_a, p_b, rng):
    """ROC-AUC(a) - ROC-AUC(b) with a paired bootstrap 95% CI (same resampled sites for both)."""
    d = roc_auc_score(y, p_a) - roc_auc_score(y, p_b)
    vals, n = [], len(y)
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return d, lo, hi


# ---------------------------------------------------------------- checks
def checks_1_2(feats, y, tr, va, te, rng):
    preds, rows = {}, []
    for name, X in feats.items():
        t = time.time()
        m, c = fit_best(X, y, tr, va)
        p = m.predict_proba(X[te])[:, 1]
        preds[name] = p
        rows.append({"model": name, "n_features": X.shape[1], "C": c,
                     "test_roc_auc": roc_auc_score(y[te], p), "test_accuracy": accuracy_score(y[te], p >= 0.5)})
        print(f"  {name:30s} ROC-AUC {rows[-1]['test_roc_auc']:.4f}  (C={c}, {time.time() - t:.0f} s)", flush=True)
    models = pd.DataFrame(rows)

    pairs = [  # (a, b, question)
        ("seq full (29 bp)", "seq core (15 bp)", "Do the flanks help sequence?"),
        ("shape", "seq core (15 bp)", "Shape vs core sequence (the baseline comparison)"),
        ("shape", "seq full (29 bp)", "Shape vs sequence with the same 29 bp (fair comparison)"),
        ("seq full + shape", "seq full (29 bp)", "Does shape add to 29 bp sequence?"),
        ("seq full + di", "shape", "Dinucleotides vs shape"),
        ("seq full + di + tri", "shape", "Di + trinucleotides vs shape"),
        ("seq full + di + tri + shape", "seq full + di + tri", "Does shape add to di + trinucleotides?"),
    ]
    deltas = []
    for a, b, q in pairs:
        d, lo, hi = paired_delta(y[te], preds[a], preds[b], rng)
        deltas.append({"question": q, "a": a, "b": b, "delta_roc_auc": d, "ci_lo": lo, "ci_hi": hi})
    return models, pd.DataFrame(deltas), preds


def check_3(feats, y, tr, va, te, rng):
    names = ["seq full (29 bp)", "shape", "seq full + shape", "seq full + di + tri"]
    tr_idx = np.flatnonzero(tr)
    te_idx, va_idx = np.flatnonzero(te), np.flatnonzero(va)
    rows = []
    for f in FRACTIONS:
        for r in range(1 if f == 1.0 else N_REPEATS):
            sub = rng.choice(tr_idx, size=int(round(f * len(tr_idx))), replace=False)
            for name in names:
                X = feats[name]
                best = None
                for c in C_GRID:
                    m = LogisticRegression(C=c, max_iter=3000).fit(X[sub], y[sub])
                    auc = roc_auc_score(y[va_idx], m.predict_proba(X[va_idx])[:, 1])
                    if best is None or auc > best[0]:
                        best = (auc, m)
                rows.append({"fraction": f, "n_train": len(sub), "repeat": r, "model": name,
                             "test_roc_auc": roc_auc_score(y[te_idx], best[1].predict_proba(X[te_idx])[:, 1])})
        print(f"  fraction {f:.3f} done", flush=True)
    return pd.DataFrame(rows)


def check_4(preds, pwm_score, y, te, rng):
    pairs = [("seq full + shape", "seq full (29 bp)"), ("seq core + shape", "seq core (15 bp)"),
             ("shape", "seq full (29 bp)"), ("seq full + di + tri", "seq full (29 bp)"),
             ("seq full + di + tri + shape", "seq full + di + tri")]
    s = pwm_score[te]
    yt = y[te]
    edges = np.quantile(s, [1 / 3, 2 / 3])
    group = np.digitize(s, edges)
    labels = ["low PWM", "middle PWM", "high PWM"]
    rows = []
    for g, lab in enumerate(labels):
        m = group == g
        for a, b in pairs:
            d, lo, hi = paired_delta(yt[m], preds[a][m], preds[b][m], rng)
            rows.append({"stratum": lab, "pwm_range": f"{s[m].min():.1f} to {s[m].max():.1f}",
                         "n_sites": int(m.sum()), "bound_share": yt[m].mean(),
                         "a": a, "b": b, "roc_auc_a": roc_auc_score(yt[m], preds[a][m]),
                         "roc_auc_b": roc_auc_score(yt[m], preds[b][m]),
                         "delta_roc_auc": d, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- plots
def plot_curve(curve):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    agg = curve.groupby(["model", "n_train"])["test_roc_auc"].agg(["mean", "min", "max"]).reset_index()
    for name, g in agg.groupby("model", sort=False):
        ax.plot(g["n_train"], g["mean"], marker="o", ms=4, label=name)
        ax.fill_between(g["n_train"], g["min"], g["max"], alpha=0.2)
    ax.set_xscale("log")
    ax.set_xlabel("training sites (log scale)")
    ax.set_ylabel("test ROC-AUC (chr6 + chr7)")
    ax.set_title("Learning curve (band = min-max over random subsets)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "learning_curve.png", dpi=150)
    plt.close(fig)


def plot_strata(strata):
    bars = [(("seq full + shape", "seq full (29 bp)"), "add shape to 29 bp sequence", "#4c78a8"),
            (("seq full + di + tri", "seq full (29 bp)"), "add di + trinucleotides instead", "#f58518"),
            (("seq full + di + tri + shape", "seq full + di + tri"), "add shape to di + trinucleotides", "#54a24b")]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    width = 0.27
    for k, ((a, b), label, color) in enumerate(bars):
        d = strata[(strata["a"] == a) & (strata["b"] == b)]
        x = np.arange(len(d)) + (k - 1) * width
        ax.bar(x, d["delta_roc_auc"], width, color=color, label=label)
        ax.errorbar(x, d["delta_roc_auc"], yerr=[d["delta_roc_auc"] - d["ci_lo"], d["ci_hi"] - d["delta_roc_auc"]],
                    fmt="none", ecolor="black", capsize=3, lw=0.8)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(np.arange(len(d)), [f"{s}\n(n={n:,})" for s, n in zip(d["stratum"], d["n_sites"])])
    ax.set_ylabel("test ROC-AUC gain")
    ax.set_title("Gain by PWM score (test sites split in thirds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "gain_by_pwm.png", dpi=150)
    plt.close(fig)


def main():
    warnings.filterwarnings("ignore")
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    df = ds.load_sites(shapes=True)
    assert df["sequence"].str.len().eq(2 * ds.FLANK + ds.CORE).all(), "expected 29 bp sequences"
    shape_cols = ds.shape_columns(df)
    feats = feature_sets(df, shape_cols)
    _, pwm_score = build_features(df, shape_cols, ds.load_pwm())
    y = df["label"].to_numpy()
    split = ds.split_of(df["chrom"])
    tr, va, te = split == "train", split == "val", split == "test"
    print(f"train {tr.sum()}, val {va.sum()}, test {te.sum()} sites")

    print("\nChecks 1-2: fair comparison and neighbouring-base features")
    models, deltas, preds = checks_1_2(feats, y, tr, va, te, rng)
    models.to_csv(RESULTS / "models.csv", index=False)
    deltas.to_csv(RESULTS / "deltas.csv", index=False)

    print("\nCheck 4: gain by PWM score")
    strata = check_4(preds, pwm_score, y, te, rng)
    strata.to_csv(RESULTS / "gain_by_pwm.csv", index=False)
    plot_strata(strata)

    pd.set_option("display.width", 220)
    print("\n", models.round(4).to_string(index=False))
    print("\n", deltas.round(4).to_string(index=False))
    print("\n", strata.round(4).to_string(index=False))
    if "--skip-curve" in sys.argv:
        return

    print("\nCheck 3: learning curve")
    curve = check_3(feats, y, tr, va, te, rng)
    curve.to_csv(RESULTS / "learning_curve.csv", index=False)
    plot_curve(curve)
    print("\n", curve.groupby(["n_train", "model"])["test_roc_auc"].mean().unstack().round(4).to_string())


if __name__ == "__main__":
    main()
