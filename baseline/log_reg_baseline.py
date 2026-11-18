"""Step 11: baseline classifiers for CTCF bound vs unbound sites.

Replaces the evaluation in log_reg1.ipynb, which had three problems:
  - random 80/10/10 split -> overlapping/nearby sites leak between train and test
  - accuracy only
  - shape columns were read by position (iloc), and positives/negatives had a
    different column order (see positive_strand/rearrange_cols.py)

What this script does:
  - whole-chromosome hold-out: TEST_CHROMS for test, VAL_CHROMS to pick the
    regularization strength C, all other chromosomes for training
  - reads features by column NAME and checks that both classes have identical columns
  - models: PWM score alone (no training), and logistic regression on
    sequence, shape, PWM + shape, sequence + shape
  - metrics: ROC-AUC and PR-AUC with 95% bootstrap confidence intervals, plus accuracy

The 'score' column is NOT used as a feature: for positives it is the Factorbook
score and for negatives Nathan's PWM score, so it would leak the label.
The PWM score here is recomputed the same way for both classes (log-odds).

Usage (from the repo root):  python baseline/log_reg_baseline.py
"""
import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
POS_FILE = ROOT / "positive_strand" / "rearranged_data_with_dna_shapes.txt"
NEG_FILE = ROOT / "non_binding_samples_ctcf" / "rearranged_data_with_dna_shapes.txt"
PWM_FILE = ROOT / "data" / "factorbookMotifPwm.txt.gz"
RESULTS_FILE = Path(__file__).resolve().parent / "baseline_results.csv"

TF_NAME = "CTCF"
FLANK, CORE = 7, 15
TEST_CHROMS = {"chr6", "chr7"}
VAL_CHROMS = {"chr8", "chr9", "chrX"}
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
N_BOOT = 1000
SEED = 0

SHAPE_COL = re.compile(
    r"^(shear|stretch|stagger|buckle|prot|opening|mgw|shift|slide|rise|tilt|roll|helt)_\d+$",
    re.IGNORECASE,
)


# ---------- data ----------
def load_pwm(path, tf):
    """Returns a (4, L) probability matrix, rows A, C, G, T."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if parts[0] == tf:
                rows = [[float(x) for x in block.strip(",").split(",") if x] for block in parts[2:6]]
                return np.array(rows)
    raise ValueError(f"{tf} not found in {path}")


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


def load_class(path, label):
    df = pd.read_csv(path, sep="\t")
    df["label"] = label
    return df


def load_data():
    pos, neg = load_class(POS_FILE, 1), load_class(NEG_FILE, 0)
    shape_pos = [c for c in pos.columns if SHAPE_COL.match(c)]
    shape_neg = [c for c in neg.columns if SHAPE_COL.match(c)]
    if shape_pos != shape_neg:
        raise ValueError("Positive and negative files have different shape columns / order. "
                         "Re-run positive_strand/rearrange_cols.py for both classes.")
    cols = ["chrom", "sequence", "label"] + shape_pos
    df = pd.concat([pos[cols], neg[cols]], ignore_index=True)
    n_before = len(df)
    df = df.dropna()
    lengths = df["sequence"].str.len()
    df = df[lengths == CORE + 2 * FLANK].reset_index(drop=True)
    if len(df) != n_before:
        print(f"Dropped {n_before - len(df)} rows with missing values or wrong length.")
    return df, shape_pos


# ---------- features ----------
def build_features(df, shape_cols, pwm):
    core = one_hot(df["sequence"].tolist())[:, FLANK:FLANK + CORE, :]   # (N, 15, 4)
    log_odds = np.log2(((pwm + 0.01) / (1 + 0.04)) / 0.25).T            # (15, 4)
    fwd = (core * log_odds).sum(axis=(1, 2))
    rev = (core[:, ::-1, ::-1] * log_odds).sum(axis=(1, 2))             # reverse complement
    pwm_score = np.maximum(fwd, rev)

    y = df["label"].to_numpy()
    for lab, name in [(1, "positives"), (0, "negatives")]:
        frac = np.mean(fwd[y == lab] >= rev[y == lab])
        print(f"Orientation check: {frac:.1%} of {name} score best on the forward strand")

    shape = df[shape_cols].to_numpy(dtype=np.float32)
    seq = core.reshape(len(df), -1)
    return {
        "sequence": seq,
        "shape": shape,
        "pwm+shape": np.column_stack([pwm_score, shape]),
        "sequence+shape": np.column_stack([seq, shape]),
    }, pwm_score


# ---------- evaluation ----------
def bootstrap_ci(y, p, metric, rng):
    n = len(y)
    vals = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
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
    df, shape_cols = load_data()
    pwm = load_pwm(PWM_FILE, TF_NAME)
    feats, pwm_score = build_features(df, shape_cols, pwm)

    y = df["label"].to_numpy()
    split = np.where(df["chrom"].isin(TEST_CHROMS), "test",
                     np.where(df["chrom"].isin(VAL_CHROMS), "val", "train"))
    for s in ["train", "val", "test"]:
        m = split == s
        print(f"{s:5s}: {m.sum():7d} sites, {y[m].sum():7d} positive ({y[m].mean():.1%})")
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    print(f"PR-AUC of a random classifier on test = positive fraction = {y[te].mean():.3f}\n")

    results = [evaluate("PWM score (no training)", y[te], pwm_score[te], rng)]

    for name, X in feats.items():
        best_c, best_auc, best_model = None, -1, None
        for c in C_GRID:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
            model.fit(X[tr], y[tr])
            auc = roc_auc_score(y[va], model.predict_proba(X[va])[:, 1])
            if auc > best_auc:
                best_c, best_auc, best_model = c, auc, model
        p_test = best_model.predict_proba(X[te])[:, 1]
        results.append(evaluate(f"LogReg: {name}", y[te], p_test, rng, best_c))
        print(f"done: {name} (best C = {best_c}, val ROC-AUC = {best_auc:.3f})")

    res = pd.DataFrame(results)
    res.to_csv(RESULTS_FILE, index=False)
    pd.set_option("display.width", 200)
    print("\nTest set (held-out chromosomes: " + ", ".join(sorted(TEST_CHROMS)) + ")")
    print(res.round(3).to_string(index=False))
    print(f"\nSaved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
