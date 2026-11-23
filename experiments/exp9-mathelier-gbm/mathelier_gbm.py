"""Experiment 9: the method of Mathelier et al. (Cell Systems 2016) on our data.

Mathelier et al. ("DNA shape features improve transcription factor binding site predictions in vivo")
score each motif hit with a PSSM, add DNA shape features of the hit and its flanks, and train a
gradient boosting classifier. Their shape features were MGW, ProT, Roll and HelT. This script repeats
that design on our sites and split, with xgboost (gradient boosted trees), and adds the sequence
controls our other experiments use.

Feature sets (all in motif orientation):
  pwm                     : PSSM log-odds score of the 15 bp core (Factorbook CTCF PWM; computed from the
                            sequence, NOT the 'score' column, which leaks the label)
  pwm + 4 shapes          : + MGW, ProT, Roll, HelT over the core            (Mathelier's features)
  pwm + 4 shapes + flanks : + the same 4 features over the 7 bp flanks too  (Mathelier used flanks)
  pwm + 13 shapes + flanks: all 13 Deep DNAshape features, core + flanks
  pwm + seq29             : + one-hot 29 bp sequence (control: same positions, sequence instead of shape)
  pwm + seq29 + 13 shapes + flanks

Model: xgboost, hist trees; number of trees by early stopping on validation ROC-AUC; depth and learning
rate picked on validation (small grid). Paired bootstrap 95% CIs on test (chr6, chr7).

Usage (from the repo root; needs the raw Deep DNAshape outputs for the flank values):
  python experiments/exp9-mathelier-gbm/mathelier_gbm.py --raw <folder with pos_shape_data/ and neg_shape_data/>
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
import ctcf_dataset as ds  # noqa: E402

RESULTS = HERE / "results"
N_BOOT = 1000
GRID = [{"max_depth": d, "learning_rate": lr} for d in (3, 6) for lr in (0.05, 0.2)]
FEATURES = [("Shear", "shear"), ("Stretch", "stretch"), ("Stagger", "stagger"), ("Buckle", "buckle"),
            ("ProT", "prot"), ("Opening", "opening"), ("MGW", "mgw"), ("Shift", "shift"),
            ("Slide", "slide"), ("Rise", "rise"), ("Tilt", "tilt"), ("Roll", "roll"), ("HelT", "helt")]
STEP = {"shift", "slide", "rise", "tilt", "roll", "helt"}
MATHELIER = ["mgw", "prot", "roll", "helt"]


def pwm_score(seqs):
    """Log-odds score (log2 p / 0.25, pseudocount 0.01) of the 15 bp core, motif orientation."""
    pwm = ds.load_pwm()
    lo = np.log2((pwm + 0.01) / (1 + 0.04) / 0.25)                       # (4, 15)
    lut = np.full(256, 0, dtype=np.int64)
    for i, b in enumerate("ACGT"):
        lut[ord(b)] = i
    core = np.stack([lut[np.frombuffer(s[ds.FLANK:ds.FLANK + ds.CORE].encode(), np.uint8)] for s in seqs])
    return lo[core, np.arange(ds.CORE)].sum(1)


def one_hot(seqs):
    lut = np.full(256, -1, dtype=np.int64)
    for i, b in enumerate("ACGT"):
        lut[ord(b)] = i
    idx = np.stack([lut[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])
    out = np.zeros(idx.shape + (4,), dtype=np.float32)
    r, c = np.nonzero(idx >= 0)
    out[r, c, idx[r, c]] = 1.0
    return out.reshape(len(seqs), -1)


def site_rows():
    """Row numbers in the raw pos / neg files for the sites ds.load_sites() returns (same as Exp 4)."""
    pos_chrom = pd.read_csv(ds.POS_FILE, sep="\t", usecols=["chrom"])["chrom"]
    mask = pd.read_csv(ds.MASK_FILE, sep="\t").iloc[:, 0].to_numpy() == 1
    neg_chrom = pd.read_csv(ds.NEG_FILE, sep="\t", usecols=["chrom"])["chrom"].to_numpy()
    k = pos_chrom[mask].value_counts()
    neg_rows = np.concatenate([np.flatnonzero(neg_chrom == c)[:n] for c, n in k.items()])
    return np.flatnonzero(mask), neg_rows


def raw_shapes(raw_dir, df):
    """{feature: (N, 29 or 28)} from the raw outputs; checks the core equals the main data."""
    pos_rows, neg_rows = site_rows()
    out = {}
    for fname, prefix in FEATURES:
        pos = np.loadtxt(Path(raw_dir) / "pos_shape_data" / f"shape_output_{fname}.txt", dtype=np.float32, ndmin=2)
        neg = np.loadtxt(Path(raw_dir) / "neg_shape_data" / f"shape_output_{fname}.txt", dtype=np.float32, ndmin=2)
        a = np.vstack([pos[pos_rows], neg[neg_rows]])
        w = a.shape[1]
        assert w == (28 if prefix in STEP else 29), (prefix, w)
        main = df[[f"{prefix}_{j + 1}" for j in range(w - 14)]].to_numpy(np.float32)
        assert np.abs(a[:, 7:w - 7] - main).max() < 1e-3, f"{prefix}: raw files do not line up with the main data"
        out[prefix] = a
    return out


def fit_predict(X, y, tr, va, te, seed=0):
    import xgboost as xgb
    best = None
    for p in GRID:
        m = xgb.XGBClassifier(n_estimators=2000, tree_method="hist", eval_metric="auc", early_stopping_rounds=50,
                              subsample=0.8, colsample_bytree=0.8, n_jobs=8, random_state=seed, **p)
        m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
        auc = roc_auc_score(y[va], m.predict_proba(X[va])[:, 1])
        if best is None or auc > best[0]:
            best = (auc, p, m)
    return best[2].predict_proba(X[te])[:, 1], best[0], best[1], best[2].best_iteration + 1


def paired(y, pa, pb, rng):
    d = roc_auc_score(y, pa) - roc_auc_score(y, pb)
    vals = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        vals.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return d, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)

    df = ds.load_sites(shapes=True)
    y = df["label"].to_numpy()
    split = ds.split_of(df["chrom"])
    tr, va, te = split == "train", split == "val", split == "test"
    seqs = df["sequence"].tolist()
    pwm = pwm_score(seqs)[:, None].astype(np.float32)
    print(f"PWM score ROC-AUC on test (no model): {roc_auc_score(y[te], pwm[te, 0]):.4f}", flush=True)
    raw = raw_shapes(args.raw, df)

    def shapes(names, flanks):
        cols = []
        for n in names:
            a = raw[n]
            cols.append(a if flanks else a[:, 7:a.shape[1] - 7])
        return np.hstack(cols)

    all13 = [p for _, p in FEATURES]
    seq29 = one_hot(seqs)
    feats = {                      # built one at a time, to keep memory low
        "pwm": lambda: pwm,
        "pwm + 4 shapes": lambda: np.hstack([pwm, shapes(MATHELIER, False)]),
        "pwm + 4 shapes + flanks": lambda: np.hstack([pwm, shapes(MATHELIER, True)]),
        "pwm + 13 shapes + flanks": lambda: np.hstack([pwm, shapes(all13, True)]),
        "pwm + seq29": lambda: np.hstack([pwm, seq29]),
        "pwm + seq29 + 13 shapes + flanks": lambda: np.hstack([pwm, seq29, shapes(all13, True)]),
    }
    preds, rows = {}, []
    for name, make in feats.items():
        X = make()
        t = time.time()
        p, val_auc, params, n_trees = fit_predict(X, y, tr, va, te)
        preds[name] = p
        rows.append({"model": name, "n_features": X.shape[1], **params, "n_trees": n_trees, "val_roc_auc": val_auc,
                     "test_roc_auc": roc_auc_score(y[te], p), "test_pr_auc": average_precision_score(y[te], p),
                     "test_accuracy": accuracy_score(y[te], p >= 0.5)})
        print(f"  {name:34s} test ROC-AUC {rows[-1]['test_roc_auc']:.4f}  PR-AUC {rows[-1]['test_pr_auc']:.4f}  "
              f"acc {rows[-1]['test_accuracy']:.4f}  ({time.time() - t:.0f} s)", flush=True)
    models = pd.DataFrame(rows)
    models.to_csv(RESULTS / "models.csv", index=False)
    pd.DataFrame({"chrom": df["chrom"][te], "start": df["start"][te], "label": y[te], **preds}).to_csv(
        RESULTS / "predictions_test.csv", index=False)

    pairs = [("pwm + 4 shapes", "pwm", "Mathelier's 4 shapes (core) added to the PWM score"),
             ("pwm + 4 shapes + flanks", "pwm", "Mathelier's 4 shapes (core + flanks) added to the PWM score"),
             ("pwm + 13 shapes + flanks", "pwm + 4 shapes + flanks", "All 13 Deep DNAshape features vs Mathelier's 4"),
             ("pwm + seq29", "pwm", "29 bp sequence added to the PWM score (control)"),
             ("pwm + 13 shapes + flanks", "pwm + seq29", "Shape vs sequence, same 29 positions"),
             ("pwm + seq29 + 13 shapes + flanks", "pwm + seq29", "Shape on top of PWM + 29 bp sequence")]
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
