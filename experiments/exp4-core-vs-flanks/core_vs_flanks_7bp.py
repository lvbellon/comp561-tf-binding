"""Experiment 4 (7 bp version): does DNA shape just OUTSIDE the motif help?

Uses the raw Deep DNAshape outputs of the main pipeline (ctcf_data/pos_shape_data, neg_shape_data;
29 values per site for base features, 28 for step features). The main dataset keeps only the
15 core positions (integrate_shapes_into_df.py drops 7 values on each side); here the dropped
flank values are used too. No new Deep DNAshape run needed.

Shape regions (motif orientation; positions 1-29 of the 29 bp window, core = 8-22):
  core          : the 189 values used everywhere else (checked to match the main data exactly)
  left flank    : positions 1-7      right flank : positions 23-29 (step features: 22-28)
  flanks        : left + right       all         : core + flanks

Models: logistic regression, C picked on validation; same sites and split as the baseline
(ctcf_dataset.py). Paired bootstrap 95% CIs on test (chr6, chr7).

Caveat: Deep DNAshape pads the window ends, so shape at the outermost flank positions is
computed with less surrounding sequence than the core.

Usage (from the repo root):
  python experiments/exp4-core-vs-flanks/core_vs_flanks_7bp.py --raw <folder with pos_shape_data/ and neg_shape_data/>
"""
import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
import ctcf_dataset as ds  # noqa: E402

RESULTS = HERE / "results_7bp"
C_GRID = [0.01, 0.1, 1.0, 10.0]
N_BOOT = 1000
FEATURES = [("Shear", "shear"), ("Stretch", "stretch"), ("Stagger", "stagger"), ("Buckle", "buckle"),
            ("ProT", "prot"), ("Opening", "opening"), ("MGW", "mgw"), ("Shift", "shift"),
            ("Slide", "slide"), ("Rise", "rise"), ("Tilt", "tilt"), ("Roll", "roll"), ("HelT", "helt")]
STEP = {"shift", "slide", "rise", "tilt", "roll", "helt"}


def read_raw(path):
    return np.loadtxt(path, dtype=np.float32, ndmin=2)


def site_rows():
    """Row numbers in the raw pos / neg files for the sites ds.load_sites() returns, in its order."""
    pos_chrom = pd.read_csv(ds.POS_FILE, sep="\t", usecols=["chrom"])["chrom"]
    mask = pd.read_csv(ds.MASK_FILE, sep="\t").iloc[:, 0].to_numpy() == 1
    pos_rows = np.flatnonzero(mask)
    neg_chrom = pd.read_csv(ds.NEG_FILE, sep="\t", usecols=["chrom"])["chrom"]
    k = pos_chrom[mask].value_counts()
    neg_rows = np.concatenate([np.flatnonzero(neg_chrom.to_numpy() == c)[:n] for c, n in k.items()])
    return pos_rows, neg_rows


def load_regions(raw_dir, df):
    pos_rows, neg_rows = site_rows()
    n_pos = (df["label"] == 1).sum()
    assert len(pos_rows) == n_pos and len(neg_rows) == len(df) - n_pos
    regions = {"core": [], "left": [], "right": []}
    full = {}
    max_diff = 0.0
    for fname, prefix in FEATURES:
        pos = read_raw(Path(raw_dir) / "pos_shape_data" / f"shape_output_{fname}.txt")[pos_rows]
        neg = read_raw(Path(raw_dir) / "neg_shape_data" / f"shape_output_{fname}.txt")[neg_rows]
        a = np.vstack([pos, neg])                                   # (N, 29) or (N, 28)
        width = a.shape[1]
        assert width == (28 if prefix in STEP else 29), (prefix, width)
        core = a[:, 7:width - 7]
        # the core must equal the 189 values of the main data (same sites, same order)
        main = df[[f"{prefix}_{j + 1}" for j in range(core.shape[1])]].to_numpy(np.float32)
        max_diff = max(max_diff, float(np.abs(core - main).max()))
        regions["core"].append(core)
        regions["left"].append(a[:, :7])
        regions["right"].append(a[:, width - 7:])
        full[prefix] = a
    print(f"core vs main data: max |difference| = {max_diff:.2e}")
    assert max_diff < 1e-3, "raw files do not line up with the main data"
    return {k: np.hstack(v) for k, v in regions.items()}, full


def one_hot(seqs):
    lut = np.full(256, -1, dtype=np.int64)
    for i, b in enumerate("ACGT"):
        lut[ord(b)] = i
    idx = np.stack([lut[np.frombuffer(s.encode(), dtype=np.uint8)] for s in seqs])
    out = np.zeros(idx.shape + (4,), dtype=np.float32)
    r, c = np.nonzero(idx >= 0)
    out[r, c, idx[r, c]] = 1.0
    return out.reshape(len(seqs), -1)


def fit_predict(X, y, tr, va, te):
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)

    df = ds.load_sites(shapes=True)
    reg, full = load_regions(args.raw, df)
    y = df["label"].to_numpy()
    split = ds.split_of(df["chrom"])
    tr, va, te = split == "train", split == "val", split == "test"
    oh = one_hot(df["sequence"].tolist())                             # 29 bp
    seq_core = oh[:, ds.FLANK * 4:(ds.FLANK + ds.CORE) * 4]
    flanks = np.hstack([reg["left"], reg["right"]])
    allshape = np.hstack([reg["core"], flanks])
    feats = {
        "shape: core": reg["core"],
        "shape: left flank": reg["left"],
        "shape: right flank": reg["right"],
        "shape: flanks only": flanks,
        "shape: core + flanks": allshape,
        "seq: core (15 bp)": seq_core,
        "seq: 29 bp": oh,
        "seq 29 bp + shape core": np.hstack([oh, reg["core"]]),
        "seq 29 bp + shape core + flanks": np.hstack([oh, allshape]),
    }
    preds, rows = {}, []
    for name, X in feats.items():
        p, c = fit_predict(X, y, tr, va, te)
        preds[name] = p
        rows.append({"model": name, "n_features": X.shape[1], "C": c,
                     "test_roc_auc": roc_auc_score(y[te], p), "test_accuracy": accuracy_score(y[te], p >= 0.5)})
        print(f"  {name:34s} ROC-AUC {rows[-1]['test_roc_auc']:.4f}", flush=True)
    models = pd.DataFrame(rows)
    models.to_csv(RESULTS / "models.csv", index=False)

    pairs = [("shape: core + flanks", "shape: core", "Do flank shapes add to core shape?"),
             ("shape: flanks only", "shape: core", "Flank shape alone vs core shape"),
             ("shape: left flank", "shape: right flank", "Left vs right flank"),
             ("seq 29 bp + shape core + flanks", "seq 29 bp + shape core", "Do flank shapes add on top of 29 bp sequence + core shape?"),
             ("seq 29 bp + shape core + flanks", "seq: 29 bp", "Does all shape add to 29 bp sequence?")]
    deltas = []
    for a, b, q in pairs:
        d, lo, hi = paired(y[te], preds[a], preds[b], rng)
        deltas.append({"question": q, "a": a, "b": b, "delta_roc_auc": d, "ci_lo": lo, "ci_hi": hi})
    deltas = pd.DataFrame(deltas)
    deltas.to_csv(RESULTS / "deltas.csv", index=False)

    # per-position: ROC-AUC of shape at one position alone (all 13 features there)
    pos_rows = []
    for pos in range(1, 30):
        X = np.column_stack([a[:, pos - 1] for a in full.values() if pos <= a.shape[1]])
        p, _ = fit_predict(X, y, tr, va, te)
        pos_rows.append({"position": pos, "region": "core" if 8 <= pos <= 22 else "flank",
                         "test_roc_auc": roc_auc_score(y[te], p)})
    per_pos = pd.DataFrame(pos_rows)
    per_pos.to_csv(RESULTS / "per_position.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    colors = ["#4c78a8" if r == "core" else "#bab0ac" for r in per_pos["region"]]
    ax.bar(per_pos["position"], per_pos["test_roc_auc"] - 0.5, bottom=0.5, color=colors)
    ax.axvspan(7.5, 22.5, color="#4c78a8", alpha=0.06)
    ax.set_xlabel("position in the 29 bp window (motif orientation; core = 8-22)")
    ax.set_ylabel("test ROC-AUC, shape at this position only")
    ax.set_title("Shape at one position alone (blue = core, grey = 7 bp flanks)")
    ax.set_xticks(range(1, 30, 2))
    fig.tight_layout()
    fig.savefig(RESULTS / "per_position.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 220)
    print("\n", models.round(4).to_string(index=False))
    print("\n", deltas.round(4).to_string(index=False))
    print("\n", per_pos.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
