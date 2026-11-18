"""Exp 4, step 2: is the binding-relevant DNA shape in the core motif or in the flanks?

Reads make_windows.py's windows.tsv and the Deep DNAshape outputs in cache/shape_data/.

1. Region ablation: logistic regression on shape from one region only
     core (15 bp) | left flank | right flank | both flanks | all
     and flank distance bins (1-10, 11-25, 26-50 bp from the core, both sides)
   The SAME regions with one-hot SEQUENCE instead of shape are a control: if flank
   shape helps but flank sequence helps just as much, the signal may be composition
   (e.g. GC content), not shape specifically.
   Chromosome hold-out as everywhere (test chr6, chr7; validation chr8, chr9, chrX picks C).
2. SHAP on the "shape, all" model. For logistic regression, SHAP values are exact:
     phi_j = w_j * (x_j - mean of x_j over TRAINING NEGATIVES)      (log-odds, standardized x)
   identical to shap.LinearExplainer(model, background=negatives). Using negatives as
   the background means the explanation answers "what makes bound sites differ from
   look-alike unbound sites". Importance = mean |phi| over test positives.

Positions: offset 0..14 = core (motif orientation, so negative offsets = upstream).
Step features (shift, slide, rise, tilt, roll, helt) sit between two bases; a step is
plotted at its left base and counts as core only if both bases are in the core.

Outputs (experiments/exp4-core-vs-flanks/results/):
  region_ablation.csv, deltas.csv, shap_by_position.csv,
  region_ablation.png, shap_by_position.png

Usage (from the repo root):
  python experiments/exp4-core-vs-flanks/core_vs_flanks.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import ctcf_dataset as ds  # noqa: E402  (split and constants shared with the baseline)
CORE, PAD = 15, 7
TEST_CHROMS, VAL_CHROMS = ds.TEST_CHROMS, ds.VAL_CHROMS
C_GRID = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0, 10.0]
DIST_BINS = [(1, 10), (11, 25), (26, 50)]

# Deep DNAshape output file name -> feature name (as in integrate_shapes_into_df.py)
BASE_FEATURES = {"Shear": "shear", "Stretch": "stretch", "Stagger": "stagger", "Buckle": "buckle",
                 "ProT": "prot", "Opening": "opening", "MGW": "mgw"}
STEP_FEATURES = {"Shift": "shift", "Slide": "slide", "Rise": "rise", "Tilt": "tilt", "Roll": "roll", "HelT": "helt"}

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID, CORE_BAND = "#0b0b0b", "#52514e", "#e4e3df", "#f0efec"
SEQ_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


# ---------- loading ----------
def load_shape(shape_dir, n_sites, flank):
    """Returns X (n, P) and a column table: feature, kind, offset, region, dist."""
    blocks, cols = [], []
    for fname, feat in {**BASE_FEATURES, **STEP_FEATURES}.items():
        step = feat in STEP_FEATURES.values()
        rows = [line.split() for line in (shape_dir / f"shape_output_{fname}.txt").read_text().splitlines() if line.strip()]
        if len(rows) != n_sites:
            raise ValueError(f"{fname}: {len(rows)} lines but {n_sites} windows. Was Deep DNAshape run on this exact input?")
        vals = np.array([r[PAD:len(r) - PAD] for r in rows], dtype=np.float32)
        expected = 2 * flank + CORE - (1 if step else 0)
        if vals.shape[1] != expected:
            raise ValueError(f"{fname}: {vals.shape[1]} values after trimming, expected {expected}")
        blocks.append(vals)
        for j in range(vals.shape[1]):
            left = j - flank  # base offset (or left base of the step)
            if step:
                region = "core" if (left >= 0 and left + 1 <= CORE - 1) else ("left" if left < 0 else "right")
                dist = -left if region == "left" else (left + 1 - (CORE - 1) if region == "right" else 0)
            else:
                region = "core" if 0 <= left <= CORE - 1 else ("left" if left < 0 else "right")
                dist = -left if region == "left" else (left - (CORE - 1) if region == "right" else 0)
            cols.append({"feature": feat, "kind": "step" if step else "base", "offset": left,
                         "region": region, "dist": dist})
    return np.hstack(blocks), pd.DataFrame(cols)


def load_sequence(windows, flank):
    """One-hot of the same base positions as the shape values: X (n, 4*P) and column table."""
    trimmed = [w[PAD:len(w) - PAD] for w in windows]
    lut = np.full(256, -1)
    for i, b in enumerate("ACGT"):
        lut[ord(b)] = i
    idx = np.stack([lut[np.frombuffer(s.encode(), dtype=np.uint8)] for s in trimmed])
    X = np.zeros(idx.shape + (4,), dtype=np.float32)
    r, c = np.nonzero(idx >= 0)
    X[r, c, idx[r, c]] = 1
    cols = []
    for j in range(idx.shape[1]):
        off = j - flank
        region = "core" if 0 <= off <= CORE - 1 else ("left" if off < 0 else "right")
        dist = -off if region == "left" else (off - (CORE - 1) if region == "right" else 0)
        cols += [{"feature": b, "kind": "base", "offset": off, "region": region, "dist": dist} for b in "ACGT"]
    return X.reshape(len(windows), -1), pd.DataFrame(cols)


def region_sets(cols):
    sets = {"core": cols["region"] == "core",
            "left flank": cols["region"] == "left",
            "right flank": cols["region"] == "right",
            "both flanks": cols["region"] != "core",
            "all": np.ones(len(cols), bool)}
    for lo, hi in DIST_BINS:
        sets[f"flanks {lo}-{hi} bp"] = (cols["region"] != "core") & cols["dist"].between(lo, hi)
    return {k: np.asarray(v) for k, v in sets.items() if np.asarray(v).any()}


# ---------- models ----------
def fit_logreg(X, y, tr, va):
    best = (-1, None, None)
    for c in C_GRID:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000)).fit(X[tr], y[tr])
        auc = roc_auc_score(y[va], m.predict_proba(X[va])[:, 1])
        if auc > best[0]:
            best = (auc, c, m)
    return best


def linear_shap(model, X, background):
    """Exact SHAP values (log-odds) of a StandardScaler + LogisticRegression pipeline."""
    scaler, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    Z, Zb = scaler.transform(X), scaler.transform(background)
    return lr.coef_[0] * (Z - Zb.mean(axis=0))


def boot_idx(y, n_boot, rng):
    out = []
    while len(out) < n_boot:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            out.append(i)
    return out


# ---------- figures ----------
def plot_ablation(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regions = list(dict.fromkeys(res["region"]))[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(regions) + 1.6))
    for rep, color, dy in [("shape", BLUE, 0.15), ("sequence", ORANGE, -0.15)]:
        s = res[res["representation"] == rep].set_index("region").reindex(regions)
        yy = np.arange(len(regions)) + dy
        ax.errorbar(s["roc_auc"], yy, xerr=[s["roc_auc"] - s["roc_auc_lo"], s["roc_auc_hi"] - s["roc_auc"]],
                    fmt="o", color=color, ms=7, elinewidth=2, capsize=0, label=rep)
    ax.axvline(0.5, color=INK2, lw=1, ls=":")
    ax.set_yticks(np.arange(len(regions)), regions, fontsize=9, color=INK)
    ax.set_xlabel("ROC-AUC on held-out chromosomes (95% bootstrap CI); dotted = chance", color=INK2, fontsize=9)
    fig.suptitle("Where is the information? Core motif vs flanking DNA", fontsize=11, color=INK, x=0.02, ha="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_shap(imp, path, flank):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    feats = list(BASE_FEATURES.values()) + list(STEP_FEATURES.values())
    offsets = np.arange(-flank, flank + CORE)
    grid = imp.pivot_table(index="feature", columns="offset", values="mean_abs_shap").reindex(index=feats, columns=offsets)
    total = grid.fillna(0).sum(axis=0)

    # Colorbar gets its own column so both panels have exactly the same width (x aligned)
    fig = plt.figure(figsize=(10, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.6], width_ratios=[1, 0.018], wspace=0.02)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    cax = fig.add_subplot(gs[1, 1])
    plt.setp(ax1.get_xticklabels(), visible=False)
    for ax in (ax1, ax2):
        ax.axvspan(-0.5, CORE - 0.5, color=CORE_BAND, zorder=0)
    ax1.plot(offsets, total.values, color=BLUE, lw=2)
    ax1.text(CORE / 2 - 0.5, total.max() * 1.02, "core motif", ha="center", va="bottom", fontsize=8, color=INK2)
    ax1.set_ylabel("mean |SHAP|, summed\nover shape features", color=INK2, fontsize=9)
    ax1.set_ylim(0, total.max() * 1.15)
    ax1.grid(True, axis="y", color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP)
    im = ax2.imshow(grid.values, aspect="auto", cmap=cmap, interpolation="nearest",
                    extent=(offsets[0] - 0.5, offsets[-1] + 0.5, len(feats) - 0.5, -0.5))
    ax2.axvline(-0.5, color=INK2, lw=0.8, ls="--")
    ax2.axvline(CORE - 0.5, color=INK2, lw=0.8, ls="--")
    ax2.set_yticks(range(len(feats)), feats, fontsize=8, color=INK)
    ax2.set_xlabel("position relative to the motif start (bp; negative = upstream)", color=INK2, fontsize=9)
    ax2.set_xlim(offsets[0] - 0.5, offsets[-1] + 0.5)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("mean |SHAP|", color=INK2, fontsize=8)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    for ax in (ax1, ax2):
        ax.tick_params(colors=INK2, labelsize=8)
    fig.suptitle("Which positions' shape separates bound from look-alike unbound CTCF sites?",
                 fontsize=11, color=INK, x=0.02, ha="left")
    fig.subplots_adjust(left=0.1, right=0.93, top=0.92, bottom=0.09, hspace=0.08)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=ds.cache_dir(HERE))
    ap.add_argument("--out-dir", type=Path, default=HERE / "results")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    win = pd.read_csv(args.cache / "windows.tsv", sep="\t")
    flank = int((args.cache / "flank.txt").read_text())
    y, chrom = win["label"].to_numpy(), win["chrom"].to_numpy()
    te, va = np.isin(chrom, list(TEST_CHROMS)), np.isin(chrom, list(VAL_CHROMS))
    tr = ~te & ~va
    print(f"{len(win)} windows, flank {flank} bp: {tr.sum()} train, {va.sum()} val, {te.sum()} test")

    Xs, cs = load_shape(args.cache / "shape_data", len(win), flank)
    Xq, cq = load_sequence(win["sequence"].tolist(), flank)

    # 1. region ablation
    idx = boot_idx(y[te], args.n_boot, rng)
    rows, preds, models = [], {}, {}
    for rep, X, cols in [("shape", Xs, cs), ("sequence", Xq, cq)]:
        for region, mask in region_sets(cols).items():
            val_auc, c, m = fit_logreg(X[:, mask], y, tr, va)
            p = m.predict_proba(X[te][:, mask])[:, 1]
            preds[(rep, region)] = p
            models[(rep, region)] = m
            b = np.array([roc_auc_score(y[te][i], p[i]) for i in idx])
            rows.append({"representation": rep, "region": region, "n_features": int(mask.sum()), "C": c,
                         "roc_auc": roc_auc_score(y[te], p), "roc_auc_lo": np.percentile(b, 2.5),
                         "roc_auc_hi": np.percentile(b, 97.5), "pr_auc": average_precision_score(y[te], p)})
            print(f"done: {rep:8s} {region}")
    res = pd.DataFrame(rows)

    deltas = []
    for rep in ["shape", "sequence"]:
        for a, b in [("all", "core"), ("both flanks", "core")]:
            d = np.array([roc_auc_score(y[te][i], preds[(rep, a)][i]) - roc_auc_score(y[te][i], preds[(rep, b)][i])
                          for i in idx])
            deltas.append({"representation": rep, "comparison": f"{a} - {b}",
                           "delta_roc_auc": roc_auc_score(y[te], preds[(rep, a)]) - roc_auc_score(y[te], preds[(rep, b)]),
                           "ci_lo": np.percentile(d, 2.5), "ci_hi": np.percentile(d, 97.5),
                           "p_one_sided": float(np.mean(d <= 0))})
    deltas = pd.DataFrame(deltas)

    # 2. SHAP on the shape "all" model; background = training negatives
    model = models[("shape", "all")]
    phi = linear_shap(model, Xs[te & (y == 1)], Xs[tr & (y == 0)])
    imp = cs.assign(mean_abs_shap=np.abs(phi).mean(axis=0))
    # Summarize per POSITION, not summed per region: summing over hundreds of flank
    # features accumulates noise and would make an empty flank look important.
    pos_total = imp.groupby(["region", "offset"])["mean_abs_shap"].sum().reset_index()
    by_region = (pos_total.groupby("region")["mean_abs_shap"]
                 .agg(mean_per_position="mean", peak_position_value="max")
                 .reindex(["left", "core", "right"]))
    peaks = pos_total.loc[pos_total.groupby("region")["mean_abs_shap"].idxmax()].set_index("region")["offset"]
    by_region["peak_offset"] = peaks.reindex(by_region.index)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out_dir / "region_ablation.csv", index=False)
    deltas.to_csv(args.out_dir / "deltas.csv", index=False)
    imp.to_csv(args.out_dir / "shap_by_position.csv", index=False)
    plot_ablation(res, args.out_dir / "region_ablation.png")
    plot_shap(imp, args.out_dir / "shap_by_position.png", flank)

    pd.set_option("display.width", 200)
    print("\nRegion ablation (test):")
    print(res.pivot_table(index="region", columns="representation", values="roc_auc", sort=False).round(3).to_string())
    print("\nPaired bootstrap differences:")
    print(deltas.round(4).to_string(index=False))
    print("\nSHAP importance per position (shape 'all' model, summed over shape features at each position):")
    print(by_region.round(4).to_string())
    print(f"\nSaved to {args.out_dir}")


if __name__ == "__main__":
    main()
