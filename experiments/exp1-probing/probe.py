"""Exp 1, step 3: probe each layer for DNA shape (ridge regression, R^2 on held-out chromosomes).

For every layer, two representations:
  fwd     forward-strand embedding only (left context only, HyenaDNA is causal)
  fwd+rc  forward + reverse-complement embedding (both sides)
and two baselines that use only the local sequence:
  onehot  linear ridge on the one-hot bases in a +/-K bp window
  kmer    lookup table: mean shape per k-mer seen in training (5-mer for base features,
          6-mer for step features). This is how classic pentamer DNAshape works, so it is
          the "local sequence only" reference the embeddings must beat.

Targets: Deep DNAshape values at the 15 core positions (7 base features at 15 positions,
6 step features at 14 steps; for a step, the embeddings of its two bases are averaged).
Split: same chromosome hold-out as baseline/log_reg_baseline.py.

Outputs (experiments/exp1-probing/results/<model_tag>/):
  probe_r2.csv           long table: representation, layer, feature, r2
  probe_r2_by_layer.png  R^2 vs layer, one panel per shape feature

Usage (from the repo root):
  python experiments/exp1-probing/probe.py --model-tag hyenadna-medium-160k-seqlen-hf
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import ctcf_dataset as ds  # noqa: E402  (split and constants shared with the baseline)
CORE = ds.CORE
TEST_CHROMS = ds.TEST_CHROMS
VAL_CHROMS = ds.VAL_CHROMS    # not needed by RidgeCV (it uses efficient leave-one-out); kept out of training
ALPHAS = np.logspace(-1, 5, 7)
ONEHOT_K = 3                   # +/-3 bp window for the one-hot baseline

BLUE, ORANGE = "#2a78d6", "#eb6834"          # validated categorical slots 1-2
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ---------- representations ----------
def base_rows(E):
    """(N, 15, D) -> per-base rows (N*15, D)."""
    return E.reshape(-1, E.shape[-1])


def step_rows(E):
    """(N, 15, D) -> per-step rows (N*14, D): mean of the two bases of each step."""
    return ((E[:, :-1] + E[:, 1:]) / 2).reshape(-1, E.shape[-1])


def onehot_windows(windows, context, k, step):
    """One-hot of bases around each core position (or step): (N*P, 4*W)."""
    lut = {b: i for i, b in enumerate("ACGT")}
    n_pos = CORE - 1 if step else CORE
    width = 2 * k + (2 if step else 1)
    X = np.zeros((len(windows), n_pos, width, 4), dtype=np.float32)
    for s, w in enumerate(windows):
        for p in range(n_pos):
            first = context + p - k
            for j, ch in enumerate(w[first:first + width]):
                if ch in lut:
                    X[s, p, j, lut[ch]] = 1
    return X.reshape(len(windows) * n_pos, -1)


def kmers(windows, context, step):
    """k-mer string centred on each core position (5-mer) or step (6-mer): (N*P,)."""
    n_pos = CORE - 1 if step else CORE
    width = 6 if step else 5
    return np.array([w[context + p - 2: context + p - 2 + width] for w in windows for p in range(n_pos)])


# ---------- probes ----------
def ridge_r2(X, Y, tr, te):
    scaler = StandardScaler().fit(X[tr])
    model = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(scaler.transform(X[tr]), Y[tr])
    return r2_score(Y[te], model.predict(scaler.transform(X[te])), multioutput="raw_values")


def kmer_r2(K, Y, tr, te):
    train = pd.DataFrame(Y[tr]).assign(k=K[tr])
    table = train.groupby("k").mean()
    pred = table.reindex(K[te]).to_numpy(copy=True)
    missing = np.isnan(pred).any(axis=1)
    pred[missing] = Y[tr].mean(axis=0)            # unseen k-mer -> global mean
    return r2_score(Y[te], pred, multioutput="raw_values")


def expand(mask, n_pos):
    return np.repeat(mask, n_pos)


# ---------- figure ----------
def plot(res, path, model_tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    feats = list(dict.fromkeys(res["feature"]))
    ncol = 5
    nrow = int(np.ceil(len(feats) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.2 * nrow), sharex=True, sharey=True)
    emb = res[res["representation"].isin(["fwd", "fwd+rc"])]
    for ax, feat in zip(axes.flat, feats):
        sub = emb[emb["feature"] == feat]
        for rep, color in [("fwd+rc", BLUE), ("fwd", ORANGE)]:
            s = sub[sub["representation"] == rep].sort_values("layer")
            ax.plot(s["layer"], s["r2"], color=color, lw=2, marker="o", ms=4, label=rep)
        for rep, ls in [("kmer", "--"), ("onehot", ":")]:
            v = res[(res["representation"] == rep) & (res["feature"] == feat)]["r2"]
            if len(v):
                ax.axhline(v.iloc[0], color=INK2, lw=1, ls=ls)
        ax.set_title(feat, fontsize=10, color=INK)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    from matplotlib.ticker import MaxNLocator
    for ax in axes.flat:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes.flat[len(feats):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("R² (test)", color=INK2, fontsize=9)
    # x labels on the lowest VISIBLE panel of each column
    for col in range(ncol):
        visible = [r for r in range(nrow) if r * ncol + col < len(feats)]
        if visible:
            ax = axes[visible[-1], col]
            ax.xaxis.set_tick_params(labelbottom=True)
            ax.set_xlabel("layer (0 = token embedding)", color=INK2, fontsize=9)
    handles = [plt.Line2D([], [], color=BLUE, lw=2, marker="o", ms=4, label="embedding: fwd + rc"),
               plt.Line2D([], [], color=ORANGE, lw=2, marker="o", ms=4, label="embedding: fwd only"),
               plt.Line2D([], [], color=INK2, lw=1, ls="--", label="k-mer lookup (local sequence)"),
               plt.Line2D([], [], color=INK2, lw=1, ls=":", label=f"one-hot ±{ONEHOT_K} bp, linear")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"How much DNA shape can a linear probe read from {model_tag}?", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-tag", default="hyenadna-medium-160k-seqlen-hf")
    ap.add_argument("--data", type=Path, default=ds.cache_dir(HERE) / "probe_data.npz")
    args = ap.parse_args()

    emb_dir = ds.cache_dir(HERE) / args.model_tag
    info = json.loads((emb_dir / "info.json").read_text())
    d = np.load(args.data)
    n = info["n_sites"]
    windows = list(d["windows"][:n])
    context = int(d["context"])
    chrom = d["chrom"][:n]
    base_y = d["base"][:n].reshape(-1, len(d["base_names"]))
    step_y = d["step"][:n].reshape(-1, len(d["step_names"]))
    base_names, step_names = list(d["base_names"]), list(d["step_names"])

    test_site = np.isin(chrom, list(TEST_CHROMS))
    train_site = ~test_site & ~np.isin(chrom, list(VAL_CHROMS))
    print(f"{train_site.sum()} train sites, {test_site.sum()} test sites ({', '.join(sorted(TEST_CHROMS))})")
    masks = {False: (expand(train_site, CORE), expand(test_site, CORE)),
             True: (expand(train_site, CORE - 1), expand(test_site, CORE - 1))}

    rows = []

    def record(rep, layer, names, r2):
        rows.extend({"representation": rep, "layer": layer, "feature": f, "r2": float(v)}
                    for f, v in zip(names, r2))

    # Baselines (local sequence only)
    for step, Y, names in [(False, base_y, base_names), (True, step_y, step_names)]:
        tr, te = masks[step]
        record("onehot", None, names, ridge_r2(onehot_windows(windows, context, ONEHOT_K, step), Y, tr, te))
        record("kmer", None, names, kmer_r2(kmers(windows, context, step), Y, tr, te))
    print("baselines done")

    # Every layer, fwd-only and fwd+rc
    dim = info["d_model"]
    for layer in range(info["n_layers"]):
        E = np.load(emb_dir / f"layer_{layer:02d}.npy", mmap_mode="r")[:n].astype(np.float32)
        for rep, part in [("fwd", E[..., :dim]), ("fwd+rc", E)]:
            for step, rows_fn, Y, names in [(False, base_rows, base_y, base_names),
                                            (True, step_rows, step_y, step_names)]:
                tr, te = masks[step]
                record(rep, layer, names, ridge_r2(rows_fn(part), Y, tr, te))
        print(f"layer {layer} done")

    res = pd.DataFrame(rows)
    out_dir = HERE / "results" / args.model_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "probe_r2.csv", index=False)

    best = (res[res["representation"] == "fwd+rc"].sort_values("r2", ascending=False)
            .groupby("feature").head(1).set_index("feature")[["layer", "r2"]]
            .rename(columns={"layer": "best_layer", "r2": "best_r2_fwd+rc"}))
    for rep in ["kmer", "onehot"]:
        best[f"r2_{rep}"] = res[res["representation"] == rep].set_index("feature")["r2"]
    pd.set_option("display.width", 200)
    print("\n" + best.round(3).to_string())

    plot(res, out_dir / "probe_r2_by_layer.png", args.model_tag)
    print(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()
