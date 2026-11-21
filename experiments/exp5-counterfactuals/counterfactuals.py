"""Exp 5: what is the smallest DNA-shape change that makes an unbound site look "bound"?

1. Classifier: logistic regression on the 189 shape features (motif orientation), C picked
   on the validation chromosomes, same sites and split as the baseline (ctcf_dataset.py).
2. Queries: unbound test sites (chr6, chr7) that the model correctly calls unbound.
3. Two counterfactual methods, both only change shape and stay inside the 1st-99th
   percentile of each feature on training sites:
     dice   : DiCE (Mothilal et al. 2020), method "random" + its post-hoc sparsity step
     greedy : closed form for logistic regression: change the features with the largest
              possible gain in log-odds first (w_j * distance to the bound), until the
              prediction flips. Gives the sparsest exact counterfactual for this model.
4. Summary: how often each (feature, motif position) is changed, and in which direction.
5. Plausibility (does such a shape exist in real DNA?): nearest REAL training site to each
   counterfactual in standardized shape space. Reported: distance (vs the original query's
   distance), share of the 10 nearest real sites that are bound, and how many of the 15 core
   bases differ between the query and the nearest real site (a sequence route to that shape).

Outputs (experiments/exp5-counterfactuals/results/):
  counterfactual_summary.csv, change_frequency.csv, counterfactuals_<method>.csv,
  change_frequency.png, example_profiles.png

Usage (from the repo root):
  python experiments/exp5-counterfactuals/counterfactuals.py --n-queries 200
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import ctcf_dataset as ds  # noqa: E402

C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
TARGET = 0.5            # counterfactual = predicted probability of "bound" >= TARGET
MARGIN = 0.05           # aim a little above the threshold (log-odds 0.2) so the flip is not borderline
FEATURES = ["shear", "stretch", "stagger", "buckle", "prot", "opening", "mgw",
            "shift", "slide", "rise", "tilt", "roll", "helt"]
BLUE, INK, INK2, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df"


def parse(col):
    f, p = re.fullmatch(r"([a-z]+)_(\d+)", col).groups()
    return f, int(p)


def fit_classifier(X, y, tr, va):
    best = (-1, None, None)
    for c in C_GRID:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000)).fit(X[tr], y[tr])
        auc = roc_auc_score(y[va], m.predict_proba(X[va])[:, 1])
        if auc > best[0]:
            best = (auc, c, m)
    return best


def greedy_cf(model, x, lo, hi):
    """Sparsest exact counterfactual for logistic regression within [lo, hi]. Returns x_cf or None."""
    scaler, lr = model[0], model[1]
    w, b = lr.coef_[0] / scaler.scale_, lr.intercept_[0] - (lr.coef_[0] * scaler.mean_ / scaler.scale_).sum()
    need = np.log((TARGET + MARGIN) / (1 - TARGET - MARGIN)) - (w @ x + b)   # log-odds still missing
    bound = np.where(w > 0, hi, lo)
    gain = w * (bound - x)                                                   # >= 0 by construction
    x_cf = x.copy()
    for j in np.argsort(-gain):
        if need <= 0:
            break
        if gain[j] <= 0:
            return None
        step = min(1.0, need / gain[j])
        x_cf[j] = x[j] + step * (bound[j] - x[j])
        need -= step * gain[j]
    return x_cf if need <= 1e-9 else None


def dice_cfs(model, train_df, queries, cols, lo, hi, seed):
    import dice_ml
    data = dice_ml.Data(dataframe=train_df, continuous_features=cols, outcome_name="label")
    exp = dice_ml.Dice(data, dice_ml.Model(model=model, backend="sklearn"), method="random")
    ranges = {c: [float(a), float(b)] for c, a, b in zip(cols, lo, hi)}
    out = []
    for i in range(len(queries)):
        try:
            r = exp.generate_counterfactuals(queries.iloc[[i]], total_CFs=1, desired_class=1,
                                             permitted_range=ranges, random_seed=seed + i,
                                             verbose=False)
            cf = r.cf_examples_list[0].final_cfs_df
            out.append(None if cf is None or len(cf) == 0 else cf[cols].to_numpy(float)[0])
        except Exception:                                                    # no CF found for this query
            out.append(None)
    return out


def plot_heatmap(freq, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#f7f9fc", "#b9d2f1", BLUE, "#123f78"])
    methods = list(dict.fromkeys(freq["method"]))
    fig, axes = plt.subplots(1, len(methods), figsize=(6.2 * len(methods), 4.6), squeeze=False)
    for ax, m in zip(axes[0], methods):
        mat = (freq[freq["method"] == m].pivot(index="feature", columns="position", values="share_changed")
               .reindex(FEATURES))
        im = ax.imshow(mat.to_numpy(float), aspect="auto", cmap=cmap, vmin=0, vmax=max(0.01, freq["share_changed"].max()))
        ax.set_xticks(range(mat.shape[1]), mat.columns, fontsize=8, color=INK2)
        ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=9, color=INK)
        ax.set_xlabel("motif position (step features: step after this base)", fontsize=9, color=INK2)
        ax.set_title(m, fontsize=10, color=INK, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.025, pad=0.02)
    cb.set_label("share of counterfactuals that change it", fontsize=9, color=INK2)
    fig.suptitle("Which shape features does a counterfactual change to make an unbound site 'bound'?",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_examples(examples, cols, path):
    """Original vs counterfactual profile for the most-changed features of a few sites."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(examples), 3, figsize=(11, 2.4 * len(examples)), squeeze=False)
    parsed = [parse(c) for c in cols]
    for row, (x, x_cf) in zip(axes, examples):
        diff = np.abs(x_cf - x)
        by_feat = pd.Series(diff).groupby([p[0] for p in parsed]).sum().sort_values(ascending=False)
        by_feat = by_feat[by_feat > 1e-9]                                    # only features that changed
        for ax in row[len(by_feat):]:
            ax.set_visible(False)
        for ax, f in zip(row, by_feat.index[:3]):
            idx = [i for i, p in enumerate(parsed) if p[0] == f]
            pos = [parsed[i][1] for i in idx]
            ax.plot(pos, x[idx], color=INK2, lw=2, marker="o", ms=3, label="original (unbound)")
            ax.plot(pos, x_cf[idx], color=BLUE, lw=2, marker="o", ms=3, label="counterfactual")
            ax.set_title(f, fontsize=9, color=INK, loc="left")
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=INK2, labelsize=8)
    axes[0, 0].legend(frameon=False, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("motif position", fontsize=9, color=INK2)
    fig.suptitle("Example counterfactuals (greedy): the features each site needs changed (up to 3)", fontsize=11,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-queries", type=int, default=200, help="unbound test sites to explain")
    ap.add_argument("--dice-train-rows", type=int, default=20000, help="training rows given to DiCE (ranges/scales)")
    ap.add_argument("--methods", default="greedy,dice")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    df = ds.load_sites(shapes=True)
    cols = ds.shape_columns(df)
    X, y = df[cols].to_numpy(float), df["label"].to_numpy()
    split = ds.split_of(df["chrom"])
    tr, va, te = split == "train", split == "val", split == "test"
    val_auc, c, model = fit_classifier(X, y, tr, va)
    p_te = model.predict_proba(X[te])[:, 1]
    print(f"shape classifier: C = {c}, val ROC-AUC {val_auc:.3f}, test ROC-AUC {roc_auc_score(y[te], p_te):.3f}")

    lo, hi = np.percentile(X[tr], [1, 99], axis=0)
    cand = np.flatnonzero(te & (y == 0))
    cand = cand[model.predict_proba(X[cand])[:, 1] < TARGET]                 # correctly called unbound
    q_idx = np.sort(rng.choice(cand, min(args.n_queries, len(cand)), replace=False))
    print(f"{len(q_idx)} queries (unbound test sites called unbound, out of {len(cand)})")

    # plausibility reference: real training sites in standardized shape space
    scaler = model[0]
    ref = np.flatnonzero(tr)
    nn = NearestNeighbors(n_neighbors=10).fit(scaler.transform(X[ref]))
    seqs = df["sequence"].to_numpy()

    def plausibility(points, q):
        dist, ind = nn.kneighbors(scaler.transform(points))
        near = ref[ind]
        core = lambda s: s[ds.FLANK:ds.FLANK + ds.CORE]
        hamming = [sum(a != b for a, b in zip(core(seqs[i]), core(seqs[n[0]]))) for i, n in zip(q, near)]
        return dist[:, 0], y[near].mean(axis=1), np.array(hamming)

    args.out.mkdir(parents=True, exist_ok=True)
    d0, bound0, ham0 = plausibility(X[q_idx], q_idx)
    summary, freq_rows, examples = [], [], []
    parsed = [parse(c) for c in cols]
    for method in args.methods.split(","):
        t0 = time.time()
        if method == "greedy":
            cfs = [greedy_cf(model, X[i], lo, hi) for i in q_idx]
        else:
            train_df = df.loc[ref, cols + ["label"]].sample(min(args.dice_train_rows, len(ref)), random_state=args.seed)
            cfs = dice_cfs(model, train_df, df.loc[q_idx, cols], cols, lo, hi, args.seed)
        ok = np.array([cf is not None for cf in cfs])
        Q, CF = X[q_idx][ok], np.array([cf for cf in cfs if cf is not None])
        if len(CF) == 0:
            print(f"{method}: no counterfactuals found")
            continue
        changed = ~np.isclose(CF, Q, atol=1e-6, rtol=0)
        z_change = (CF - Q) / scaler.scale_
        p_cf = model.predict_proba(CF)[:, 1]
        d1, bound1, ham1 = plausibility(CF, q_idx[ok])
        summary.append({
            "method": method, "queries": len(q_idx), "found": int(ok.sum()), "valid_flip": float((p_cf >= TARGET).mean()),
            "median_features_changed": float(np.median(changed.sum(1))),
            "median_l1_change_sd": float(np.median(np.abs(z_change).sum(1))),
            "median_dist_nearest_real_query": float(np.median(d0[ok])),
            "median_dist_nearest_real_cf": float(np.median(d1)),
            "bound_share_10nn_query": float(bound0[ok].mean()), "bound_share_10nn_cf": float(bound1.mean()),
            "median_core_bases_to_nearest_real_query": float(np.median(ham0[ok])),
            "median_core_bases_to_nearest_real_cf": float(np.median(ham1)),
            "seconds": round(time.time() - t0, 1)})
        for j, (f, pos) in enumerate(parsed):
            freq_rows.append({"method": method, "feature": f, "position": pos,
                              "share_changed": float(changed[:, j].mean()),
                              "mean_change_sd_when_changed": float(z_change[changed[:, j], j].mean()) if changed[:, j].any() else 0.0})
        pd.DataFrame(np.column_stack([q_idx[ok], CF]), columns=["site_index"] + cols).to_csv(
            args.out / f"counterfactuals_{method}.csv", index=False)
        if method == "greedy":                                               # sites that need 1, 2 and 3+ changes
            n_ch = changed.sum(1)
            examples = [(Q[k], CF[k]) for k in [np.flatnonzero(n_ch == v)[0] if (n_ch == v).any() else None
                                                  for v in (1, 2, n_ch.max())] if k is not None]
        print(f"{method}: {ok.sum()}/{len(q_idx)} found in {time.time() - t0:.0f} s")

    summary, freq = pd.DataFrame(summary), pd.DataFrame(freq_rows)
    summary.to_csv(args.out / "counterfactual_summary.csv", index=False)
    freq.to_csv(args.out / "change_frequency.csv", index=False)
    plot_heatmap(freq, args.out / "change_frequency.png")
    if examples:
        plot_examples(examples, cols, args.out / "example_profiles.png")

    pd.set_option("display.width", 220)
    print("\n" + summary.round(3).T.to_string())
    for m in freq["method"].unique():
        top = freq[freq["method"] == m].sort_values("share_changed", ascending=False).head(8)
        print(f"\nMost changed ({m}):")
        print(top[["feature", "position", "share_changed", "mean_change_sd_when_changed"]].round(3).to_string(index=False))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
