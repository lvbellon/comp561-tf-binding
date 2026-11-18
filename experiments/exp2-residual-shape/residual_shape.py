"""Exp 2: does the DNA shape that the foundation model MISSES explain CTCF binding?

Uses the cache made by Experiment 1 (probe_data.npz + per-layer embeddings).

1. Pick the embedding layer that best predicts shape on the VALIDATION chromosome
   (never on test), unless --layer is given.
2. Probe: ridge regression, embedding at a position -> shape at that position
   (same probe as Exp 1).
3. Residual shape = true shape - shape predicted from the embedding
   (= the shape information the model does not have, at least not linearly).
   CROSS-FITTING: a training site's residual comes from a probe that never saw its
   chromosome (GroupKFold by chromosome). Otherwise training residuals would be
   too small (the probe memorized them) and differ in distribution from test residuals.
4. Binding classifiers (logistic regression, C tuned on validation, test on chr6, chr7):

   A   embeddings                         what the model knows
   B   embeddings + shape                 does shape add anything?
   C   embeddings + residual shape        does the shape the model MISSES add anything?
   C0  embeddings + shuffled residual     control: same number of extra features, no information
   D   residual shape only                does the missing part alone predict binding?
   E   shape only                         reference (as in the baseline)
   F   predicted shape only               the part of shape the model DOES have

   Embeddings = PCA of the flattened per-position embeddings (fit on training sites).
5. Paired bootstrap on the test set for ROC-AUC differences (B-A, C-A, C-C0, C0-A).

Interpretation (main test: C - C0, same number of features, only C informative):
                 C ~ C0 -> model already has the binding-relevant shape information
                 C > C0 -> shape carries binding information the model misses (main finding)

Outputs (experiments/exp2-residual-shape/results/<model_tag>/):
  layer_selection.csv, probe_r2_test.csv, classifiers.csv, deltas.csv, classifiers_roc_auc.png

Usage (from the repo root, after running Exp 1's prepare_probe_data.py and embed.py):
  python experiments/exp2-residual-shape/residual_shape.py --model-tag hyenadna-medium-160k-seqlen-hf
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import ctcf_dataset as ds  # noqa: E402  (split and constants shared with the baseline)
TEST_CHROMS, VAL_CHROMS = ds.TEST_CHROMS, ds.VAL_CHROMS
EXP1_CACHE = ds.cache_dir(HERE.parent / "exp1-probing")
ALPHAS = np.logspace(-1, 5, 7)
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]   # same grid as baseline/log_reg_baseline.py

BLUE, INK, INK2, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df"


# ---------- probes ----------
def as_rows(E, step):
    """(n, 15, D) -> base rows (n*15, D) or step rows (n*14, D, mean of the step's two bases)."""
    if step:
        E = (E[:, :-1] + E[:, 1:]) / 2
    return E.reshape(-1, E.shape[-1])


class ShapeProbe:
    """Ridge probes for base features (per base) and step features (per step)."""

    def fit(self, E, Yb, Ys):
        self.models = {}
        for step, Y in [(False, Yb), (True, Ys)]:
            X = as_rows(E, step)
            scaler = StandardScaler().fit(X)
            ridge = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(scaler.transform(X), Y.reshape(-1, Y.shape[-1]))
            self.models[step] = (scaler, ridge)
        return self

    def predict(self, E):
        out = []
        for step, n_pos in [(False, E.shape[1]), (True, E.shape[1] - 1)]:
            scaler, ridge = self.models[step]
            out.append(ridge.predict(scaler.transform(as_rows(E, step))).reshape(len(E), n_pos, -1))
        return out  # [base (n, 15, 7), step (n, 14, 6)]


def probe_r2(Yb, Ys, Pb, Ps):
    return np.concatenate([r2_score(Yb.reshape(-1, Yb.shape[-1]), Pb.reshape(-1, Pb.shape[-1]), multioutput="raw_values"),
                           r2_score(Ys.reshape(-1, Ys.shape[-1]), Ps.reshape(-1, Ps.shape[-1]), multioutput="raw_values")])


# ---------- classifiers ----------
def fit_logreg(X, y, tr, va):
    best = (-1, None, None)
    for c in C_GRID:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000)).fit(X[tr], y[tr])
        auc = roc_auc_score(y[va], model.predict_proba(X[va])[:, 1])
        if auc > best[0]:
            best = (auc, c, model)
    return best


def bootstrap(y, preds, n_boot, rng):
    """Returns {name: array of bootstrap ROC-AUCs}, same resampled indices for every model (paired)."""
    n = len(y)
    out = {k: [] for k in preds}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        for k, p in preds.items():
            out[k].append(roc_auc_score(y[i], p[i]))
    return {k: np.array(v) for k, v in out.items()}


def plot(res, path, model_tag, layer):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = res.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(res) + 1.4))
    y = np.arange(len(res))
    ax.errorbar(res["roc_auc"], y, xerr=[res["roc_auc"] - res["roc_auc_lo"], res["roc_auc_hi"] - res["roc_auc"]],
                fmt="o", color=BLUE, ms=8, elinewidth=2, capsize=0)
    a_auc = res.loc[res["model"].str.startswith("A "), "roc_auc"]
    if len(a_auc):  # reference line through model A
        ax.axvline(a_auc.iloc[0], color=INK2, lw=1, ls="--")
    for yi, (auc, lo, hi) in enumerate(zip(res["roc_auc"], res["roc_auc_lo"], res["roc_auc_hi"])):
        ax.text(hi + 0.005, yi, f"{auc:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, res["model"], fontsize=9, color=INK)
    ax.set_xlabel("ROC-AUC on held-out chromosomes (95% bootstrap CI)", color=INK2, fontsize=9)
    fig.suptitle("Does the shape the model misses explain CTCF binding?", fontsize=11, color=INK,
                 x=0.02, ha="left")
    ax.set_title(f"{model_tag}, layer {layer}; dashed line = model A", fontsize=8.5, color=INK2, loc="left")
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    lo = max(0.0, res["roc_auc_lo"].min() - 0.03)
    ax.set_xlim(lo, min(1.0, res["roc_auc_hi"].max() + 0.05))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-tag", default="hyenadna-medium-160k-seqlen-hf")
    ap.add_argument("--data", type=Path, default=EXP1_CACHE / "probe_data.npz")
    ap.add_argument("--layer", type=int, default=None, help="default: best layer on the validation chromosomes")
    ap.add_argument("--pca", type=int, default=256, help="PCA components for the embedding features")
    ap.add_argument("--folds", type=int, default=5, help="chromosome folds for cross-fitting residuals")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    emb_dir = EXP1_CACHE / args.model_tag
    info = json.loads((emb_dir / "info.json").read_text())
    d = np.load(args.data)
    n = info["n_sites"]
    chrom, y = d["chrom"][:n], d["label"][:n].astype(int)
    Yb, Ys = d["base"][:n], d["step"][:n]
    names = list(d["base_names"]) + list(d["step_names"])

    te = np.isin(chrom, list(TEST_CHROMS))
    va = np.isin(chrom, list(VAL_CHROMS))
    tr = ~te & ~va
    print(f"sites: {tr.sum()} train, {va.sum()} val, {te.sum()} test; positives in test: {y[te].mean():.1%}")

    def load_layer(l):
        return np.load(emb_dir / f"layer_{l:02d}.npy", mmap_mode="r")[:n].astype(np.float32)

    # 1. layer selection on the validation chromosomes
    sel = []
    for l in range(info["n_layers"]):
        E = load_layer(l)
        P = ShapeProbe().fit(E[tr], Yb[tr], Ys[tr]).predict(E[va])
        sel.append({"layer": l, "mean_val_r2": probe_r2(Yb[va], Ys[va], *P).mean()})
    sel = pd.DataFrame(sel)
    layer = args.layer if args.layer is not None else int(sel.loc[sel["mean_val_r2"].idxmax(), "layer"])
    print(sel.round(3).to_string(index=False))
    print(f"-> using layer {layer}")
    E = load_layer(layer)

    # 2-3. predicted and residual shape, cross-fitted on training chromosomes
    Pb, Ps = np.zeros_like(Yb), np.zeros_like(Ys)
    tr_idx = np.flatnonzero(tr)
    n_groups = len(np.unique(chrom[tr]))
    for f_tr, f_out in GroupKFold(n_splits=min(args.folds, n_groups)).split(tr_idx, groups=chrom[tr]):
        a, b = tr_idx[f_tr], tr_idx[f_out]
        Pb[b], Ps[b] = ShapeProbe().fit(E[a], Yb[a], Ys[a]).predict(E[b])
    rest = ~tr
    Pb[rest], Ps[rest] = ShapeProbe().fit(E[tr], Yb[tr], Ys[tr]).predict(E[rest])

    r2_test = pd.DataFrame({"feature": names, "r2_test": probe_r2(Yb[te], Ys[te], Pb[te], Ps[te])})
    print("\nShape explained by the embeddings on test (R^2):")
    print(r2_test.round(3).to_string(index=False))

    flat = lambda B, S: np.concatenate([B.reshape(len(B), -1), S.reshape(len(S), -1)], axis=1)
    shape, pred = flat(Yb, Ys), flat(Pb, Ps)
    resid = shape - pred

    # Embedding features: PCA of per-position embeddings, fit on training sites
    Eflat = E.reshape(n, -1)
    k = min(args.pca, tr.sum() - 1, Eflat.shape[1])
    pca = make_pipeline(StandardScaler(), PCA(n_components=k, random_state=args.seed)).fit(Eflat[tr])
    emb = pca.transform(Eflat)

    # Control: shuffle residual rows within each split (keeps the distribution, breaks the link to the site)
    shuffled = resid.copy()
    for m in (tr, va, te):
        idx = np.flatnonzero(m)
        shuffled[idx] = resid[rng.permutation(idx)]

    feature_sets = {
        "A  embeddings": emb,
        "B  embeddings + shape": np.hstack([emb, shape]),
        "C  embeddings + residual shape": np.hstack([emb, resid]),
        "C0 embeddings + shuffled residual (control)": np.hstack([emb, shuffled]),
        "D  residual shape only": resid,
        "E  shape only": shape,
        "F  predicted shape only": pred,
    }

    # 4. classifiers
    rows, test_preds = [], {}
    for name, X in feature_sets.items():
        val_auc, c, model = fit_logreg(X, y, tr, va)
        p = model.predict_proba(X[te])[:, 1]
        test_preds[name] = p
        rows.append({"model": name, "C": c, "val_roc_auc": val_auc,
                     "roc_auc": roc_auc_score(y[te], p), "pr_auc": average_precision_score(y[te], p)})
        print(f"done: {name}")
    boots = bootstrap(y[te], test_preds, args.n_boot, rng)
    res = pd.DataFrame(rows)
    res["roc_auc_lo"] = [np.percentile(boots[m], 2.5) for m in res["model"]]
    res["roc_auc_hi"] = [np.percentile(boots[m], 97.5) for m in res["model"]]

    # 5. paired differences. C - C0 is the fairest test: both add the same number of
    # features, only C's carry real information (adding uninformative features can cost
    # a little through overfitting, which makes C - A understate a real effect).
    deltas = []
    A, B, C, C0 = (k for k in feature_sets if k.split()[0] in ("A", "B", "C", "C0"))
    for x, ref in [(B, A), (C, A), (C, C0), (C0, A)]:
        diff = boots[x] - boots[ref]
        deltas.append({"comparison": f"{x.split()[0]} - {ref.split()[0]}",
                       "delta_roc_auc": roc_auc_score(y[te], test_preds[x]) - roc_auc_score(y[te], test_preds[ref]),
                       "ci_lo": np.percentile(diff, 2.5), "ci_hi": np.percentile(diff, 97.5),
                       "p_one_sided": float(np.mean(diff <= 0))})
    deltas = pd.DataFrame(deltas)

    out = HERE / "results" / args.model_tag
    out.mkdir(parents=True, exist_ok=True)
    sel.to_csv(out / "layer_selection.csv", index=False)
    r2_test.to_csv(out / "probe_r2_test.csv", index=False)
    res.to_csv(out / "classifiers.csv", index=False)
    deltas.to_csv(out / "deltas.csv", index=False)
    plot(res, out / "classifiers_roc_auc.png", args.model_tag, layer)

    pd.set_option("display.width", 200)
    print(f"\nTest set ({', '.join(sorted(TEST_CHROMS))}), layer {layer}:")
    print(res[["model", "C", "roc_auc", "roc_auc_lo", "roc_auc_hi", "pr_auc"]].round(3).to_string(index=False))
    print("\nPaired bootstrap, difference in ROC-AUC vs A (p = share of bootstrap samples with no gain):")
    print(deltas.round(4).to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
