"""Exp 2, robustness check: does shape add anything to the embeddings for a NON-LINEAR classifier?

residual_shape.py uses logistic regression. A "no gain from shape" result could, in
principle, come from logistic regression not being able to combine shape with the
embeddings. This script re-runs the key models with two non-linear classifiers:

  hgb : HistGradientBoostingClassifier (trees; learning rate and leaves tuned on validation)
  mlp : MLPClassifier (one hidden layer, early stopping)

Same layer, same PCA embedding features, same cross-fitted residuals and same split as
residual_shape.py (its functions are reused). Models: A embeddings, B + shape,
C + residual shape, C0 + shuffled residual (control), E shape only.
Paired bootstrap on test for B - A and C - C0.

If B ~ A and C ~ C0 here too, "shape adds nothing" does not depend on the classifier.

Outputs (experiments/exp2-residual-shape/results/<model_tag>/):
  nonlinear_classifiers.csv, nonlinear_deltas.csv

Usage (from the repo root, after Exp 1's embed.py):
  python experiments/exp2-residual-shape/nonlinear_check.py --model-tag hyenadna-medium-160k-seqlen-hf --layer 2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import residual_shape as rs  # noqa: E402  (same probe, residuals, split and bootstrap)


def build_features(args, rng):
    """Same steps 2-3 as residual_shape.py for one layer -> (feature sets, y, masks)."""
    emb_dir = rs.EXP1_CACHE / args.model_tag
    info = json.loads((emb_dir / "info.json").read_text())
    d = np.load(args.data)
    n = info["n_sites"]
    chrom, y = d["chrom"][:n], d["label"][:n].astype(int)
    Yb, Ys = d["base"][:n], d["step"][:n]
    te, va = np.isin(chrom, list(rs.TEST_CHROMS)), np.isin(chrom, list(rs.VAL_CHROMS))
    tr = ~te & ~va
    E = np.load(emb_dir / f"layer_{args.layer:02d}.npy", mmap_mode="r")[:n].astype(np.float32)

    Pb, Ps = np.zeros_like(Yb), np.zeros_like(Ys)
    tr_idx = np.flatnonzero(tr)
    n_groups = len(np.unique(chrom[tr]))
    for f_tr, f_out in GroupKFold(n_splits=min(args.folds, n_groups)).split(tr_idx, groups=chrom[tr]):
        a, b = tr_idx[f_tr], tr_idx[f_out]
        Pb[b], Ps[b] = rs.ShapeProbe().fit(E[a], Yb[a], Ys[a]).predict(E[b])
    Pb[~tr], Ps[~tr] = rs.ShapeProbe().fit(E[tr], Yb[tr], Ys[tr]).predict(E[~tr])

    flat = lambda B, S: np.concatenate([B.reshape(len(B), -1), S.reshape(len(S), -1)], axis=1)
    shape = flat(Yb, Ys)
    resid = shape - flat(Pb, Ps)
    Eflat = E.reshape(n, -1)
    k = min(args.pca, tr.sum() - 1, Eflat.shape[1])
    emb = make_pipeline(StandardScaler(), PCA(n_components=k, random_state=args.seed)).fit(Eflat[tr]).transform(Eflat)
    shuffled = resid.copy()
    for m in (tr, va, te):
        idx = np.flatnonzero(m)
        shuffled[idx] = resid[rng.permutation(idx)]
    sets = {
        "A  embeddings": emb,
        "B  embeddings + shape": np.hstack([emb, shape]),
        "C  embeddings + residual shape": np.hstack([emb, resid]),
        "C0 embeddings + shuffled residual (control)": np.hstack([emb, shuffled]),
        "E  shape only": shape,
    }
    print(f"layer {args.layer}: {tr.sum()} train, {va.sum()} val, {te.sum()} test sites")
    return sets, y, tr, va, te


def fit_hgb(X, y, tr, va, seed):
    best = (-1, None, None)
    for lr in (0.05, 0.1):
        for leaves in (15, 31):
            m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, max_iter=500,
                                               early_stopping=True, validation_fraction=0.1,
                                               n_iter_no_change=20, random_state=seed).fit(X[tr], y[tr])
            auc = roc_auc_score(y[va], m.predict_proba(X[va])[:, 1])
            if auc > best[0]:
                best = (auc, f"lr={lr}, leaves={leaves}", m)
    return best


def fit_mlp(X, y, tr, va, seed):
    best = (-1, None, None)
    for alpha in (1e-4, 1e-2):
        m = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256,), alpha=alpha, early_stopping=True,
                                                          n_iter_no_change=5, max_iter=200, random_state=seed))
        m.fit(X[tr], y[tr])
        auc = roc_auc_score(y[va], m.predict_proba(X[va])[:, 1])
        if auc > best[0]:
            best = (auc, f"alpha={alpha}", m)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-tag", default="hyenadna-medium-160k-seqlen-hf")
    ap.add_argument("--data", type=Path, default=rs.EXP1_CACHE / "probe_data.npz")
    ap.add_argument("--layer", type=int, default=2, help="use the layer residual_shape.py picked (default 2)")
    ap.add_argument("--pca", type=int, default=256)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--classifiers", default="hgb,mlp")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="default: results/<model_tag>/")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    sets, y, tr, va, te = build_features(args, rng)
    fitters = {"hgb": fit_hgb, "mlp": fit_mlp}
    rows, deltas = [], []
    for clf in args.classifiers.split(","):
        preds = {}
        for name, X in sets.items():
            val_auc, params, model = fitters[clf](X, y, tr, va, args.seed)
            p = model.predict_proba(X[te])[:, 1]
            preds[name] = p
            rows.append({"classifier": clf, "model": name, "params": params, "val_roc_auc": val_auc,
                         "roc_auc": roc_auc_score(y[te], p), "pr_auc": average_precision_score(y[te], p)})
            print(f"done: {clf} {name}")
        boots = rs.bootstrap(y[te], preds, args.n_boot, rng)
        for r in rows:
            if r["classifier"] == clf:
                r["roc_auc_lo"], r["roc_auc_hi"] = np.percentile(boots[r["model"]], [2.5, 97.5])
        A, B, C, C0 = (k for k in sets if k.split()[0] in ("A", "B", "C", "C0"))
        for x, ref in [(B, A), (C, C0)]:
            diff = boots[x] - boots[ref]
            deltas.append({"classifier": clf, "comparison": f"{x.split()[0]} - {ref.split()[0]}",
                           "delta_roc_auc": roc_auc_score(y[te], preds[x]) - roc_auc_score(y[te], preds[ref]),
                           "ci_lo": np.percentile(diff, 2.5), "ci_hi": np.percentile(diff, 97.5),
                           "p_one_sided": float(np.mean(diff <= 0))})

    res, deltas = pd.DataFrame(rows), pd.DataFrame(deltas)
    out = args.out or HERE / "results" / args.model_tag
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "nonlinear_classifiers.csv", index=False)
    deltas.to_csv(out / "nonlinear_deltas.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + res[["classifier", "model", "params", "roc_auc", "roc_auc_lo", "roc_auc_hi", "pr_auc"]].round(3).to_string(index=False))
    print("\nPaired bootstrap differences in ROC-AUC:")
    print(deltas.round(4).to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
