"""Is the baseline 'tuned'? Effect of standardization and regularization strength C.

Logistic regression on the same sites, features and chromosome split as
baseline/log_reg_baseline.py (via ctcf_dataset.py), trained three ways:

  1. raw values, default C=1     : plain sklearn LogisticRegression(), no scaling
  2. standardized, C=1           : StandardScaler + default C
  3. standardized, C tuned       : what baseline/log_reg_baseline.py does
                                   (C picked on the validation chromosomes)

Result (Nov 19, 2026, test chr6 + chr7): all three give the same test numbers
(e.g. sequence + shape: ROC-AUC 0.944, accuracy 0.870-0.871). So the baseline is
not tuned: standardization and C do not matter here.

Usage (from the repo root):  python checks/baseline_ablation.py
"""
import sys
import warnings
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baseline"))
import ctcf_dataset as ds  # noqa: E402
from log_reg_baseline import C_GRID, build_features  # noqa: E402

SETUPS = [("raw, C=1", False, [1.0]),
          ("standardized, C=1", True, [1.0]),
          ("standardized, C tuned", True, C_GRID)]


def main():
    warnings.filterwarnings("ignore")
    df = ds.load_sites(shapes=True)
    feats, _ = build_features(df, ds.shape_columns(df), ds.load_pwm())
    y = df["label"].to_numpy()
    split = ds.split_of(df["chrom"])
    tr, va, te = split == "train", split == "val", split == "test"

    rows = []
    for name, X in feats.items():
        for setup, scale, c_values in SETUPS:
            best = None
            for c in c_values:
                lr = LogisticRegression(C=c, max_iter=3000)
                model = make_pipeline(StandardScaler(), lr) if scale else lr
                model.fit(X[tr], y[tr])
                val_auc = roc_auc_score(y[va], model.predict_proba(X[va])[:, 1])
                if best is None or val_auc > best[0]:
                    best = (val_auc, c, model)
            p = best[2].predict_proba(X[te])[:, 1]
            rows.append({"features": name, "setup": setup, "C": best[1],
                         "test_roc_auc": roc_auc_score(y[te], p),
                         "test_accuracy": accuracy_score(y[te], p >= 0.5)})
        print(f"done: {name}", flush=True)

    print("\nTest set (held-out chromosomes: " + ", ".join(sorted(ds.TEST_CHROMS)) + ")")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
