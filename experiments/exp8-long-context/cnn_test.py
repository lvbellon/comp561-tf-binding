"""Experiment 8, step 4: score the Colab CNN predictions on test (once), with paired bootstrap CIs.

Inputs (from exp8_long_context_colab.ipynb, put in experiments/exp8-long-context/results/):
  exp8_cnn_predictions_val.csv, exp8_cnn_predictions_test.csv
Outputs: results/cnn_models.csv, results/cnn_deltas.csv  ((flank F) - (flank 7), test ROC-AUC)

Usage (from the repo root):
  python experiments/exp8-long-context/cnn_test.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

RESULTS = Path(__file__).resolve().parent / "results"
N_BOOT = 1000


def main():
    rng = np.random.default_rng(0)
    val = pd.read_csv(RESULTS / "exp8_cnn_predictions_val.csv")
    test = pd.read_csv(RESULTS / "exp8_cnn_predictions_test.csv")
    assert len(val) == 19400 and len(test) == 17368
    cols = [c for c in test.columns if c.startswith("cnn:flank")]
    yv, yt = val["label"].to_numpy(), test["label"].to_numpy()
    rows = []
    for c in cols:
        rows.append({"model": c, "window_bp": 15 + 2 * int(c.split("flank")[1]),
                     "val_roc_auc": roc_auc_score(yv, val[c]), "val_accuracy": accuracy_score(yv, val[c] >= 0.5),
                     "test_roc_auc": roc_auc_score(yt, test[c]), "test_pr_auc": average_precision_score(yt, test[c]),
                     "test_accuracy": accuracy_score(yt, test[c] >= 0.5)})
    models = pd.DataFrame(rows)
    models.to_csv(RESULTS / "cnn_models.csv", index=False)

    base = test["cnn:flank7"].to_numpy()
    idx = [rng.integers(0, len(yt), len(yt)) for _ in range(N_BOOT)]
    deltas = []
    for c in cols[1:]:
        p = test[c].to_numpy()
        boot = [roc_auc_score(yt[i], p[i]) - roc_auc_score(yt[i], base[i]) for i in idx]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        da = accuracy_score(yt, p >= 0.5) - accuracy_score(yt, base >= 0.5)
        deltas.append({"model": c, "minus": "cnn:flank7", "delta_roc_auc": roc_auc_score(yt, p) - roc_auc_score(yt, base),
                       "ci_lo": lo, "ci_hi": hi, "delta_accuracy": da})
    deltas = pd.DataFrame(deltas)
    deltas.to_csv(RESULTS / "cnn_deltas.csv", index=False)
    pd.set_option("display.width", 220)
    print(models.round(4).to_string(index=False))
    print("\n", deltas.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
