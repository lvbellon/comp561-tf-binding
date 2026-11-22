# Experiment 8: Does sequence context beyond 29 bp explain CTCF binding?

**Branch:** `exp/8-long-context`

## Question
Every tuned model (MLP, CNN, transformer, gradient boosting) stops at about 0.89–0.90 accuracy on the
15–29 bp window, and shape adds almost nothing to sequence. Related work (DeepSEA, DanQ, Leopard) uses
windows of hundreds of bp. Does the sequence **around** the site (up to 500 bp on each side) explain the
remaining errors, and how does its gain compare with the gain from shape?

## Method
- Same sites and split as everything else (`ctcf_dataset.py`; test chr6 + chr7).
- `make_long_windows.py`: core ± 500 bp for every site from hg19, in motif orientation (N and positions
  past a chromosome end coded as missing). Checked: the central 29 bp equal the pipeline's `sequence`
  column for every site (0 mismatches). Output in `colab/exp8/` (git-ignored, 47 MB).
- **Logistic regression** (`long_context_lr.py`, CPU): one-hot 29 bp sequence + k-mer frequencies (counts
  of every 1- to 4-letter word, left and right context kept separate) of the context between 8 and F bp
  from the core, for F = 25, 50, 100, 250, 500. k-mer frequencies capture composition (GC, CpG, repeats)
  but not position. Features standardized; C picked on validation from 0.01–1.
- **CNN** (`exp8_long_context_colab.ipynb`, Colab GPU): two branches.
  - Core branch: the best seq29 CNN from Experiment 7 (3 conv layers, 256 channels, kernel 3) on the
    central 29 bp.
  - Context branch (F > 7): conv (64 channels, kernel 15) → max-pool 4 → conv (64, kernel 7) → global max
    + mean pooling over the whole core ± F window.
  - With F = 7 the model is exactly the Experiment 7 seq29 CNN, so every gain is from the context.
  - AdamW (lr 3e-4, weight decay 1e-4), batch 512, early stopping on validation ROC-AUC (patience 5, at
    most 40 epochs); 3 seeds per F, seed-averaged predictions. Test scored once (`cnn_test.py`).
- Differences: paired bootstrap 95% CI (1,000 resamples of the test sites). A CI that excludes 0 = a real
  difference.

## How to run
```bash
python experiments/exp8-long-context/make_long_windows.py     # windows -> colab/exp8/exp8_windows.npz
python experiments/exp8-long-context/long_context_lr.py       # ~10 min
# CNN: upload colab/exp8/exp8_windows.npz to MyDrive/exp8, run the notebook on a T4 GPU (~1 h),
# put its 3 CSVs in results/, then:
python experiments/exp8-long-context/cnn_test.py
```

## Results
Files: `results/` (`lr_models.csv`, `lr_deltas.csv`; `cnn_models.csv`, `cnn_deltas.csv`,
`exp8_cnn_summary.csv`; `exp8_cnn_predictions_val.csv` / `_test.csv` = per-site probabilities).

**Logistic regression (test chr6 + chr7)**

| Model | Features | Test ROC-AUC | Test accuracy |
|---|---|---|---|
| 29 bp sequence | 116 | 0.9429 | 0.8689 |
| 29 bp sequence + shape (core) | 305 | 0.9453 | 0.8711 |
| Context 25 only | 680 | 0.648 | 0.607 |
| Context 100 only | 680 | 0.658 | 0.612 |
| Context 500 only | 680 | 0.671 | 0.626 |
| 29 bp sequence + context 25 | 796 | 0.9439 | 0.8693 |
| 29 bp sequence + context 50 | 796 | 0.9445 | 0.8700 |
| 29 bp sequence + context 100 | 796 | 0.9453 | 0.8711 |
| 29 bp sequence + context 250 | 796 | 0.9459 | 0.8738 |
| 29 bp sequence + context 500 | 796 | 0.9456 | 0.8736 |

| Added to 29 bp sequence | Δ test ROC-AUC [95% CI] |
|---|---|
| Shape (core) | +0.0024 [+0.0017, +0.0031] |
| Context 25 | +0.0010 [+0.0002, +0.0018] |
| Context 50 | +0.0016 [+0.0008, +0.0025] |
| Context 100 | +0.0024 [+0.0016, +0.0034] |
| Context 250 | +0.0031 [+0.0021, +0.0040] |
| Context 500 | +0.0027 [+0.0018, +0.0036] |

**CNN (3-seed average)**

| Flank F | Window | Val accuracy (per seed) | Val ROC-AUC | Test ROC-AUC | Test PR-AUC | Test accuracy |
|---|---|---|---|---|---|---|
| 7 (no context) | 29 bp | 0.8924 (0.888, 0.886, 0.890) | 0.9656 | 0.9683 | 0.9668 | 0.9006 |
| 25 | 65 bp | 0.8848 (0.884, 0.884, 0.866) | 0.9628 | 0.9672 | 0.9660 | 0.8898 |
| 50 | 115 bp | 0.8907 (0.890, 0.869, 0.888) | 0.9649 | 0.9683 | 0.9668 | 0.8962 |
| 100 | 215 bp | 0.8917 (0.889, 0.886, 0.864) | 0.9653 | 0.9681 | 0.9666 | 0.8968 |
| 250 | 515 bp | **0.8960** (0.882, 0.892, 0.891) | **0.9663** | **0.9691** | **0.9675** | **0.9027** |
| 500 | 1,015 bp | 0.8875 (0.882, 0.888, 0.861) | 0.9613 | 0.9646 | 0.9621 | 0.8961 |

| CNN, flank F − flank 7 | Δ test ROC-AUC [95% CI] | Δ test accuracy |
|---|---|---|
| 25 | −0.0011 [−0.0023, −0.0000] | −0.011 |
| 50 | −0.0001 [−0.0012, +0.0010] | −0.004 |
| 100 | −0.0002 [−0.0015, +0.0011] | −0.004 |
| 250 | +0.0008 [−0.0001, +0.0018] | +0.002 |
| 500 | −0.0037 [−0.0049, −0.0026] | −0.005 |

## Conclusions
1. **Context alone is weak but real:** k-mer composition of the surroundings, with no motif, gives test
   ROC-AUC 0.65–0.67. Bound sites sit in slightly different DNA than look-alike unbound sites.
2. **Plain context composition helps a linear model as much as shape:** 100 bp of k-mer counts add the
   same as core shape (+0.0024), 250 bp more (+0.0031); no further gain at 500 bp.
3. **The CNN gets nothing reliable from context:** no flank size beats the 29 bp model (best: 250 bp,
   +0.0008, CI includes 0; 500 bp is worse). The context branch makes training less stable (single seeds
   drop to 0.86–0.87 validation accuracy). The 29 bp CNN is already at the ceiling (test ROC-AUC 0.968).
4. **The ~0.90 accuracy ceiling is not a window-size problem** for these models: the remaining errors are
   not explained by sequence within 500 bp, nor by shape.
5. The CNN with 250 bp context has the highest validation accuracy of all our models (0.8960; Nathan's
   transformer 0.8952, Experiment 7 MLP 0.8954), but the difference is within seed noise and uses no
   shape.
