# Experiment 2: Residual shape (does the shape the model misses explain binding?)

**Priority:** must have. **Branch:** `exp/2-residual-shape`. **Depends on:** Experiment 1 (needs the trained probes).

## Question
Does DNA shape add information for TF binding that the foundation model does not already have?

## Method
1. Use the probes from Experiment 1 to predict shape from embeddings.
2. **Residual shape** = true shape − predicted shape (the shape information the model does not have). Compute probes on training chromosomes only, to avoid leakage.
3. Compare, with the same chromosome split as the baseline:

| Model | Features |
|---|---|
| A | Embeddings only |
| B | Embeddings + full shape |
| C | Embeddings + residual shape |
| D | Residual shape only |

## Why this matters (baseline result on `main`)

| Logistic regression (test chr6, chr7) | ROC-AUC |
|---|---|
| Sequence | 0.940 |
| Shape | 0.939 |
| Sequence + shape | 0.944 |

Shape alone is as good as sequence alone, but adds only +0.004 on top of it: for a linear model, most of the shape information is already in the sequence. This experiment asks the same question for a foundation model, and isolates the part of shape it does **not** have.

## Interpretation

| Result | Meaning |
|---|---|
| C ≈ A | The model already captures the shape information that matters for binding |
| C > A | Shape has binding information the model misses (main finding) |
| D > chance | The missing part of shape alone predicts binding |

## How to run

Run Experiment 1's `prepare_probe_data.py` and `embed.py` first (this script reuses their cache), then:

```bash
python experiments/exp2-residual-shape/residual_shape.py --model-tag hyenadna-medium-160k-seqlen-hf
```

Options: `--layer` (default: best layer on the validation chromosomes), `--pca 256`, `--folds 5`, `--n-boot 1000`.

## Models (final version)

| Model | Features | Answers |
|---|---|---|
| A | Embeddings (PCA of per-position embeddings) | What the model knows |
| B | A + shape | Does shape add anything? |
| C | A + residual shape | Does the shape the model **misses** add anything? |
| C0 | A + shuffled residual (control) | Same number of extra features, no information |
| D | Residual shape only | Does the missing part alone predict binding? |
| E | Shape only | Reference (as in the baseline) |
| F | Predicted shape only | The part of shape the model does have |

**Main test: C − C0** (paired bootstrap on the test set). Both add the same number of features, but only C's carry information. Adding uninformative features can cost a little through overfitting, so C − A alone can understate a real effect (this showed up in the synthetic test below).

## Design decisions

- **Cross-fitting:** a training site's residual comes from a probe that never saw its chromosome (GroupKFold by chromosome). Without this, training residuals would be too small (the probe memorized them), and their distribution would differ from test residuals.
- **Layer choice** uses the validation chromosomes (chr8, chr9, chrX), never the test chromosomes (chr6, chr7).
- "Residual" means the part of shape a **linear** probe cannot read from the embeddings. A non-linear probe might read more; mention this as a limitation.

## Outputs (`results/<model>/`)

`layer_selection.csv`, `probe_r2_test.csv`, `classifiers.csv`, `deltas.csv`, `classifiers_roc_auc.png` (forest plot of ROC-AUC with 95% CIs).

## Validated on synthetic data (HyenaDNA-tiny)

Binding depended on a sequence feature the model can see, plus, in scenario 1 only, a hidden shape signal that cannot be derived from sequence.

| Scenario | C − C0 (95% CI) | D (residual only) | Correct? |
|---|---|---|---|
| 1: shape carries hidden binding information | **+0.25** [0.15, 0.34] | 0.79 | ✅ detected |
| 2: shape fully derivable from sequence | −0.02 [−0.07, 0.04] | 0.46 (chance) | ✅ no false positive |

## Status
Code written and tested on synthetic data. Data on `main` is ready (motif orientation). Next: run Experiment 1's `prepare_probe_data.py` and `embed.py`, then this script.
