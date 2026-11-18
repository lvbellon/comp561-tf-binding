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
python experiments/exp2-residual-shape/nonlinear_check.py --model-tag hyenadna-medium-160k-seqlen-hf --layer 2   # robustness check
python experiments/exp2-residual-shape/diagnostics.py --model-tag hyenadna-medium-160k-seqlen-hf --layer 2       # follow-up checks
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
- "Residual" means the part of shape a **linear** probe cannot read from the embeddings. Exp 1's MLP probe reads more (R² 0.97–0.99), so part of this residual is still decodable from the embeddings by a non-linear model; see the results below.

## Outputs (`results/<model>/`)

`layer_selection.csv`, `probe_r2_test.csv`, `classifiers.csv`, `deltas.csv`, `classifiers_roc_auc.png` (forest plot of ROC-AUC with 95% CIs);
from `nonlinear_check.py`: `nonlinear_classifiers.csv`, `nonlinear_deltas.csv`;
from `diagnostics.py`: `diagnostics_models.csv`, `diagnostics_deltas.csv`, `diagnostics_by_class.csv`.

## Validated on synthetic data (HyenaDNA-tiny)

Binding depended on a sequence feature the model can see, plus, in scenario 1 only, a hidden shape signal that cannot be derived from sequence.

| Scenario | C − C0 (95% CI) | D (residual only) | Correct? |
|---|---|---|---|
| 1: shape carries hidden binding information | **+0.25** [0.15, 0.34] | 0.79 | ✅ detected |
| 2: shape fully derivable from sequence | −0.02 [−0.07, 0.04] | 0.46 (chance) | ✅ no false positive |

## Results (HyenaDNA-medium, layer 2, 5,000 sites per class)

Files: `results/hyenadna-medium-160k-seqlen-hf-n5000/`. Layer 2 was picked on the validation chromosomes
(mean probe R² 0.91). Test: chr6 + chr7, 1,026 sites (49% bound), 95% bootstrap CIs.

![ROC-AUC per model](results/hyenadna-medium-160k-seqlen-hf-n5000/classifiers_roc_auc.png)

**Main analysis (logistic regression)**

| Model | Features | ROC-AUC [95% CI] |
|---|---|---|
| A | Embeddings | 0.924 [0.907, 0.938] |
| B | Embeddings + shape | 0.925 [0.909, 0.939] |
| C | Embeddings + residual shape | 0.921 [0.905, 0.936] |
| C0 | Embeddings + shuffled residual (control) | 0.920 [0.903, 0.935] |
| D | Residual shape only | 0.758 [0.729, 0.786] |
| E | Shape only | 0.918 [0.901, 0.935] |
| F | Predicted shape only | 0.920 [0.903, 0.936] |

| Paired difference | ΔROC-AUC [95% CI] | one-sided p |
|---|---|---|
| B − A (does shape add anything?) | +0.001 [−0.002, +0.004] | 0.20 |
| **C − C0 (does the missed shape add anything?)** | **+0.001 [−0.005, +0.008]** | **0.35** |

**Robustness: non-linear classifiers** (`nonlinear_check.py`, same features and split)

| Classifier | A embeddings | B + shape | B − A [95% CI] | C − C0 [95% CI] |
|---|---|---|---|---|
| Logistic regression (main) | **0.924** | **0.925** | +0.001 [−0.002, +0.004] | +0.001 [−0.005, +0.008] |
| MLP | 0.919 | 0.923 | +0.004 [−0.005, +0.013] | +0.005 [−0.006, +0.016] |
| Gradient boosting | 0.906 | 0.919 | +0.013 [+0.005, +0.022] | +0.007 [+0.000, +0.013] |

**Findings**
1. **Shape adds nothing on top of HyenaDNA embeddings** with logistic regression or an MLP: all differences ≈ 0, CIs include 0.
2. **The binding information in shape is the part HyenaDNA already has:** predicted shape alone (F, 0.920) is as good as real shape (E, 0.918).
3. **Gradient boosting is the exception, and the weakest model on embeddings** (0.906 vs 0.924): trees use 256 PCA dimensions poorly, and shape features are easier for them, so its gain mostly recovers what it lost. The best model with shape (0.925) is no better than the best without (0.924).
4. **Residual shape alone (D) predicts binding above chance (0.758)** but adds nothing next to the embeddings. Checked with `diagnostics.py` (below): the residual is mostly sequence information the *linear* probe could not extract (57% of it is explained by one-hot sequence), so it is redundant with sequence and embeddings.

**Follow-up checks** (`diagnostics.py`, same sites and split)

| Model, trained on the same 7,813 sites | ROC-AUC [95% CI] |
|---|---|
| A HyenaDNA embeddings | 0.924 [0.907, 0.938] |
| S one-hot sequence, 15 bp core | 0.920 [0.903, 0.936] |
| P PWM score | 0.901 [0.882, 0.919] |
| D residual shape only | 0.758 [0.729, 0.786] |
| M residual *magnitude* only (13 mean \|residual\| values) | 0.618 [0.585, 0.651] |
| S+R sequence + residual shape | 0.919 [0.903, 0.935] |

| Paired difference | ΔROC-AUC [95% CI] |
|---|---|
| A − S: embeddings vs plain sequence on the same sites | +0.004 [−0.003, +0.010] |
| S+R − S: does the residual add to plain sequence? | −0.001 [−0.007, +0.006] |
| D − M: specific residual values vs probe error size | +0.140 [+0.099, +0.184] |

- On the same sites, **HyenaDNA embeddings are no better than one-hot sequence** (the gap to the baseline's 0.940 comes from its 17× larger training set).
- Why D works: not because the probe errs more on bound sites (probe R² bound 0.854 vs unbound 0.878; mean |residual| 0.033 vs 0.035; magnitude alone only 0.618). The residual is still **a function of sequence**: a linear model on one-hot core ± 7 bp explains 57% of it on test, and D's score correlates with the PWM score (Spearman 0.45). It carries some motif signal, so it predicts binding alone, but adds nothing to sequence (S+R − S ≈ 0) or to the embeddings (C − C0 ≈ 0).

**Conclusion:** for CTCF, DNA shape is redundant with what HyenaDNA learns from sequence. This matches the baseline,
where shape adds only +0.004 ROC-AUC on top of one-hot sequence.

**Limitations:** small test set (1,026 sites, CIs about ±0.015 for single models; paired differences are tighter);
training on 7,813 sites (shape only scores 0.918 here vs 0.939 in the baseline trained on 136,326 sites);
residual defined by a linear probe; one model, one TF.

## Status
Done on 5,000 sites per class (the results above are the ones for the report). A 20,000-per-class run was embedded but
stopped for lack of memory before this step; it would mainly tighten the CIs and settle the gradient-boosting difference.
