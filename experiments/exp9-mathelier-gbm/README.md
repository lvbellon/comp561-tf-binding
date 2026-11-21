# Experiment 9: Mathelier et al. 2016 on our data (PWM + shape, gradient boosting)

**Branch:** `exp/9-mathelier-gbm`

## Question
Mathelier et al. ("DNA shape features improve transcription factor binding site predictions in vivo",
Cell Systems 2016) score each motif hit with a PWM (position weight matrix), add DNA shape features of the
hit and its flanks, and train a gradient boosting classifier. They found shape improves over the PWM score
for most transcription factors. Does that hold for CTCF on our data, and does it survive a sequence
control (the same positions given as sequence instead of shape)?

## Method
- Same sites and split as the baseline (`ctcf_dataset.py`; test chr6 + chr7).
- PWM score: log-odds of the 15 bp core (Factorbook CTCF PWM), computed from the sequence (never the
  `score` column, which leaks the label). Alone it gives test ROC-AUC 0.917, as in the baseline.
- Shape: Mathelier's 4 features, MGW (minor groove width), ProT (propeller twist), Roll, HelT (helix
  twist), or all 13 Deep DNAshape features. Flank values (7 bp each side) come from the raw Deep DNAshape
  outputs, read as in Experiment 4; the core values are checked against the main data.
- Model: xgboost (gradient boosted trees, `hist`), up to 2,000 trees with early stopping on validation
  ROC-AUC (50 rounds), subsample 0.8, column subsample 0.8. Depth {3, 6} × learning rate {0.05, 0.2}
  picked on validation.
- Differences: paired bootstrap 95% CI (1,000 resamples of the test sites). A CI that excludes 0 = a real
  difference.

## How to run
```bash
python experiments/exp9-mathelier-gbm/mathelier_gbm.py --raw <folder with pos_shape_data/ and neg_shape_data/>   # ~30 min
```

## Results
Files: `results/` (`models.csv`, `deltas.csv`, `predictions_test.csv` = per-site test probabilities).

**All models (test chr6 + chr7)**

| Model | Features | Test ROC-AUC | Test PR-AUC | Test accuracy |
|---|---|---|---|---|
| PWM score | 1 | 0.917 | 0.906 | 0.837 |
| PWM + 4 shapes (core) | 59 | 0.964 | 0.961 | 0.897 |
| PWM + 4 shapes (core + flanks) | 115 | 0.965 | 0.962 | 0.898 |
| PWM + 13 shapes (core + flanks) | 372 | 0.966 | 0.963 | 0.897 |
| **PWM + 29 bp sequence** | 117 | **0.967** | **0.964** | **0.900** |
| PWM + 29 bp sequence + 13 shapes (core + flanks) | 488 | 0.966 | 0.963 | 0.898 |

**Paired differences (test ROC-AUC)**

| Question | Δ ROC-AUC [95% CI] |
|---|---|
| Mathelier's 4 shapes (core) added to the PWM score | +0.047 [+0.044, +0.050] |
| Mathelier's 4 shapes (core + flanks) added to the PWM score | +0.048 [+0.045, +0.051] |
| All 13 Deep DNAshape features vs Mathelier's 4 | +0.0009 [+0.0001, +0.0016] |
| **Control:** 29 bp sequence added to the PWM score | +0.050 [+0.047, +0.053] |
| Shape vs sequence, same 29 positions | −0.0011 [−0.0019, −0.0002] |
| Shape on top of PWM + 29 bp sequence | −0.0012 [−0.0020, −0.0003] |

## Conclusions
1. **Mathelier's result is reproduced, and strongly:** shape improves the PWM score by +0.047 ROC-AUC
   (logistic regression in Experiment 3: +0.021).
2. **The sequence control explains it:** the same model given the 29 bp sequence instead of shape improves
   the PWM score even more (+0.050). The "shape gain" is mostly what any per-position description of the
   site adds beyond one PWM number, not information only shape carries.
3. **On top of sequence, shape slightly hurts** gradient boosting (−0.001): 371 more correlated features,
   no new information.
4. **Same ceiling as the tuned neural networks** (Experiment 7: test ROC-AUC 0.965–0.969, accuracy ~0.90).
