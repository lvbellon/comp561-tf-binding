# Experiment 10: test-set evaluation of the transformers

## Question
Nathan's transformer results (`../README.md`) are validation accuracy only. How do his models score on
the **test** chromosomes (chr6 + chr7), with the same metrics and paired bootstrap CIs as Experiments 1–9?

## Method
- Same sites and split as everything else (`ctcf_dataset.py`).
- **Binding transformers** (`eval_binding_transformers.py`): Nathan's two best checkpoints from
  `tf_binding_multitask_transformer.ipynb` (d_model 32, 7 encoder layers, full attention, 29 bp input),
  in `experiments/exp10-transformers/`:

  | Checkpoint | Training |
  |---|---|
  | `stage2_full_attention_dmodel32_seqonly.pth` | binding loss only |
  | `stage2_full_attention_dmodel32_seqonly_for_first_10.pth` | binding only for 10 epochs, then binding + shape (multi-task) |

  The model code is copied from the notebook. Check: the validation accuracies reproduce the notebook's
  exactly (0.8952 and 0.8945).
- **Logistic regression on predicted shapes** (`eval_logreg_predicted_shapes.py`): the test version of
  `all_log_reg_tests.ipynb`. 15 bp one-hot sequence, Deep DNAshape, and the shapes predicted by
  `d8_transformer.pth` / `d16_transformer.pth`; same scaler and C values as the notebook. Check: the
  validation accuracies match the notebook's (e.g. sequence 0.8603).
- Test ROC-AUC 95% CIs by bootstrap and differences by paired bootstrap (1,000 resamples of the test sites).
- The transfer-learning models were not saved (and had no seed), so that experiment stays validation only.

## How to run (from the repo root)
```bash
python experiments/exp10-transformers/test_eval/eval_binding_transformers.py      # ~1 min on CPU
python experiments/exp10-transformers/test_eval/eval_logreg_predicted_shapes.py   # ~5 min on CPU
```

## Results
Files in `results/`: `transformer_test_metrics.csv`, `transformer_test_predictions.csv` (per-site test
probabilities of both transformers), `logreg_transformer_shapes_metrics.csv`,
`logreg_transformer_shapes_paired.csv`.

**Binding transformers (test chr6 + chr7)**

| Model | Validation accuracy | Test ROC-AUC [95% CI] | Test PR-AUC | Test accuracy |
|---|---|---|---|---|
| Binding only | 0.8952 | 0.9671 [0.9648, 0.9693] | 0.9647 | 0.9020 |
| Binding + shape (multi-task) | 0.8945 | 0.9673 [0.9650, 0.9694] | 0.9648 | 0.9014 |

Paired difference (binding + shape − binding only): ROC-AUC +0.0002 [−0.0003, +0.0007]. The two models'
test probabilities correlate at 0.997.

**Logistic regression on predicted shapes (test chr6 + chr7)**

| Input | Validation accuracy | Test accuracy | Test ROC-AUC [95% CI] |
|---|---|---|---|
| Sequence (15 bp) | 0.8603 | 0.8699 | 0.9399 [0.9365, 0.9430] |
| Sequence + Deep DNAshape | 0.8598 | 0.8710 | 0.9439 [0.9408, 0.9469] |
| Sequence + transformer_16 shapes | 0.8618 | 0.8692 | 0.9442 [0.9411, 0.9472] |
| Sequence + transformer_8 shapes | 0.8616 | 0.8710 | 0.9430 [0.9399, 0.9459] |
| Deep DNAshape only | 0.8546 | 0.8603 | 0.9387 [0.9357, 0.9420] |
| transformer_16 shapes only | 0.8584 | 0.8662 | 0.9413 [0.9382, 0.9443] |
| transformer_8 shapes only | 0.8479 | 0.8557 | 0.9339 [0.9306, 0.9374] |

| Paired comparison | Δ test ROC-AUC [95% CI] |
|---|---|
| Sequence + transformer_16 − sequence + Deep DNAshape | +0.0003 [−0.0003, +0.0009] |
| transformer_16 shapes − Deep DNAshape (no sequence) | +0.0025 [+0.0016, +0.0035] |

## Conclusions
1. **Shape as a training target does not help:** the multi-task transformer scores the same as the
   binding-only one on test (+0.0002, CI includes 0). It neither helps nor clearly hurts.
2. **The transformers reach the same ceiling** as the tuned MLP, CNN and gradient boosting
   (test ROC-AUC ≈ 0.967, accuracy ≈ 0.90).
3. **transformer_16 shapes are as useful as Deep DNAshape once sequence is in the model.** Alone they score
   higher (+0.0025), possibly because transformer_16 was trained only on CTCF bound sites; its shapes
   correlate 0.988 with Deep DNAshape on the test sites.
