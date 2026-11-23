# Experiment 7: Tuned MLP and CNN (sequence vs sequence + shape)

**Branch:** `exp/7-tuned-models`

## Question
Nathan's request: with properly tuned non-linear models (MLP, CNN), does shape add to sequence, and what is
the best score each model can reach? The linear baseline says shape adds little on top of sequence; a
tuned model could use shape differently.

## Method
- Same sites and split as everything else (`ctcf_dataset.py`): train / validation chr8, chr9, chrX /
  test chr6, chr7. No standardization (Nathan's request).
- **Inputs**
  | Input | What |
  |---|---|
  | seq | 15 bp core, one-hot (Nathan's "seq") |
  | seq+shape | 15 bp core one-hot + 189 Deep DNAshape values (13 features over the core); for the CNN, 17 channels × 15 positions as in Nathan's `conv1.ipynb` |
  | seq29 | 29 bp one-hot (core + 7 bp flanks). Fair comparison: Deep DNAshape uses the flanks to compute the core's shape (Experiment 6) |
- **Models**: MLP (1–4 hidden layers of 64–1,024 units, dropout, weight decay) and CNN (Nathan's
  ConvClassifier generalized: 1–3 conv layers, 32–256 channels, kernel 3–9, flatten + hidden layer).
  AdamW; early stopping on validation ROC-AUC (patience 5, at most 40 epochs).
- **Searches** (all selection on validation only)
  | Search | Where | Trials per input |
  |---|---|---|
  | MLP random search (same configurations for every input) | local CPU | 20 |
  | MLP Optuna (TPE sampler) | local CPU | 40 |
  | CNN Optuna (TPE sampler) | Colab GPU, `exp7_optuna_cnn_colab.ipynb` | 30 |

  A CNN random search was started locally but stopped at 6 of 10 configurations (the machine ran low on
  memory); the CNN Optuna search replaces it.
- **Final scores**: the best configuration per (search, input) by validation ROC-AUC (ties are the same
  configuration sampled more than once by Optuna) is retrained with 3 seeds; the seed average is scored on test **once**. Test ROC-AUC 95% CI by bootstrap; differences by
  paired bootstrap (1,000 resamples of the test sites). A CI that excludes 0 = a real difference.

## How to run
```bash
python experiments/exp7-tuned-models/tune.py --trials 20     # MLP random search (resumable)
python experiments/exp7-tuned-models/tune.py --optuna 40     # MLP Optuna search (resumable)
# CNN Optuna: run exp7_optuna_cnn_colab.ipynb on Colab (GPU), put its 3 CSVs in results/
python experiments/exp7-tuned-models/tune.py --final         # retrain best configurations, score test once (~1 h)
```
`--final` caches each retrained model in `results/final_cache/` (git-ignored), so an interrupted run
resumes.

## Results
Files: `results/` (`search.csv`, `optuna_mlp.csv`, `optuna_cnn.csv` = every trial; `final.csv`,
`deltas.csv` = test scores; `predictions_val.csv`, `predictions_test.csv` = per-site probabilities of all
9 final models, for an ensemble).

**Best configurations**

| Model | Input | Configuration |
|---|---|---|
| CNN (Optuna) | seq | 2 conv × 256 channels, kernel 3, hidden 32; lr 1e-3, weight decay 1e-3 |
| CNN (Optuna) | seq+shape | 1 conv × 64 channels, kernel 3, hidden 256; lr 1e-3, weight decay 1e-5 |
| CNN (Optuna) | seq29 | 3 conv × 256 channels, kernel 3, hidden 32; lr 3e-4, weight decay 1e-4 |
| MLP (Optuna) | seq | [128]; lr 1e-3, no dropout |
| MLP (Optuna) | seq+shape | [128, 128, 128]; lr 3e-4, dropout 0.1 |
| MLP (Optuna) | seq29 | [512, 512, 512]; lr 3e-4, dropout 0.5, weight decay 1e-4 |
| MLP (random) | seq | [1024, 512]; lr 3e-4, dropout 0.5 |
| MLP (random) | seq+shape | [512]; lr 3e-4, dropout 0.2 |
| MLP (random) | seq29 | [64, 32]; lr 3e-3, dropout 0.2 |

**Final scores (3-seed average; test chr6 + chr7)**

| Model | Input | Validation accuracy | Test ROC-AUC [95% CI] | Test PR-AUC | Test accuracy |
|---|---|---|---|---|---|
| CNN (Optuna) | seq | 0.8932 | 0.9652 [0.9628, 0.9674] | 0.9619 | 0.9036 |
| CNN (Optuna) | seq+shape | 0.8925 | 0.9664 [0.9640, 0.9683] | 0.9640 | 0.8999 |
| CNN (Optuna) | seq29 | 0.8915 | 0.9688 [0.9666, 0.9709] | 0.9674 | 0.8989 |
| MLP (Optuna) | seq | 0.8954 | 0.9652 [0.9628, 0.9676] | 0.9617 | 0.9022 |
| MLP (Optuna) | seq+shape | 0.8929 | 0.9667 [0.9645, 0.9689] | 0.9642 | 0.9028 |
| MLP (Optuna) | seq29 | 0.8918 | 0.9688 [0.9667, 0.9708] | 0.9671 | 0.9029 |
| MLP (random) | seq | 0.8944 | 0.9657 [0.9633, 0.9678] | 0.9623 | 0.9052 |
| MLP (random) | seq+shape | 0.8927 | 0.9666 [0.9643, 0.9687] | 0.9640 | 0.8995 |
| MLP (random) | seq29 | 0.8915 | 0.9684 [0.9662, 0.9704] | 0.9665 | 0.9032 |

For comparison: Nathan's best transformer, validation accuracy 0.8952 (seq, no shape).

**Paired differences in test ROC-AUC [95% CI]**

| Comparison | CNN (Optuna) | MLP (Optuna) | MLP (random) |
|---|---|---|---|
| seq+shape − seq (shape added to the core sequence) | +0.0012 [+0.0004, +0.0022] | +0.0015 [+0.0006, +0.0024] | +0.0009 [−0.0000, +0.0018] |
| seq29 − seq (7 bp flank sequence added) | +0.0036 [+0.0023, +0.0049] | +0.0036 [+0.0023, +0.0050] | +0.0027 [+0.0014, +0.0040] |
| seq+shape − seq29 (shape vs flank sequence) | −0.0024 [−0.0035, −0.0013] | −0.0021 [−0.0033, −0.0009] | −0.0018 [−0.0028, −0.0006] |

## Conclusions
1. **Shape adds very little to tuned models:** about +0.001 test ROC-AUC on top of the core sequence, and
   no consistent change in accuracy (−0.006 to +0.001).
2. **Flank sequence beats shape:** 7 bp of flank sequence adds 2–3 times more than shape, and seq29 beats
   seq+shape for every model. Same result as the linear models in Experiment 6.
3. **A ceiling:** every tuned model (MLP, CNN, Nathan's transformer, and gradient boosting in Experiment 9)
   reaches about 0.89–0.90 validation accuracy, 0.90 test accuracy and 0.965–0.969 test ROC-AUC on a
   15–29 bp window.
4. Test accuracy is higher than validation accuracy for every model: chr6 + chr7 are slightly easier than
   chr8, chr9 and chrX.
