# Experiment 10: Transformers that learn DNA shape (Nathan)

**Author:** Nathan. Code as shared by Nathan (Nov 24, 2026); the full method
and results are in the report's Methodology and Results sections.

## Question
Does DNA shape help CTCF binding prediction when it is used as a **training signal** (a target the model
learns to predict) rather than as an input?

## Method
- Encoder-only transformer, 7 layers, sinusoidal positional encoding, pre-layer norm. Input: 29 bp
  (core + 7 bp flanks); the central 15 outputs go to the prediction heads.
- Attention: "neighbour attention" (each token attends only to its 2 neighbours, so after 7 layers each
  position has seen ±7 bp, like Deep DNAshape's 7 message-passing layers) or full attention.
- Hidden size 8, 16 or 32 (6,269 / 23,277 / 89,549 parameters; Deep DNAshape: 3,806,016).
- Same sites and split as the rest of the project: test chr6, chr7; validation chr8, chr9, chrX; top-k
  negatives per chromosome.
- **Shape pretraining** uses bound CTCF sites **outside** the GM12878 regions (mask = 0), training
  chromosomes only (chr6–9, chrX and chrY excluded), so it does not overlap the binding dataset's
  validation or test sites.

| Notebook | What it does |
|---|---|
| `transformer.ipynb` | Trains the shape-predicting transformers (13 Deep DNAshape features × 15 positions); saves `d8_transformer.pth`, `d16_transformer.pth` |
| `all_log_reg_tests.ipynb` | Logistic regression on sequence, Deep DNAshape shape, transformer-predicted shape, and combinations |
| `thresholding.ipynb` | Approach 1: classifies sites by thresholding the transformer's shape-prediction error |
| `proper_transfer_learning.ipynb` | Approach 2: binding head on the pretrained transformer (5 layers frozen) vs the same with random weights |
| `tf_binding_multitask_transformer.ipynb` | Approach 3: joint shape + binding training vs binding only (Colab GPU) |

| File | What |
|---|---|
| `d16_transformer.pth`, `d8_transformer.pth` | Weights of the shape-predicting transformers (hidden size 16 and 8) |

Paths: the local notebooks read `..\ctcf_data\` (run from a folder next to `ctcf_data/`); the multi-task
notebook reads from Google Drive (`/content/drive/MyDrive/ctcf_data_comp561_project/`).

## Results (validation accuracy, chr8 + chr9 + chrX; one seed)

| Approach | Model | Validation accuracy |
|---|---|---|
| Logistic regression | Deep DNAshape shape / transformer_16 shape | 0.8546 / 0.8579 |
| Logistic regression | Sequence / + Deep DNAshape shape / + transformer_16 shape | 0.8603 / 0.8599 / 0.8615 |
| 1 Thresholding | transformer_16 / transformer_8 | 0.6890 / 0.5994 |
| 2 Transfer learning | pretrained / random weights (5 frozen layers) | 0.8664 / 0.8662 |
| 3 Multi-task | best joint shape + binding / binding only | 0.8945 / **0.8952** |

**Conclusion:** shape predictions from transformer_16 (which is much smaller and faster than Deep DNAshape) increases logistic regression performance (but using an MLP without shapes outperforms this), shape as a training target does not improve binding prediction: pretrained and random
weights match, and the best transformer is trained on binding only (mutli-task training doesn't help).

**Still to do:** score the final models on the test chromosomes once (ROC-AUC, PR-AUC, accuracy) and save
per-site test probabilities, so they can join the paired-bootstrap comparisons of the other experiments.
