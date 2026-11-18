# comp561-tf-binding

COMP 561 project: predicting CTCF binding from DNA shape (GM12878, hg19).

## Run the pipeline

Run the commands in [`readme.txt`](readme.txt) in order, from the repo root.
Inputs go in `orig_data/` (hg19.2bit, factorbookMotifPos.txt, factorbookMotifPwm.txt, the GM12878 .bed),
outputs in `ctcf_data/`. Neither folder is in git.

All sequences (positives and negatives) are in **motif orientation**: sites whose CTCF motif is on the
'-' strand are reverse-complemented, so the motif reads the same direction in every row.
If you already have the older '+' strand shape files, `python orient_existing_shapes.py` converts them
without re-running Deep DNAshape (it is strand-symmetric, see `checks/deepdnashape_strand_test.py`).

## Layout

| Path | What |
|---|---|
| `readme.txt` | Pipeline commands, in order |
| `ctcf_dataset.py` | The one dataset definition (sites, negatives, chromosome split) used by the baseline and all experiments |
| `baseline/log_reg1_baseline.ipynb` | Baseline notebook (MLP / logistic regression) |
| `baseline/log_reg_baseline.py` | Baseline script: PWM score, logistic regression, ROC-AUC / PR-AUC with confidence intervals |
| `checks/` | Orientation tests (logistic regression with leakage check, Deep DNAshape strand symmetry) |
| `orient_existing_shapes.py` | Converts older '+' strand shape files to motif orientation |
| `experiments/` | One branch per experiment (`exp/1-probing`, `exp/2-residual-shape`, ...) |

**Split:** test chr6, chr7; validation chr8, chr9, chrX; all other chromosomes for training.
Never use a random split, because nearby sites leak.
