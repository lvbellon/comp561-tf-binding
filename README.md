# Does DNA shape help predict CTCF binding?

COMP 561 (Computational Biology), McGill, Fall 2026: Project 3.1. Team: Laura Valentina Bellon Padilla and
Nathan Johnson.

We predict which CTCF motif matches are bound in the GM12878 cell line (human genome hg19), and ask
whether DNA shape features (Deep DNAshape) add information beyond the DNA sequence they are computed from.

## Main result

| Finding | Evidence (test ROC-AUC) |
|---|---|
| Shape predicts binding | Shape alone 0.939: same as the 15 bp core sequence (0.940), well above the PWM (position weight matrix) score (0.917) |
| It improves the PWM score, as in Mathelier et al. 2016 | +0.021 (logistic regression) to +0.047 (gradient boosting) |
| But it adds almost nothing once sequence is in the model | At most +0.002 for every model type (logistic regression, MLP, CNN, gradient boosting, HyenaDNA embeddings, transformers). The 7 bp flank sequence that shape is computed from always adds more |
| Why | Shape encodes interactions of neighbouring bases: dinucleotide + trinucleotide features beat shape, and shape adds only +0.0006 on top of them. HyenaDNA embeddings already contain shape (probe R² 0.97–0.99) |

All models share one dataset and one chromosome split, so every number is comparable:

| Split | Chromosomes | Sites |
|---|---|---|
| Train | all others | 136,326 |
| Validation | chr8, chr9, chrX | 19,400 |
| Test | chr6, chr7 | 17,368 |

Each class is half of every split. Differences between models are tested with a paired bootstrap
(1,000 resamples of the test sites); a 95% CI that excludes 0 is treated as a real difference.

## Repository layout

| Path | What |
|---|---|
| `ctcf_dataset.py` | **The shared dataset loader**: reads the files the pipeline writes, picks the negatives, checks motif orientation and defines the chromosome split. It is not a pipeline step: the baseline, the checks and every experiment import it (`from ctcf_dataset import load_sites, split_of`), so it stays at the root and all results use the same sites |
| `pipeline/` | Data pipeline: scripts for positives, negatives and Deep DNAshape input/output, and [`pipeline/README.md`](pipeline/README.md) with the commands in order |
| `baseline/` | PWM score and logistic regression baselines (`log_reg_baseline.py`); the first MLP (`log_reg1_baseline.ipynb`) and CNN (`conv1.ipynb`) notebooks |
| `checks/` | Sanity checks: motif orientation (with a leakage test), Deep DNAshape strand symmetry, baseline ablations |
| `experiments/expN-*/` | One folder per experiment, each with a `README.md` (question, method, how to run, results), the code, and `results/` |
| `CLAUDE.md` | Project notes used with Claude Code (see "Use of AI tools"); also a compact summary of all decisions and results |

## Experiments

| # | Folder | Question | Answer |
|---|---|---|---|
| – | [`baseline`](baseline) | How well do the PWM score, sequence and shape do with logistic regression? | PWM 0.917, sequence 0.940, shape 0.939, sequence + shape 0.944 |
| 1 | [`exp1-probing`](experiments/exp1-probing) | Do HyenaDNA embeddings encode DNA shape? | Yes: MLP probe R² 0.97–0.99 for all 13 features, in layers 1–2 |
| 2 | [`exp2-residual-shape`](experiments/exp2-residual-shape) | Does the shape the embeddings miss explain binding? | No: +0.001 [−0.005, +0.008] |
| 3 | [`exp3-dnashape-comparison`](experiments/exp3-dnashape-comparison) | Pentamer DNAshape vs Deep DNAshape | Nearly the same signal (r 0.93–0.99); Deep DNAshape's wider context does not help |
| 4 | [`exp4-core-vs-flanks`](experiments/exp4-core-vs-flanks) | Is the shape signal in the core or in the flanks? | In the core, motif positions 5–8; flank shape adds nothing beyond the flank sequence |
| 5 | [`exp5-counterfactuals`](experiments/exp5-counterfactuals) | What shape change makes an unbound site "bound"? | One value at motif positions 5–8, which amounts to a base change towards the consensus |
| 6 | [`exp6-shape-redundancy`](experiments/exp6-shape-redundancy) | Is shape redundant with sequence (same window, k-mers, small data)? | Yes: 29 bp sequence beats shape; with di + trinucleotides, shape adds +0.0006 |
| 7 | [`exp7-tuned-models`](experiments/exp7-tuned-models) | Does shape help tuned MLPs and CNNs? | +0.001–0.002; 7 bp of flank sequence adds 2–3 times more |
| 8 | [`exp8-long-context`](experiments/exp8-long-context) | Does sequence up to 500 bp around the site help? | Not for the CNN (best +0.0008, CI includes 0) |
| 9 | [`exp9-mathelier-gbm`](experiments/exp9-mathelier-gbm) | Mathelier et al. 2016 (PWM + shape, gradient boosting) on our data | Reproduced (+0.047), but 29 bp sequence gives more (+0.050) |
| 10 | [`exp10-transformers`](experiments/exp10-transformers) | Does shape help as a training target (transfer learning, multi-task learning)? | No: on test, binding + shape = binding only (ROC-AUC 0.9673 vs 0.9671, +0.0002 [−0.0003, +0.0007]; [`test_eval/`](experiments/exp10-transformers/test_eval)) |

## How to reproduce

**1. Environment** (Python 3.12):
```bash
pip install -r requirements.txt
```

**2. Data** (not in git; put the files in `orig_data/`):

| File | Source |
|---|---|
| `hg19.2bit` | UCSC: https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.2bit |
| `factorbookMotifPos.txt`, `factorbookMotifPwm.txt` | UCSC hg19 Factorbook tables, provided with the project description |
| `wgEncodeRegTfbsClusteredV3.GM12878.merged.bed` | GM12878 active regulatory regions, provided with the project description |

**3. Pipeline:** run the commands in [`pipeline/README.md`](pipeline/README.md) from the repository root. Outputs go to
`ctcf_data/` (not in git). The Deep DNAshape step (Li, Chiu & Rohs 2024) runs on Google Colab, on the
29 bp sequences written by `pipeline/get_dnashape_input.py`.

**4. Baseline and experiments:**
```bash
python baseline/log_reg_baseline.py
python experiments/exp6-shape-redundancy/redundancy.py     # for example; each experiment's README lists its commands
```
Scripts find the data through two optional environment variables: `CTCF_ROOT` (the folder that contains
`ctcf_data/` and `orig_data/`; default: the repository root) and `CTCF_CACHE` (caches; default: a
`cache/` folder inside each experiment, ignored by git). The Colab notebooks (Experiments 7, 8 and 10) need
a GPU.

Every experiment's `results/` folder already contains the CSV files and figures used in the report, so the
results can be checked without re-running anything.

## Key design decisions

| Decision | Why |
|---|---|
| **Motif orientation**: '−' strand sites are reverse-complemented | The motif then reads the same way in every site. Sequence-only test accuracy 0.694 → 0.870; a label-blind rule gives the same result, so it does not leak the label. Deep DNAshape is strand-symmetric, so shape converts exactly |
| Hard negatives: unbound motif matches with high PWM scores in GM12878 active regions, top-k per chromosome (k = number of positives) | Bound and unbound sites look alike, so a model must learn more than the motif |
| Whole chromosomes held out | Nearby sites share sequence; a random split would leak |
| The Factorbook `score` column is never a feature | For negatives it is the score used to select them (it would leak the label) |
| 29 bp windows (15 bp core + 7 bp flanks) | Deep DNAshape needs the flanks to compute the core's shape; in the fair comparisons, sequence models get the same 29 bp |

## Use of AI tools

We used Claude Code (Anthropic) to help write and check code, analyses and documentation. `CLAUDE.md` is
the context file it used. All design choices and results were reviewed by the team.
