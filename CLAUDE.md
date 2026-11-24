# CLAUDE.md — COMP 561 Project 3.1: CTCF binding from DNA shape

Context for any Claude session on this repo (Laura and Nathan both use Claude Code).
**This file is the current state** (Nov 24, 2026). The project overview for readers is `README.md`.
(The early planning handoff was removed from the repo; it is in git history before Nov 24, 2026.)

## Team and communication
- Team of 2: Laura and Nathan. Due **Dec 4, 2026**. Report: research-paper format.
- Writing style for everyone: same term for each concept, explain abbreviations in parentheses, prefer
  tables, English only. It keeps the report consistent.

## Branches
| Branch | What |
|---|---|
| `main` | **The working base**: Nathan's project2 pipeline + motif orientation + shared dataset + baseline, and **all 9 experiments** (each merged with a merge commit) |
| `exp/<n>-<name>` | One branch per experiment, built on `main`. All 10 are merged and deleted; new work: a new branch from `main`, merged back with a merge commit (not squash) |

## Data and pipeline
- Inputs in `orig_data/` (hg19.2bit, factorbookMotifPos.txt, factorbookMotifPwm.txt, GM12878 .bed), outputs in `ctcf_data/`. Neither is in git.
- Run the commands in `pipeline/README.md` from the repo root, in order (pipeline scripts are in `pipeline/`; `ctcf_dataset.py` stays at the root because everything imports it).
- TF = **CTCF**, 15 bp core + 7 bp flank on each side (29 bp; Deep DNAshape needs the flanks).
- Positives: Factorbook CTCF sites fully inside a GM12878 region (mask file). Negatives: top-scoring PWM look-alikes inside GM12878 regions, not overlapping any CTCF site; top-k per chromosome, k = number of positives on that chromosome.
- **`ctcf_dataset.py` is the single definition of the dataset and split.** Every script must load sites through it (`load_sites()`, `split_of()`), so all results are comparable.
- **Split:** test chr6, chr7; validation chr8, chr9, chrX; train = all other chromosomes. Never a random split (nearby sites leak).

## Key decisions (with evidence)
| Decision | Why |
|---|---|
| **Motif orientation** for both classes: '-' sites are reverse-complemented (positives: Factorbook strand; negatives: strand where the PWM scores best) | Genome '+' strand puts the motif forwards in half the sites and backwards in the other half. Sequence-only logistic regression: test accuracy 0.694 -> 0.870 (`checks/orientation_logreg_test.py`). Not leakage: one label-blind rule for every site gives the same 0.870 |
| Deep DNAshape is **strand-symmetric** | Nathan's Colab test (`checks/deepdnashape_strand_test.py`): RC shape = forward shape reversed, sign flipped for shear, buckle, shift, tilt (corr +-1.0000, max diff 0). So `orient_existing_shapes.py` converts old '+' strand shape files exactly, no re-run needed |
| The `score` column is never a feature | Positives: Factorbook score; negatives: the PWM score used to pick them -> leaks the label |
| Metrics: ROC-AUC and PR-AUC with bootstrap 95% CIs | Accuracy alone is not enough for the report |

## Current results (baseline/log_reg_baseline.py, test chr6 + chr7, motif orientation)
| Model | ROC-AUC | PR-AUC | Accuracy |
|---|---|---|---|
| PWM score (no training) | 0.917 | 0.907 | – |
| LogReg sequence | 0.940 | 0.927 | 0.870 |
| LogReg shape | 0.939 | 0.930 | 0.860 |
| LogReg PWM + shape | 0.943 | 0.933 | 0.867 |
| LogReg sequence + shape | 0.944 | 0.934 | 0.871 |

Shape alone is as good as the 15 bp core sequence, but adds little on top of it for a linear model. With the same 29 bp as shape (core + flanks), sequence beats shape (Experiment 6). That is the
project's central question; Experiment 2 tests it properly. C grid goes up to 100; results are the same
as with a grid up to 10. A plain default `LogisticRegression()` (no scaling, C=1) gives the same test numbers (accuracy 0.870, ROC-AUC 0.944 on sequence + shape), so the baseline is not "tuned": standardization and C do not matter here.

## Experiments (see each `experiments/<name>/README.md`)
| # | Branch | Status |
|---|---|---|
| 1 Probing: do HyenaDNA embeddings encode shape? | `exp/1-probing` | **Done** (HyenaDNA-medium, 5,000 sites/class). Yes: linear probe R² 0.80–1.00, MLP probe 0.97–0.99 (≥ local k-mer lookup); peaks at layers 1–2; needs the reverse complement (causal model) |
| 2 Residual shape: does shape the embeddings miss explain binding? | `exp/2-residual-shape` | **Done** (layer 2). No: embeddings 0.924, + shape 0.925, C − C0 = +0.001 [−0.005, +0.008]; same with an MLP classifier; gradient boosting shows +0.007 but is the weakest model on embeddings (0.906). Shape is redundant with HyenaDNA for CTCF |
| 3 Pentamer DNAshape vs Deep DNAshape | `exp/3-dnashape-comparison` | **Done**. Python re-implementation of DNAshapeR's pentamer lookup (MGW, ProT, Roll, HelT; checked against DNAshapeR's example output). The two sources correlate 0.93–0.99; Deep DNAshape's wider context does not help (4 shared features: −0.004 alone, +0.0002 with PWM). Shape adds +0.021 over the PWM score, but only +0.0015–0.0025 on top of 29 bp sequence |
| 4 Core vs flanks | `exp/4-core-vs-flanks` | **Done (7 bp flanks)**, from the flank values the main pipeline drops (raw `pos/neg_shape_data`, no new Deep DNAshape run). Shape at single positions peaks at motif positions 5–8 (same hotspot as Exp 5). Flank shape adds +0.003 to core shape but nothing on top of 29 bp sequence + core shape (−0.0001 [−0.0004, +0.0003]). The 57 bp version (129 bp windows) is future work |
| 5 Counterfactuals (DiCE) | `exp/5-counterfactuals` | **Done** (300 unbound test sites, shape-only logistic regression). Most sites flip with **one** shape value changed (greedy; DiCE median 2), always at motif positions 5–8 (Tilt@6, Shear@7, Shear@5). These are base changes in disguise: shear there is 98–100% set by the base, and the changes push toward the consensus C. Counterfactuals do not resemble real bound sites (10 nearest real sites: bound share 0.29 → 0.32) |
| 6 Shape redundancy (fair comparison, k-mers, learning curve, PWM thirds) | `exp/6-shape-redundancy` | **Done**. Sequence on the same 29 bp beats shape (−0.004 ROC-AUC). Di + trinucleotides beat shape (+0.007), and shape adds only +0.0006 on top of them: shape encodes neighbouring-base interactions, not new information. No small-data advantage. Shape gain on high-PWM sites (+0.019) is exceeded by di + trinucleotides (+0.030) |
| 7 Tuned MLP + CNN (Nathan's request) | `exp/7-tuned-models` | **Done**. MLP random (20) + Optuna (40 trials per input), CNN Optuna on Colab (30); best configs retrained with 3 seeds, test scored once. Test ROC-AUC 0.965–0.969, accuracy ~0.90. Shape adds ~+0.001 to the core sequence; 7 bp of flank sequence adds 2–3× more; seq29 beats seq+shape for every model. Best val accuracy: MLP on seq 0.8954 (Nathan's transformer, no shape: 0.8952). Per-site val/test predictions saved (an ensemble needs the transformer's) |
| 8 Sequence context beyond 29 bp | `exp/8-long-context` | **Done** (core ± 500 bp windows). Logistic regression: k-mer counts of 100 bp of context add as much as core shape (+0.0024), 250 bp +0.0031; context alone 0.65–0.67. CNN with a context branch (Colab): no flank size reliably beats the 29 bp model (best 250 bp +0.0008, CI includes 0; 500 bp worse). The ~0.90 ceiling is not a window-size problem |
| 9 Mathelier et al. 2016 method | `exp/9-mathelier-gbm` | **Done** (xgboost, PWM score + shape, core + flanks). Shape adds +0.047 over the PWM score (reproduces Mathelier), but the 29 bp sequence adds +0.050, and shape on top of PWM + sequence slightly hurts (−0.001). Same ceiling: test ROC-AUC 0.967, accuracy 0.90 |
| 10 Transformers that learn shape (Nathan) | `exp/10-transformers` | **Done** (test scores in `test_eval/`, from Nathan's checkpoints). Shape as a training target: error thresholding 0.69 val accuracy; transfer learning pretrained = random weights (0.8664 vs 0.8662); multi-task best joint 0.8945 vs binding only **0.8952**. Pretraining uses bound sites outside GM12878 regions, training chromosomes only. Test (chr6 + chr7): binding only ROC-AUC 0.9671, accuracy 0.9020; binding + shape 0.9673 / 0.9014; difference +0.0002 [−0.0003, +0.0007]. Logistic regression: seq + transformer_16 shapes = seq + Deep DNAshape (+0.0003 [−0.0003, +0.0009]). Transfer-learning models were not saved: validation only |

**Summary across experiments:** shape predicts CTCF binding (alone ≈ the 15 bp core sequence, and well above the PWM score), but it adds at most +0.004 ROC-AUC once sequence is in the model (+0.001–0.002 for tuned models), for every model type (logistic regression, MLP, CNN, gradient boosting, HyenaDNA embeddings); the same amount of extra sequence (flanks, k-mers, context) always matches or beats it.

## Pitfalls
- Never run `pipeline/orient_existing_shapes.py` on files that are already oriented (it refuses), and never reverse-complement again after the pipeline (old `convert_to_pos_strands.py` was removed for this reason).
- Shape columns are named `<feature>_<position>` (e.g. `mgw_5`, `roll_14`): read them by name, not by position. Base features have 15 positions, step features (shift, slide, rise, tilt, roll, helt) have 14.
- Experiment caches (`experiments/**/cache/`, `experiments/**/final_cache/`) and Colab upload data (`colab/`) are ignored by git; they can be large.
- Colab notebooks (Exp 7 CNN Optuna, Exp 8 CNN) must run on a GPU: Exp 8's notebook stops without one (on CPU each model took hours).
- `.claude/` is ignored by git (the Claude Code skills used here are local, not part of the project).
