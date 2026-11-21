# CLAUDE.md — COMP 561 Project 3.1: CTCF binding from DNA shape

Context for any Claude session on this repo (Laura and Nathan both use Claude Code).
Background, papers and the research plan: [`COMP561_Project3.1_handoff.md`](COMP561_Project3.1_handoff.md).
**This file is the current state** (Nov 20, 2026). Where the handoff disagrees, this file wins
(its section 10 "open items" are done: TF = CTCF, split chosen, Deep DNAshape used).

## Team and communication
- Team of 2: Laura and Nathan. Due **Dec 4, 2026**. Report: research-paper format.
- Handoff section 1 describes Laura's preferences: same term for each concept, explain abbreviations
  in parentheses, prefer tables, English only. Use them for everyone; they keep the report consistent.

## Branches
| Branch | What |
|---|---|
| `main` | **The working base**: Nathan's project2 pipeline + motif orientation + shared dataset + baseline (merged from `project2-motif-orientation`, PR #2) |
| `exp/1-probing`, `exp/2-residual-shape` (builds on exp 1), `exp/3-dnashape-comparison`, `exp/4-core-vs-flanks`, `exp/5-counterfactuals`, `exp/6-shape-redundancy`, `exp/7-tuned-models` | One branch per experiment, all built on `main`. Merge each into `main` with a merge commit (not squash) when it is done |

## Data and pipeline
- Inputs in `orig_data/` (hg19.2bit, factorbookMotifPos.txt, factorbookMotifPwm.txt, GM12878 .bed), outputs in `ctcf_data/`. Neither is in git.
- Run the commands in `readme.txt` from the repo root, in order.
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

## Experiments (see each branch's `experiments/<name>/README.md`)
| # | Branch | Status |
|---|---|---|
| 1 Probing: do HyenaDNA embeddings encode shape? | `exp/1-probing` | **Done** (HyenaDNA-medium, 5,000 sites/class). Yes: linear probe R² 0.80–1.00, MLP probe 0.97–0.99 (≥ local k-mer lookup); peaks at layers 1–2; needs the reverse complement (causal model) |
| 2 Residual shape: does shape the embeddings miss explain binding? | `exp/2-residual-shape` | **Done** (layer 2). No: embeddings 0.924, + shape 0.925, C − C0 = +0.001 [−0.005, +0.008]; same with an MLP classifier; gradient boosting shows +0.007 but is the weakest model on embeddings (0.906). Shape is redundant with HyenaDNA for CTCF |
| 3 Pentamer DNAshape vs Deep DNAshape | `exp/3-dnashape-comparison` | Plan only (optional) |
| 4 Core vs flanks | `exp/4-core-vs-flanks` | **Done (7 bp flanks)**, from the flank values the main pipeline drops (raw `pos/neg_shape_data`, no new Deep DNAshape run). Shape at single positions peaks at motif positions 5–8 (same hotspot as Exp 5). Flank shape adds +0.003 to core shape but nothing on top of 29 bp sequence + core shape (−0.0001 [−0.0004, +0.0003]). The 57 bp version (129 bp windows) is future work |
| 5 Counterfactuals (DiCE) | `exp/5-counterfactuals` | **Done** (300 unbound test sites, shape-only logistic regression). Most sites flip with **one** shape value changed (greedy; DiCE median 2), always at motif positions 5–8 (Tilt@6, Shear@7, Shear@5). These are base changes in disguise: shear there is 98–100% set by the base, and the changes push toward the consensus C. Counterfactuals do not resemble real bound sites (10 nearest real sites: bound share 0.29 → 0.32) |
| 6 Shape redundancy (fair comparison, k-mers, learning curve, PWM thirds) | `exp/6-shape-redundancy` | **Done**. Sequence on the same 29 bp beats shape (−0.004 ROC-AUC). Di + trinucleotides beat shape (+0.007), and shape adds only +0.0006 on top of them: shape encodes neighbouring-base interactions, not new information. No small-data advantage. Shape gain on high-PWM sites (+0.019) is exceeded by di + trinucleotides (+0.030) |
| 7 Tuned MLP + CNN (Nathan's request) and ensemble | `exp/7-tuned-models` | **Running**. Random search (same configs for seq, seq+shape, seq29; no standardization; selection on validation), then best configs retrained with 3 seeds and scored once on test. Ensemble with Nathan's transformer needs its per-site val/test predictions. Tuned MLPs reach ~0.893 val accuracy on every input (Nathan's transformer 0.894): a ceiling for a 15–29 bp window |
| CNN (Nathan) | – | Nathan's approach. Feed it motif-oriented data (fair comparison with the baseline); optionally reverse-complement augmentation |

## Pitfalls
- Never run `orient_existing_shapes.py` on files that are already oriented (it refuses), and never reverse-complement again after the pipeline (old `convert_to_pos_strands.py` was removed for this reason).
- Shape columns are named `<feature>_<position>` (e.g. `mgw_5`, `roll_14`): read them by name, not by position. Base features have 15 positions, step features (shift, slide, rise, tilt, roll, helt) have 14.
- Experiment caches (`experiments/**/cache/`) are ignored by git; they can be large.
- Skills for this project are in `.claude/skills/` (scikit-learn, shap, transformers, pysam, statistical-analysis, literature-review, scientific-writing).
