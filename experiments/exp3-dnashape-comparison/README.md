# Experiment 3: Old vs new shape (pentamer DNAshape vs Deep DNAshape)

**Priority:** optional. **Branch:** `exp/3-dnashape-comparison`

## Question
Does flanking-aware shape prediction (Deep DNAshape, 2024) help binding prediction more than the classic pentamer lookup (DNAshape, 2013)?

## Method
1. The pipeline already computes **Deep DNAshape** features.
2. Add **pentamer DNAshape** features for the same sites. Easiest and safest: compute them with DNAshapeR (pentamer table lookup) directly on the `sequence` column, which is already in motif orientation.
   - If you use the genome-wide rohsdb tracks instead: they are on the genome '+' strand, so '-' sites must be reversed (with the sign flips listed in `orient_existing_shapes.py`, after checking they hold for pentamer DNAshape too).
   - Load sites through `ctcf_dataset.py`, so the sites and split are the baseline's.
3. Same logistic regression and chromosome split as `baseline/log_reg_baseline.py`; compare shape-only and PWM + shape for both shape sources. Use only the 4 features both methods share (MGW, ProT, Roll, HelT) for a fair comparison, then all features.

## Outputs
- ROC-AUC / PR-AUC with 95% CIs per shape source.
- Correlation between the two shape sources per feature.

## Status
Not started (optional). Data on `main` is ready. Reference numbers from `baseline/log_reg_baseline.py` (Deep DNAshape, all 13 features): shape ROC-AUC 0.939, PWM + shape 0.943.
