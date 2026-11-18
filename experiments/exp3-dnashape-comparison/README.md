# Experiment 3: Old vs new shape (pentamer DNAshape vs Deep DNAshape)

**Priority:** optional. **Branch:** `exp/3-dnashape-comparison`

## Question
Does flanking-aware shape prediction (Deep DNAshape, 2024) help binding prediction more than the classic pentamer lookup (DNAshape, 2013)?

## Method
1. The pipeline already computes **Deep DNAshape** features.
2. Add **pentamer DNAshape** features for the same sites: download from rohsdb.cmb.usc.edu or compute with DNAshapeR (pentamer table lookup).
3. Same logistic regression and chromosome split as `baseline/log_reg_baseline.py`; compare shape-only and PWM + shape for both shape sources. Use only the 4 features both methods share (MGW, ProT, Roll, HelT) for a fair comparison, then all features.

## Outputs
- ROC-AUC / PR-AUC with 95% CIs per shape source.
- Correlation between the two shape sources per feature.

## Status
Not started.
