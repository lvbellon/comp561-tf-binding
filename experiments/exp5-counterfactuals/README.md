# Experiment 5: Counterfactuals (what shape change would make a site "bound"?)

**Priority:** should have (pick this one or Experiment 4). **Branch:** `exp/5-counterfactuals`

## Question
For an unbound look-alike site, what is the smallest change in DNA shape that makes the model predict "bound"?

## Method
1. Train the shape classifier: logistic regression on shape from `baseline/log_reg_baseline.py` (test ROC-AUC 0.939), or a small MLP. Load sites through `ctcf_dataset.py`. Shape is in motif orientation, so "position 5" is the same motif position in every site.
   - For logistic regression the smallest change has a closed form (move along the weight vector), a useful sanity check for DiCE's output.
2. For negative sites (test chromosomes only), generate counterfactuals with **DiCE** (Mothilal et al., FAT* 2020; Wachter et al. 2018):
   - only shape features may change,
   - keep changes small and sparse (few positions / features),
   - keep values inside the observed range of each feature.
3. Summarize which features and positions change most often (e.g. "widen the minor groove at positions 4–6").
4. Sanity check: are the counterfactual shapes physically plausible? Compare with the shape of real positives.

## Outputs
- Heat map: how often each (feature, position) is changed in counterfactuals.
- 2–3 example sites with original vs counterfactual shape profiles.

## Status
Not started. Data on `main` is ready.
