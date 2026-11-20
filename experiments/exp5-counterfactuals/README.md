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

## How to run

```bash
pip install dice-ml
python experiments/exp5-counterfactuals/counterfactuals.py --n-queries 300   # ~32 min (DiCE), greedy < 1 s
python experiments/exp5-counterfactuals/base_check.py                        # follow-up: shear vs base
```

| Script | What it does |
|---|---|
| `counterfactuals.py` | Shape-only logistic regression (same sites/split as the baseline); counterfactuals for unbound test sites with **DiCE** (random + post-hoc sparsity) and a **greedy closed form** (sparsest exact counterfactual for logistic regression); change frequency per feature × motif position; plausibility check against real sites |
| `base_check.py` | For motif positions 5–8: base frequency by class and how much of Shear the base alone explains |

Both methods only change shape and stay inside the 1st–99th percentile of each feature on training sites; a counterfactual must reach P(bound) ≥ 0.55.

## Results (300 unbound test sites, chr6 + chr7, correctly called unbound)

Files: `results/` (`counterfactual_summary.csv`, `change_frequency.csv/.png`, `counterfactuals_<method>.csv`, `example_profiles.png`, `base_check.csv`).

![change frequency](results/change_frequency.png)

| | Greedy (closed form) | DiCE |
|---|---|---|
| Counterfactuals found / prediction flipped | 300 / 300 | 300 / 300 |
| Shape values changed (median) | **1** (231 sites: 1, 65: 2, 4: 3) | 2 |
| Total change (median, in SDs) | 1.8 | 4.2 |
| Most changed (share of counterfactuals) | Tilt @6 40%, Shear @7 35%, Shear @5 11%, Buckle @7 11%, Roll @5 8%, Opening @8 7% | Shear @7 22%, Roll @5 17%, Tilt @6 15%, Shear @5 10%, Opening @8 8% |
| Distance to nearest real site: query → counterfactual (median) | 6.1 → 6.5 | 6.1 → 7.2 |
| Bound share among the 10 nearest real sites: query → counterfactual | 0.29 → 0.32 | 0.29 → 0.33 |

**The shape changes are base changes in disguise** (`base_check.py`, training sites):

| Motif position | Shear explained by the base alone | Bound sites | Unbound look-alikes |
|---|---|---|---|
| 5 | 98% | C 99% | C 82% (A/G/T 18%) |
| 6 | 99% | C 58%, A 29% | C 64%, A 14% |
| 7 | 100% | C 64%, T 34% (A/G 2%) | C 57%, T 21%, **A/G 21%** |
| 8 | 98% | C 100% | C 87% |

Mean Shear by base: C 0.39–0.43 (highest), A 0.13–0.16, T −0.11 to −0.19, G −0.37 to −0.39.

**Findings**
1. **Very small shape changes flip the model:** most unbound sites need only **one** shape value changed (greedy), always in the central motif region, **positions 5–8**. Both methods agree on the same hotspot.
2. **The requested shape changes are base changes in disguise.** Shear at these positions is 98–100% determined by the base, and the counterfactuals push it *up*, i.e. towards a **C**: exactly the consensus base that 99–100% of bound sites have at positions 5 and 8, and that separates bound from unbound at position 7 (A/G in 21% of unbound vs 2% of bound sites).
3. **Counterfactual shapes do not look like real bound DNA:** they move slightly *away* from real sites (nearest-real distance 6.1 → 6.5–7.2) and their real neighbours stay mostly unbound (bound share 0.29 → 0.32). A single shape value is enough to flip a linear model, but real bound sites differ in many coordinated shape values, because these come from the sequence.

**Conclusion:** the model's "shape" decision is anchored on a few motif positions (5–8), and what it asks for there is a sequence change (the consensus C). This agrees with Experiments 1–2: for CTCF, shape carries the same information as the sequence that produces it.

**Limitations:** linear classifier (DiCE on a non-linear model could find different changes); shape values are treated as independent (a real base change moves several shape features at once); one TF.

## Status
Done (300 queries).
