# Experiment 6: Is DNA shape redundant with sequence?

**Branch:** `exp/6-shape-redundancy`

## Question
The baseline shows shape alone ≈ sequence alone (ROC-AUC 0.939 vs 0.940) and shape adds little on top
(+0.004). Four checks make that claim fair and explain it:

| # | Check | Question |
|---|---|---|
| 1 | Fair comparison | The baseline's sequence model sees only the 15 bp core, but Deep DNAshape computes the core's shape from the full 29 bp (core + 7 bp flanks). Does sequence with the same 29 bp beat shape? |
| 2 | Neighbouring bases | Shape depends on neighbouring bases together. Do dinucleotide + trinucleotide features (each pair / triple of neighbouring bases at each position) match shape? |
| 3 | Learning curve | Does shape help when training data is scarce (shape as a physics-based summary)? |
| 4 | Hard cases | Is the shape gain larger for some PWM (position weight matrix) score ranges? |

## Method
- Same sites, negatives and chromosome split as `baseline/log_reg_baseline.py` (via `ctcf_dataset.py`):
  train 136,326 / validation 19,400 / test 17,368 sites (test chr6 + chr7).
- Logistic regression for every model, C (regularization strength) picked on the validation chromosomes
  from 0.01–10. Sequence features are 0/1 columns; shape values are used as they are
  (`checks/baseline_ablation.py`: scaling makes no difference).
- Differences between two models: paired bootstrap 95% CI (both models scored on the same 1,000
  resamples of the test sites). A CI that excludes 0 = a real difference.
- Learning curve: random training subsets of 0.5%–100% (3 subsets per size, 1 for 100%).
- Hard cases: test sites split into thirds by PWM score; ROC-AUC computed within each third.

## How to run
```bash
python experiments/exp6-shape-redundancy/redundancy.py               # ~20 min (the learning curve is most of it)
python experiments/exp6-shape-redundancy/redundancy.py --skip-curve  # checks 1, 2, 4 only (~5 min)
```

## Results
Files: `results/` (`models.csv`, `deltas.csv`, `gain_by_pwm.csv/.png`, `learning_curve.csv/.png`).

**All models (test chr6 + chr7)**

| Model | Features | Test ROC-AUC | Test accuracy |
|---|---|---|---|
| Sequence, core (15 bp) = baseline | 60 | 0.940 | 0.870 |
| Sequence, full (29 bp) | 116 | 0.943 | 0.869 |
| Shape | 189 | 0.939 | 0.861 |
| Sequence core + shape = baseline | 249 | 0.944 | 0.870 |
| Sequence full + shape | 305 | 0.945 | 0.872 |
| Sequence full + dinucleotides | 564 | 0.944 | 0.872 |
| Sequence full + di + trinucleotides | 2,292 | 0.945 | 0.868 |
| Sequence full + di + tri + shape | 2,481 | 0.946 | 0.869 |

**Checks 1–2: paired differences in test ROC-AUC**

| Question | Difference [95% CI] |
|---|---|
| Do the flanks help sequence? (29 bp − 15 bp) | +0.0030 [+0.0023, +0.0038] |
| Shape − 15 bp sequence (the baseline comparison) | −0.0014 [−0.0027, −0.0001] |
| **Shape − 29 bp sequence (fair comparison)** | **−0.0044 [−0.0057, −0.0033]** |
| Does shape add to 29 bp sequence? | +0.0022 [+0.0015, +0.0028] |
| Dinucleotides − shape | +0.0059 [+0.0047, +0.0071] |
| Di + trinucleotides − shape | +0.0067 [+0.0054, +0.0080] |
| **Does shape add to di + trinucleotides?** | **+0.0006 [+0.0002, +0.0010]** |

**Check 3: learning curve** (mean test ROC-AUC over the random subsets)

![learning curve](results/learning_curve.png)

| Training sites | Sequence 29 bp | Shape | Sequence 29 bp + shape | Sequence + di + tri |
|---|---|---|---|---|
| 682 (0.5%) | **0.911** | 0.909 | 0.905 | 0.874 |
| 2,727 (2%) | **0.935** | 0.929 | 0.933 | 0.916 |
| 13,633 (10%) | 0.942 | 0.937 | **0.943** | 0.937 |
| 136,326 (100%) | 0.943 | 0.939 | **0.945** | **0.945** |

**Check 4: gain by PWM score** (test sites in thirds; ROC-AUC within each third)

![gain by PWM score](results/gain_by_pwm.png)

| PWM third (n ≈ 5,790 each) | Bound share | + shape on 29 bp sequence | + di + tri on 29 bp sequence (instead) | + shape on di + tri |
|---|---|---|---|---|
| Low (−0.0 to 7.9) | 4% | −0.001 [−0.002, +0.001] | −0.004 [−0.008, −0.001] | +0.000 [−0.001, +0.001] |
| Middle (7.9 to 10.6) | 57% | +0.007 [+0.004, +0.011] | +0.008 [+0.002, +0.013] | +0.001 [−0.001, +0.003] |
| High (10.6 to 22.8) | 89% | +0.019 [+0.015, +0.023] | **+0.030** [+0.025, +0.036] | +0.004 [+0.001, +0.006] |

## Findings
1. **With a fair comparison, sequence beats shape.** Part of shape's apparent strength comes from the
   flanks: sequence on the same 29 bp beats shape by 0.004 ROC-AUC (CI excludes 0). The baseline claim
   "shape alone ≈ sequence alone" should be stated as "shape alone ≈ core sequence, slightly below
   sequence over the same 29 bp".
2. **Shape works because it encodes neighbouring-base interactions.** Dinucleotide + trinucleotide
   features beat shape (+0.007), and once they are in the model, shape adds only +0.0006. Shape is a
   compact (189 values vs 2,176) and interpretable summary of the same information, not new information.
3. **No small-data advantage.** At every training size, 29 bp sequence is as good as or better than
   shape; with < 3,000 sites, sequence alone is best. Shape is a better small-data summary than the
   2,292 k-mer features (which overfit with little data), but not better than plain sequence.
4. **Where shape helps, neighbouring bases help more.** Shape's gain is concentrated in high-PWM
   sites (+0.019), where the core motif is strong in both classes and the model must use finer
   detail. Dinucleotides + trinucleotides give a larger gain there (+0.030), and shape on top of them
   adds +0.004.

**Conclusion:** the small extra information in shape is information about **pairs and triples of
neighbouring bases** that a one-hot linear model cannot represent. A sequence model that can (k-mer
features here; HyenaDNA in Experiment 2) leaves almost nothing for shape to add. This matches
Experiments 1, 2 and 5.

**Limitations:** linear models only (a CNN learns neighbour interactions by itself, so it should behave
like the k-mer model); one TF; PWM thirds have very different class balances, so ROC-AUC values are only
comparable within a third, not across thirds.

## Status
Done.
