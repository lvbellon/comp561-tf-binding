# Experiment 3: Old vs new shape (pentamer DNAshape vs Deep DNAshape)

**Branch:** `exp/3-dnashape-comparison`

## Question
Does flanking-aware shape prediction (Deep DNAshape, 2024) help binding prediction more than the classic
pentamer lookup (DNAshape, Zhou et al. 2013, the table behind DNAshapeR)?

## Method
- **Pentamer DNAshape** (`pentamer_shape.py`): a Python re-implementation of DNAshapeR's `getShape()` for
  the 4 classic features, MGW (minor groove width), ProT (propeller twist), Roll and HelT (helix twist),
  following its C++ source. No R needed. The lookup table (`QueryTable[]` in DNAshapeR's
  `src/TableCompiler.cpp`) is downloaded once into the experiment cache; it is GPL, so it is not copied
  into this repository.
  - Checked against DNAshapeR's own example output (`SingleSeqsample.fa.MGW`) and for strand symmetry
    (`python experiments/exp3-dnashape-comparison/pentamer_shape.py`).
  - Computed on the `sequence` column (29 bp, already in motif orientation); kept over the 15 bp core,
    the same positions as the main data (15 positions for MGW and ProT, 14 steps for Roll and HelT).
- **Deep DNAshape**: the pipeline's features (all 13, or the same 4).
- Same sites and split as the baseline (`ctcf_dataset.py`; test chr6 + chr7). Logistic regression,
  features standardized (pentamer values are in physical units, Deep DNAshape values are normalized, so
  the same C would mean different penalties); C picked on validation from 0.01–10.
- PWM (position weight matrix) score: log-odds of the 15 bp core (Factorbook CTCF PWM), computed from the
  sequence (never the `score` column, which leaks the label).
- Differences: paired bootstrap 95% CI (1,000 resamples of the test sites). A CI that excludes 0 = a real
  difference.

## How to run
```bash
python experiments/exp3-dnashape-comparison/compare.py     # ~5 min
```

## Results
Files: `results/` (`correlation.csv`, `models.csv`, `deltas.csv`).

**The two shape sources agree closely** (Pearson correlation over all core positions of all sites)

| Feature | Pearson r |
|---|---|
| MGW | 0.932 |
| ProT | 0.988 |
| Roll | 0.987 |
| HelT | 0.993 |

**All models (test chr6 + chr7)**

| Model | Features | Test ROC-AUC | Test PR-AUC | Test accuracy |
|---|---|---|---|---|
| Pentamer, 4 features | 58 | 0.883 | 0.873 | 0.797 |
| Deep DNAshape, 4 features | 58 | 0.879 | 0.869 | 0.794 |
| Deep DNAshape, 13 features | 189 | 0.939 | 0.930 | 0.860 |
| PWM score | 1 | 0.917 | 0.907 | 0.821 |
| PWM + pentamer 4 | 59 | 0.937 | 0.926 | 0.861 |
| PWM + Deep DNAshape 4 | 59 | 0.938 | 0.926 | 0.861 |
| PWM + Deep DNAshape 13 | 190 | 0.943 | 0.933 | 0.867 |
| Sequence, 29 bp | 116 | 0.943 | 0.933 | 0.869 |
| Sequence 29 bp + pentamer 4 | 174 | 0.944 | 0.936 | 0.870 |
| Sequence 29 bp + Deep DNAshape 4 | 174 | 0.944 | 0.936 | 0.870 |
| Sequence 29 bp + Deep DNAshape 13 | 305 | 0.945 | 0.937 | 0.871 |

**Paired differences (test ROC-AUC)**

| Question | Δ ROC-AUC [95% CI] |
|---|---|
| Deep vs pentamer, 4 shared features, shape only | −0.0038 [−0.0062, −0.0013] |
| Deep vs pentamer, with the PWM score | +0.0002 [−0.0005, +0.0008] |
| Pentamer shape added to the PWM score | +0.021 [+0.018, +0.023] |
| Deep DNAshape (4) added to the PWM score | +0.021 [+0.019, +0.023] |
| Deep DNAshape: 13 features vs 4 | +0.060 [+0.056, +0.063] |
| Pentamer shape on top of 29 bp sequence | +0.0015 [+0.0010, +0.0020] |
| Deep DNAshape (13) on top of 29 bp sequence | +0.0025 [+0.0017, +0.0032] |

## Conclusions
1. **Deep DNAshape's wider context does not help.** On the 4 shared features, pentamer shape is slightly
   better alone (+0.004) and equal with the PWM score. The two sources are almost the same signal
   (r 0.93–0.99).
2. **The feature set matters, not the predictor.** The 9 extra Deep DNAshape features (Shear, Stretch,
   Stagger, Buckle, Opening, Shift, Slide, Rise, Tilt) add +0.060 over the classic 4.
3. **The related-work result is reproduced:** shape improves over the PWM score (+0.021 for both sources),
   as in Mathelier et al. 2016 (see Experiment 9 for their full method).
4. **That gain mostly vanishes once sequence is in the model:** on top of the 29 bp sequence, shape adds
   +0.0015 (pentamer) to +0.0025 (Deep DNAshape 13), the same small gain as in Experiment 6.
