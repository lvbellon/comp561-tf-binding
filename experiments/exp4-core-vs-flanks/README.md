# Experiment 4: Core vs flanks (where does shape matter?)

**Priority:** should have (pick this one or Experiment 5). **Branch:** `exp/4-core-vs-flanks`

## Question
Is the shape information that separates bound from unbound sites in the 15 bp core motif, or in the flanking DNA? (Dror et al., *Genome Research* 2015: differences extend far beyond the core.)

## Method
1. **Longer windows needed.** The current pipeline keeps only the 15 bp core. Extract windows of e.g. core ± 50 bp, and run Deep DNAshape on them (it still needs +7 bp of extra context on each side).
2. Train logistic regression (and optionally the CNN) on shape over the whole window.
3. Importance per position:
   - SHAP (`shap` skill) with **negative sites as the background distribution**, so the explanation answers "what makes bound sites differ from look-alike unbound sites".
   - Group SHAP values by position (core vs left flank vs right flank) and by shape feature.
4. Simple check: shape-only models trained on core only vs flanks only vs both.

## How to run (two stages, Deep DNAshape in between)

Needs the pipeline outputs in `ctcf_data/` (`pos_data_with_dna_shapes.txt`, `neg_data_with_dna_shapes.txt`, the mask) in motif orientation, and `orig_data/hg19.2bit`. Sites come from `ctcf_dataset.py`, so they are the same as the baseline's.

```bash
# 1. windows of core +/- 50 bp (+7 bp padding for Deep DNAshape) -> 129 bp
python experiments/exp4-core-vs-flanks/make_windows.py --n-per-class 10000 --flank 50

# 2. run Deep DNAshape on   experiments/exp4-core-vs-flanks/cache/deep_dnashape_input.txt
#    put the 13 shape_output_<Feature>.txt files in   experiments/exp4-core-vs-flanks/cache/shape_data/

# 3. analysis
python experiments/exp4-core-vs-flanks/core_vs_flanks.py
```

## What the analysis does

| Part | Method |
|---|---|
| Region ablation | Logistic regression on shape from one region only: core, left flank, right flank, both flanks, all, and flank distance bins (1–10, 11–25, 26–50 bp). Paired bootstrap for all − core and flanks − core |
| Sequence control | The same regions with one-hot **sequence**. If flank shape helps but flank sequence helps as much, the signal may be composition (e.g. GC content), not shape |
| SHAP | On the "shape, all" model. Exact for logistic regression: φ = w · (x − mean of training negatives), identical to `shap.LinearExplainer` with negatives as background, so it answers "what makes bound sites differ from look-alike unbound sites". Importance = mean \|φ\| over test positives |

Sites are in motif orientation, so negative offsets are always upstream of the motif. CTCF has a known upstream motif module roughly 20 bp before the core, so a left-flank signal there would be a sensible, citable finding.

**Reading the SHAP summary:** compare regions per position (mean and peak), never summed per region. A flank has hundreds of features, so summed noise would make an empty flank look important (this happened in the synthetic test before it was fixed).

## Outputs (`results/`)

`region_ablation.csv`, `deltas.csv`, `shap_by_position.csv`, `region_ablation.png` (forest plot, shape vs sequence per region), `shap_by_position.png` (importance per position + feature × position heat map, core shaded).

## Validated on synthetic data

Planted: MGW at core +5 and Roll at −20 (upstream) separate bound from unbound; right flank and sequence carry nothing. Also checked: window extraction with a fake genome (centre matches, mismatches and chromosome edges dropped), and our SHAP formula against `shap.LinearExplainer` (equal).

| Region | Shape ROC-AUC | Sequence ROC-AUC | Expected |
|---|---|---|---|
| core | 0.72 | 0.46 | shape signal ✅ |
| left flank | 0.68 | 0.53 | shape signal ✅ |
| right flank | 0.50 | 0.45 | nothing ✅ |
| flanks 11–25 bp | 0.68 | 0.51 | contains −20 ✅ |
| flanks 1–10 / 26–50 bp | 0.52 / 0.52 | 0.47 / 0.49 | nothing ✅ |

SHAP's two highest positions were exactly MGW @ +5 and Roll @ −20.

## Results: 7 bp flanks (`core_vs_flanks_7bp.py`, no new Deep DNAshape run)

The main pipeline already computes shape at all 29 positions of each site (core 15 bp + 7 bp on each
side) but keeps only the core (`integrate_shapes_into_df.py` drops 7 values on each side). This version
uses the dropped flank values from the raw outputs (`ctcf_data/pos_shape_data/`, `neg_shape_data/`),
for **all** sites (train 136,326 / test 17,368), with the same split as the baseline.

```bash
python experiments/exp4-core-vs-flanks/core_vs_flanks_7bp.py --raw ctcf_data   # ~10 min
```

Check: the core part of the raw files equals the 189 shape values of the main data exactly
(max difference 0), so rows and positions line up.

Files: `results_7bp/` (`models.csv`, `deltas.csv`, `per_position.csv`, `per_position.png`).

**Region ablation (logistic regression, test chr6 + chr7)**

| Model | Features | Test ROC-AUC | Test accuracy |
|---|---|---|---|
| Shape: core (= baseline) | 189 | 0.939 | 0.860 |
| Shape: left flank (positions 1–7) | 91 | 0.654 | 0.610 |
| Shape: right flank (positions 23–29) | 91 | 0.624 | 0.589 |
| Shape: both flanks | 182 | 0.678 | 0.627 |
| Shape: core + flanks | 371 | 0.941 | 0.864 |
| Sequence: core (15 bp) | 60 | 0.940 | 0.870 |
| Sequence: 29 bp | 116 | 0.943 | 0.869 |
| Sequence 29 bp + shape core | 305 | 0.945 | 0.871 |
| Sequence 29 bp + shape core + flanks | 487 | 0.945 | 0.870 |

**Paired differences in test ROC-AUC [95% CI]**

| Question | Difference |
|---|---|
| Does flank shape add to core shape? | +0.0027 [+0.0020, +0.0035] |
| Flank shape alone vs core shape | −0.260 [−0.269, −0.252] |
| Left vs right flank | +0.030 [+0.020, +0.041] |
| **Does flank shape add on top of 29 bp sequence + core shape?** | **−0.0001 [−0.0004, +0.0003]** |
| Does all shape (core + flanks) add to 29 bp sequence? | +0.0022 [+0.0014, +0.0029] |

**Shape at one position alone** (all 13 features at that position; window position = motif position + 7)

![per position](results_7bp/per_position.png)

**Findings**
1. **The information is in the core, at its centre.** Shape at single positions peaks at window positions
   12–15 (= motif positions 5–8, ROC-AUC 0.71–0.74): the same hotspot the counterfactuals found
   (Experiment 5). Flank positions reach at most 0.63, and fall off with distance from the core.
2. **Flank shape adds a little to core shape (+0.003), but nothing once the flank sequence is in the
   model (−0.0001, CI includes 0).** The flank shape carries flank-sequence information, not extra
   shape information. Same pattern as Experiments 2 and 6.
3. The left (upstream) flank is somewhat more informative than the right (+0.03).

**Caveats:** Deep DNAshape (layer 7) computes each position's shape from ±7 bp of sequence, so shape at
flank positions next to the core partly reflects the core bases. This explains part of the decay with
distance. The outermost positions are computed with padding (less context). Only 7 bp of flank:
CTCF's upstream motif module (~20 bp upstream) is outside this window. Longer flanks (the 129 bp plan
above) are future work.

## Status
| Step | Status |
|---|---|
| 7 bp version (`core_vs_flanks_7bp.py`) | **Done** (results above) |
| 57 bp version: code | Written, tested on synthetic data (table above) |
| `make_windows.py` on real data | ✅ Tested: 20,000 windows of 129 bp, 0 mismatches against hg19, 0 with N |
| Deep DNAshape on `cache/deep_dnashape_input.txt` | Not run (future work). Colab needs `--batch_size 1024` or less on 129 bp windows; 32768 runs out of memory |
| `core_vs_flanks.py` | After Deep DNAshape |
