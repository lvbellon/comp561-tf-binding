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

## Status
| Step | Status |
|---|---|
| Code | Written, tested on synthetic data (table above) |
| `make_windows.py` on real data | ✅ Tested: 20,000 windows of 129 bp, 0 mismatches against hg19, 0 with N |
| Deep DNAshape on `cache/deep_dnashape_input.txt` | **Next** (Colab, same notebook as the main pipeline). The windows are already in motif orientation, so no conversion afterwards |
| `core_vs_flanks.py` | After Deep DNAshape |

Reference from `baseline/log_reg_baseline.py` (core only, 15 bp): shape ROC-AUC 0.939. The "core" row of the region ablation should land close to it.
