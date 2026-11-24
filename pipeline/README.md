# Data pipeline

Builds the dataset used by `ctcf_dataset.py`, the baseline and every experiment. Run every command **from
the repository root**. Inputs go in `orig_data/`, outputs in `ctcf_data/` (both ignored by git); see the
main `README.md` for the input files.

**Motif orientation:** every sequence (positives and negatives) is in motif orientation. Sites whose CTCF
motif is on the '−' strand are reverse-complemented, so the motif reads the same direction in every row.
- Positives: `positives/get_ctcf_binds_7leadtrail.py` uses the Factorbook strand.
- Negatives: `negatives/process_reg_regions_for_negatives.py` saves the strand with the best PWM score (a
  `strand` column), and `negatives/get_neg_site_seqs_with-7bp_flanks.py` reverse-complements the '−' ones.
- The negative file has one extra column (`strand`), so the sequence is in column 5 and the shapes start
  at column 6.

| Folder / file | Step |
|---|---|
| `positives/` | Bound sites: Factorbook CTCF sites with 7 bp flanks; mask of the sites inside GM12878 active regions |
| `negatives/` | Unbound look-alikes: high PWM scores in GM12878 active regions, not overlapping any CTCF site |
| `get_dnashape_input.py`, `integrate_shapes_into_df.py` | Write the 29 bp sequences for Deep DNAshape; join its 13 outputs back to the sites |
| `orient_existing_shapes.py` | Shortcut for older '+' strand files (below) |

## 1. Positives

Sequences of the CTCF binding sites with 7 bp leading and trailing flanks, in motif orientation:
```bash
python pipeline/positives/get_ctcf_binds_7leadtrail.py --genome "orig_data/hg19.2bit" --input "orig_data/factorbookMotifPos.txt" --output "ctcf_data/ctcf_binding_7_leadtrail.txt"
```
Just the sequences, as input for Deep DNAshape:
```bash
python pipeline/get_dnashape_input.py --input "ctcf_data/ctcf_binding_7_leadtrail.txt" --output "ctcf_data/pos_deep_dnashape_input.txt"
```
Run `ctcf_data/pos_deep_dnashape_input.txt` through Deep DNAshape (Colab) to get `ctcf_data/pos_shape_data/`.

Join Deep DNAshape's outputs to the sites:
```bash
python pipeline/integrate_shapes_into_df.py --data "ctcf_data/ctcf_binding_7_leadtrail.txt" --preds "ctcf_data/pos_shape_data" --output "ctcf_data/pos_data_with_dna_shapes.txt"
```

## 2. Negatives

Sequences of all GM12878 regulatory regions (with 7 bp flanks):
```bash
python pipeline/negatives/get_reg_region_seqs.py --genome "orig_data/hg19.2bit" --input "orig_data/wgEncodeRegTfbsClusteredV3.GM12878.merged.bed" --output "ctcf_data/reg_region_seqs.txt"
```
Negatives = highest-scoring regions under the CTCF PWM; overlaps with positive sites and with already
chosen negatives are discarded:
```bash
python pipeline/negatives/process_reg_regions_for_negatives.py --motif_pwm "orig_data/factorbookMotifPwm.txt" --tf "CTCF" --reg_regions "ctcf_data/reg_region_seqs.txt" --pos_sites "ctcf_data/ctcf_binding_7_leadtrail.txt" --output "ctcf_data/negative_ctcf_sites.txt" --target_count 160000
```
The negative site sequences with 7 bp flanks:
```bash
python pipeline/negatives/get_neg_site_seqs_with-7bp_flanks.py --genome "orig_data/hg19.2bit" --input "ctcf_data/negative_ctcf_sites.txt" --output "ctcf_data/neg_ctcf_sites_7bp_flanks.txt"
```
Just the sequences, as input for Deep DNAshape:
```bash
python pipeline/get_dnashape_input.py --input "ctcf_data/neg_ctcf_sites_7bp_flanks.txt" --output "ctcf_data/neg_deep_dnashape_input.txt"
```
Run `ctcf_data/neg_deep_dnashape_input.txt` through Deep DNAshape (Colab) to get `ctcf_data/neg_shape_data/`.

Join Deep DNAshape's outputs to the negative sites:
```bash
python pipeline/integrate_shapes_into_df.py --data "ctcf_data/neg_ctcf_sites_7bp_flanks.txt" --preds "ctcf_data/neg_shape_data" --output "ctcf_data/neg_data_with_dna_shapes.txt"
```

## 3. Mask of positives inside GM12878 active regions

```bash
python pipeline/positives/get_reg_region_containment_mask.py --input "ctcf_data/ctcf_binding_7_leadtrail.txt" --regions "orig_data/wgEncodeRegTfbsClusteredV3.GM12878.merged.bed" --output "ctcf_data/ctcf_binding_7_leadtrail_pos_in_reg_region_mask.txt"
```

## 4. Baseline

Run `baseline/log_reg1_baseline.ipynb` (open it from inside `baseline/`: it reads `..\ctcf_data\`). The
full baseline uses the same sites and split as the notebook, plus a PWM-score baseline and ROC-AUC / PR-AUC
with 95% confidence intervals (writes `baseline/baseline_results.csv`):
```bash
python baseline/log_reg_baseline.py
```

## Shortcut: older '+' strand files (no Deep DNAshape re-run)

If you have the old '+' strand files `ctcf_data/pos_data_with_dna_shapes.txt` and
`ctcf_data/neg_data_with_dna_shapes.txt`, run
```bash
python pipeline/orient_existing_shapes.py
```
It writes `ctcf_data/pos_data_with_dna_shapes_motif.txt` and `ctcf_data/neg_data_with_dna_shapes_motif.txt`.
This is exact because Deep DNAshape is strand-symmetric (`checks/deepdnashape_strand_test.py`): for '−'
sites it reverses each shape feature and flips the sign of shear, buckle, shift and tilt. Then rename the
two `*_motif.txt` files to `pos_data_with_dna_shapes.txt` / `neg_data_with_dna_shapes.txt` (keep the old
ones somewhere else). The mask file does not change. Never run it on files that are already oriented (it
refuses).
