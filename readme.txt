#MOTIF ORIENTATION:
#  every sequence (positives AND negatives) is in motif orientation: sites whose CTCF motif is on the
#  '-' strand are reverse-complemented, so the motif reads the same direction in every row.
#  positives: get_ctcf_binds_7leadtrail.py uses the Factorbook strand
#  negatives: non_binding_samples_ctcf/process_reg_regions_for_negatives.py saves the best-scoring PWM strand
#             (new 'strand' column), non_binding_samples_ctcf/get_neg_site_seqs_with-7bp_flanks.py flips the '-' ones
#  Run every command from the repo root. Inputs go in orig_data/, outputs in ctcf_data/ (both ignored by git).
#  -> after this change, re-run everything below, including Deep DNAshape for both classes.
#  -> the negative file has one extra column (strand), so the notebook now reads the sequence at column 5
#     and the shapes from column 6.
#
#SHORTCUT (no Deep DNAshape re-run): if you already have the OLD '+' strand files
#  ctcf_data/pos_data_with_dna_shapes.txt and ctcf_data/neg_data_with_dna_shapes.txt, run
#
#      python orient_existing_shapes.py
#
#  It writes ctcf_data/pos_data_with_dna_shapes_motif.txt and ctcf_data/neg_data_with_dna_shapes_motif.txt.
#  This is exact because Deep DNAshape is strand-symmetric (checks/deepdnashape_strand_test.py): for '-' sites
#  it reverses each shape feature and flips the sign of shear, buckle, shift and tilt. Then rename the two
#  *_motif.txt files to pos_data_with_dna_shapes.txt / neg_data_with_dna_shapes.txt (keep the old ones
#  somewhere else) and run baseline/log_reg1_baseline.ipynb. The mask file does not change.

#get sequences for ctcf binding spots with 7 leading and trailing BPs, in motif orientation

python get_ctcf_binds_7leadtrail.py --genome "orig_data/hg19.2bit" --input "orig_data/factorbookMotifPos.txt" --output "ctcf_data/ctcf_binding_7_leadtrail.txt"

#get just the sequences of teh above file to feed into Deep DNAshape

python get_dnashape_input.py --input "ctcf_data/ctcf_binding_7_leadtrail.txt" --output "ctcf_data/pos_deep_dnashape_input.txt"


Run `ctcf_data/pos_deep_dnashape_input.txt` through Colab notebook to get `ctcf_data/pos_shape_data`


#integrate Deep DNAshape's outputs into the sequence dataframe

python integrate_shapes_into_df.py --data "ctcf_data/ctcf_binding_7_leadtrail.txt" --preds "ctcf_data/pos_shape_data" --output "ctcf_data/pos_data_with_dna_shapes.txt"

#get sequences for all regulatory regions (including 7bp trailing and leading)

python non_binding_samples_ctcf/get_reg_region_seqs.py --genome "orig_data/hg19.2bit" --input "orig_data/wgEncodeRegTfbsClusteredV3.GM12878.merged.bed" --output "ctcf_data/reg_region_seqs.txt"

#get negatives based on highest scoring regions using CTCF PWM. Discard overlaps with positive regions and overlaps with chosen negative regions

python non_binding_samples_ctcf/process_reg_regions_for_negatives.py --motif_pwm "orig_data/factorbookMotifPwm.txt" --tf "CTCF" --reg_regions "ctcf_data/reg_region_seqs.txt" --pos_sites "ctcf_data/ctcf_binding_7_leadtrail.txt" --output "ctcf_data/negative_ctcf_sites.txt" --target_count 160000

#get the actual negative site sequence with 7bp leading and trailing flanks

python non_binding_samples_ctcf/get_neg_site_seqs_with-7bp_flanks.py --genome "orig_data/hg19.2bit" --input "ctcf_data/negative_ctcf_sites.txt" --output "ctcf_data/neg_ctcf_sites_7bp_flanks.txt"

#get just the sequence column to feed into deep dnashape

python get_dnashape_input.py --input "ctcf_data/neg_ctcf_sites_7bp_flanks.txt" --output "ctcf_data/neg_deep_dnashape_input.txt"


Run `ctcf_data/neg_deep_dnashape_input.txt` through Colab notebook to get `ctcf_data/neg_shape_data`

#integrate deep dnashape output into negative site sequences df

python integrate_shapes_into_df.py --data "ctcf_data\neg_ctcf_sites_7bp_flanks.txt" --preds "ctcf_data/neg_shape_data" --output "ctcf_data/neg_data_with_dna_shapes.txt"

#get a mask of all positive ctcf binding sites that are contained in the regulatory region 

python positive_strand/get_reg_region_containment_mask.py --input "ctcf_data/ctcf_binding_7_leadtrail.txt" --regions "orig_data/wgEncodeRegTfbsClusteredV3.GM12878.merged.bed" --output "ctcf_data/ctcf_binding_7_leadtrail_pos_in_reg_region_mask.txt"


Run baseline/log_reg1_baseline.ipynb (open it from inside baseline/: it reads ..\ctcf_data\)

#full baseline: same sites and split as the notebook, plus a PWM-score baseline and ROC-AUC / PR-AUC
#with 95% confidence intervals (writes baseline/baseline_results.csv)

python baseline/log_reg_baseline.py