# comp561-tf-binding

COMP 561 Project 3.1: predicting CTCF binding from DNA shape (GM12878, hg19).

## Data (not in git, put these in `data/`)

| File | Source |
|---|---|
| `hg19.2bit` | https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.2bit |
| `factorbookMotifPos.txt.gz`, `factorbookMotifPwm.txt.gz` | UCSC hg19 database (Factorbook tables) |
| `wgEncodeRegTfbsClusteredV3.GM12878.merged.bed.gz` | Project description |

Python packages: `pandas numpy scikit-learn intervaltree twobitreader` (plus `torch` for the old notebook).

## Pipeline (run from the repo root unless noted)

| # | Step | Command | Output |
|---|---|---|---|
| 1 | All CTCF sites + 7 bp flanks, genomic orientation | `python get_ctcf_binds_7leadtrail.py` | `ctcf_binding_7_leadtrail.txt` |
| 2 | Put positives in motif orientation | `python positive_strand/convert_to_pos_strands.py` | `positive_strand/ctcf_binding_7_leadtrail_pos.txt` |
| 3 | Keep positives inside GM12878 regions, remove overlaps | `python positive_strand/filter_positives.py` | `positive_strand/ctcf_binding_7_leadtrail_pos_filtered.txt` |
| 4 | GM12878 region sequences | `python non_binding_samples_ctcf/get_reg_region_seqs.py` | `non_binding_samples_ctcf/reg_region_seqs.txt` |
| 5 | Pick negatives (PWM look-alikes, no CTCF site), records best strand | run `non_binding_samples_ctcf/process2.ipynb` | `non_binding_samples_ctcf/negative_ctcf_sites.txt` |
| 6 | Negative sequences + flanks, motif orientation | `python non_binding_samples_ctcf/get_neg_site_seqs_with-7bp_flanks.py` | `non_binding_samples_ctcf/neg_ctcf_sites_7bp_flanks.txt` |
| 7 | Deep DNAshape input files | `python get_dnashape_input.py <sites file> <output>` (once per class, see the script) | `*/deep_dnashape_input.txt` |
| 8 | Run Deep DNAshape on each input | external tool | `*/shape_data/shape_output_<Feature>.txt` |
| 9 | Merge shapes into the site table | `python integrate_shapes_into_df.py pos` and `... neg` | `*/data_with_dna_shapes.txt` |
| 10 | Reorder shape columns | `python positive_strand/rearrange_cols.py pos` and `... neg` | `*/rearranged_data_with_dna_shapes.txt` |
| 11 | Baselines (chromosome hold-out, ROC-AUC / PR-AUC) | `python baseline/log_reg_baseline.py` | `baseline/baseline_results.csv` |

## Design decisions

- **Orientation:** both classes are stored in motif orientation. Positives use the Factorbook strand, negatives the strand where the PWM scores best.
- **Positives** are restricted to sites inside GM12878 regions, because negatives come only from those regions. Overlapping positives are removed (highest score kept).
- **Negatives** exclude every known CTCF site (the unfiltered positive file).
- **Evaluation:** whole chromosomes are held out (test: chr6, chr7; validation: chr8, chr9, chrX). Never use a random split, because nearby sites leak.
- `baseline/log_reg1.ipynb` is the first exploration and is superseded by `baseline/log_reg_baseline.py`.
