import argparse
from twobitreader import TwoBitFile

parser = argparse.ArgumentParser()

parser.add_argument("--genome", default="orig_data/hg19.2bit")
parser.add_argument("--input", default="ctcf_data/negative_ctcf_sites.txt")
parser.add_argument("--output", default="ctcf_data/neg_ctcf_sites_7bp_flanks.txt")

args = parser.parse_args()

genome_path = args.genome
input_file = args.input
output_file = args.output

genome = TwoBitFile(genome_path)

def reverse_complement(seq):
    translat = str.maketrans('ATCGatcgNn', 'TAGCtagcNn')
    return seq.translate(translat)[::-1]

count = 0
with open(input_file, 'r') as fin, open(output_file, 'w') as fout:
    # same layout as the positives: sequence in MOTIF orientation, 'strand' = best PWM strand
    fout.write("chrom\tstart\tend\tscore\tstrand\tsequence\n")
    
    for i, line in enumerate(fin):
        if i == 0:
            continue
        if not line.strip():
            continue
        parts = line.strip().split()
        if len(parts) < 5:
            raise ValueError("negative_ctcf_sites.txt needs a 'strand' column: "
                             "re-run process_reg_regions_for_negatives.py")

        chrom, start_str, end_str, score, strand = parts[0], parts[1], parts[2], parts[3], parts[4]
        
        orig_start = int(start_str)
        orig_end = int(end_str)
        
        # fetch_start = orig_start - 7 #leading flank of 7bp for deep DNAshape
        # fetch_end = orig_end + 7 #trailing flank of 7bp for deep DNAshape

        chrom_seq = genome[chrom]

        fetch_start = max(0, orig_start - 7) #leading flank of 7bp for deep DNAshape
        fetch_end = min(len(chrom_seq), orig_end + 7) #trailing flank of 7bp for deep DNAshape

        seq = chrom_seq[fetch_start:fetch_end]
                    
        seq = seq.upper()

        # motif orientation: flip windows whose best PWM match is on the '-' strand
        if strand == '-':
            seq = reverse_complement(seq)

        fout.write(f"{chrom}\t{orig_start}\t{orig_end}\t{score}\t{strand}\t{seq}\n")
        count += 1
        
        if count % 1000 == 0:
            print(f"Processed {count} rows...")

print(f"Done! Extracted {count} active regulatory regions locally in seconds into {output_file}")