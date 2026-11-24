from twobitreader import TwoBitFile
import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--genome", default="orig_data/hg19.2bit")
parser.add_argument("--input", default="orig_data/wgEncodeRegTfbsClusteredV3.GM12878.merged.bed")
parser.add_argument("--output", required=True) #ctcf_data/reg_region_seqs.txt

args = parser.parse_args()

genome_path = args.genome
input_file = args.input
output_file = args.output

genome = TwoBitFile(genome_path)

count = 0
with open(input_file, 'r') as fin, open(output_file, 'w') as fout:
    fout.write("chrom\tstart\tend\tsequence\n")

    total_len = 0
    
    for line in fin:
        if not line.strip():
            continue
        parts = line.strip().split()
        if len(parts) < 3:
            continue
        
        chrom, start_str, end_str = parts[0], parts[1], parts[2]
        
        orig_start = int(start_str)
        orig_end = int(end_str)
        
        # fetch_start = orig_start - 7 #leading flank of 7bp for deep DNAshape
        # fetch_end = orig_end + 7 #trailing flank of 7bp for deep DNAshape

        chrom_seq = genome[chrom]

        fetch_start = max(0, orig_start - 7) #leading flank of 7bp for deep DNAshape
        fetch_end = min(len(chrom_seq), orig_end + 7) #trailing flank of 7bp for deep DNAshape

        seq = chrom_seq[fetch_start:fetch_end]

        total_len += orig_end - orig_start
                    
        seq = seq.upper()
        
        fout.write(f"{chrom}\t{orig_start}\t{orig_end}\t{seq}\n")
        count += 1
        
        if count % 1000 == 0:
            print(f"Processed {count} rows...")

print(f"Done! Extracted {count} active regulatory regions locally in seconds into {output_file}")
print(total_len)