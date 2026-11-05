from twobitreader import TwoBitFile

# Load the local .2bit file (instant and tiny footprint)
genome = TwoBitFile('../hg19.2bit')

input_file = '../wgEncodeRegTfbsClusteredV3.GM12878.merged.bed'
output_file = 'reg_region_seqs.txt'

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
        
        fetch_start = orig_start - 7 #leading flank of 7bp for deep DNAshape
        fetch_end = orig_end + 7 #trailing flank of 7bp for deep DNAshape
            
        try:
            # TwoBitFile uses 0-based indexing just like BED format
            seq = genome[chrom][fetch_start:fetch_end]
            total_len += len(seq) - 14
        except KeyError:
            continue
                    
        seq = seq.upper()
        
        fout.write(f"{chrom}\t{orig_start}\t{orig_end}\t{seq}\n")
        count += 1
        
        if count % 1000 == 0:
            print(f"Processed {count} rows...")

print(f"Done! Extracted {count} active regulatory regions locally in seconds into {output_file}")
print(total_len)