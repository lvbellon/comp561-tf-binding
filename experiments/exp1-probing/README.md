# Experiment 1: Probing (do foundation models encode DNA shape?)

**Priority:** must have. **Branch:** `exp/1-probing`

## Question
Do DNA foundation-model embeddings already contain DNA shape information?

## Method
A **probe** = a simple model trained to read a property out of embeddings.

1. For each site sequence, get **per-position** embeddings from every layer of the model.
   - HyenaDNA (`LongSafari/hyenadna-tiny-1k-seqlen`): one token per nucleotide, so positions align with shape directly.
   - Evo 2 1B (`arcinstitute/evo2_1b_base`) as a second model if time allows (needs a GPU).
   - Not DNABERT-2: its BPE tokens have variable length, so per-position alignment is hard.
2. For each layer and each shape feature (MGW, ProT, Roll, HelT, and the other 9 Deep DNAshape features), train **ridge regression**: embedding at position i -> shape value at position i.
3. Split by chromosome (same split as the baseline: test chr6, chr7; validation chr8, chr9, chrX).

## Outputs
- R² per layer per shape feature (main figure: R² vs layer, one line per feature).
- Table: best layer and best R² per feature.

## Notes
- Data uses hg19, HyenaDNA was pretrained on hg38. Not a problem: the model sees only the sequence.
- Context: the language model sees core ± 100 bp (215 bp, `--context`), not only the 29 bp used by Deep DNAshape; only the central 15 positions are probed.
- Motif orientation (see `CLAUDE.md`): every window reads the motif in the same direction, so core position i is the same motif position in every site. Deep DNAshape is strand-symmetric, so the shape targets are exact in this orientation.
- Baseline for R²: ridge regression on one-hot k-mer features around each position (shows what a model gets from "local sequence only").

## How to run

Needs the pipeline outputs in `ctcf_data/` (`pos_data_with_dna_shapes.txt`, `neg_data_with_dna_shapes.txt`, the mask) in motif orientation, and `orig_data/hg19.2bit`. Sites come from `ctcf_dataset.py`, so they are the same as the baseline's.

```bash
pip install torch transformers scikit-learn pandas matplotlib twobitreader
python experiments/exp1-probing/prepare_probe_data.py --n-per-class 5000 --context 100
python experiments/exp1-probing/embed.py --model LongSafari/hyenadna-medium-160k-seqlen-hf
python experiments/exp1-probing/probe.py --model-tag hyenadna-medium-160k-seqlen-hf
```

| Script | What it does |
|---|---|
| `prepare_probe_data.py` | Samples sites, extracts core ±`context` bp windows in motif orientation, **checks the central 29 bp match the pipeline sequence**, collects Deep DNAshape targets |
| `embed.py` | Per-position hidden states of every layer, for the forward strand **and** the reverse complement (see below). Saves only the 15 core positions, float16 |
| `probe.py` | Ridge regression per layer / shape feature, R² on held-out chromosomes, plus 2 baselines. Writes `results/<model>/probe_r2.csv` and `probe_r2_by_layer.png` |

Disk: about 150 MB per layer for 10,000 sites with d_model = 256. Set the environment variable `CTCF_CACHE` to keep caches outside the repo (e.g. outside OneDrive); otherwise they go to `cache/` here (git-ignored).

## Design decisions

- **HyenaDNA is causal** (reads left to right): the embedding at position i has not seen the bases to its right, but shape at i depends on both sides. Each window is therefore also embedded as its reverse complement, and the two vectors are concatenated (`fwd+rc`). `fwd` alone is also reported, which shows how much the missing right context costs.
- **Step features** (Shift, Slide, Rise, Tilt, Roll, HelT) describe the step between bases j and j+1; they are probed from the mean of the two bases' embeddings.
- **Baselines** (local sequence only):
  - `kmer`: mean shape per 5-mer (base features) or 6-mer (step features) seen in training. This is how classic pentamer DNAshape works, so it is the reference the embeddings must beat.
  - `onehot`: linear ridge on one-hot bases within ±3 bp.
- **Layer 0** is the token-embedding layer (no context): a control.
- HyenaDNA's last hidden state (after the final LayerNorm) is dropped; layer index = block number.

## Validated on synthetic data (HyenaDNA-tiny)

Planted signals with known answers, to check position alignment:

| Planted signal | Layer 0 | fwd, layer 1 | fwd+rc, layer 1 | Shows |
|---|---|---|---|---|
| shape = base at the same position | 1.00 | 0.87 | 0.97 | Positions aligned correctly |
| shape = base to the left | 0.00 | 0.79 | 0.79 | Left context flows in |
| shape = base to the right | 0.00 | **0.00** | **0.76** | Causal model is blind to the right; the RC half fixes it |

## Status
| Step | Status |
|---|---|
| Code | Written, tested on synthetic data (table above) |
| `prepare_probe_data.py` on real data | ✅ Tested: 4,000 sites, 215 bp windows, 0 mismatches against hg19 |
| `embed.py` | Next. HyenaDNA-medium is slow on CPU: use Colab (GPU) or start with `--model LongSafari/hyenadna-tiny-1k-seqlen-hf` |
| `probe.py` | After `embed.py` |
