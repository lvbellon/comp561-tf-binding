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
python experiments/exp1-probing/probe_mlp.py --model-tag hyenadna-medium-160k-seqlen-hf --layers 2   # robustness check
```

| Script | What it does |
|---|---|
| `prepare_probe_data.py` | Samples sites, extracts core ±`context` bp windows in motif orientation, **checks the central 29 bp match the pipeline sequence**, collects Deep DNAshape targets |
| `embed.py` | Per-position hidden states of every layer, for the forward strand **and** the reverse complement (see below). Saves only the 15 core positions, float16 |
| `probe.py` | Ridge regression per layer / shape feature, R² on held-out chromosomes, plus 2 baselines. Writes `results/<model>/probe_r2.csv` and `probe_r2_by_layer.png` |
| `probe_mlp.py` | Robustness check: non-linear (MLP) probe next to ridge on the same rows. Writes `results/<model>/probe_mlp_vs_ridge.csv` |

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

## Results (HyenaDNA-medium, 5,000 sites per class)

Files: `results/hyenadna-medium-160k-seqlen-hf-n5000/` (`probe_r2.csv`, `probe_r2_by_layer.png`, `probe_mlp_vs_ridge.csv`).
10,000 sites (5,000 bound, 5,000 unbound), core ± 100 bp, 7,813 training sites, R² on the test chromosomes
chr6 + chr7 (1,026 sites × 15 positions). Embedding took 14 min on a laptop CPU.

![R² per layer](results/hyenadna-medium-160k-seqlen-hf-n5000/probe_r2_by_layer.png)

| Feature | Best layer | Ridge (linear) | MLP (non-linear), layer 2 | k-mer lookup | fwd only, best layer |
|---|---|---|---|---|---|
| MGW | 2 | 0.954 | 0.985 | 0.935 | 0.47 |
| ProT | 1 | 0.980 | 0.992 | 0.986 | 0.77 |
| Roll | 2 | 0.864 | 0.993 | 0.982 | 0.72 |
| HelT | 2 | 0.797 | 0.993 | 0.991 | 0.66 |
| Opening | 2 | 0.969 | 0.987 | 0.976 | 0.87 |
| Stagger | 1 | 0.968 | 0.989 | 0.977 | 0.65 |
| Buckle | 2 | 0.952 | 0.987 | 0.950 | 0.47 |
| Slide | 2 | 0.942 | 0.991 | 0.979 | 0.83 |
| Rise | 2 | 0.898 | 0.987 | 0.973 | 0.66 |
| Shift | 2 | 0.875 | 0.993 | 0.985 | 0.74 |
| Stretch | 2 | 0.854 | 0.971 | 0.927 | 0.44 |
| Tilt | 2 | 0.819 | 0.993 | 0.990 | 0.68 |
| Shear | 1 | 0.999 | 0.998 | 0.999 | 1.00 (trivial: layer 0 already 0.99) |

**Findings**
1. **HyenaDNA encodes DNA shape.** A linear probe reads all 13 features with R² 0.80–1.00; layer 0 (no context) is near 0 for most, so the information comes from context.
2. **Shape lives in the early layers**: every feature peaks at layer 1 or 2, then declines with depth.
3. **Both sides of the context are needed**: forward-only embeddings (HyenaDNA is causal) lose a lot, e.g. MGW 0.95 → 0.47. Embedding the reverse complement fixes it.
4. **A non-linear probe reads shape almost completely**: MLP R² 0.97–0.99 for every feature, as good as or better than the local k-mer lookup. The linear probe underestimates what is in the embeddings, mostly for the step features (Tilt +0.17, HelT +0.20, Roll +0.13).

**Limitations:** one model (HyenaDNA-medium) and one TF (CTCF); Deep DNAshape values are predictions, not measured shape;
the k-mer lookup shows Deep DNAshape is itself almost a function of the local 5–6 bases.

## Status
Done on 5,000 sites per class. A 20,000-per-class run was embedded (cache `cache-n20000`) but stopped for lack of memory
before probing; the 5,000-per-class results are the ones used for the report.
