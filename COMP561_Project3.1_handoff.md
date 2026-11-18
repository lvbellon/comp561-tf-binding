# Handoff: COMP 561 Final Project 3.1 (TF binding from DNA shape)

Context file for a new Claude session. It summarizes the decisions and reasoning so far.

**Most important update:** a novelty check showed that the original model ladder (section 4) is mostly already published. The project was **reframed** around a new main question (sections 7–8): *do DNA foundation models already encode DNA shape, and does the shape they miss explain TF binding?*

## 1. About the user (how to communicate)

- MSc Computer Science student at McGill (Fall 2026), background in biomedical engineering, 3 years as an ML engineer. Strong in ML, weaker in molecular biology.
- Not a native English speaker:
  - Use the **same term for each concept** every time (no synonyms).
  - Explain abbreviations and unfamiliar terms **in parentheses** where they first appear.
  - Prefer **tables and diagrams** over dense paragraphs.
  - English only.

## 2. The project (from the official project description)

**Project 3.1: Prediction of transcription factor (TF) binding based on DNA physical properties (DNA shape).**

Goal: determine whether bound TF sites (positives) can be distinguished from sites that look bindable by sequence but are not bound (negatives), using the predicted structural properties of the DNA.

Required steps:
1. Build a set of bound and non-bound DNA sequences for a given TF from experimental data.
2. Compute DNA physical properties (DNA shape) for each sequence.
3. Train a machine learning classifier to separate bound from unbound sites.

Data sources (all given in the project description):

| # | Data | Notes |
|---|---|---|
| 1 | Human genome **hg19** (UCSC chromFa) | Treat lower-case (repeats) and upper-case the same |
| 2 | GM12878 active regulatory regions (`wgEncodeRegTfbsClusteredV3.GM12878.merged.bed.gz`) | GM12878 = lymphoblastoid cell line. Negatives come from here |
| 3 | TF binding sites (`factorbookMotifPos.txt.gz`) | Fields: 2–4 = coordinates, 5 = TF name, 6 = score, 7 = strand |
| 4 | Labels | Positives = sites of TF T from (3). Negatives = sequences inside regions from (2) with no site for T |
| 5 | Position weight matrices (PWM) (`factorbookMotifPwm.txt.gz`) | PWM = table of nucleotide probabilities per position describing a TF's preferred sequence |
| 6 | Predicted DNA shape for every human genome position | rohsdb.cmb.usc.edu (DNAshape) |

Logistics:

| Item | Detail |
|---|---|
| Team | User + **Nathan Johnson** (nathan.johnson@mail.mcgill.ca), team of 2 |
| Due | **Dec 4, 2026** (extensions possible until Dec 12 on request) |
| Report | Research-paper format: Introduction, Methodology, Results, Discussion/future work, Bibliography. 5–6 pages (8–10 pages for a team of 3; confirm length for a team of 2) |
| Grading | Originality/quality of approach **50%**; quality of performance assessment **30%**; presentation **20%** |
| Key grading note | Good results are not required. A well-evaluated and well-explained approach that fails still gets a good grade |

Suggested repository name: `tf-binding-dna-shape`.

## 3. Decisions made so far

| Decision | Choice | Reason |
|---|---|---|
| Task type | **Binary classification** (bound / not bound) | Use **logistic regression**, not linear regression, for linear baselines |
| Which TF | **Start with one TF: the one with the most binding sites** (often CTCF; confirm by counting) | Labels are defined per TF; more sites = more stable training and evaluation. Also check that this TF has enough sites inside the GM12878 regions |
| Extension | 3–5 more TFs with fewer sites (does "shape helps" generalize?). Optional: multi-task model over all TFs | Good for originality, but only after the main experiment works |
| Foundation model use | Frozen model (not fine-tuned): one embedding per DNA window, then a simple classifier | Labels change per TF; embeddings do not |
| Test split | Hold out whole chromosomes | Avoids data leakage between nearby sites |
| Metrics | ROC-AUC and PR-AUC (PR-AUC important if classes are imbalanced) | |

Command to count sites per TF:

```bash
zcat factorbookMotifPos.txt.gz | cut -f5 | sort | uniq -c | sort -rn | head -20
```

## 4. Model ladder (same train/test split for every model)

| # | Model | Input | Question it answers |
|---|---|---|---|
| 1 | PWM score threshold | Sequence | Can the motif alone separate the classes? (Expected weak: negatives were chosen to look bindable) |
| 2 | Logistic regression | DNA shape features (MGW = minor groove width, ProT = propeller twist, Roll, HelT = helix twist) | Main question: does shape help? |
| 3 | Logistic regression | Shape + PWM score | Does shape add information beyond the motif? |
| 4 | 1D CNN (convolutional neural network) + sigmoid | One-hot sequence | Learned sequence features |
| 5 | 1D CNN + sigmoid | One-hot sequence + DNA shape channels | Does shape help a learned model too? |
| 6 | Logistic regression | Foundation-model embeddings (DNABERT-2; Evo 2 1B or HyenaDNA) | Do pretrained embeddings already capture shape? |
| 7 | Logistic regression | Embeddings + shape | If adding shape adds nothing, embeddings likely already contain it |

Core comparisons for the Results section: **2 vs 3**, **4 vs 5**, **6 vs 7**.

CNN sketch: Conv1D (about 32 filters, width about 15; filters act like learned PWMs) → ReLU → global max pooling → linear layer → sigmoid.

## 5. Foundation models (where to get them)

| Model | Source | Notes |
|---|---|---|
| DNABERT-2 | Hugging Face `zhihan1996/DNABERT-2-117M` (`trust_remote_code=True`) | Easiest; mean-pool hidden states → 768-dim vector |
| HyenaDNA | Hugging Face `LongSafari/hyenadna-tiny-1k-seqlen` | One token per nucleotide → position-level embeddings that align with shape tracks |
| Evo 2 | Hugging Face `arcinstitute/evo2_1b_base` (also 7B base, 40B); code `github.com/arcinstitute/evo2` | Start with 1B base (smallest). Needs a GPU |

Notes:
- Do a **layer sweep**: same logistic regression on embeddings from each layer, plot AUROC per layer (the Evo 2 paper did this).
- Data uses hg19; HyenaDNA was pretrained on hg38. Not a problem, because the model receives the DNA sequence, not coordinates.

## 6. Papers and how each one is used

### Uploaded papers (already read)

| Paper | Relevance | Key points for the project |
|---|---|---|
| **Evo 2**: Brixi et al., *Nature* 2026 | High | Ridge regression on Evo 2 embeddings beat zero-shot prediction for BRCA1 variants (AUROC 0.95, AUPRC 0.88). Authors chose the best layer by sweeping all blocks. SAE (sparse autoencoder) features matched 70% of HOCOMOCO promoter TF motifs vs 35% for HOMER. Caveat: on DART-eval chromatin tasks, Evo 2 trails task-trained sequence-to-function models |
| **G-DeepSHAP**: Chen, Lundberg & Lee, *Nat Commun* 2022, "Explaining a series of models by propagating Shapley values" | High | Explains a series of models (foundation model → classifier) in terms of the original inputs. Use **negative sites as the baseline distribution**, so the explanation answers "what makes bound sites differ from look-alike unbound sites". **Group rescale rule** → one attribution per shape property. Running it through all of Evo 2 may be too heavy: apply fully to the CNN and shape models, and report only layer sweep + classifier results for Evo 2 |
| **VIPRS**: Zabad, Gravel & Li, *AJHG* 2023 | Low | Bayesian polygenic risk scores; not about TF binding. Optional link: sparse (L1) logistic regression for selecting shape features |

### COMP 565 (Fall 2026) readings that fit Project 3.1

| Reading | Use |
|---|---|
| Quang NAR2016 (DanQ: CNN + recurrent network) | CNN baseline architecture |
| Ji Bioinf2021 (DNABERT), DNABERT-2 | Foundation-model embeddings |
| Nguyen arXiv23 (HyenaDNA), Nguyen Sci25 (Evo) | Second foundation model for comparison |
| Dalla-Torre 2023 (Nucleotide Transformer) | Justify foundation-model choice / alternative model |
| Lundberg NeurIPS 2017 (SHAP) | Importance for shape-feature models |
| Shrikumar PMLR 2017 (DeepLIFT) | Position-level importance for the CNN |
| Johnsen BMC Bioinf2021 (SHAP for interactions) | SHAP interaction values: test sequence × shape interactions |
| Wachter 2018, Mothilal FAT*2020 (DiCE counterfactuals) | **Main originality idea** (see below) |
| Avsec NatMet21 (Enformer), Linder NatGen24 (Borzoi), Avsec Nat26 (AlphaGenome) | Possible feature source, but **data-leakage risk**: trained on ENCODE data that may include the GM12878 binding data being tested. Mention this in the report |
| Eraslan NatRev19 | Review for the Introduction |
| Sasse bioRxiv23 | Limits of sequence-to-function models; supports the Discussion |

Not related: polygenic risk scores, single-cell, vision-language models, EHR (electronic health records), agentic AI.

### Outside the course, but important

| Paper | Use |
|---|---|
| Mathelier et al., *Cell Systems* 2016, "DNA shape features improve transcription factor binding site predictions in vivo" | Nearly the same question; cite in the Introduction and compare |
| DNAshape (Zhou et al., *NAR* 2013) and the DNAshape database paper | Tool for the shape features |
| DeepBind (Alipanahi et al., *Nat Biotechnol* 2015) | Classic CNN for TF binding |
| BPNet (Avsec et al., *Nat Genet* 2021) | Example of "predict, then explain" |
| TF-MoDISco (Shrikumar et al., 2018) | Turn DeepLIFT scores into motifs; check whether the CNN learned the known PWM |

## 7. Novelty check (literature search, Nov 17, 2026)

**Conclusion: the original model ladder (section 4) is mostly a replication of published work.** It is still useful as baselines, but it is not the contribution.

| Our original idea | Already published |
|---|---|
| Shape + PWM (models 2–3) | Mathelier et al., *Cell Systems* 2016: 400 human ChIP-seq datasets, 76 TFs; shape + PSSM (position-specific scoring matrix, same as PWM) improves predictions |
| Bound vs look-alike unbound sites | Dror et al., *Genome Research* 2015: bound and unbound sites sharing the same motif differ in sequence and DNA shape, and the differences extend far beyond the core motif |
| CNN with sequence + shape (model 5) | "DeepShape", bioRxiv 2025 ("Improving interpretability of transcription factor binding models with DNA shape features"): separate sequence and shape branches (MGW, HelT, ProT, Roll, EP = electrostatic potential) |
| Foundation-model embeddings + hand-made features (model 7) | "Transfer learning and DNA language models enhance transcription factor binding predictions" (bioRxiv 2024; later "Modeling strategies for in vivo transcription factor binding predictions"): hand-made features + Nucleotide Transformer embeddings, gradient-boosted trees, ENCODE-DREAM |
| Shape features themselves | Deep DNAshape (Li, Chiu & Rohs, *Nat Commun* 2024): improves on pentamer-lookup DNAshape by using longer flanking regions |

**Gap found (not fully verified, only a few searches were run):** no paper found that tests **whether DNA foundation-model embeddings already encode DNA shape**, and **whether the shape information they miss explains TF binding**. Check this during the literature review.

## 8. Reframed project (new main contribution)

**Suggested title:** *"Do DNA foundation models know DNA shape? Probing embeddings for structural information and its role in TF binding"*

| # | Experiment | Method | Why it is original |
|---|---|---|---|
| 1 | **Probing** (a probe = a simple model trained to read a property out of embeddings) | Per-position embeddings (HyenaDNA or Evo 2) → ridge regression predicting MGW, ProT, Roll, HelT at each position. Report R² per layer and per shape property | Directly tests whether shape is inside the embeddings; layer curves make a strong figure |
| 2 | **Residual shape** | Remove from the shape features the part predicted from embeddings; the remainder = **residual shape** (shape information the model does not have). Compare embeddings alone vs embeddings + residual shape for binding prediction | Answers "does shape add something the foundation model missed?" |
| 3 | **Old vs new shape** | Pentamer DNAshape (rohsdb) vs Deep DNAshape (flanking-aware) as features | Uses a 2024 method; tests whether flanking context matters for this TF |
| 4 | **Core vs flanks** | SHAP / DeepLIFT importance of shape in the core motif vs flanking regions | Tests the Dror 2015 finding on this data |
| 5 | **Counterfactuals** (DiCE) | For negative sites, find the smallest shape change (for example, minimum groove width) that makes the model predict "bound" | Course counterfactual lecture applied to biology; likely "interesting finding" |

Other optional ideas: SHAP interaction values (sequence × shape); comparing two foundation models; transfer across TFs.

**Priority (about 2.5 weeks until Dec 4):**

| Priority | Items |
|---|---|
| **Must have** | Baselines (PWM, shape logistic regression, embeddings logistic regression) + **Experiment 1 (probing)** + **Experiment 2 (residual shape)** |
| **Should have** | Experiment 5 (counterfactuals) **or** Experiment 4 (core vs flanks): pick one |
| **Optional** | Experiment 3 (Deep DNAshape), the CNN (cite DeepShape; present as a baseline, not a contribution), more TFs |

**Introduction storyline:**

```
Known:   shape helps TF binding prediction (Mathelier 2016; Dror 2015; DeepShape 2025)
Known:   foundation-model embeddings help TF binding prediction (2024–2026 papers)
Unknown: are these two sources of information redundant?
Ours:    probe embeddings for shape → isolate residual shape → test its value
         → explain with SHAP / counterfactuals
```

## 9. Overall plan (updated)

```
Introduction → Eraslan 2019 (review) + Mathelier 2016 + Dror 2015 + DeepShape 2025
               + DNA-LM TF-binding papers (2024–2026) → the open question
Data         → one TF (most sites); positives vs look-alike negatives in GM12878 regions;
               hold out whole chromosomes
Baselines    → PWM score; logistic regression on DNA shape; logistic regression on embeddings
Main         → Exp 1 probing (embeddings → shape, per layer)
               Exp 2 residual shape (does missing shape explain binding?)
Analysis     → Exp 5 counterfactuals (DiCE) or Exp 4 core vs flanks (SHAP / DeepLIFT)
               G-DeepSHAP for foundation model → classifier (baseline = negatives,
               groups = shape properties), if time allows
Optional     → Deep DNAshape vs pentamer DNAshape; CNN; more TFs
Evaluation   → ROC-AUC, PR-AUC, R² for probes, class balance, leakage discussion
```

## 10. Open items / next steps

- Count sites per TF and pick the main TF (check it has enough sites inside GM12878 regions).
- Decide the window size around each site (for example 100–200 bp) and how to sample negatives (number, balance).
- Get DNA shape values (download from rohsdb or compute with DNAshape) for each window.
- Choose the foundation model for probing: it must give **per-position** embeddings (HyenaDNA: one token per nucleotide; Evo 2 also single-nucleotide). DNABERT-2 uses variable-length tokens (BPE), so per-position alignment with shape is harder.
- Confirm the novelty gap (section 7) with a short literature search before writing the introduction.
- Confirm report length for a team of 2.
- An email to the instructor (Prof. Mathieu Blanchette) announcing the team and Project 3.1 choice was drafted; the project description mentions a separate meeting with tool and data details.
