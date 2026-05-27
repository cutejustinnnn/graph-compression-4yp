# Graph Compression via Triangle Motifs

Fourth-year project (4YP) exploring **lossless graph compression** using triangle motifs (3-cliques) as reusable encoding templates.

> **Core question:** which triangles in a graph, when encoded as a shared template, reduce the total bit cost of storing the graph?

---

## Core Idea

A graph is normally stored as an adjacency list with cost:

```
cost_baseline = (N + M) × bits_per_id
```

Encoding a triangle `(u, v, w)` as a single template removes its three edges from the adjacency list:

```
cost_after = 3 × bits_per_id  +  (N_remain + M_remain) × bits_per_id
```

**Oracle label = 1** if `cost_after < cost_baseline` — encoding that triangle saves bits.

The project investigates several ways to _learn_ which triangles are worth encoding, drawing on graph neural networks, the Motif-CNN paper, and deep-learning methods from DNA/RNA motif detection.

---

## Repository Structure

```
graph-compression-4yp/
├── data/                          Graph datasets (.edges / .mtx)
│   ├── test.edges                 Small test graph
│   ├── soc-hamsterster.edges
│   ├── soc-anybeat.edges
│   └── ...                        (see Datasets section)
│
├── results/                       Generated figures and CSV outputs
│
├── testmodel.py                   CART decision tree (baseline)
├── testmodelclassify.py           Motif-CNN classifier (Sankar et al.)
├── testmotifseqclassify.py        DNA-survey 4-arch classifier
├── testmodelclassification.py     DNA-survey 6-arch classifier (full)
│
├── testLeiden.py                  Leiden community detection
├── testMC.py                      Markov Clustering (MCL)
├── testbenchmarkMarkov.py         MCL benchmark with triangle packing
├── testbitscalculation.py         Per-cluster bit-cost comparison
├── testconstrains.py              Constrained MCL (min/max cluster size)
├── testdeepcluster.py             SVD-GAE proxy + k-means clustering
│
├── test_for_reportsection2.py     Multi-dataset baseline analysis
├── test_for_reportsection3.py     Clustering objective comparison
├── test_for_reportsection4.py     Full SEAM multi-motif pipeline
├── test_for_reportsection4_v2.py  SEAM v2 — extended motif types
│
├── plot_weight_comparison.py      Weighted SEAM result visualisation
├── soc-themarker.py               TheMarker dataset exploration
└── soc-delicious.py               Delicious dataset exploration
```

---

## Method Progression

```
testmodel.py                 Hand-crafted features → CART tree
        ↓
testmodelclassify.py         Motif-Adjacency Tensor + attention (Motif-CNN)
        ↓
testmotifseqclassify.py      BFS sequence encoding + CNN/RNN (4 DNA-inspired archs)
        ↓
testmodelclassification.py   Full 6-arch comparison, k-gram tokens, PSSM-G
```

Clustering-based approach runs in parallel via the `testLeiden.py` / `testMC.py` / `testbenchmarkMarkov.py` family.

---

## Script Descriptions

### `testmodel.py` — CART Decision Tree (Baseline)

Compute hand-crafted structural features per triangle, compute oracle labels, then train a CART decision tree.

| Feature | Description |
|---|---|
| `deg_mean/min/max` | Degree statistics of the 3 vertices |
| `cn_sum/cn_mean` | Common-neighbour counts per edge |
| `p_local` | Edge density in the induced local subgraph |
| `H_edge` | Bernoulli entropy of edge density |
| `clust_mean` | Mean clustering coefficient |
| `edgeTriCountSum` | Sum of per-edge triangle counts |

```bash
python testmodel.py
```

---

### `testmodelclassify.py` — Motif-CNN Classifier

Based on *Motif-based Convolutional Neural Network on Graphs* (Sankar, Zhang & Chang, 2019).

Builds a **Motif-Adjacency Tensor** where `A^M[i,j]` counts the triangles containing both nodes `i` and `j`, then applies multi-motif attention fusion.

```bash
python testmodelclassify.py --edges data/test.edges --epochs 30 --hidden-dim 64
```

---

### `testmotifseqclassify.py` — DNA-Survey 4-Architecture Classifier

Bridges graph analysis and DNA motif detection: BFS-orders the local subgraph into a "sequence", then applies four architectures (DeepBind, DeepSEA, DanQ, BiRen analogues).

**Node feature encoding (17 channels):**

| Channels | Meaning |
|---|---|
| 0 | Normalised degree |
| 1 | Clustering coefficient |
| 2–4 | One-hot motif-vertex role |
| 5–16 | One-hot BFS distance to each of the 3 motif vertices |

```bash
python testmotifseqclassify.py --edges data/test.edges --hops 1 --epochs 20
```

---

### `testmodelclassification.py` — DNA-Survey 6-Architecture Classifier (Full)

Most complete version. Adds k-gram structural tokens, **PSSM-G** (graph analogue of the Position Weight Matrix), and two extra architectures.

| Model | Input | Architecture | DNA Paper |
|---|---|---|---|
| `GraphBind` | one-hot | 1 × Conv1d | DeepBind |
| `GraphSEA` | one-hot | 3 × Conv1d + BN | DeepSEA |
| `GraphDilated` | one-hot | dilated d=1,2,4 | Dilated CNN |
| `GraphQ` | one-hot | Conv1d + BiGRU | DanQ |
| `GraphKGRU` | k-gram | BiGRU | KEGRU |
| `GraphRen` | k-gram | Conv1d + BiGRU | BiRen |

```bash
python testmodelclassification.py data/test.edges
python testmodelclassification.py data/soc-hamsterster.edges
```

---

### Clustering-Based Scripts

| Script | Description |
|---|---|
| `testLeiden.py` | Leiden algorithm community detection |
| `testMC.py` | Markov Clustering (MCL) |
| `testbenchmarkMarkov.py` | Sweep MCL inflation values; measure triangle packing and bits saved |
| `testbitscalculation.py` | Per-cluster: adjacency-list vs triplet encoding cost |
| `testconstrains.py` | MCL with `max_clusters` / `min_cluster_size` hard constraints |
| `testdeepcluster.py` | SVD-based Graph Autoencoder + k-means hybrid |

---

### Report Experiment Scripts

| Script | Section |
|---|---|
| `test_for_reportsection2.py` | Multi-dataset baseline compression analysis |
| `test_for_reportsection3.py` | Clustering objective comparison (CPM vs modified J) |
| `test_for_reportsection4.py` | Full SEAM pipeline — multi-motif, multi-dataset |
| `test_for_reportsection4_v2.py` | SEAM v2 — triangle / tailed-tri / 4-cycle / diamond / 4-clique |

---

## Datasets

All files are stored in `data/`. Format: one edge per line (`u v`).

| File | Domain | Nodes | Edges |
|---|---|---|---|
| `test.edges` | Small test graph | — | — |
| `soc-anybeat.edges` | Social (Anybeat) | 21,528 | 67,053 |
| `soc-hamsterster.edges` | Social (Hamsterster) | 2,426 | 16,630 |
| `soc-advogato.edges` | Online community | 6,551 | 51,332 |
| `soc-themarker.edges` | Social Q&A | 69,413 | 1,644,843 |
| `soc-twitter-higgs.edges` | Twitter (Higgs) — *not in git, 193 MB* | 456,631 | 14.8M |
| `fb-pages-politician.edges` | Facebook pages | — | — |
| `fb-pages-artist.edges` | Facebook pages | — | — |
| `fb-pages-food.edges` | Facebook pages | — | — |
| `fb-pages-media.edges` | Facebook pages | — | — |
| `aves-songbird-social.edges` | Animal network (songbirds) | 110 | 1,027 |
| `aves-hens-pecking-order.edges` | Animal network (hens) | 32 | 496 |
| `aves-weaver-social-11.edges` | Animal network (weavers) | — | — |
| `copresence-InVS13.edges` | Co-presence (InVS13) | 95 | — |
| `ia-dnc-corecipient.edges` | Email (DNC) | 906 | 12,085 |
| `SFHH-conf-sensor.edges` | Conference proximity | 403 | 9,565 |

> `soc-twitter-higgs.edges` is listed in `.gitignore` (193 MB). Download it from [SNAP](http://snap.stanford.edu/data/) if needed.

---

## Installation

```bash
pip install torch numpy scikit-learn networkx scipy matplotlib
pip install python-igraph leidenalg        # for testLeiden.py
pip install markov_clustering               # for testMC.py / testbenchmarkMarkov.py
```

---

## Quick Start

```bash
# 1. Baseline CART decision tree
python testmodel.py

# 2. Motif-CNN (Sankar et al.)
python testmodelclassify.py --edges data/test.edges --epochs 30

# 3. DNA-survey 4-arch
python testmotifseqclassify.py --edges data/test.edges --epochs 20

# 4. DNA-survey 6-arch with k-gram + PSSM-G (recommended)
python testmodelclassification.py data/test.edges

# 5. Leiden clustering baseline
python testLeiden.py

# 6. MCL benchmark sweep
python testbenchmarkMarkov.py
```

---

## Key Constants (`testmodelclassification.py`)

| Constant | Value | Meaning |
|---|---|---|
| `MAX_LEN` | 32 | BFS sequence length |
| `FEAT_DIM` | 17 | One-hot feature channels per node |
| `MAX_DIST` | 3 | BFS distance bins |
| `VOCAB` | 49 | K-gram token vocabulary size |
| `EMB_DIM` | 32 | K-gram embedding dimension |
| `EPOCHS` | 30 | Training epochs per model |
| `HIDDEN` | 64 | Hidden dimension |
