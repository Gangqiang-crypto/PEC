# PEC: Privacy-Preserving Top-k Graph Query

A two-server architecture for privacy-preserving top-k graph proximity queries with bilinear pre-filtering. The system enables a client to find the top-k nearest vertices to a source vertex under a given label constraint, without revealing the source vertex identity, query label, or graph distances to any single server.

## Architecture

```
Client                          Server 0 (S0)                    Server 1 (S1)
  |                                 |                                 |
  |  QueryToken (enc_source,        |                                 |
  |  label_hash, LSH sigs,          |                                 |
  |  projection shares)             |                                 |
  |────────────────────────────────>|                                 |
  |                                 |  Beaver triple multiplication  |
  |                                 |<──────────────────────────────->|
  |                                 |  Bilinear scores (shared)       |
  |                                 |                                 |
  |  Encrypted distances (C2 only)  |                                 |
  |<────────────────────────────────|                                 |
  |                                 |                                 |
  |  Top-k result                   |                                 |
  |<────────────────────────────────|                                 |
```

- **S0** holds the Paillier private key and model share (A0, B0)
- **S1** holds encrypted graph data and model share (A1, B1)
- **Client** decrypts distances and computes final top-k locally
- Semi-honest, non-colluding security model

## Methods

| Method | Architecture | Description |
|--------|-------------|-------------|
| **PEC** (ours) | Two-server | LSH candidate filtering → bilinear model secure scoring → exact distance on top-kλ candidates only |
| **Sun** | Single-server | LSH intersection candidates → exact distance on all candidates (baseline from Sun et al. 2021) |
| **PathFQ-GES** | Single-server | Fuzzy LSH union candidates → exact distance on all candidates (baseline from PathFQ-GES 2025) |

### PEC Pipeline

1. **Candidate generation (C1)**: Multi-table Simhash LSH with threshold τ filtering
2. **Bilinear pre-filtering (C2)**: Secure two-party bilinear scoring `score(s,t) = u_s^T · M · u_t` where `M = AB^T`, selects top-kλ candidates
3. **Exact distance**: Paillier-encrypted 3-hop hub-labeling distance computed only for C2
4. **Client-side top-k**: Client decrypts distances and sorts locally

## Project Structure

```
two_server_pec/
├── config.py              # Experiment configuration (datasets, hyperparameters)
├── runner.py              # Main experiment runner
├── summarize_results.py   # Aggregate results into paper tables
├── requirements.txt
├── common/
│   ├── shared_index.py    # SharedEncryptedIndex (LSH + 3-hop + Paillier + EncID)
│   ├── secure_ops.py      # Paillier cipher, Beaver triples, secure bilinear scoring
│   ├── metrics.py         # Recorder, QueryResult, CommTracker
│   └── token.py           # QueryToken, deterministic truncation
├── methods/
│   ├── base.py            # BaseTopKMethod abstract interface
│   ├── ours_bilinear.py   # PEC method (proposed)
│   ├── sun_full.py        # SunFull baseline
│   └── pathfq_full.py     # PathFQ baseline
├── data/
│   ├── graphs/            # Edge list TXT files (format: "u v" or "u v w")
│   └── labels/            # Label pool TXT files (one label per line)
└── results/               # Output CSV/JSON files
```

## Installation

```bash
pip install -r requirements.txt
```

Dependencies:
- `phe` >= 1.5.0 — Paillier homomorphic encryption
- `networkx` >= 2.8 — Graph data structures and algorithms
- `gensim` >= 4.0 — Word2Vec/Node2Vec embeddings
- `torch` >= 1.10 — Bilinear model training
- `numpy` >= 1.20 — Numerical computation

## Usage

### 1. Configure datasets

Edit `config.py` to specify your graph and label files:

```python
DATASETS = [
    DatasetConfig(
        name="CA-HepTh",
        graph_file="data/graphs/CA-HepTh.txt",
        label_pool_file="data/labels/Label_diverse.txt",
    ),
]
```

Graph files should be edge lists (one edge per line, `u v` or `u v w`, `#` for comments). Label pool files contain one label word per line.

### 2. Run experiments

```bash
python runner.py
```

This executes the full experiment matrix:
- **Main experiment + k scan**: k={10,20,30}, λ={1,3,5,7,9}, all 3 methods
- **Ablation on rank r**: r={8,16,64}, PEC only
- **Ablation on dimension d**: d={32,128}, PEC only
- **Ablation on LSH threshold τ**: τ={6,8,10,12}, fixed ℓ=12, all 3 methods
- **Ablation on LSH tables ℓ**: ℓ={4,8,12,16,20,24}, τ=ceil(ℓ/2), all 3 methods

Each configuration runs 50 queries and outputs averaged results.

### 3. Summarize results

```bash
python summarize_results.py results/
```

Generates `paper_metrics.csv` and prints formatted tables for query-stage metrics and initialization costs.

## Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `paillier_key_bits` | 1024 | Paillier encryption key size |
| `beaver_modulus_bits` | 64 | Beaver triple modulus bit-width |
| `lsh_num_tables` (ℓ) | 12 | Number of LSH tables |
| `lsh_num_functions` (τ) | 6 | Candidate filtering threshold (≥τ tables must match) |
| `lsh_bits` | 16 | Simhash signature bit-width |
| `node2vec_dim` (d) | 64 | Landmark embedding dimension |
| `bilinear_rank` (r) | 32 | Bilinear model low-rank factorization dimension |
| `bilinear_margin` | 0.2 | Triplet margin ranking loss margin |
| `max_candidates` | 256 | Maximum C1 candidates after truncation |
| `k` | 10 | Top-k query parameter |
| `lam` (λ) | 1 | Candidate amplification factor (C2 = top-kλ) |

## Output Format

Results are written to `results/`:
- `query_results.csv` — Averaged query metrics per configuration (time, recall, candidate counts, communication)
- `init_results.csv` — Index construction time and storage costs
- `summary.json` — Experiment metadata

### Recall Metric

PathFQ's top-k results serve as ground truth (recall = 1.0). Other methods' recall = |method result ∩ PathFQ result| / k.

## Security Model

- **Paillier homomorphic encryption**: Server encrypts graph distances; only client can decrypt
- **Beaver triples**: Two-party secure multiplication for bilinear scoring without revealing model parameters or embeddings
- **Deterministic ID encryption (BLAKE2b)**: Vertex identities hidden from servers during query processing
- **Semi-honest, non-colluding servers**: S0 and S1 do not collude; each sees only their share of data