# KiranaVec — Pure-Kirana AOT Vector Similarity Search, pHash Index & Burst Clustering

[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-14b8a6.svg)](https://rvanveshana.github.io/kiranavec/) [![Sponsor: RV Anveshana](https://img.shields.io/badge/sponsor-RV%20Anveshana-8b5cf6.svg)](https://rvanveshana.com)

**Author:** Ravikirana Byadarahalli · **Sponsor:** [RV Anveshana](https://rvanveshana.com) · **[Documentation & API Reference](https://rvanveshana.github.io/kiranavec/)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero Native DLLs](https://img.shields.io/badge/Dependencies-Zero%20C%2FDLL-10b981.svg)](docs/architecture.md)
[![Runtime: KiranaLang VM + AOT](https://img.shields.io/badge/KiranaLang-VM%20%2B%20Native%20AOT-0ea5e9.svg)](https://rvanveshana.github.io/kiranalang/)

**KiranaVec** is a **100% pure-KiranaLang** vector similarity search, 64-bit perceptual hash (`pHash`/`dHash`) Hamming index, and temporal-semantic agglomerative clustering library compiled directly to native machine code via `kirana build` — with **zero external DLLs, zero C++ build chains, and zero runtime bloat**.

---

## Why KiranaVec?

| Capability | KiranaVec | FAISS | HNSWlib | NumPy Brute-Force |
| :--- | :---: | :---: | :---: | :---: |
| **External C++ / BLAS / DLL dependencies** | **0 (Pure Kirana AOT)** | Heavy C++ + MKL/OpenMP | C++11 wheel | NumPy + OpenBLAS |
| **Vector cosine & L2 top-K search** | **Built-in (`VectorIndex`)** | Yes | Yes | Manual |
| **64-bit `pHash` Hamming + 4-band multi-index** | **Built-in (`PhashIndex`)** | No | No | Manual |
| **Temporal-semantic average-linkage burst clustering** | **Built-in (`cluster_temporal_graph`)** | No | No | Manual |
| **Compiles into single Native AOT `.exe`** | **Yes (zero extra files)** | No | No | No |

---

## Architecture Overview

```mermaid
flowchart LR
    Emb["f32 Embeddings (kirana.buffers)"] --> VI["VectorIndex (L2-Normalized Cosine / L2)"]
    Hashes["64-bit Hex pHash / dHash"] --> PI["PhashIndex (4-Band Multi-Index Hamming)"]
    Meta["EXIF Timestamps + Camera IDs + Embeddings"] --> CL["cluster_temporal_graph (Average-Linkage Agglomerative)"]
    VI --> TopK["Top-K Semantic Matches"]
    PI --> Dup["Near-Duplicate Groups"]
    CL --> Bursts["Accurate Non-Chaining Burst Clusters"]
```

---

## Quick Start

```kirana
from kiranavec import VectorIndex, PhashIndex, cluster_temporal_graph
from kirana.buffers import alloc

# 1. Semantic Top-K Vector Search
idx = VectorIndex(4)
v1 = alloc("f32", 4)
v1[0] = 1.0
v1[1] = 0.0
idx.add("photo_1", v1)
hits = idx.search(v1, 5)

# 2. 64-bit Perceptual Hash Near-Duplicate Lookup
ph = PhashIndex()
ph.add("photo_1", "a1b2c3d4e5f60708")
dups = ph.query_within("a1b2c3d4e5f60709", 4)

# 3. Temporal-Semantic Burst Clustering
clusters = cluster_temporal_graph([
    {"id": "p1", "vec": v1, "ts_ms": 1000, "camera": "R5"},
    {"id": "p2", "vec": v1, "ts_ms": 1400, "camera": "R5"}
], 0.85, 8000)
```

---

## Documentation

| Guide | Description |
| :--- | :--- |
| [Architecture & Algorithms](docs/architecture.md) | L2-normalized vector search, 4-band Hamming pigeonhole indexing, average-linkage burst clustering |
| [Complete API Reference](https://rvanveshana.github.io/kiranavec/latest/api/kiranavec/) | `VectorIndex`, `PhashIndex`, `cosine_sim`, `l2_distance`, `hamming_hex`, `cluster_temporal_graph` |
| [Use Cases & Advantages](docs/use-cases-and-advantages.md) | Local RAG, burst photo grouping, near-duplicate detection, zero-DLL AOT distribution |

---

## Test (VM & Native AOT — Zero Env Vars via `kirana.json`)

```powershell
kirana run tests/kiranavec_test.krn
kirana build
.\dist\kiranavec_test.exe
```

---

## Part of the KiranaLang Official Ecosystem

- [KiranaLang](https://github.com/rvanveshana/kiranalang) · [KiranaUI](https://github.com/rvanveshana/kiranaui) · [KiranaDB](https://github.com/rvanveshana/kiranadb) · [KiranaIMG](https://github.com/rvanveshana/kiranaimg) · [KiranaONNX](https://github.com/rvanveshana/kiranaonnx) · [kproc](https://github.com/rvanveshana/kproc)

---

## Documentation, Author & Sponsor

- **Documentation & API Reference**: [https://rvanveshana.github.io/kiranavec/](https://rvanveshana.github.io/kiranavec/)
- **Author**: Ravikirana Byadarahalli
- **Sponsored by**: **[RV Anveshana](https://rvanveshana.com)** ([https://rvanveshana.com](https://rvanveshana.com))
- **License**: MIT
---

## Sponsors & Support

**KiranaVec** is free, open-source software maintained independently by **Ravikirana Byadarahalli**. Sponsors receive visible logo, name, and link credit across our documentation sites, repository READMEs, and releases.

| Tier | Sponsors | How to Sponsor |
| :--- | :--- | :--- |
| **Founding & Platinum** | **[RV Anveshana](https://rvanveshana.com)** — *Open-Source Systems & AI Research* | [Contact RV Anveshana](https://rvanveshana.com/contact/) *(corporate sponsorship, invoices & priority support)* |
| **Gold & Community Backers** | *Your name or company logo here!* | [Support via Razorpay (UPI / Card)](https://razorpay.me/@ravikiranabyadarahalli) |

## Contributing

Contributions of every kind — bug fixes, new features, tests, benchmarks, documentation improvements, and examples — are warmly welcomed! See **[CONTRIBUTING.md](CONTRIBUTING.md)** to get started, or support the project for free by starring the repository and sharing your feedback.