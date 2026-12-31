# KiranaVec — Pure-Kirana AOT Vector Similarity Search, 64-Bit pHash Index & Burst Clustering

[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-14b8a6.svg)](https://rvanveshana.github.io/kiranavec/) [![Sponsor: RV Anveshana](https://img.shields.io/badge/sponsor-RV%20Anveshana-8b5cf6.svg)](https://rvanveshana.com)

**Author:** Ravikirana Byadarahalli · **Sponsor:** [RV Anveshana](https://rvanveshana.com) · **[Documentation & API Reference](https://rvanveshana.github.io/kiranavec/)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero Native DLLs](https://img.shields.io/badge/Dependencies-Zero%20C%2FDLL-10b981.svg)](docs/architecture.md)
[![Runtime: KiranaLang VM + AOT](https://img.shields.io/badge/KiranaLang-VM%20%2B%20Native%20AOT-0ea5e9.svg)](https://rvanveshana.github.io/kiranalang/)

**KiranaVec** is a **100% pure-KiranaLang** library for exact Top-K vector similarity search, 64-bit perceptual hash (`pHash`/`dHash`) multi-band near-duplicate indexing, and temporal-semantic average-linkage burst clustering. It runs identically on Windows, Linux, and macOS and compiles directly into standalone native binaries with `kirana build` — **zero external DLLs, zero C++ toolchains, and zero FFI marshaling overhead**.

---

## Why KiranaVec?

Desktop AI apps, local RAG tools, and photo-culling pipelines routinely struggle with heavy C++ vector wheels (`FAISS`, `HNSWlib`, `NumPy/OpenBLAS`) that bloat installers, break across OS updates, and still leave perceptual hashing and camera burst grouping unimplemented. KiranaVec puts all three primitives in one tiny, audited, pure-KiranaLang package:

| Capability | KiranaVec | FAISS | HNSWlib | NumPy Brute-Force |
| :--- | :---: | :---: | :---: | :---: |
| **External C++ / BLAS / DLL dependencies** | **0 (Pure Kirana AOT)** | C++ + MKL / OpenMP | C++11 wheel | NumPy + OpenBLAS |
| **Exact cosine & L2 Top-K vector search** | **Built-in (`VectorIndex`)** | Yes | Approx only | Manual |
| **64-bit `pHash` Hamming + multi-band index** | **Built-in (`PhashIndex`)** | No | No | Manual |
| **Temporal-semantic average-linkage clustering** | **Built-in (`cluster_temporal_graph`)** | No | No | Manual |
| **Strict dimension, `NaN`/`Inf`, & hex validation** | **Built-in (`ValueError`)** | Varies | Varies | Manual |
| **Single-file Native AOT distribution** | **Yes (zero extra files)** | No | No | No |

---

## Architecture Overview

```mermaid
flowchart LR
    Emb["f32 Buffers or Lists"] --> VI["VectorIndex (Unit-Normalized Cosine / L2)"]
    Hashes["64-Bit Hex Strings or Ints"] --> PI["PhashIndex (4-Band & 8-Band Pigeonhole)"]
    Meta["EXIF Timestamps + Camera IDs + Vectors"] --> CL["cluster_temporal_graph (Incremental UPGMA)"]
    VI --> TopK["Exact Top-K Semantic Matches"]
    PI --> Dup["Near-Duplicate Queries & Groups"]
    CL --> Bursts["Non-Chaining Camera Burst Clusters"]
```

---

## Quick Start

All vector helpers accept contiguous `kirana.buffers` `f32` buffers (zero-copy fast path for `KiranaONNX` outputs) as well as plain KiranaLang numeric lists. `PhashIndex` stores canonical 16-character lowercase hex strings for identical 64-bit precision across VM and Native AOT builds, and accepts both 16-char hex strings and 64-bit integers.

```kirana
# kirana: language=en
from kirana.buffers import alloc, set as buf_set
from kiranavec import VectorIndex, PhashIndex, cosine_sim, cluster_temporal_graph

# 1. Exact Top-K Vector Search (f32 buffers or numeric lists)
idx = VectorIndex(4)
v1 = alloc("f32", 4)
buf_set(v1, 0, 1.0)
buf_set(v1, 1, 0.1)
idx.add("photo_1", v1)
idx.add("photo_2", [0.98, 0.2, 0.0, 0.0])
idx.add("photo_3", [0.0, 0.0, 1.0, 0.1])

hits = idx.search(v1, top_k=2, min_score=0.5)
print("Top semantic match:", hits[0]["id"], hits[0]["score"])
print("Direct cosine_sim:", cosine_sim([1.0, 0.0], [0.9, 0.1]))

# 2. 64-Bit Perceptual Hash Near-Duplicate Lookup
ph = PhashIndex()
ph.add("photo_1", "a1b2c3d4e5f60708")
ph.add("photo_2", "a1b2c3d4e5f60709")
dups = ph.query_within("a1b2c3d4e5f60708", 3)
print("Near-duplicates:", dups)

# 3. Temporal-Semantic Burst Clustering (no chaining drift)
clusters = cluster_temporal_graph([
    {"id": "p1", "vec": v1, "ts_ms": 1000, "camera": "R5"},
    {"id": "p2", "vec": [0.98, 0.2, 0.0, 0.0], "ts_ms": 1400, "camera": "R5"},
    {"id": "p3", "vec": [0.0, 0.0, 1.0, 0.1], "ts_ms": 1500, "camera": "R5"}
], 0.85, 8000.0)
print("Burst clusters:", clusters)
```

---

## Core API Summary

| Module | Exported Symbols | Purpose |
| :--- | :--- | :--- |
| `kiranavec.vectors` | `l2_norm`, `normalize_f32`, `cosine_sim`, `l2_distance`, `VectorIndex`, `create_vector_index` | Exact `f32`/list vector math, unit normalization, dimension & `NaN`/`Inf` safety, exact Top-K cosine search |
| `kiranavec.phash` | `hamming_distance`, `hamming_hex`, `PhashIndex`, `create_phash_index` | Full 64-bit Hamming distance, strict hex validation, 4-band `query` / `query_within`, band-accelerated `find_duplicate_groups` |
| `kiranavec.clustering` | `cluster_temporal_graph` | Gap-segmented, incremental average-linkage (`O(W^2)`) agglomerative clustering with boundary-overlap merging |

All public symbols are also re-exported directly from the top-level `kiranavec` package.

---

## Documentation

| Guide | Description |
| :--- | :--- |
| [Architecture & Algorithms](docs/architecture.md) | Module layout (`src/kiranavec/`), unit-normalized flat search, 4-band & 8-band pigeonhole indexing, incremental UPGMA clustering |
| [Vector Search, Distance Metrics & Persistence](docs/vector-search-and-metrics.md) | `l2_norm`, `normalize_f32`, `cosine_sim`, `l2_distance`, `VectorIndex`, `NaN`/dimension guards, and `KiranaDB` persistence |
| [pHash Indexing & Temporal Burst Clustering](docs/phash-and-burst-clustering.md) | 64-bit hex `PhashIndex`, `query_within`, duplicate grouping, and tuning `cluster_temporal_graph` for real camera shoots |
| [Use Cases & Advantages](docs/use-cases-and-advantages.md) | Offline desktop RAG, wedding/event photo culling, near-duplicate media pipelines, and exact-vs-ANN sizing tradeoffs |
| [Complete API Reference](https://rvanveshana.github.io/kiranavec/latest/api/kiranavec/) | Auto-generated KEP-002 KDoc reference for every public class, method, and function |

---

## Testing, Linting & Quality Checks

Run the unit test suite, KEP-001/KEP-002 strict linter, and 450-line file-budget check directly from the repository root:

```powershell
# Run full unit test suite (zero env vars required via kirana.json)
kirana test

# Verify KEP-001 style/correctness and 100% KEP-002 KDoc coverage
kiranalint --kdoc --strict src

# Verify all source, test, and tool files satisfy the 450-line budget
.\tools\check_src_sizes.ps1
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
