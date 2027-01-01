# KiranaVec — Pure-Kirana AOT Vector Search, 64-Bit pHash Index & Burst Clustering

[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-14b8a6.svg)](https://rvanveshana.github.io/kiranavec/) [![Sponsor: RV Anveshana](https://img.shields.io/badge/sponsor-RV%20Anveshana-8b5cf6.svg)](https://rvanveshana.com)

**Author:** Ravikirana Byadarahalli · **Sponsor:** [RV Anveshana](https://rvanveshana.com) · **[Documentation & API Reference](https://rvanveshana.github.io/kiranavec/)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero Native DLLs](https://img.shields.io/badge/Dependencies-Zero%20C%2FDLL-10b981.svg)](docs/topics/architecture-and-aot-performance.md)
[![Runtime: KiranaLang VM + AOT](https://img.shields.io/badge/KiranaLang-VM%20%2B%20Native%20AOT-0ea5e9.svg)](https://rvanveshana.github.io/kiranalang/)

**KiranaVec** is a pure-KiranaLang library for exact Top-K cosine vector search, 64-bit perceptual hash (`pHash`/`dHash`) multi-band near-duplicate indexing, and temporal-semantic average-linkage burst clustering. It runs identically on Windows, Linux, and macOS and compiles directly into standalone native executables via `kirana build` with zero external DLLs or C++ toolchains.

---

## First steps

New to KiranaVec? Start with a runnable example, then walk through the two hands-on tutorials:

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
print("Near-duplicates:", ph.query_within("a1b2c3d4e5f60708", max_dist=3))

# 3. Temporal-Semantic Burst Clustering (average linkage, no chaining drift)
clusters = cluster_temporal_graph([
    {"id": "p1", "vec": v1, "ts_ms": 1000, "camera": "R5"},
    {"id": "p2", "vec": [0.98, 0.2, 0.0, 0.0], "ts_ms": 1400, "camera": "R5"},
    {"id": "p3", "vec": [0.0, 0.0, 1.0, 0.1], "ts_ms": 1500, "camera": "R5"}
], sim_threshold=0.85, time_window_ms=8000.0)
print("Burst clusters:", clusters)
```

---

## Documentation

### Tutorials

Step-by-step hands-on walkthroughs that build working pipelines with expected output:

- [Tutorial 1: Semantic Vector Search with VectorIndex](docs/tutorials/01-semantic-vector-search.md) — Build an in-memory embedding index, insert `f32` buffers and lists, run exact top-K cosine queries, and compare with L2 distance.
- [Tutorial 2: Photo Deduplication and Burst Clustering](docs/tutorials/02-photo-dedup-and-burst-clustering.md) — Combine 64-bit `PhashIndex` near-duplicate detection with `cluster_temporal_graph()` for multi-camera photo shoots.

### How-to guides

Practical recipes for real-world tuning, edge cases, and cross-package integration:

- [Choose Cosine Similarity vs L2 Distance and Normalize Embeddings](docs/how-to/choose-cosine-vs-l2-and-normalize.md) — Metric trade-offs, pre-normalization with `normalize_f32()`, L2 re-ranking, and zero/`NaN` guards.
- [Tune pHash Hamming Thresholds and Banded Lookups](docs/how-to/tune-phash-hamming-thresholds.md) — Threshold ranges for exact copies vs recompression vs crops, 4-band and 8-band lookup paths, and hex/int interoperability.
- [Cluster Camera Bursts and Events with Temporal Graphs](docs/how-to/cluster-bursts-and-events.md) — Configuring `sim_threshold`, `time_window_ms`, cross-camera tags, and selecting hero frames per burst.
- [Combine KiranaVec with KiranaONNX and KiranaDB](docs/how-to/combine-with-kiranaonnx-and-kiranadb.md) — Extracting CLIP embeddings with `KiranaONNX`, persisting vectors and pHashes in `KiranaDB`, and hydrating indexes on startup.

### Topic guides

Architectural design, complexity analysis, and algorithmic proofs:

- [Architecture and Pure-Kirana AOT Performance](docs/topics/architecture-and-aot-performance.md) — Four-module layout, zero-copy `f32` buffer fast paths, memory sizing, and exact flat search vs external ANN servers.
- [Banded pHash Indexing and Temporal Clustering Math](docs/topics/banded-phash-and-clustering-math.md) — Nibble popcount, 4-band and 8-band pigeonhole proofs, and incremental Lance-Williams UPGMA with 96-frame boundary-overlap merging.

### Reference

Complete specifications for every public class, method, function, input schema, and `ValueError` condition:

- [Vector Index and Metrics API Reference](docs/reference/vector-index-api.md) — `l2_norm`, `normalize_f32`, `cosine_sim`, `l2_distance`, `VectorIndex`, `create_vector_index`.
- [PhashIndex and Hamming Distance API Reference](docs/reference/phash-index-api.md) — `hamming_distance`, `hamming_hex`, `PhashIndex`, `create_phash_index`.
- [Temporal Clustering API Reference](docs/reference/clustering-api.md) — `cluster_temporal_graph`, item schema, affinity formula, and validation rules.

### API reference

- [Generated KEP-002 API Reference (GitHub Pages)](https://rvanveshana.github.io/kiranavec/latest/api/kiranavec/) — Auto-generated documentation for `kiranavec`, `kiranavec.vectors`, `kiranavec.phash`, and `kiranavec.clustering`.

---

## Testing, Linting & Quality Checks

Run the unit test suite, strict KEP-001/KEP-002 linter, and source-file line budget check from the repository root:

```powershell
# Run full unit test suite
kirana test

# Verify KEP-001 style/correctness and 100% KEP-002 KDoc coverage
kiranalint --kdoc --strict src

# Verify all source, test, and tool files satisfy the 450 non-KDoc line budget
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

Contributions of every kind — bug fixes, new features, tests, benchmarks, documentation improvements, and examples — are warmly welcomed. See **[CONTRIBUTING.md](CONTRIBUTING.md)** to get started.
