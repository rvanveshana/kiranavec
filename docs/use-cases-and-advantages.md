# KiranaVec Use Cases & Advantages

Discover why pure-KiranaLang AOT vector search, 64-bit multi-band perceptual hashing, and incremental average-linkage burst clustering outperform heavy native vector stacks for desktop and offline AI applications.

---

## Why Teams Choose KiranaVec

### 1. Zero Packaging & Cross-Platform Friction
Shipping C++ vector libraries (`FAISS`, `HNSWlib`, `OpenBLAS`, `MKL`) inside desktop apps means wrestling with OS-specific DLLs, OpenMP runtime conflicts, AVX2/NEON build matrices, and 50–150 MB installer bloat. Because **KiranaVec** is 100% pure KiranaLang, `kirana build` compiles every vector loop straight into your single native binary across **Windows, Linux, and macOS** with zero extra files.

### 2. 100% Exact Recall Without ANN Tuning
Approximate nearest-neighbor graphs (HNSW, IVF-PQ) shine at tens of millions of vectors—but at desktop scale (1,000 to 100,000 local embeddings), flat unit-normalized dot-product search in native AOT code delivers **single-digit-millisecond latency with 100% exact recall**:

- Zero `efSearch`, `M`, or `nprobe` tuning parameters.
- Zero graph corruption, index rebuild pauses, or tombstone fragmentation when adding/reloading items.
- Deterministic cosine scores on every run, backed by strict dimension and `NaN`/`Inf` validation.

### 3. True 64-Bit pHash Parity (VM & Native AOT)
Many lightweight perceptual hash indexes silently truncate hashes to 32 or 48 bits or scan `O(N^2)` pairs during deduplication. KiranaVec's `PhashIndex` stores canonical 16-character lowercase hexadecimal hashes, validates every hex character strictly, and accelerates both `query_within` (4-band 16-bit pigeonhole) and `find_duplicate_groups` (4-band and 8-band pigeonhole) with **zero false negatives**.

### 4. Burst Clustering That Matches How Photographers Shoot
Single-linkage clustering chains unrelated shots together during long events, while naive fixed-slice caps arbitrarily split continuous high-speed bursts. `cluster_temporal_graph()` splits strictly on EXIF time gaps, uses incremental `O(W^2)` average-linkage merging with a cross-camera penalty and proximity bonus, and reconciles huge continuous bursts across chunk boundaries—producing clean, non-chaining burst groups ready for culling.

### 5. Native Fit with the KiranaLang AI & Media Stack
- **KiranaONNX**: Pass `f32` embedding buffers from CLIP, SigLIP, BGE, or MiniLM straight into `VectorIndex.add()` with zero conversion copy.
- **KiranaIMG**: Pass 16-character `phash_hex()` strings straight into `PhashIndex.add()` and `hamming_hex()`.
- **KiranaDB**: Persist normalized embeddings and asset metadata in local SQLite WAL and hydrate `VectorIndex` on app startup.

---

## Production Use Cases

### Event & Wedding Photo Culling Pipelines
Professional photographers routinely import 3,000–10,000 RAW/JPEG frames from multi-camera shoots:

1. Compute 64-bit `phash_hex()` with `KiranaIMG` and flag exact/recompressed duplicates instantly via `PhashIndex.find_duplicate_groups(max_dist=4)`.
2. Extract 512-dim CLIP embeddings via `KiranaONNX`.
3. Run `cluster_temporal_graph(shots, sim_threshold=0.84, time_window_ms=15000.0)` with `"camera"` EXIF body tags to isolate every continuous burst cleanly for side-by-side sharpness and blink picking.

### Offline Desktop Semantic Search & Local RAG
Index personal knowledge bases, Markdown vaults, PDF chunks, or local source repositories completely offline:

- 10,000 × 384-dim or 512-dim `f32` embeddings require only **~15–20 MB of RAM**.
- Persist vectors in `KiranaDB` and hydrate into `VectorIndex` at startup for instant exact Top-K retrieval with zero external vector database daemon.

### Media Asset Deduplication & Content Moderation
Ingest user uploads, stock libraries, or video keyframes into `PhashIndex`:

- Run `query_within(incoming_hash, max_dist=3)` in sub-millisecond 4-band pigeonhole time to block exact or recompressed duplicates on upload.
- Run periodic batch audits with `find_duplicate_groups(max_dist=6)` using 8-band candidate indexing to reclaim storage across tens of thousands of assets.

---

## When to Use KiranaVec vs. a Dedicated ANN Server

| Dataset Scale | Recommended Approach |
| :--- | :--- |
| **1 – 100,000 embeddings** (desktop apps, photo shoots, local RAG, CLI tools) | **KiranaVec `VectorIndex`** — 100% exact recall, instant startup, zero external services |
| **100,000 – 500,000 embeddings** (large workstation archive) | Partition by folder/date/category into multiple `VectorIndex` instances or pre-filter in `KiranaDB` |
| **1,000,000+ embeddings** (multi-tenant cloud search cluster) | Dedicated distributed ANN vector database (Qdrant, pgvector HNSW, Milvus, FAISS IVF-PQ) |

---

## Next Steps

- Try the runnable examples in [Vector Search, Distance Metrics & Persistence](vector-search-and-metrics.md).
- Configure duplicate detection and burst clustering in [pHash Indexing & Temporal Burst Clustering](phash-and-burst-clustering.md).
- Review module internals in [Architecture & Algorithms](architecture.md).
