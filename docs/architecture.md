# KiranaVec Architecture & Algorithms

KiranaVec is written 100% in KiranaLang (`bindings/kirana/kiranavec/`) so that `kirana build` compiles every tight inner loop straight to native SIMD-friendly machine code with zero FFI overhead and zero external DLLs.

## 1. `VectorIndex` (`bindings/kirana/kiranavec/vector_index.krn`)

- Operates directly on `kirana.buffers` `f32` vectors (`dot` / `cosine_sim` / `l2_distance`).
- Automatically L2-normalizes vectors on `add(id, vec)` so cosine similarity reduces to a single inner dot product during `search(query_vec, top_k)`.
- Ideal for desktop-scale local indexes (1,000 to 100,000 embeddings) where sub-10 ms exact recall eliminates approximate-index recall tuning headaches.

## 2. `PhashIndex` (`bindings/kirana/kiranavec/phash.krn`)

- Represents 64-bit hashes as 16-character lowercase hex strings (`0-9a-f`), keeping full 64-bit precision identically across Kirana's 48-bit VM integers and 64-bit Native AOT.
- Uses a **4-band (16-bit per band) multi-index hash table**: by the pigeonhole principle, any two 64-bit hashes within Hamming distance `<= 3` are guaranteed to share at least one identical 16-bit band, cutting candidate comparisons by >99% before exact nibble-popcount verification.

## 3. Temporal-Semantic Agglomerative Clustering (`bindings/kirana/kiranavec/cluster.krn`)

Naive photo-deduplication tools use single-linkage or greedy first-anchor clustering, which causes **chaining drift** (Frame 1 matches Frame 2, Frame 2 matches Frame 3, merging an entire 30-minute ceremony into one giant cluster).

`cluster_temporal_graph` eliminates chaining drift using **average-linkage agglomerative clustering**:
1. Computes pairwise affinity fusing **cosine similarity**, **sub-second EXIF capture time window (`max_dt_ms`)**, and **camera body bonus** (`camera`).
2. Iteratively merges only the highest average-affinity cluster pair whose average linkage exceeds `sim_threshold`.
3. Produces tight, photographer-accurate burst groups ready for side-by-side comparison and best-shot selection.
