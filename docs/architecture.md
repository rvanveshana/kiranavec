# KiranaVec Architecture & Algorithms

Understand the internal module layout, exact vector search pipeline, 64-bit multi-band perceptual hash index, and incremental average-linkage temporal clustering powering **KiranaVec**.

KiranaVec is written 100% in pure KiranaLang under `src/` with zero native C/C++ dependencies or external DLLs. Every hot loop operates directly on contiguous `kirana.buffers` `f32` buffers and flat lists so `kirana build` compiles the entire library straight into your standalone executable on Windows, Linux, and macOS.

---

## Module Layout

| File | Role | Key Exports |
| :--- | :--- | :--- |
| `src/kiranavec.krn` | Public package facade | `VectorIndex`, `PhashIndex`, `create_vector_index`, `create_phash_index`, `l2_norm`, `normalize_f32`, `cosine_sim`, `l2_distance`, `hamming_distance`, `hamming_hex`, `cluster_temporal_graph` |
| `src/kiranavec/vectors.krn` | Vector metrics & flat Top-K index | `l2_norm`, `normalize_f32`, `cosine_sim`, `l2_distance`, `VectorIndex` |
| `src/kiranavec/phash.krn` | 64-bit Hamming distance & multi-band index | `hamming_distance`, `hamming_hex`, `PhashIndex` |
| `src/kiranavec/clustering.krn` | Temporal-semantic burst clustering | `cluster_temporal_graph` |

```mermaid
flowchart TD
    Facade["src/kiranavec.krn (Public Facade)"] --> Vec["src/kiranavec/vectors.krn"]
    Facade --> Ph["src/kiranavec/phash.krn"]
    Facade --> Cl["src/kiranavec/clustering.krn"]
    Cl -->|"normalize_f32"| Vec
    Vec -->|"alloc / length / dot"| Buf["kirana.buffers (f32)"]
    Vec -->|"sqrt"| Math["kirana.math"]
```

---

## 1. Vector Metrics & `VectorIndex` (`src/kiranavec/vectors.krn`)

### Zero-Copy `f32` Fast Path + List Ergonomics
Every public function (`l2_norm`, `normalize_f32`, `cosine_sim`, `l2_distance`) and `VectorIndex` method passes inputs through `_to_f32_buf(vec)`:

- **`kirana.buffers` buffer**: returned directly with zero allocation or copy, feeding straight into native `dot(a, b)`.
- **KiranaLang `list`**: validated element-by-element (`int` or `float`) and packed once into a contiguous `f32` buffer.
- **Invalid type**: raises `ValueError` immediately.

### Defensive Validation & Numerical Safety
Vector libraries frequently fail silently across runtimes when given mismatched lengths or corrupted embeddings. `src/kiranavec/vectors.krn` enforces deterministic safety across both VM and Native AOT:

- **Dimension validation**: `VectorIndex(dim)` requires `dim > 0`; `.add()` and `.search()` verify `length(vec) == self.dim`; `cosine_sim(a, b)` and `l2_distance(a, b)` require `length(a) == length(b)` and raise `ValueError` on mismatch instead of crashing or silently truncating.
- **`NaN` / `Inf` / Zero-Vector guards**: every squared norm checks `not (sq > 0.0) or not _is_finite(sq)` using pure IEEE-754 comparisons (`(x == x) and ((x - x) == 0.0)`), returning `0.0` (for metrics) or a zero-filled buffer (for `normalize_f32`) instead of propagating `NaN`.
- **Zero-norm queries**: `VectorIndex.search()` checks query norm up front and returns `[]` immediately for zero-norm or non-finite queries, while validating `top_k > 0`.
- **Cosine clamping**: floating-point rounding slightly outside `[-1.0, 1.0]` is clamped back into `[-1.0, 1.0]`.

### Unit-Normalized Top-K Selection
1. `.add(item_id, vec)` normalizes `vec` once to unit length (`||v|| = 1.0`), reducing every future cosine comparison to a single `dot(q, vec[i])`.
2. `.search(query_vec, top_k, min_score)` filters candidates below `min_score` and runs an in-place **partial selection sort (`O(N * K)`)** rather than a full `O(N log N)` sort, keeping latency in single-digit milliseconds for desktop-scale datasets (1,000–100,000 vectors) with **100% exact recall**.

---

## 2. 64-Bit Perceptual Hash Index (`src/kiranavec/phash.krn`)

### Canonical 16-Character Hex Storage for VM/AOT Parity
To guarantee identical 64-bit precision across every KiranaLang target (without 48-bit integer truncation):

- `PhashIndex` stores every hash as a **canonical 16-character lowercase hexadecimal string** (`0-9a-f`).
- `.add(item_id, h)`, `.query(h, max_dist)`, and `.query_within(hash_val, max_dist)` accept **either** a 16-character hex string (case-insensitive) **or** a 64-bit integer (converted via 16-nibble arithmetic shifts `v & 15`, `v >> 4` covering all 64 bits including two's-complement negative integers).
- `hamming_hex(a, b)` requires `a.length() == b.length()` and strictly rejects any non-hexadecimal character with `ValueError`.
- `hamming_distance(a, b)` computes XOR popcount across all 16 nibbles (all **64 bits**) using a 16-entry lookup table `_pop4`.

### Multi-Band Pigeonhole Acceleration
Splitting a 64-bit hex hash into disjoint fixed-width bands yields exact candidate pruning with **zero false negatives**:

- **4-Band Index (`max_dist <= 3`)**: `PhashIndex` maintains four persistent hash tables keyed by the four 4-character (16-bit) hex bands `h[0:4]`, `h[4:8]`, `h[8:12]`, and `h[12:16]`. By the pigeonhole principle, any two 64-bit hashes within Hamming distance `<= 3` must share at least one identical 16-bit band, eliminating >99% of comparisons before exact `hamming_hex` verification.
- **8-Band Index (`4 <= max_dist <= 7`) in `find_duplicate_groups`**: For medium thresholds (including the default `max_dist = 6`), `find_duplicate_groups` builds an `O(N)` 8-band table over 2-character (8-bit) hex slices `h[0:2]..h[14:16]`. Any pair differing in at most 7 bits must share at least one identical 8-bit byte, avoiding `O(N^2)` brute force while maintaining 100% exact recall.
- **Linear Fallback (`max_dist >= 8`)**: For wide thresholds, exact unvisited comparison guarantees zero missed duplicates.

---

## 3. Temporal-Semantic Agglomerative Clustering (`src/kiranavec/clustering.krn`)

Greedy single-linkage photo grouping suffers from **chaining drift** (Frame 1 links to Frame 2, Frame 2 links to Frame 3, eventually merging an entire ceremony into one giant cluster). `cluster_temporal_graph` prevents chaining drift while scaling cleanly to multi-thousand-photo shoots:

1. **Input Validation & Normalization**: Validates every item dictionary (`"id"`, `"vec"`, and `"ts_ms"` or `"ts"`), enforces consistent vector dimensions, and L2-normalizes all vectors once.
2. **`O(N log N)` Iterative Merge Sort**: Sorts item indices chronologically by capture timestamp without recursion-depth limits.
3. **Strict Temporal-Gap Segmentation**: Splits the sorted timeline strictly where consecutive timestamps exceed `time_window_ms` (`cur_ts - prev_ts > time_window_ms`). Continuous camera bursts of 30, 50, or 90 frames are **never** arbitrarily severed at a small fixed cap.
4. **Upper-Triangle Incremental Average Linkage (`O(W^2)`)**:
   - Computes pairwise affinity once over the upper triangle (`i < j`), combining cosine similarity, an optional `-0.08` cross-camera body penalty, and a smooth `[0.0, +0.05]` temporal proximity bonus.
   - Uses **`-2.0`** as the out-of-window sentinel (checked with `s < -1.5`), so legitimate negative cosine similarities in `[-1.0, -0.5)` are never misclassified as out-of-window.
   - Updates cluster-pair affinity sums and veto flags incrementally via the Lance-Williams UPGMA formula in `O(W)` per merge instead of recomputing all inner pairs from scratch.
5. **Boundary-Overlap Merging for Huge Continuous Bursts**: If a single continuous burst exceeds 96 frames (`_max_chunk = 96`), it is clustered in 96-frame chunks and merged across overlapping chunk boundaries using the same exact average-linkage criterion, reconnecting bursts seamlessly without `O(N^3)` blowup.

---

## Complexity & Memory Summary

| Operation | Time Complexity | Space Complexity | Exactness |
| :--- | :--- | :--- | :---: |
| `VectorIndex.add` | `O(D)` | `4 * D` bytes (`f32`) | Exact |
| `VectorIndex.search` | `O(N * D + N * K)` | `O(N)` | 100% exact |
| `PhashIndex.add` | `O(1)` (4 band inserts) | ~128 B / item | Exact (64-bit) |
| `PhashIndex.query` (`max_dist <= 3`) | `O(candidates)` via 4 bands | `O(candidates)` | 100% exact |
| `PhashIndex.find_duplicate_groups` (`<= 7`) | `O(N + candidate_pairs)` | `O(N)` | 100% exact |
| `cluster_temporal_graph` | `O(N log N + N * W)` (`W <= 96`) | `O(N + W^2)` | Exact UPGMA per segment |

---

## Next Steps

- Explore vector search and `KiranaDB` persistence in [Vector Search, Distance Metrics & Persistence](vector-search-and-metrics.md).
- Tune near-duplicate thresholds and camera burst clustering in [pHash Indexing & Temporal Burst Clustering](phash-and-burst-clustering.md).
- Review real-world deployment patterns in [Use Cases & Advantages](use-cases-and-advantages.md).
