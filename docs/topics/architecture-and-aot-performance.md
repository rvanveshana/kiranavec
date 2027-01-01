# Architecture and Pure-Kirana AOT Performance

Explore KiranaVec's four-module pure-KiranaLang layout, contiguous f32 buffer storage, exact top-K scan mechanics, and memory footprint for desktop AOT builds.

KiranaVec is written entirely in KiranaLang under `src/` with zero external C, C++, BLAS, or DLL dependencies. When you build an application with `kirana build`, every vector loop, hash band lookup, and clustering pass compiles straight into the standalone binary across Windows, Linux, and macOS.

## Module Layout

| File | Responsibility | Exported Symbols |
| :--- | :--- | :--- |
| `src/kiranavec.krn` | Public facade package | Re-exports all classes, factories, metric functions, pHash functions, and `cluster_temporal_graph` |
| `src/kiranavec/vectors.krn` | Vector math & flat Top-K index | `l2_norm`, `normalize_f32`, `cosine_sim`, `l2_distance`, `VectorIndex` |
| `src/kiranavec/phash.krn` | 64-bit Hamming distance & banded index | `hamming_distance`, `hamming_hex`, `PhashIndex` |
| `src/kiranavec/clustering.krn` | Temporal-semantic burst clustering | `cluster_temporal_graph` |

```mermaid
flowchart TD
    Facade["src/kiranavec.krn (Public Facade)"] --> Vec["src/kiranavec/vectors.krn"]
    Facade --> Ph["src/kiranavec/phash.krn"]
    Facade --> Cl["src/kiranavec/clustering.krn"]
    Cl -->|"normalize_f32"| Vec
    Vec -->|"alloc / length / get / set / dot"| Buf["kirana.buffers (f32)"]
    Vec -->|"sqrt"| Math["kirana.math"]
```

## Flat `f32` Buffer Storage and Zero-Copy Input Path

Every function in `src/kiranavec/vectors.krn` routes inputs through `_to_f32_buf(vec)`:

- **Buffer fast path**: if `type(vec) == "buffer"`, `_to_f32_buf` returns `vec` directly with zero allocation and zero element copies. Native `kirana.buffers.dot(a, b)` executes directly over contiguous 32-bit floats.
- **Numeric list ergonomic path**: if `type(vec) == "list"`, `_to_f32_buf` allocates `alloc("f32", n)`, validates each element is `"int"` or `"float"`, and packs it once into contiguous `f32` memory.
- **Strict rejection**: any other type or non-numeric list element raises `ValueError` immediately.

### Why `VectorIndex` Pre-Normalizes on Insert

Inside `VectorIndex`:
1. `.add(item_id, vec)` checks `buf_len(b) == self.dim`, runs `normalize_f32(b)` once, and appends the unit `f32` buffer to `self.vecs` and `item_id` to `self.ids`.
2. `.search(query_vec, top_k, min_score)` normalizes `query_vec` once, then scores every indexed item with a single `dot(q, self.vecs[i])` call—no per-item square root or division inside the `N`-vector scan loop.
3. Candidates passing `sc >= float(min_score)` are collected into `scored`, and an in-place **partial selection sort** selects only the top `k = min(top_k, M)` items in `O(M * K)` time instead of sorting all `M` entries in `O(M log M)`.

Because `K` is typically `5` to `20` while `N` is `1,000` to `100,000`, partial selection sort avoids full-sort overhead while guaranteeing **100% exact recall** and deterministic ranking.

## Defensive Numerical Guarantees (VM and AOT Parity)

Floating-point edge cases and integer width differences often cause silent divergence between interpreted VMs and compiled native code. KiranaVec eliminates both:

- **Pure IEEE-754 finiteness check**: `_is_finite(x)` checks `(x == x) and ((x - x) == 0.0)`, catching both `NaN` and `±Inf` without platform-specific math flags.
- **Zero-norm and `1e-7` guard**: `normalize_f32`, `cosine_sim`, and `VectorIndex.search` guard against `norm <= 0.0000001` so division by tiny denormals never overflows to `Inf`.
- **Cosine clamping**: dot products slightly exceeding `1.0` or falling below `-1.0` due to `f32` rounding are clamped back into `[-1.0, 1.0]`.
- **Canonical 16-char lowercase hex in `PhashIndex`**: storing perceptual hashes as 16-character strings (`0-9a-f`) rather than relying on narrow integer keys guarantees identical 64-bit MSB behavior across VM and Native AOT targets.

## Complexity and Memory Footprint

| Operation | Time Complexity | Space Complexity | Exactness |
| :--- | :--- | :--- | :--- |
| `l2_norm(vec)` / `normalize_f32(vec)` | `O(D)` | `O(1)` / `4 * D` bytes | Exact |
| `cosine_sim(a, b)` / `l2_distance(a, b)` | `O(D)` | `O(1)` (buffer inputs) | Exact |
| `VectorIndex.add(id, vec)` | `O(D)` | `4 * D` bytes (`f32`) + ID ref | Exact |
| `VectorIndex.search(q, K, min_s)` | `O(N * D + M * K)` | `O(M)` scored candidates | 100% exact |
| `PhashIndex.add(id, h)` | `O(1)` (4 band inserts) | ~128 bytes / item | Exact (64-bit) |
| `PhashIndex.query(h, max_dist <= 3)` | `O(candidates)` via 4 bands | `O(candidates)` | 100% exact |
| `PhashIndex.query(h, max_dist >= 4)` | `O(N)` | `O(matches)` | 100% exact |
| `PhashIndex.find_duplicate_groups(<= 7)` | `O(N + candidate_pairs)` | `O(N)` | Exact per seed |
| `cluster_temporal_graph(items)` | `O(N log N + N * W)` (`W <= 96`) | `O(N + W^2)` | Exact UPGMA per chunk |

### Desktop RAM Sizing for `VectorIndex`

Each stored vector occupies `4 * dim` bytes of contiguous `f32` memory plus the `ids` list slot:

| Catalog Size | 384-dim (`f32`) | 512-dim (`f32`) | 768-dim (`f32`) |
| :--- | :---: | :---: | :---: |
| **1,000 vectors** | ~1.5 MB | ~2.0 MB | ~3.0 MB |
| **10,000 vectors** | ~15 MB | ~20 MB | ~30 MB |
| **50,000 vectors** | ~75 MB | ~100 MB | ~150 MB |
| **100,000 vectors** | ~150 MB | ~200 MB | ~300 MB |

## Exact Flat Search vs. External ANN Servers

| Scale | Recommended Approach |
| :--- | :--- |
| **1 – 100,000 vectors** (desktop apps, photo culling, local RAG, CLI tools) | KiranaVec `VectorIndex`: 100% exact recall, zero external DLLs, instant startup, zero index tuning (`M`, `efSearch`, `nprobe`) |
| **100,000 – 500,000 vectors** (large local workstation archive) | Partition by folder, date, or workspace into multiple `VectorIndex` instances or pre-filter rows in `KiranaDB` |
| **1,000,000+ vectors** (multi-tenant cloud retrieval cluster) | Dedicated distributed ANN database (Qdrant, Milvus, pgvector HNSW, or FAISS IVF-PQ) |

## Related Guides

- Banding proofs and UPGMA equations: [Banded pHash and Clustering Math](banded-phash-and-clustering-math.md).
- Integration with `KiranaONNX` and `KiranaDB`: [Combine KiranaVec with KiranaONNX and KiranaDB](../how-to/combine-with-kiranaonnx-and-kiranadb.md).
- API specifications: [Vector Index API Reference](../reference/vector-index-api.md).
