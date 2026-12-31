# Vector Search, Distance Metrics & Persistence Guide

Compute L2 norms, cosine similarity, and Euclidean distance, run exact Top-K semantic search with `VectorIndex`, and persist `f32` embeddings in `KiranaDB` using 100% pure-KiranaLang AOT code.

**KiranaVec** (`kiranavec.vectors`) provides exact, dependency-free vector math and flat-index Top-K search built directly on `kirana.buffers` `f32` arrays. Every function accepts both contiguous `f32` buffers (zero-copy fast path) and standard KiranaLang numeric lists, while enforcing strict dimension validation and `NaN`/`Inf`/zero-vector safety.

```mermaid
flowchart LR
    Ingest["Raw f32 Buffers or Lists"] --> Norm["normalize_f32()"]
    Norm --> DB["KiranaDB Persistence (SQLite WAL)"]
    DB --> Hydrate["Startup Hydration"]
    Hydrate --> VIdx["VectorIndex (In-Memory Unit Vectors)"]
    Query["Query Vector"] --> QNorm["Validate Dim + normalize_f32()"]
    QNorm --> Dot["dot(q, vec[i]) + O(N*K) Selection"]
    VIdx --> Dot
    Dot --> Hits["Top-K Matches [{id, score}]"]
```

---

## Working with `f32` Buffers and Numeric Lists

Contiguous `f32` buffers allocated with `kirana.buffers.alloc("f32", dim)` eliminate boxed-list indirection and let KiranaLang's native `dot(a, b)` execute tight inner products. For scripting, tests, and quick prototypes, KiranaVec also accepts plain numeric lists and converts them cleanly into `f32` buffers under the hood.

```kirana
# kirana: language=en
from kirana.buffers import alloc, get as buf_get, set as buf_set
from kiranavec import cosine_sim

def make_vec(values: list):
    n = values.length()
    buf = alloc("f32", n)
    i = 0
    while i < n:
        buf_set(buf, i, float(values[i]))
        i = i + 1
    return buf

v_buf = make_vec([0.85, 0.25, 0.10, 0.45])
print("Component 0:", buf_get(v_buf, 0))
print("Buffer vs list cosine:", cosine_sim(v_buf, [0.80, 0.30, 0.10, 0.40]))
```

> [!TIP]
> When integrating with **KiranaONNX**, model inference outputs are already returned as flat `f32` buffers. Pass them straight into `VectorIndex.add()` or `cosine_sim()` for the zero-copy fast path.

---

## Core Vector Metrics & Normalization API

Import metric helpers directly from the top-level `kiranavec` package (or `kiranavec.vectors`):

```kirana
from kiranavec import l2_norm, normalize_f32, cosine_sim, l2_distance
```

### Function Reference

| Function | Signature | Return Range | Edge & Validation Behavior |
| :--- | :--- | :--- | :--- |
| `l2_norm` | `l2_norm(vec) -> float` | `[0.0, +inf)` | Returns `0.0` for empty, zero, `NaN`, or `Inf` vectors |
| `normalize_f32` | `normalize_f32(vec)` | Unit `f32` buffer (`\|\|v\|\| = 1.0`) | Returns zero-filled `f32` buffer if empty, non-finite, or `l2_norm <= 1e-7` |
| `cosine_sim` | `cosine_sim(a, b) -> float` | `[-1.0, 1.0]` | Raises `ValueError` on dim mismatch; returns `0.0` on empty/zero/`NaN`/`Inf`; clamps rounding noise to `[-1.0, 1.0]` |
| `l2_distance` | `l2_distance(a, b) -> float` | `[0.0, +inf)` | Raises `ValueError` on dim mismatch; returns `0.0` on empty or non-finite inputs |

---

### `l2_norm(vec)` — Euclidean Magnitude

Computes the Euclidean (L2) norm `sqrt(dot(vec, vec))` of an `f32` buffer or numeric list. Empty vectors, all-zero vectors, and vectors containing `NaN` or `Inf` safely return `0.0`.

```kirana
# kirana: language=en
from kiranavec import l2_norm

print("L2 norm:", l2_norm([3.0, 4.0]))  # 5.0
print("Empty norm:", l2_norm([]))       # 0.0
```

### `normalize_f32(vec)` — Unit-Length Normalization

Allocates a new `f32` buffer of the same length and scales each element by `1.0 / l2_norm(vec)` so `l2_norm(out) == 1.0`. If the input is empty, non-finite (`NaN`/`Inf`), or has `l2_norm(vec) <= 1e-7`, it avoids division by zero and returns a freshly allocated zero-filled `f32` buffer without mutating the caller's input.

```kirana
# kirana: language=en
from kirana.buffers import dot
from kiranavec import normalize_f32, l2_norm

unit_a = normalize_f32([3.0, 4.0, 0.0])
unit_b = normalize_f32([6.0, 8.0, 0.0])

# For unit vectors, cosine similarity is a single dot() call
print("Unit norm:", l2_norm(unit_a), "Cosine:", dot(unit_a, unit_b))
```

> [!NOTE]
> `normalize_f32` always allocates and returns a **new** `f32` buffer. Your original unnormalized embedding remains untouched.

### `cosine_sim(a, b)` — Scale-Invariant Directional Similarity

Validates that `a` and `b` have identical lengths (raising `ValueError` on mismatch), then computes `dot(a, b) / (l2_norm(a) * l2_norm(b))` clamped to `[-1.0, 1.0]`. Returns `0.0` for empty, zero-norm (`<= 1e-7`), or non-finite vectors.

- **`1.0`**: Identical direction (strong semantic or visual match).
- **`0.0`**: Orthogonal embeddings (or zero/empty vector).
- **`-1.0`**: Opposite direction.

Use `cosine_sim` when comparing CLIP image/text embeddings, sentence transformers, or face descriptors where orientation carries meaning regardless of vector scale.

### `l2_distance(a, b)` — Euclidean Spatial Distance

Validates that `a` and `b` have identical lengths (raising `ValueError` on mismatch) and computes `sqrt(sum((a[i] - b[i])^2))`.

- **`0.0`**: Identical coordinates (or empty vectors).
- **Larger values**: Greater spatial separation.

Use `l2_distance` when absolute feature magnitude matters (color histograms, spatial coordinates, or metric-learning models trained with Euclidean triplet loss). For unit-normalized vectors, Euclidean distance and cosine similarity are monotonically related: `l2_distance(a, b)^2 = 2 * (1 - cosine_sim(a, b))`.

---

## Exact Top-K Search with `VectorIndex`

`VectorIndex` is an in-memory flat index built for **100% exact Top-K cosine similarity search** at desktop scale (1,000 to 100,000+ embeddings).

### Constructor & Methods

```kirana
from kiranavec import VectorIndex, create_vector_index
```

| Symbol | Signature | Behavior |
| :--- | :--- | :--- |
| `VectorIndex` | `VectorIndex(dim: int)` | Creates an empty index for positive integer dimension `dim`; raises `ValueError` if `dim <= 0` |
| `create_vector_index` | `create_vector_index(dim: int) -> VectorIndex` | Convenience factory returning `VectorIndex(dim)` |
| `.count` | `idx.count() -> int` | Returns the total number of indexed vectors |
| `.add` | `idx.add(item_id: str, vec) -> VectorIndex` | Validates `length(vec) == self.dim`, normalizes via `normalize_f32`, appends under `item_id`; returns `self` |
| `.search` | `idx.search(query_vec, top_k: int = 10, min_score: float = -1.0) -> list` | Validates `top_k > 0` and `length(query_vec) == self.dim`, returns `[]` on zero-norm/`NaN` queries, returns up to `top_k` dicts `{"id", "score"}` sorted descending |

### How `.search()` Keeps Latency Low

1. **Pre-normalized storage**: Every vector is normalized once at `.add()` time. At query time, `query_vec` is normalized once and each candidate score is a single `dot(q, self.vecs[i])` call—no per-candidate `sqrt` or division.
2. **Early exit on degenerate queries**: Empty indexes and zero-norm or `NaN` queries short-circuit immediately and return `[]`.
3. **Threshold pre-filtering**: Candidates with `score < min_score` are discarded before Top-K selection.
4. **Partial selection sort (`O(N * K)`)**: Selects only the top `K` matches in-place instead of sorting all `N` items in `O(N log N)`.

### Complete Top-K Semantic Search Example

```kirana
# kirana: language=en
from kirana.buffers import alloc, set as buf_set
from kiranavec import create_vector_index

def vec4(a: float, b: float, c: float, d: float):
    v = alloc("f32", 4)
    buf_set(v, 0, a)
    buf_set(v, 1, b)
    buf_set(v, 2, c)
    buf_set(v, 3, d)
    return v

idx = create_vector_index(4)
idx.add("hampi_chariot", vec4(0.92, 0.14, 0.35, 0.08))
idx.add("mysore_palace", vec4(0.89, 0.21, 0.39, 0.11))
idx.add("coorg_coffee", [0.12, 0.94, 0.20, 0.25])
idx.add("gokarna_beach", [0.08, 0.18, 0.95, 0.22])

print("Indexed items:", idx.count())

hits = idx.search([0.90, 0.18, 0.37, 0.10], top_k=2, min_score=0.75)
for h in hits:
    print(h["id"], "-> cosine:", h["score"])
```

---

## Persisting and Reloading Embeddings with `KiranaDB`

Because `VectorIndex` runs in RAM for sub-millisecond scans, desktop applications (photo managers, local RAG assistants, code search tools) persist normalized vectors in **KiranaDB** (vendored SQLite WAL) and hydrate `VectorIndex` on startup:

```kirana
# kirana: language=en
from kirana.buffers import get as buf_get
from kiranadb import open_db, Model, CharField, IntField, JsonField
from kiranavec import create_vector_index, normalize_f32

def embedding_model() -> Model:
    return Model("embeddings", [
        CharField("id", primary_key=true),
        CharField("label", index=true),
        IntField("dim"),
        JsonField("values")
    ])

def buf_to_list(buf, dim: int) -> list:
    out = []
    i = 0
    while i < dim:
        out.append(buf_get(buf, i))
        i = i + 1
    return out

async def save_embedding(db, item_id: str, label: str, raw_vec, dim: int):
    unit_vec = normalize_f32(raw_vec)
    Emb = embedding_model()
    await db.objects(Emb).create({
        "id": item_id,
        "label": label,
        "dim": dim,
        "values": buf_to_list(unit_vec, dim)
    })

async def load_vector_index(db, dim: int):
    Emb = embedding_model()
    rows = await db.objects(Emb).filter("dim", "=", dim).all()
    idx = create_vector_index(dim)
    for row in rows:
        # VectorIndex.add() accepts numeric lists directly
        idx.add(row["id"], row["values"])
    return idx

async def main():
    db = await open_db("catalog.db", 4)
    await db.auto_migrate([embedding_model()])

    await save_embedding(db, "shot_001", "Hampi Sunset", [0.92, 0.14, 0.35, 0.08], 4)

    idx = await load_vector_index(db, 4)
    hits = idx.search([0.90, 0.16, 0.36, 0.10], 5, 0.80)
    print("Loaded", idx.count(), "vectors | Top hit:", hits[0]["id"], hits[0]["score"])
    await db.close()
```

> [!IMPORTANT]
> For catalogs larger than 50,000 × 512-dim embeddings, store raw binary `f32` payloads in KiranaDB's `BlobField` or `open_blob_cache()` to eliminate JSON parsing time on startup.

---

## Pure-Kirana AOT Speed & Memory Sizing

| Property | KiranaVec (Pure Kirana AOT) | External C++ ANN Libraries (FAISS / HNSWlib) |
| :--- | :--- | :--- |
| **Recall accuracy** | **100% exact recall** (no ANN recall drift) | Approximate (`efSearch` / `M` / `nprobe` tuning) |
| **External DLL / runtime footprint** | **0 bytes** (compiled into your binary) | 20–150 MB native wheels + OpenMP / MKL runtimes |
| **Memory per 512-dim `f32` vector** | **2 KB** (`512 * 4 bytes`) | 2 KB + HNSW graph adjacency overhead (2–4×) |
| **10,000 × 512-dim memory footprint** | **~20 MB RAM** | ~40–80 MB RAM |
| **Insert / update cost** | **O(dim)** instant append | Graph link insertion or periodic rebuilds |
| **FFI boundary overhead** | **Zero** (native `kirana.buffers.dot`) | Cross-language marshaling per query |

---

## Next Steps

- Pair semantic vector search with 64-bit perceptual duplicate detection and temporal burst grouping in [pHash Indexing & Temporal Burst Clustering](phash-and-burst-clustering.md).
- Inspect internal algorithms and complexity bounds in [Architecture & Algorithms](architecture.md).
- Browse all exported symbols in the [API Reference](../api/kiranavec/).
