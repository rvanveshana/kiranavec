# Vector Search, Distance Metrics & Persistence Guide

Learn how to compute L2 norms, cosine similarity, and Euclidean distance, run exact Top-K search with `VectorIndex`, and persist `f32` embeddings in `KiranaDB` using pure-Kirana AOT code.

**KiranaVec** (`kiranavec.vectors`) is a **100% pure KiranaLang** vector math and flat-index search module operating directly on contiguous `kirana.buffers` `f32` arrays. Because it requires zero external C++, BLAS, or DLL dependencies, `kirana build` compiles every vector loop straight into your native application executable with zero FFI marshaling overhead.

```mermaid
flowchart LR
    Ingest["Raw f32 Embeddings (ONNX / CLIP / Text)"] --> Norm["normalize_f32()"]
    Norm --> DB["KiranaDB Persistence (SQLite WAL)"]
    DB --> Hydrate["Startup Hydration"]
    Hydrate --> VIdx["VectorIndex (In-Memory Unit Vectors)"]
    Query["Query f32 Buffer"] --> QNorm["normalize_f32()"]
    QNorm --> Dot["dot(q, vec[i]) + O(N*K) Selection"]
    VIdx --> Dot
    Dot --> Hits["Top-K Matches [{id, score}]"]
```

---

## Working with `kirana.buffers` `f32` Vectors

All functions in `kiranavec.vectors` operate directly on typed `f32` buffers created with `kirana.buffers.alloc("f32", dim)`. Contiguous `f32` buffers avoid boxed-list indirection and let KiranaLang's `dot(a, b)` builtin run tight native inner products.

```kirana
# kirana: language=en
from kirana.buffers import alloc, get as buf_get, set as buf_set

def make_vec(values: list) -> any:
    n = values.length()
    buf = alloc("f32", n)
    i = 0
    while i < n:
        buf_set(buf, i, float(values[i]))
        i = i + 1
    return buf

v = make_vec([0.85, 0.25, 0.10, 0.45])
print("Component 0:", buf_get(v, 0))
```

> [!TIP]
> When integrating with **KiranaONNX**, model inference outputs are already returned as flat `f32` buffers. Pass them straight into `VectorIndex.add()` or `cosine_sim()` with zero copy or conversion glue.

---

## Core Vector Metrics & Normalization API

Import metric helpers directly from the top-level `kiranavec` package (or `kiranavec.vectors`):

```kirana
from kiranavec import l2_norm, normalize_f32, cosine_sim, l2_distance
```

### Function Reference

| Function | Signature | Return Range | Zero-Vector / Edge Behavior |
| :--- | :--- | :--- | :--- |
| `l2_norm` | `l2_norm(vec) -> float` | `[0.0, +inf)` | Returns `0.0` when `dot(vec, vec) <= 0.0` |
| `normalize_f32` | `normalize_f32(vec)` | Unit `f32` buffer (`\|\|v\|\| = 1.0`) | Returns zero-filled `f32` buffer if `l2_norm(vec) <= 1e-7` |
| `cosine_sim` | `cosine_sim(a, b) -> float` | `[-1.0, 1.0]` | Returns `0.0` if either vector has `l2_norm <= 1e-7` |
| `l2_distance` | `l2_distance(a, b) -> float` | `[0.0, +inf)` | Iterates across `min(len(a), len(b))` overlapping components |

---

### `l2_norm(vec)` — Euclidean Magnitude

Computes the Euclidean (L2) norm `sqrt(dot(vec, vec))` of a numeric buffer. Guarding `sq <= 0.0` ensures `sqrt` never receives negative floating-point noise and safely returns `0.0` for empty or all-zero vectors.

```kirana
from kirana.buffers import alloc, set as buf_set
from kiranavec import l2_norm

v = alloc("f32", 2)
buf_set(v, 0, 3.0)
buf_set(v, 1, 4.0)

print("L2 norm:", l2_norm(v))  # 5.0
```

### `normalize_f32(vec)` — Unit-Length Normalization

Allocates a new `f32` buffer of the same length and scales each element by `1.0 / l2_norm(vec)` so `l2_norm(out) == 1.0`. If `l2_norm(vec) <= 0.0000001` (`1e-7`), it avoids division by zero and returns a freshly allocated zero-filled `f32` buffer without mutating the caller's input buffer.

```kirana
from kiranavec import normalize_f32, l2_norm
from kirana.buffers import dot

unit_a = normalize_f32(raw_a)
unit_b = normalize_f32(raw_b)

# For unit vectors, cosine similarity is a single dot() call
fast_sim = dot(unit_a, unit_b)
print("Unit norm:", l2_norm(unit_a), "Cosine:", fast_sim)
```

> [!NOTE]
> `normalize_f32` always allocates and returns a **new** `f32` buffer. Your original unnormalized embedding remains untouched.

### `cosine_sim(a, b)` — Scale-Invariant Directional Similarity

Computes `dot(a, b) / (l2_norm(a) * l2_norm(b))` in `[-1.0, 1.0]`. Returns `0.0` if either vector's norm is `<= 1e-7`.

- **`1.0`**: Identical direction (strong semantic or visual match).
- **`0.0`**: Orthogonal / unrelated embeddings (or a zero vector).
- **`-1.0`**: Opposite direction.

Use `cosine_sim` when comparing CLIP image/text embeddings, sentence embeddings, or face descriptors where vector orientation encodes semantics regardless of magnitude.

### `l2_distance(a, b)` — Euclidean Spatial Distance

Computes `sqrt(sum((a[i] - b[i])^2))` over the overlapping prefix length `min(len(a), len(b))`.

- **`0.0`**: Identical coordinates.
- **Larger values**: Greater spatial separation.

Use `l2_distance` when absolute feature magnitude matters (for example, color histograms, spatial coordinates, or metric-learning models trained explicitly with Euclidean triplet loss). For unit-normalized vectors, Euclidean distance and cosine similarity are monotonically linked: `l2_distance(a, b)^2 = 2 * (1 - cosine_sim(a, b))`.

---

## Exact Top-K Search with `VectorIndex`

`VectorIndex` is an in-memory flat index optimized for **exact Top-K cosine similarity queries** over desktop-scale datasets (1,000 to 100,000+ embeddings).

### Constructor & Methods

```kirana
from kiranavec import VectorIndex, create_vector_index
```

| Symbol | Signature | Behavior |
| :--- | :--- | :--- |
| `create_vector_index` | `create_vector_index(dim: int) -> VectorIndex` | Convenience factory returning `VectorIndex(dim)` |
| `VectorIndex.__init__` | `VectorIndex(dim: int)` | Creates an empty index tracking expected dimensionality `dim` |
| `.add` | `idx.add(item_id: str, vec) -> VectorIndex` | L2-normalizes `vec` via `normalize_f32` and appends it under `item_id`; returns `self` for chaining |
| `.count` | `idx.count() -> int` | Returns the total number of indexed vectors |
| `.search` | `idx.search(query_vec, top_k: int = 10, min_score: float = -1.0) -> list` | Normalizes `query_vec`, scores all items via `dot()`, filters `score >= min_score`, returns up to `top_k` dicts `{"id", "score"}` sorted descending |

### How `.search()` Achieves Low Latency

1. **Pre-normalized storage**: Every vector is normalized once at `.add()` time. At query time, `query_vec` is normalized once and each candidate comparison reduces to a single `dot(q, self.vecs[i])` call—eliminating `N` redundant square roots and divisions.
2. **Threshold pre-filtering**: Candidates with `sc < min_score` are discarded immediately before selection, shrinking the candidate list when querying for high-confidence matches (e.g., `min_score = 0.70`).
3. **Partial selection sort (`O(N * K)`)**: Rather than sorting all `N` matches in `O(N log N)` with comparator closure overhead, `VectorIndex.search` selects only the top `K` elements in-place. For typical queries (`K = 5..20`), this runs in a fraction of a millisecond with minimal allocations.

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

# Method chaining works out of the box
(
    idx
    .add("hampi_chariot", vec4(0.92, 0.14, 0.35, 0.08))
    .add("mysore_palace", vec4(0.89, 0.21, 0.39, 0.11))
    .add("coorg_coffee",  vec4(0.12, 0.94, 0.20, 0.25))
    .add("gokarna_beach", vec4(0.08, 0.18, 0.95, 0.22))
)

print("Indexed items:", idx.count())

query = vec4(0.90, 0.18, 0.37, 0.10)
hits = idx.search(query, top_k=2, min_score=0.75)

for h in hits:
    print(h["id"], "-> cosine:", h["score"])
```

---

## Storing and Reloading Embeddings with `KiranaDB`

Because `VectorIndex` lives in RAM for sub-millisecond scans, production desktop apps (photo managers, offline RAG tools, code search) persist embeddings in **KiranaDB** (vendored SQLite 3.55.0 WAL) and hydrate the `VectorIndex` on startup.

The example below stores normalized embeddings alongside asset metadata using KiranaDB's `Model` and `JsonField`, then reloads them directly into a `VectorIndex`:

```kirana
# kirana: language=en
from kirana.buffers import alloc, get as buf_get, set as buf_set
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

def list_to_buf(vals: list):
    n = vals.length()
    buf = alloc("f32", n)
    i = 0
    while i < n:
        buf_set(buf, i, float(vals[i]))
        i = i + 1
    return buf

async def save_embedding(db, item_id: str, label: str, raw_vec, dim: int):
    # Normalize before saving so persisted data is canonical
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
        idx.add(row["id"], list_to_buf(row["values"]))
    return idx

async def main():
    db = await open_db("catalog.db", 4)
    await db.auto_migrate([embedding_model()])

    # Persist an embedding (dim=4 shown here; 512 for CLIP ViT-B/32)
    sample = list_to_buf([0.92, 0.14, 0.35, 0.08])
    await save_embedding(db, "shot_001", "Hampi Sunset", sample, 4)

    # Hydrate into VectorIndex on next app launch
    idx = await load_vector_index(db, 4)
    hits = idx.search(list_to_buf([0.90, 0.16, 0.36, 0.10]), 5, 0.80)
    print("Loaded", idx.count(), "vectors | Top hit:", hits[0]["id"], hits[0]["score"])
    await db.close()
```

> [!IMPORTANT]
> For very large catalogs (50,000+ 512-dim embeddings), keep metadata rows in SQLite and consider storing raw binary payloads in KiranaDB's `BlobField` or `open_blob_cache()` to minimize JSON parse overhead on startup.

---

## Pure-Kirana AOT Speed & Sizing Guide

When compiled with `kirana build`, KiranaVec runs directly as native machine code inside your single-file binary:

| Property | KiranaVec (Pure Kirana AOT) | External C++ ANN Libraries (FAISS / HNSWlib) |
| :--- | :--- | :--- |
| **Recall accuracy** | **100% exact recall** (no ANN approximation drift) | Approximate (requires `efSearch` / `M` / `nprobe` tuning) |
| **External DLL / runtime footprint** | **0 bytes** (compiles directly into your binary) | 20–150 MB native wheels + OpenMP / MKL runtimes |
| **Memory per 512-dim `f32` vector** | **2 KB** (`512 * 4 bytes`) | 2 KB + HNSW graph adjacency overhead (often 2–4x) |
| **10,000 × 512-dim memory footprint** | **~20 MB RAM** | ~40–80 MB RAM |
| **Insert / rebuild cost** | **O(dim)** instant append (`normalize_f32`) | Graph link insertion or periodic index rebuilds |
| **FFI boundary overhead** | **Zero** (native `kirana.buffers.dot`) | Cross-language marshaling per query |

### When Exact Flat Search Beats Approximate Indexes

- **1 to 100,000 embeddings** (local photo libraries, desktop knowledge bases, offline semantic RAG, document vaults): Flat unit-normalized dot-product search in native AOT code returns **100% exact Top-K results** in single-digit milliseconds with zero index corruption risk and zero graph tuning.
- **Frequent additions & filtering**: Appending a new embedding to `VectorIndex` is instantaneous—no re-clustering, no stale IVF centroids, and deterministic scores every single run.

---

## Next Steps

- Pair semantic vector search with perceptual duplicate detection and temporal camera burst grouping in [pHash Indexing & Burst Clustering](phash-and-burst-clustering.md).
- Explore the underlying module layout in [Architecture & Algorithms](architecture.md).
- Review generated symbol signatures in the [API Reference](../api/kiranavec/).
