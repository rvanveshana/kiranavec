# Tutorial 1: Semantic Vector Search with VectorIndex

Build an in-memory semantic search index in KiranaVec, insert f32 buffers and lists, run exact top-K cosine queries, and compare pairs with L2 distance.

This walkthrough builds a small standalone KiranaLang script that indexes embedding vectors for a four-item media catalog, queries it with `VectorIndex.search()`, verifies degenerate-input behavior, and compares cosine scores against raw Euclidean distance via `l2_distance()`.

## Prerequisites

- KiranaLang CLI (`kirana`) installed and on your `PATH`.
- A project with `kiranavec` on its source path (or run directly from the `kiranavec` repository root where `kirana.json` configures `src`).

## Step 1: Build Embeddings as `f32` Buffers and Numeric Lists

Every vector function in KiranaVec accepts both contiguous `kirana.buffers` `f32` buffers (the zero-copy fast path) and standard KiranaLang numeric lists. Create a helper to pack a small `f32` buffer alongside plain list inputs:

```kirana
# kirana: language=en
from kirana.buffers import alloc, set as buf_set
from kiranavec import (
    create_vector_index,
    l2_norm,
    normalize_f32,
    cosine_sim,
    l2_distance
)

def make_f32(vals: list):
    n = vals.length()
    buf = alloc("f32", n)
    i = 0
    while i < n:
        buf_set(buf, i, float(vals[i]))
        i = i + 1
    return buf
```

## Step 2: Create a Fixed-Dimension `VectorIndex` and Insert Vectors

`VectorIndex` enforces a fixed positive dimension at construction time (`dim > 0`). Every `.add(item_id, vec)` call checks `length(vec) == self.dim`, L2-normalizes a copy of `vec` into a unit `f32` buffer, and returns `self` so calls can be chained.

```kirana
idx = create_vector_index(4)

# Contiguous f32 buffers pass through without list-conversion overhead
v_temple = make_f32([0.92, 0.14, 0.35, 0.08])
v_palace = make_f32([0.89, 0.21, 0.39, 0.11])

idx.add("hampi_chariot", v_temple)
idx.add("mysore_palace", v_palace)
# Numeric lists are validated and packed into f32 automatically
idx.add("coorg_coffee", [0.12, 0.94, 0.20, 0.25]).add("gokarna_beach", [0.08, 0.18, 0.95, 0.22])

print("Indexed vectors:", idx.count())
```

Expected output:

```text
Indexed vectors: 4
```

## Step 3: Run Exact Top-K Cosine Similarity Queries

Call `.search(query_vec, top_k, min_score)` to retrieve up to `top_k` matches whose cosine similarity meets or exceeds `min_score`, ordered from highest to lowest `"score"`.

```kirana
query = [0.90, 0.18, 0.37, 0.10]
hits = idx.search(query, top_k=2, min_score=0.75)

print("Top-2 cosine matches:")
for h in hits:
    print(" ", h["id"], "score=", h["score"])
```

Expected output:

```text
Top-2 cosine matches:
  hampi_chariot score= 0.999077
  mysore_palace score= 0.999124
```

Notice that `VectorIndex.search()` always returns exact results: it computes the inner product `dot(q, vec[i])` against every stored unit vector and uses an in-place partial selection sort (`O(N * D + M * K)`) to extract the top `K` matches.

## Step 4: Inspect Norms, Unit Vectors, and Euclidean L2 Distance

`VectorIndex` searches exclusively by unit-normalized cosine similarity. When absolute vector magnitude matters—for example, comparing raw coordinate vectors or re-ranking candidates by Euclidean distance—use `l2_norm()`, `normalize_f32()`, `cosine_sim()`, and `l2_distance()` directly:

```kirana
raw_a = [1.0, 0.0, 0.0, 0.0]
raw_b = [10.0, 0.0, 0.0, 0.0]
raw_q = [1.2, 0.1, 0.0, 0.0]

print("Cosine (q vs raw_a):", cosine_sim(raw_q, raw_a))
print("Cosine (q vs raw_b):", cosine_sim(raw_q, raw_b))
print("L2 dist (q vs raw_a):", l2_distance(raw_q, raw_a))
print("L2 dist (q vs raw_b):", l2_distance(raw_q, raw_b))

# For unit vectors, L2 distance and cosine similarity are monotonically coupled
u_a = normalize_f32(raw_a)
u_q = normalize_f32(raw_q)
print("Unit norm of u_q:", l2_norm(u_q))
print("Unit L2 dist:", l2_distance(u_q, u_a))
```

Expected output:

```text
Cosine (q vs raw_a): 0.9965457
Cosine (q vs raw_b): 0.9965457
L2 dist (q vs raw_a): 0.2236068
L2 dist (q vs raw_b): 8.800568
Unit norm of u_q: 1.0
Unit L2 dist: 0.083117
```

Both `raw_a` and `raw_b` have identical cosine similarity against `raw_q` because they point along the same ray, whereas `l2_distance` separates them by magnitude (`0.22` vs `8.80`).

## Step 5: Verify Edge-Case Guards

KiranaVec enforces deterministic handling for degenerate queries and dimension errors across both VM and Native AOT builds:

```kirana
# Zero-norm queries safely return [] instead of NaN
print("Zero query hits:", idx.search([0.0, 0.0, 0.0, 0.0], top_k=5))

# Dimension mismatches raise ValueError immediately
try:
    idx.search([1.0, 0.0], top_k=2)
except err:
    print("Caught expected error:", err)
```

Expected output:

```text
Zero query hits: []
Caught expected error: ValueError: query dimension mismatch (expected 4, got 2)
```

## Run the Complete Script

Save the snippets above into a `.krn` file (for example `examples/semantic_search.krn`) and run it with the KiranaLang CLI:

```powershell
kirana run examples/semantic_search.krn
```

To run the repository's built-in verification suite instead:

```powershell
kirana test
```

## Next Steps

- Continue to [Tutorial 2: Photo Deduplication and Burst Clustering](02-photo-dedup-and-burst-clustering.md) to combine `PhashIndex` with `cluster_temporal_graph()`.
- Read [Choose Cosine vs L2 and Normalize Embeddings](../how-to/choose-cosine-vs-l2-and-normalize.md) for metric trade-offs and zero-vector rules.
- Consult the [Vector Index API Reference](../reference/vector-index-api.md) for every signature, constraint, and error message.
