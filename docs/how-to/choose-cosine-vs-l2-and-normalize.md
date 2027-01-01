# Choose Cosine Similarity vs L2 Distance and Normalize Embeddings

Select between cosine similarity and Euclidean L2 distance in KiranaVec, pre-normalize embeddings with normalize_f32, and handle zero or NaN vectors safely.

Choosing the right distance metric determines whether vector magnitude influences your ranking and whether you can rely directly on `VectorIndex.search()` or need a post-processing pass with `l2_distance()`.

## When to Use Cosine Similarity vs Euclidean L2

| Criterion | `cosine_sim` / `VectorIndex` | `l2_distance` |
| :--- | :--- | :--- |
| **Formula** | `dot(a, b) / (\|\|a\|\| * \|\|b\|\|)` | `sqrt(sum((a[i] - b[i])^2))` |
| **Return range** | `[-1.0, 1.0]` (higher = closer) | `[0.0, +inf)` (lower = closer) |
| **Sensitive to vector magnitude?** | No (scale-invariant) | Yes (scale-sensitive) |
| **Best suited for** | CLIP / SigLIP embeddings, text embeddings, face descriptors | Color histograms, spatial coordinates, unnormalized metric-learning features |
| **Direct `VectorIndex` support** | Built-in (`VectorIndex.search()`) | Standalone pairwise function (use for re-ranking or direct scans) |

### Equivalence on Unit-Normalized Vectors

When both `a` and `b` have unit length (`||a|| = ||b|| = 1.0`), squared Euclidean distance is an exact monotonic transform of cosine similarity:

$$
\|a - b\|_2^2 = 2 \cdot (1 - \cos(a, b))
$$

Because this relationship is strictly decreasing with cosine similarity, sorting unit-normalized embeddings by descending `VectorIndex.search()` score produces the exact same ordering as sorting by ascending `l2_distance()`.

## Pre-Normalizing with `normalize_f32`

If your application compares the same embedding repeatedly or persists embeddings for fast startup, normalize once with `normalize_f32(vec)`:

```kirana
# kirana: language=en
from kirana.buffers import dot
from kiranavec import normalize_f32, l2_norm

raw_a = [3.0, 4.0, 0.0]
raw_b = [6.0, 8.0, 0.0]

unit_a = normalize_f32(raw_a)
unit_b = normalize_f32(raw_b)

# Cosine similarity is now a single dot() call with no sqrt or division
print("Unit norm:", l2_norm(unit_a))
print("Dot product:", dot(unit_a, unit_b))
```

Key properties of `normalize_f32`:
- **Non-mutating**: allocates a new `f32` buffer (`4 * D` bytes) and leaves the caller's buffer or list untouched.
- **Zero-copy input validation**: when `vec` is already a `kirana.buffers` `f32` buffer, it skips list conversion before scaling.
- **`VectorIndex.add()` already calls `normalize_f32()` internally**, so you do not need to normalize twice before inserting into `VectorIndex` unless you also want to persist unit vectors to disk.

## Re-Ranking Candidates by Raw Euclidean Distance

Because `VectorIndex` normalizes stored vectors to unit length, use `l2_distance()` directly whenever raw vector scale distinguishes items:

```kirana
# kirana: language=en
from kiranavec import l2_distance

def nearest_by_l2(items: list, query, max_dist: float) -> list:
    hits = []
    for it in items:
        d = l2_distance(query, it["vec"])
        if d <= max_dist:
            hits.append({"id": it["id"], "distance": d})
    # Insertion sort ascending by distance
    i = 1
    while i < hits.length():
        cur = hits[i]
        j = i - 1
        while j >= 0 and hits[j]["distance"] > cur["distance"]:
            hits[j + 1] = hits[j]
            j = j - 1
        hits[j + 1] = cur
        i = i + 1
    return hits

catalog = [
    {"id": "low_energy", "vec": [1.0, 0.0]},
    {"id": "high_energy", "vec": [10.0, 0.0]}
]
print(nearest_by_l2(catalog, [1.2, 0.1], 1.0))
# [{"id": "low_energy", "distance": 0.2236068}]
```

## Handling Zero Vectors, Near-Zero Vectors, and `NaN` / `Inf`

Corrupted embeddings from failed model runs or empty inputs can poison floating-point pipelines if unchecked. KiranaVec guards every vector operation with IEEE-754 finiteness checks and a `1e-7` norm threshold:

| Input Condition | `l2_norm` | `normalize_f32` | `cosine_sim` | `l2_distance` | `VectorIndex.search` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Empty (`[]` or 0-len buffer)** | `0.0` | 0-len `f32` buffer | `0.0` (if both empty) | `0.0` (if both empty) | Raises `ValueError` (dim mismatch) |
| **All zeros or `norm <= 1e-7`** | `0.0` (or tiny norm) | Zero-filled `f32` buffer | `0.0` | Exact distance | Returns `[]` for zero query |
| **Contains `NaN` or `Inf`** | `0.0` | Zero-filled `f32` buffer | `0.0` | `0.0` | Returns `[]` for non-finite query |
| **Dimension mismatch** | N/A | N/A | Raises `ValueError` | Raises `ValueError` | Raises `ValueError` |

> [!WARNING]
> If you insert a zero vector (or `NaN` vector) into `VectorIndex.add()`, `normalize_f32()` stores a zero-filled `f32` buffer. Its dot product with any valid query is `0.0`, so it will appear in results if `min_score <= 0.0`. Filter bad embeddings with `if l2_norm(vec) > 0.0000001:` before calling `.add()` if you want to exclude degenerate records from the index.

## Related Guides

- Step-by-step walkthrough: [Tutorial 1: Semantic Vector Search](../tutorials/01-semantic-vector-search.md).
- Implementation internals: [Architecture and AOT Performance](../topics/architecture-and-aot-performance.md).
- Full API signatures: [Vector Index API Reference](../reference/vector-index-api.md).
