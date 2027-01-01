# Vector Index and Metrics API Reference

Complete reference for kiranavec.vectors: l2_norm, normalize_f32, cosine_sim, l2_distance, VectorIndex, and create_vector_index, with all edge cases and errors.

All symbols below are implemented in `src/kiranavec/vectors.krn` and re-exported from the top-level `kiranavec` module (`src/kiranavec.krn`).

```kirana
from kiranavec import (
    l2_norm,
    normalize_f32,
    cosine_sim,
    l2_distance,
    VectorIndex,
    create_vector_index
)
```

## Accepted Vector Input Types

Every vector parameter (`vec`, `a`, `b`, `query_vec`) accepts:

- **`kirana.buffers` `f32` buffer**: zero-copy fast path (returned directly by internal `_to_f32_buf`).
- **KiranaLang `list`**: every element must be `"int"` or `"float"`; packed into a temporary `f32` buffer.

Passing any other container type or a list containing a non-numeric element raises `ValueError`.

---

## Functions

### `l2_norm(vec) -> float`

Computes the Euclidean (L2) magnitude $\sqrt{\sum_i v_i^2}$ in `O(D)` time.

- **Parameters**:
  - `vec`: `f32` buffer or numeric `list`.
- **Returns**: Non-negative finite `float`.
- **Edge cases**:
  - Empty buffer or `[]` returns `0.0`.
  - All-zero vector returns `0.0`.
  - Vector containing `NaN` or `Inf`, or whose squared norm overflows to `Inf`, returns `0.0`.
- **Raises**:
  - `ValueError`: if `vec` is not a buffer or numeric list, or contains a non-numeric element.

---

### `normalize_f32(vec)`

Returns a newly allocated unit-length (`||v|| = 1.0`) `f32` buffer copy of `vec` without mutating `vec`. Runs in `O(D)` time and allocates `4 * D` bytes.

- **Parameters**:
  - `vec`: `f32` buffer or numeric `list`.
- **Returns**: Fresh `kirana.buffers` `f32` buffer of the same length as `vec`.
- **Edge cases**:
  - Empty input returns a 0-length `f32` buffer.
  - Zero vector, vector with `l2_norm(vec) <= 1e-7` (`0.0000001`), or vector containing `NaN`/`Inf` returns a freshly allocated zero-filled `f32` buffer of length `D`.
- **Raises**:
  - `ValueError`: if `vec` is not a buffer or numeric list, or contains a non-numeric element.

---

### `cosine_sim(a, b) -> float`

Computes the cosine similarity $\frac{a \cdot b}{\|a\|_2 \|b\|_2}$ between two equal-length vectors in `O(D)` time.

- **Parameters**:
  - `a`: First vector (`f32` buffer or numeric `list`).
  - `b`: Second vector (`f32` buffer or numeric `list`), same length as `a`.
- **Returns**: Finite `float` clamped to `[-1.0, 1.0]` (`1.0` = identical direction, `0.0` = orthogonal, `-1.0` = opposite direction).
- **Edge cases**:
  - Empty vectors (`[]`, `[]`) return `0.0`.
  - Either vector having `l2_norm <= 1e-7`, non-finite norm product, or non-finite dot product returns `0.0`.
  - Floating-point rounding outside `[-1.0, 1.0]` is clamped back into `[-1.0, 1.0]`.
- **Raises**:
  - `ValueError`: if `length(a) != length(b)` or either input has invalid type/elements.

---

### `l2_distance(a, b) -> float`

Computes the Euclidean (L2) distance $\sqrt{\sum_i (a_i - b_i)^2}$ between two equal-length vectors in `O(D)` time.

- **Parameters**:
  - `a`: First vector (`f32` buffer or numeric `list`).
  - `b`: Second vector (`f32` buffer or numeric `list`), same length as `a`.
- **Returns**: Non-negative finite `float`.
- **Edge cases**:
  - Identical vectors and empty vectors (`[]`, `[]`) return `0.0`.
  - Non-positive or non-finite (`NaN`/`Inf`) squared distance returns `0.0`.
- **Raises**:
  - `ValueError`: if `length(a) != length(b)` or either input has invalid type/elements.

---

### `create_vector_index(dim: int) -> VectorIndex`

Convenience factory returning `VectorIndex(dim)`.

- **Parameters**:
  - `dim` (`int`): Positive embedding dimension (`> 0`).
- **Returns**: Empty `VectorIndex`.
- **Raises**:
  - `ValueError`: if `dim` is not an `int` or `dim <= 0`.

---

## Class: `VectorIndex`

In-memory append-only flat vector index storing unit-normalized `f32` embeddings for exact top-K cosine similarity search.

### Attributes

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `dim` | `int` | Fixed positive vector dimension configured at initialization |

### `VectorIndex(dim: int)`

Initializes an empty index enforcing dimension `dim` on every `.add()` and `.search()`.

- **Parameters**:
  - `dim` (`int`): Fixed positive dimensionality (`> 0`).
- **Raises**:
  - `ValueError`: if `type(dim) != "int"` or `dim <= 0`.

### `idx.count() -> int`

Returns the number of indexed vectors in `O(1)` time.

- **Returns**: Non-negative `int`.

### `idx.add(item_id: str, vec) -> VectorIndex`

Validates that `length(vec) == self.dim`, L2-normalizes a copy via `normalize_f32()`, and appends the entry under `item_id`. Runs in `O(dim)` time.

- **Parameters**:
  - `item_id` (`str`): Identifier associated with the vector (duplicate IDs are allowed and appended as separate entries).
  - `vec`: `f32` buffer or numeric `list` of length `self.dim`.
- **Returns**: `self` (supports method chaining).
- **Edge cases**:
  - Zero-norm (`<= 1e-7`) or non-finite vectors are stored as zero-filled `f32` buffers, yielding `0.0` dot products in `.search()`.
- **Raises**:
  - `ValueError`: if `vec` is not a buffer/numeric list or `length(vec) != self.dim`.

### `idx.search(query_vec, top_k: int = 10, min_score: float = -1.0) -> list`

Computes exact cosine similarity between unit-normalized `query_vec` and all stored vectors, keeps finite scores `>= float(min_score)`, and returns up to `top_k` matches sorted by descending `"score"` via in-place partial selection sort (`O(N * D + M * K)`).

- **Parameters**:
  - `query_vec`: Query `f32` buffer or numeric `list` of length `self.dim`.
  - `top_k` (`int`, default `10`): Maximum number of results to return (`> 0`).
  - `min_score` (`float`, default `-1.0`): Minimum inclusive cosine similarity threshold.
- **Returns**: `list[dict]`, where each element has:
  - `"id"`: stored item identifier.
  - `"score"`: finite `float` in `[-1.0, 1.0]`.
- **Edge cases**:
  - Empty index (`idx.count() == 0`) returns `[]`.
  - Zero-norm (`<= 1e-7`) or non-finite (`NaN`/`Inf`) `query_vec` returns `[]`.
  - Returns fewer than `top_k` entries when fewer than `top_k` items meet `min_score`.
- **Raises**:
  - `ValueError`: if `type(top_k) != "int"` or `top_k <= 0`.
  - `ValueError`: if `query_vec` has invalid type/elements or `length(query_vec) != self.dim`.

---

## Error Reference

| Raised Error Pattern | Cause |
| :--- | :--- |
| `ValueError: expected f32 buffer or numeric list, got <type>` | Non-buffer, non-list passed as vector |
| `ValueError: vector element at index <i> must be numeric, got <type>` | Non-`int`/`float` element inside a vector list |
| `ValueError: vector dimension mismatch (<na> != <nb>)` | `cosine_sim` or `l2_distance` called with unequal lengths |
| `ValueError: VectorIndex dim must be a positive integer, got <dim>` | `VectorIndex(dim)` or `create_vector_index(dim)` with `dim <= 0` or non-`int` |
| `ValueError: expected vector of dimension <dim>, got <n>` | `VectorIndex.add()` called with mismatched vector length |
| `ValueError: top_k must be a positive integer, got <top_k>` | `VectorIndex.search()` called with `top_k <= 0` or non-`int` |
| `ValueError: query dimension mismatch (expected <dim>, got <n>)` | `VectorIndex.search()` called with mismatched query length |

## See Also

- [Tutorial 1: Semantic Vector Search](../tutorials/01-semantic-vector-search.md)
- [Choose Cosine vs L2 and Normalize Embeddings](../how-to/choose-cosine-vs-l2-and-normalize.md)
- [Architecture and AOT Performance](../topics/architecture-and-aot-performance.md)
