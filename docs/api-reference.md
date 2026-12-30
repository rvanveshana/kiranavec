# KiranaVec API Reference

## Math Primitives (`from kiranavec import cosine_sim, l2_distance, hamming_hex`)

- `cosine_sim(a_buf, b_buf) -> float` — Cosine similarity in `[-1.0, 1.0]` over `f32` `kirana.buffers`.
- `l2_distance(a_buf, b_buf) -> float` — Euclidean L2 distance over `f32` `kirana.buffers`.
- `hamming_hex(hex_a: str, hex_b: str) -> int` — Exact 64-bit Hamming bit distance (`0..64`) between two 16-char hex perceptual hashes.

## `VectorIndex`

- `idx = VectorIndex(dim: int)` — Creates an L2-normalized vector index for dimension `dim`.
- `idx.add(item_id: str, vec_buf)` — Normalizes and inserts vector under `item_id`.
- `idx.remove(item_id: str) -> bool` — Removes vector by ID.
- `idx.count() -> int` — Number of indexed vectors.
- `idx.search(query_buf, top_k: int = 10) -> list[dict]` — Returns top-K sorted `{"id": str, "score": float}` entries.

## `PhashIndex`

- `ph = PhashIndex()` — Creates a 4-band 64-bit Hamming multi-index.
- `ph.add(item_id: str, phash_hex: str)` — Indexes a 16-char hex hash across 4×16-bit bands.
- `ph.query_within(phash_hex: str, max_dist: int = 6) -> list[dict]` — Returns sorted `{"id": str, "distance": int}` matches.

## `cluster_temporal_graph`

```kirana
clusters = cluster_temporal_graph(items, sim_threshold=0.84, max_dt_ms=10000)
```
- `items`: `list[dict]` where each item has `{"id": str, "vec": f32_buf, "ts_ms": int, "camera": str}`.
- Returns `list[list[str]]` — burst clusters of item IDs ordered deterministically.
