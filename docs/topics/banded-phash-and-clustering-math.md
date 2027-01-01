# Banded pHash Indexing and Temporal Clustering Math

Understand the pigeonhole banding proof behind PhashIndex, nibble-table 64-bit popcount, and the Lance-Williams UPGMA algorithm inside cluster_temporal_graph.

KiranaVec's perceptual hash index (`src/kiranavec/phash.krn`) and burst clusterer (`src/kiranavec/clustering.krn`) rely on exact combinatorial and hierarchical algorithms that stay fast on desktop hardware without sacrificing determinism.

## 1. 64-Bit Hamming Popcount Across All 16 Nibbles

Both `hamming_hex(a, b)` and `hamming_distance(a, b)` compute bitwise Hamming distance via a 16-entry 4-bit popcount lookup table `_pop4`:

```text
lut = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4]
```

- **`hamming_hex(a, b)`**: parses each hex character into a 4-bit nibble `0..15` (rejecting any non-hex character with `ValueError`), computes `va ^ vb`, and sums `_pop4(va ^ vb)`. For 16-character hashes, it evaluates all `16 * 4 = 64` bits identically on VM and AOT builds.
- **`hamming_distance(a, b)`**: computes `x = a ^ b`, loops exactly 16 times summing `_pop4(x & 15)` and shifting `x = x >> 4`. Because it stops at exactly 16 nibbles, two's-complement negative 64-bit integers (such as `-1`, whose 64-bit representation is all 1-bits) produce exact distances (`hamming_distance(-1, 0) == 64`, `hamming_distance(-1, -2) == 1`).

## 2. Pigeonhole Banding Theory for 64-Bit Hashes

Splitting a 64-bit hash into `B` disjoint equal-width bands yields an exact candidate filter with **zero false negatives** whenever the maximum allowed Hamming distance `d` satisfies:

$$
d \le B - 1
$$

**Proof**: Suppose two 64-bit hashes differ in at most `d <= B - 1` bit positions. Each differing bit can affect at most one of the `B` disjoint bands. By the pigeonhole principle, at least `B - d >= 1` band must contain zero differing bits—meaning the two hashes are guaranteed to share an identical key in at least one band table.

```mermaid
flowchart LR
    H["64-Bit Canonical Hex: h[0..16]"] --> B0["Band 0: h[0:4] (16 bits)"]
    H --> B1["Band 1: h[4:8] (16 bits)"]
    H --> B2["Band 2: h[8:12] (16 bits)"]
    H --> B3["Band 3: h[12:16] (16 bits)"]
    B0 --> Cand["Deduplicated Candidate Indices"]
    B1 --> Cand
    B2 --> Cand
    B3 --> Cand
    Cand --> Verify["Exact hamming_hex(q, h[idx]) <= max_dist"]
```

### How `PhashIndex` Selects Banding Configurations

| Method | Threshold `max_dist` | Bands `B` | Band Width | Pigeonhole Guarantee |
| :--- | :--- | :---: | :---: | :--- |
| `query` / `query_within` | `0 <= max_dist <= 3` | `4` (persistent) | 4 hex chars (16 bits) | `max_dist <= 4 - 1 = 3` (zero false negatives) |
| `query` / `query_within` | `max_dist >= 4` | None (linear scan) | Full 64 bits | Exact full scan |
| `find_duplicate_groups` | `0 <= max_dist <= 3` | `4` (reuses `self.bands`) | 4 hex chars (16 bits) | `max_dist <= 3` (zero false negatives) |
| `find_duplicate_groups` | `4 <= max_dist <= 7` | `8` (built on demand) | 2 hex chars (8 bits) | `max_dist <= 8 - 1 = 7` (zero false negatives) |
| `find_duplicate_groups` | `max_dist >= 8` | None (linear scan) | Full 64 bits | Exact linear scan over unvisited `j > i` |

Notice the trade-off between 4-band and 8-band tables:
- A 16-bit band has `65,536` possible keys, so buckets stay tiny even across 100,000 photos—eliminating >99% of comparisons for `max_dist <= 3`.
- An 8-bit band has `256` possible keys, so buckets are larger than 16-bit buckets, yet still prune roughly 97% of random hash pairs during batch `find_duplicate_groups(max_dist=4..7)` while catching cross-4-band pairs like `0000000000000000` vs `0001000100010001` (`distance = 4`).

### Seed-Based Grouping vs. Transitive Connected Components

`find_duplicate_groups(max_dist)` uses **greedy seed-based star grouping** in insertion order, NOT transitive connected components:

1. Pick the earliest unvisited item `i` as the group seed and mark it visited.
2. Collect every unvisited item `j > i` whose exact `hamming_hex(hashes[i], hashes[j]) <= max_dist`.
3. Mark all matched items visited and emit `[ids[i], ids[j1], ...]` if at least one match was found (singletons are omitted).

This bounds the maximum distance from every member to the group seed at `<= max_dist` and prevents chain drift across long sequences of gradually shifting frames.

## 3. Temporal-Semantic Average-Linkage Clustering (UPGMA)

`cluster_temporal_graph(items, sim_threshold, time_window_ms)` groups camera bursts without single-linkage chaining drift.

### Stage 1: Chronological Ordering and Gap Segmentation

1. All item vectors are L2-normalized once via `normalize_f32()` and checked for uniform dimensionality.
2. Indices are sorted by capture timestamp (`"ts_ms"` or fallback `"ts"`) using a stable, bottom-up iterative merge sort (`_sort_indices_by_ts`) in `O(N log N)` time with zero recursion depth risk.
3. When `time_window_ms > 0.0`, the sorted sequence is split into independent segments wherever consecutive timestamps satisfy `ts[i] - ts[i - 1] > time_window_ms`. Because no two items across such a gap can lie within `time_window_ms`, splitting strictly on gaps is **exact**—it never breaks a valid burst.

### Stage 2: Pairwise Affinity Function

For two items `u` and `v` with unit vectors $\hat{v}_u, \hat{v}_v$, timestamps $t_u, t_v$, and camera tags $c_u, c_v$:

- Let $\Delta t = |t_u - t_v|$.
- If `time_window_ms > 0.0` and $\Delta t > \text{time\_window\_ms}$, return the hard veto sentinel **`-2.0`**.
- Otherwise compute clamped cosine similarity $s = \text{clamp}(\hat{v}_u \cdot \hat{v}_v, -1.0, 1.0)$.
- Apply cross-camera penalty: if $c_u \neq \text{""}$, $c_v \neq \text{""}$, and $c_u \neq c_v$, subtract `0.08`.
- Apply temporal proximity bonus: if `time_window_ms > 0.0`, add $(1 - \Delta t / \text{time\_window\_ms}) \times 0.05$.

Using `-2.0` as the veto sentinel (tested via `s < -1.5`) leaves the entire valid cosine range `[-1.0, 1.0]` (even after the `-0.08` cross-camera penalty, minimum valid affinity is `-1.08`) completely untouched, so legitimate negative similarities are never confused with out-of-window vetoes.

### Stage 3: Incremental Lance-Williams UPGMA Update

Average-linkage (UPGMA) affinity between two clusters $A$ and $B$ is the arithmetic mean of all cross-pair affinities:

$$
\text{avg}(A, B) = \frac{1}{|A|\cdot|B|} \sum_{u \in A} \sum_{v \in B} \text{aff}(u, v)
$$

If any pair $(u, v) \in A \times B$ has a time-window veto (`aff < -1.5`), the cluster pair $(A, B)$ is marked `veto_mat[A, B] = true` and cannot merge.

When clusters $A$ and $B$ merge into $A \cup B$, the sum and veto flag against any other active cluster $C$ update incrementally in **`O(1)` per cluster `C`** (total `O(k)` per merge) without revisiting individual elements:

$$
\text{sum}(A \cup B, C) = \text{sum}(A, C) + \text{sum}(B, C)
$$

$$
\text{veto}(A \cup B, C) = \text{veto}(A, C) \lor \text{veto}(B, C)
$$

Merging stops as soon as the highest unvetoed cluster-pair average falls below `sim_threshold`.

### Stage 4: Boundary-Overlap Merging for Huge Continuous Segments

If a single unbroken temporal segment contains more than `max_chunk = 96` items (for example a 150-frame high-speed burst with no gaps), `_cluster_segment()` clusters it in 96-item chunks:

```mermaid
flowchart LR
    Chunk["Next 96-Item Chunk"] --> Slice["UPGMA Inside Chunk"]
    Active["Active Clusters from Previous Chunks"] --> Check{"chunk_min_ts - cl_max_ts > time_window_ms?"}
    Check -->|"Yes"| Fin["Emit to Finished"]
    Check -->|"No"| Carry["Carry Forward"]
    Slice --> Carry
    Carry --> Merge["Re-run UPGMA Across Carried + Chunk Clusters"]
    Merge --> Active
```

Clusters whose newest frame is strictly older than `chunk_min_ts - time_window_ms` cannot merge with any future frame and are finalized immediately, keeping active matrix dimensions bounded while allowing continuous bursts of 100+ frames to merge cleanly across chunk boundaries.

## Related Guides

- Practical threshold tuning: [Tune pHash Hamming Thresholds](../how-to/tune-phash-hamming-thresholds.md) and [Cluster Bursts and Events](../how-to/cluster-bursts-and-events.md).
- Reference documentation: [PhashIndex API Reference](../reference/phash-index-api.md) and [Clustering API Reference](../reference/clustering-api.md).
