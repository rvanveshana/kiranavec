# Temporal Clustering API Reference

Complete reference for kiranavec.clustering.cluster_temporal_graph: input item schema, affinity formula, threshold defaults, chunking behavior, and error conditions.

Implemented in `src/kiranavec/clustering.krn` and re-exported from the top-level `kiranavec` module (`src/kiranavec.krn`).

```kirana
from kiranavec import cluster_temporal_graph
```

## Function Signature

```kirana
cluster_temporal_graph(
    items: list,
    sim_threshold: float = 0.84,
    time_window_ms: float = 15000.0
) -> list
```

## Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :---: | :--- |
| `items` | `list[dict]` | Required | List of item dictionaries describing embeddings and capture timestamps |
| `sim_threshold` | `float` | `0.84` | Minimum average-linkage (UPGMA) affinity required to merge two clusters |
| `time_window_ms` | `float` | `15000.0` | Maximum capture time separation in milliseconds; values `<= 0.0` disable both the temporal cutoff and the temporal proximity bonus |

### Input Item Dictionary Schema

Each element of `items` must be a `dict` matching this schema:

| Key | Type | Required | Behavior |
| :--- | :--- | :---: | :--- |
| `"id"` | Any (typically `str`) | Yes | Item identifier returned inside output cluster lists |
| `"vec"` | `f32` buffer or numeric `list` | Yes | Embedding vector; L2-normalized internally via `normalize_f32()`; all items must have identical vector length |
| `"ts_ms"` | `int` or `float` | Yes (or `"ts"`) | Capture timestamp in milliseconds; checked first when both `"ts_ms"` and `"ts"` exist |
| `"ts"` | `int` or `float` | Fallback | Fallback numeric timestamp in milliseconds when `"ts_ms"` is omitted |
| `"camera"` | `str` | No | Optional camera body tag; non-string or missing values are treated as `""` (no cross-camera penalty) |

## Return Value

- **Type**: `list[list]`
- **Shape**: A list of clusters, where each cluster is a non-empty list of `"id"` values.
- **Partition guarantee**:
  - Empty `items` (`[]`) returns `[]`.
  - For non-empty `items`, every input item appears in **exactly one** output cluster, including standalone singletons (`[id]`).

## Exact Affinity & Merge Specification

For any two items `a` and `b` with unit-normalized vectors $\hat{v}_a, \hat{v}_b$, timestamps $t_a, t_b$, and camera strings $c_a, c_b$:

1. **Temporal gap**: $\Delta t = |t_a - t_b|$.
2. **Hard time-window veto**: if `time_window_ms > 0.0` and $\Delta t > \text{time\_window\_ms}$, pairwise affinity is `-2.0` (vetoed via `< -1.5`). Any cluster pair containing at least one vetoed item pair cannot merge.
3. **Base cosine**: `sim = clamp(dot(vec_a, vec_b), -1.0, 1.0)`.
4. **Cross-camera penalty**: if `cam_a != ""` and `cam_b != ""` and `cam_a != cam_b`, `sim = sim - 0.08`.
5. **Temporal proximity bonus**: if `time_window_ms > 0.0`, `sim = sim + (1.0 - (dt / time_window_ms)) * 0.05`.
6. **Merge rule**: iteratively merges the unvetoed cluster pair $(A, B)$ with the highest mean pairwise affinity $\frac{1}{|A|\cdot|B|}\sum_{u \in A, v \in B} \text{aff}(u, v)$ as long as that mean is `>= float(sim_threshold)`.

## Segmentation and Large-Burst Behavior

- **Chronological sorting**: items are sorted stably by timestamp using an iterative `O(N log N)` bottom-up merge sort (no call-stack recursion limit).
- **Strict gap segmentation**: when `time_window_ms > 0.0`, consecutive sorted items separated by `(cur_ts - prev_ts) > time_window_ms` start a new independent segment.
- **96-item chunking with boundary-overlap merging**: if a single continuous segment has more than `96` items (`max_chunk = 96`), it is clustered in 96-item chunks. Active clusters whose max timestamp satisfies `(chunk_min_ts - cl_max_ts) > time_window_ms` are finalized; remaining active clusters are merged together with the new chunk's clusters via the same UPGMA pass.

## Edge Cases

| Condition | Result |
| :--- | :--- |
| `items == []` | Returns `[]` |
| Single item (`items.length() == 1`) | Returns `[[items[0]["id"]]]` |
| `time_window_ms <= 0.0` | Disables gap splitting, pairwise time veto, and `+0.05` proximity bonus (pure visual UPGMA + optional `-0.08` camera penalty) |
| Negative `sim_threshold` (e.g. `-0.85`) | Legitimate negative cosine pairs in `[-1.0, 0.0)` can merge if within `time_window_ms`; out-of-window pairs still veto at `-2.0` (`< -1.5`) |
| Zero-norm item vector | Normalized to zero buffer (`dot == 0.0`); merges only if `sim_threshold <= bonus - penalty` |

## Error Reference

| Raised Error Pattern | Cause |
| :--- | :--- |
| `ValueError: items must be a list, got <type>` | Non-`list` passed as `items` |
| `ValueError: item at index <i> must be a dict, got <type>` | Element in `items` is not a `dict` |
| `ValueError: item at index <i> missing required 'id' field` | Item dict lacks `"id"` |
| `ValueError: item at index <i> missing required 'vec' field` | Item dict lacks `"vec"` |
| `ValueError: item at index <i> missing required 'ts_ms' or 'ts' timestamp` | Item dict lacks both `"ts_ms"` and `"ts"` |
| `ValueError: item at index <i> has non-numeric 'ts_ms'` | `"ts_ms"` is not `int` or `float` |
| `ValueError: item at index <i> has non-numeric 'ts'` | `"ts"` is not `int` or `float` |
| `ValueError: item vector dimension mismatch at index <i> (<d> != <expected>)` | Item vectors do not share the same length |
| `ValueError: expected f32 buffer or numeric list, got <type>` | Invalid `"vec"` container type |
| `ValueError: vector element at index <j> must be numeric, got <type>` | Non-numeric element inside `"vec"` list |

## See Also

- [Tutorial 2: Photo Deduplication and Burst Clustering](../tutorials/02-photo-dedup-and-burst-clustering.md)
- [Cluster Bursts and Events](../how-to/cluster-bursts-and-events.md)
- [Banded pHash and Clustering Math](../topics/banded-phash-and-clustering-math.md)
