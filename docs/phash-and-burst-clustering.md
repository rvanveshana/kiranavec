# Perceptual Hash Indexing & Temporal Burst Clustering

Detect near-duplicate photos with `hamming_distance`, `hamming_hex`, and 4-band `PhashIndex`, and group camera bursts accurately using `cluster_temporal_graph()` without chaining drift.

Photo culling, media deduplication, and event photography pipelines require two complementary capabilities: fast bitwise perceptual hash lookup for identical or slightly recompressed shots, and temporal-semantic clustering for continuous-shutter bursts where subjects move slightly between frames. **KiranaVec** implements both in pure KiranaLang (`kiranavec.phash` and `kiranavec.clustering`).

```mermaid
flowchart LR
    subgraph Deduplication["Perceptual Hash Pipeline (kiranavec.phash)"]
        H1["Integer pHash (48-bit)"] --> PIdx["PhashIndex (4 x 16-bit Bands)"]
        H2["Hex pHash (64-bit, e.g. KiranaIMG)"] --> HHex["hamming_hex(a, b)"]
        PIdx --> Q["query(h, max_dist)"]
        PIdx --> G["find_duplicate_groups(max_dist)"]
    end
    subgraph Bursts["Burst Clustering Pipeline (kiranavec.clustering)"]
        Items["{id, ts_ms, vec, camera?}"] --> Sort["O(N log N) Merge Sort by ts_ms"]
        Sort --> Slice["Bounded Slices (W <= 28 or dt > window)"]
        Slice --> Aff["Pairwise Affinity (Cosine + Time Bonus - Camera Penalty)"]
        Aff --> Agg["Average-Linkage Agglomerative Merge"]
        Agg --> Out["Accurate Burst Clusters"]
    end
```

---

## Bitwise Hamming Distance Functions

KiranaVec provides two complementary Hamming distance helpers depending on whether your hashes are stored as integers or hexadecimal strings.

```kirana
from kiranavec import hamming_distance, hamming_hex
```

### `hamming_distance(a: int, b: int) -> int`

Compares two integer perceptual hashes bit-by-bit across the **lowest 48 bits**, returning the number of differing bits (`0` to `48`). Operating across 48 bits guarantees identical deterministic results across both the KiranaLang VM (48-bit signed integer precision) and Native AOT builds.

```kirana
from kiranavec import hamming_distance

print(hamming_distance(255, 255))  # 0 (identical)
print(hamming_distance(255, 252))  # 2 (lowest 2 bits differ: 11111111 vs 11111100)
```

### `hamming_hex(a: str, b: str) -> int`

Computes the bitwise Hamming distance between two hexadecimal perceptual hash strings (case-insensitive) by XOR-popcounting each 4-bit hex nibble across the overlapping prefix length `min(len(a), len(b))`. For 16-character hexadecimal hashes such as those emitted by **`KiranaIMG.phash_hex()`**, `hamming_hex` compares all **64 bits** (`0` to `64`).

```kirana
from kiranavec import hamming_hex

h1 = "e56e0cb2bee14518"
h2 = "e56e0cb2bee14519"
h3 = "1122334455667788"

print("Near duplicate distance:", hamming_hex(h1, h2))  # 1 bit
print("Unrelated photo distance:", hamming_hex(h1, h3)) # 31 bits
```

### Practical Hamming Distance Thresholds

| Hamming Distance | Typical Visual Relationship | Recommended Action |
| :---: | :--- | :--- |
| **`0`** | Exact visual match or lossless re-save | Automatic duplicate candidate |
| **`1` – `3`** | JPEG recompression, minor EXIF/metadata edit, tiny exposure shift | Ultra-fast 4-band pigeonhole lookup in `PhashIndex.query()` |
| **`4` – `8`** | Slight resize, watermark, subtle crop, or handheld micro-shake | Standard near-duplicate detection (`default max_dist = 8`) |
| **`9` – `12`** | Similar framing with noticeable subject or lighting change | Review alongside semantic cosine similarity |
| **`> 12`** | Distinct compositions or unrelated scenes | Treat as different shots |

---

## Fast Near-Duplicate Lookup with `PhashIndex`

`PhashIndex` stores integer perceptual hashes alongside four 16-bit band hash tables (`bands[0..3]`), accelerating strict near-duplicate queries using the **pigeonhole principle**.

### Constructor & Methods

```kirana
from kiranavec import PhashIndex, create_phash_index
```

| Symbol | Signature | Behavior |
| :--- | :--- | :--- |
| `create_phash_index` | `create_phash_index() -> PhashIndex` | Convenience factory returning an empty `PhashIndex` |
| `.add` | `pi.add(item_id: str, h: int) -> PhashIndex` | Stores `item_id` and integer hash `h` and indexes its four 16-bit bands (`h // 65536^b % 65536`); returns `self` for chaining |
| `.query` | `pi.query(h: int, max_dist: int = 8) -> list` | Returns `[{"id": str, "distance": int}, ...]` for all items with `hamming_distance(h, item_h) <= max_dist` |
| `.find_duplicate_groups` | `pi.find_duplicate_groups(max_dist: int = 6) -> list` | Groups items within `max_dist` of each unvisited seed and returns only groups of length `>= 2` |

### How 4-Band Pigeonhole Acceleration Works

When you call `pi.query(h, max_dist)` with **`max_dist <= 3`**:

1. A hash is split into **4 non-overlapping 16-bit bands**.
2. By the pigeonhole principle, if two hashes differ in at most `3` bit positions, **at least one of the 4 bands must match identically**.
3. `PhashIndex` probes only the matching bucket in each of the 4 band tables, deduplicates candidate indices, and runs exact `hamming_distance` verification—eliminating >99% of comparisons on large photo libraries.
4. When `max_dist > 3` (including the default `max_dist = 8`), `query()` automatically falls back to a linear scan so zero true positives are ever missed.

### Complete `PhashIndex` Example

```kirana
# kirana: language=en
from kiranavec import create_phash_index

pi = create_phash_index()
(
    pi
    .add("IMG_001", 1048575)   # 0x0FFFFF
    .add("IMG_002", 1048574)   # 1 bit away from IMG_001
    .add("IMG_003", 1048572)   # 2 bits away from IMG_001
    .add("IMG_099", 999999999) # unrelated frame
)

# Pigeonhole-accelerated query (max_dist <= 3)
exact_hits = pi.query(1048575, max_dist=2)
for hit in exact_hits:
    print("Match:", hit["id"], "Hamming:", hit["distance"])

# Partition entire index into duplicate groups (only groups with >= 2 items)
groups = pi.find_duplicate_groups(max_dist=4)
for grp in groups:
    print("Duplicate group:", grp)
# Output: Duplicate group: ["IMG_001", "IMG_002", "IMG_003"]
```

> [!NOTE]
> `PhashIndex.find_duplicate_groups(max_dist)` uses deterministic seed-order grouping: the first unvisited item opens a group and claims all remaining unvisited items within `max_dist` bits of that seed. Singletons (unique photos with no matches) are omitted from the returned list.

---

## Temporal-Semantic Burst Clustering (`cluster_temporal_graph`)

Perceptual hashes alone fail on continuous-shutter bursts where a person blinks, turns their head, or walks across the frame—the pixel hash shifts too far even though the frames belong to the same moment. Conversely, naive single-linkage clustering on visual embeddings suffers from **chaining drift**: Frame 1 matches Frame 2, Frame 2 matches Frame 3, and soon an entire 20-minute ceremony collapses into one unusable cluster.

`cluster_temporal_graph()` solves both problems with **bounded-slice, average-linkage agglomerative clustering** over L2-normalized embeddings and EXIF capture timestamps.

### Function Signature & Input Schema

```kirana
from kiranavec import cluster_temporal_graph

clusters = cluster_temporal_graph(
    items,                 # list[dict]
    sim_threshold=0.84,    # float, minimum average-linkage affinity to merge
    time_window_ms=15000.0 # float, max capture gap in ms (<= 0.0 disables cutoff)
)
```

Each dictionary in `items` must provide:

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `"id"` | `str` | Yes | Unique item identifier returned inside the output clusters |
| `"ts_ms"` | `int` or `float` | Yes | Capture timestamp in milliseconds (e.g., EXIF epoch milliseconds) |
| `"vec"` | `f32` buffer | Yes | Embedding vector (`kirana.buffers` `f32`), normalized internally |
| `"camera"` | `str` | No | Optional camera body identifier (e.g., `"Canon R5"`, `"Sony A7IV"`) |

Returns `list[list[str]]`: a list of clusters, where each cluster is a list of `"id"` strings (including singletons `[id]` for isolated shots).

---

### Inside `cluster_temporal_graph()` — Step-by-Step Internals

Understanding the five exact stages in `src/kiranavec/clustering.krn` makes tuning effortless:

#### 1. Upfront Unit Normalization
Every item's `"vec"` buffer is normalized once via `normalize_f32(it["vec"])` so all pairwise visual similarities reduce to a single `dot(vec_a, vec_b)`.

#### 2. `O(N log N)` Iterative Merge Sort by `ts_ms`
Item indices are sorted chronologically by `ts_ms` using an iterative bottom-up merge sort (`_sort_indices_by_ts`), keeping memory predictable and avoiding recursion-depth limits on 10,000+ photo shoots.

#### 3. Bounded Temporal Slicing (`O(N * W)` Scalability)
Instead of building an `N x N` similarity matrix (which explodes to `O(N^3)` agglomerative runtime on multi-thousand-photo weddings), the sorted timeline is split into independent temporal slices. A new slice starts whenever **either** condition triggers:

- **Time gap exceeded**: `time_window_ms > 0.0` and `(cur_ts - prev_ts) > time_window_ms`
- **Slice size cap reached**: `cur_slice.length() >= 28` (`max_slice = 28`)

Because each slice holds at most 28 items, inner agglomerative merging is strictly bounded (`W <= 28`), yielding linear **`O(N * W)`** scaling across massive shoots.

#### 4. Pairwise Affinity Scoring (`_pair_affinity`)
For every pair `(a, b)` inside a slice with `dt = |a["ts_ms"] - b["ts_ms"]|`:

1. **Hard Temporal Cutoff**: If `time_window_ms > 0.0` and `dt > time_window_ms`, pairwise affinity is **`-1.0`**. During average-linkage checks (`_cluster_avg_sim`), **any pair below `-0.5` vetoes merging the two clusters** (`return -1.0`), strictly preventing clusters from stretching across time gaps.
2. **Base Visual Cosine Similarity**: `sim = dot(vec_a, vec_b)`.
3. **Cross-Camera Penalty (`-0.08`)**: If both items provide non-empty `"camera"` strings and `a["camera"] != b["camera"]`, `0.08` is subtracted (`sim = sim - 0.08`). Two photographers shooting the same ceremony from different angles must share significantly stronger visual similarity to merge into one burst.
4. **Temporal Proximity Bonus (`+0.00` to `+0.05`)**: When `time_window_ms > 0.0`, an extra `(1.0 - (dt / time_window_ms)) * 0.05` is added—rewarding rapid consecutive frames captured milliseconds apart (`+0.05` at `dt = 0`) while tapering smoothly to `0.0` at `dt == time_window_ms`.

#### 5. Exact Average-Linkage Agglomerative Merging
Each slice starts with singleton clusters `[0], [1], ..., [m-1]`. On each iteration:

- Computes the **mean affinity across all cross-cluster pairs** `(i in C1, j in C2)`.
- Merges only the single highest-scoring pair whose average affinity is `>= sim_threshold` (and has zero vetoed `<-0.5` pairs).
- Stops immediately once no cluster pair meets `sim_threshold`.

Because **every** photo in cluster A must stay visually compatible with **every** photo in cluster B on average, chaining drift is mathematically eliminated.

---

### Tuning `sim_threshold` and `time_window_ms` for Real Camera Bursts

Because the proximity bonus adds up to `+0.05` for sub-second shots and cross-camera shots incur `-0.08`, choose thresholds matched to your shooting scenario:

| Photography / Media Scenario | Recommended `sim_threshold` | Recommended `time_window_ms` | Notes |
| :--- | :---: | :---: | :--- |
| **Strict burst culling (10–30 fps continuous shutter)** | `0.88` – `0.92` | `3000.0` – `5000.0` | Groups only identical pose/framing bursts for eye-sharpness picking |
| **General event & wedding photography (default)** | **`0.84`** | **`15000.0`** | Balanced default; groups a posed portrait sequence across 15 seconds |
| **Portrait session / posed group shots** | `0.80` – `0.85` | `30000.0` – `60000.0` | Allows slower pose adjustments between shutter clicks |
| **Fast sports / wildlife bursts** | `0.82` – `0.86` | `2000.0` – `4000.0` | Shorter time window compensates for rapid background panning |
| **Multi-camera dual-shooter event** | `0.84` – `0.88` | `10000.0` – `15000.0` | Pass `"camera"` EXIF body name so the `-0.08` penalty keeps angle A and angle B separate |
| **Pure visual clustering (ignore timestamps)** | `0.86` – `0.90` | `0.0` | Setting `time_window_ms <= 0.0` disables time cutoff and time bonus completely |

> [!WARNING]
> Because simultaneous shots (`dt ≈ 0`) receive a `+0.05` temporal bonus, a `sim_threshold` of `0.84` merges back-to-back same-camera frames with raw cosine similarity `>= 0.79`, while frames separated by 14.9 seconds require cosine similarity `>= 0.84`, and frames from different `"camera"` bodies require `>= 0.87` even when shot simultaneously.

---

### Complete Multi-Camera Burst Clustering Example

```kirana
# kirana: language=en
from kirana.buffers import alloc, set as buf_set
from kiranavec import cluster_temporal_graph

def make_vec4(a: float, b: float, c: float, d: float):
    v = alloc("f32", 4)
    buf_set(v, 0, a)
    buf_set(v, 1, b)
    buf_set(v, 2, c)
    buf_set(v, 3, d)
    return v

bride_a = make_vec4(1.00, 0.10, 0.00, 0.00)
bride_b = make_vec4(0.98, 0.20, 0.00, 0.00)
cake    = make_vec4(0.00, 0.00, 1.00, 0.10)

shots = [
    {"id": "R5_0001", "ts_ms": 1000,  "camera": "Canon R5", "vec": bride_a},
    {"id": "R5_0002", "ts_ms": 1200,  "camera": "Canon R5", "vec": bride_b},
    {"id": "R5_0003", "ts_ms": 1300,  "camera": "Canon R5", "vec": cake},
    {"id": "R5_0090", "ts_ms": 90000, "camera": "Canon R5", "vec": bride_a}
]

clusters = cluster_temporal_graph(shots, sim_threshold=0.85, time_window_ms=10000.0)

for cl in clusters:
    print("Burst cluster:", cl)
# Output:
# Burst cluster: ["R5_0001", "R5_0002"]   (same burst, same camera, high visual match)
# Burst cluster: ["R5_0003"]              (different scene despite close timestamp)
# Burst cluster: ["R5_0090"]              (same visual scene, outside 10s time window)
```

---

## Next Steps

- Learn how to build and persist embedding indexes in [Vector Search, Distance Metrics & Persistence](vector-search-and-metrics.md).
- Inspect module internals in [Architecture & Algorithms](architecture.md).
- Browse all exported classes and functions in the [API Reference](../api/kiranavec/).
