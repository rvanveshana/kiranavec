# 64-Bit Perceptual Hash Indexing & Temporal Burst Clustering

Detect near-duplicate images across all 64 bits with `hamming_distance`, `hamming_hex`, and multi-band `PhashIndex`, and group camera bursts accurately with `cluster_temporal_graph()` without chaining drift or arbitrary slice cutoffs.

Photo culling, media deduplication, and event photography pipelines require two complementary capabilities: fast bitwise perceptual hash lookup for identical or recompressed images, and temporal-semantic clustering for continuous-shutter bursts where subjects move between frames. **KiranaVec** implements both in pure KiranaLang (`kiranavec.phash` and `kiranavec.clustering`).

```mermaid
flowchart LR
    subgraph Deduplication["64-Bit Perceptual Hash Pipeline (kiranavec.phash)"]
        HIn["16-Char Hex String or 64-Bit Int"] --> Canon["Canonical 16-Char Lowercase Hex"]
        Canon --> PIdx["PhashIndex (4x16-Bit Bands)"]
        PIdx --> Q["query / query_within"]
        PIdx --> G["find_duplicate_groups (4-Band / 8-Band)"]
    end
    subgraph Bursts["Burst Clustering Pipeline (kiranavec.clustering)"]
        Items["{id, ts_ms|ts, vec, camera?}"] --> Sort["O(N log N) Merge Sort"]
        Sort --> Gap["Split Strictly on Time Gaps (> window)"]
        Gap --> UPGMA["Upper-Triangle Incremental Average Linkage"]
        UPGMA --> BMerge["Boundary-Overlap Merge (> 96 items)"]
        BMerge --> Out["Accurate Burst Clusters"]
    end
```

---

## Bitwise 64-Bit Hamming Distance Functions

KiranaVec provides two validated Hamming distance functions covering all **64 bits**:

```kirana
from kiranavec import hamming_distance, hamming_hex
```

### `hamming_distance(a: int, b: int) -> int`

Computes the bitwise Hamming distance between two 64-bit integers across all **16 nibbles (64 bits)**, returning `0` to `64`. Works cleanly on both non-negative integers and two's-complement negative 64-bit integers (for example, `hamming_distance(-1, 0) == 64`). Raises `ValueError` if either argument is not an `int`.

```kirana
# kirana: language=en
from kiranavec import hamming_distance

print(hamming_distance(255, 255))  # 0 (identical)
print(hamming_distance(255, 252))  # 2 (lowest 2 bits differ)
print(hamming_distance(-1, 0))     # 64 (all 64 bits differ)
```

### `hamming_hex(a: str, b: str) -> int`

Computes the bitwise Hamming distance between two **equal-length** hexadecimal perceptual hash strings (case-insensitive) by XOR-popcounting each 4-bit hex nibble. For 16-character hashes emitted by **`KiranaIMG.phash_hex()`**, `hamming_hex` compares all **64 bits** (`0` to `64`) with 100% VM and Native AOT parity.

- Raises `ValueError` if `a.length() != b.length()`.
- Raises `ValueError` if either string contains any non-hexadecimal character (never maps invalid characters like `'z'` to `0`).

```kirana
# kirana: language=en
from kiranavec import hamming_hex

h1 = "e56e0cb2bee14518"
h2 = "e56e0cb2bee14519"
h3 = "1122334455667788"

print("Near duplicate distance:", hamming_hex(h1, h2))  # 1 bit
print("Unrelated photo distance:", hamming_hex(h1, h3)) # 31 bits
```

### Practical 64-Bit Hamming Distance Thresholds

| Hamming Distance | Typical Visual Relationship | Recommended Action |
| :---: | :--- | :--- |
| **`0`** | Exact visual match or lossless re-save | Automatic duplicate candidate |
| **`1` – `3`** | JPEG recompression, metadata edit, tiny exposure shift | Ultra-fast 4-band pigeonhole lookup (`PhashIndex.query_within`) |
| **`4` – `7`** | Slight resize, watermark, subtle crop, handheld micro-shake | 8-band accelerated duplicate grouping (`find_duplicate_groups`) |
| **`8` – `12`** | Similar framing with noticeable subject or lighting change | Combine with semantic cosine similarity (`VectorIndex`) |
| **`> 12`** | Distinct compositions or unrelated scenes | Treat as different shots |

---

## Fast 64-Bit Near-Duplicate Lookup with `PhashIndex`

`PhashIndex` canonicalizes every inserted hash into a **16-character lowercase hexadecimal string** (`0-9a-f`) and indexes its four 4-character (16-bit) hex bands (`h[0:4]`, `h[4:8]`, `h[8:12]`, `h[12:16]`). Both **16-character hex strings** and **64-bit integers** are accepted interchangeably across `.add()`, `.query()`, and `.query_within()`.

### Constructor & Methods

```kirana
from kiranavec import PhashIndex, create_phash_index
```

| Symbol | Signature | Behavior |
| :--- | :--- | :--- |
| `PhashIndex` | `PhashIndex()` | Creates an empty 64-bit multi-band perceptual hash index |
| `create_phash_index` | `create_phash_index() -> PhashIndex` | Convenience factory returning `PhashIndex()` |
| `.count` | `pi.count() -> int` | Returns the total number of indexed perceptual hashes |
| `.add` | `pi.add(item_id: str, h) -> PhashIndex` | Canonicalizes 16-char hex string or 64-bit int `h`, indexes its four 4-char bands; returns `self` |
| `.query` | `pi.query(h, max_dist: int = 8) -> list` | Returns `[{"id": str, "distance": int}, ...]` sorted by ascending `"distance"` for items within `max_dist` |
| `.query_within` | `pi.query_within(hash_val, max_dist: int = 8) -> list` | Unified alias for `.query(hash_val, max_dist)` |
| `.find_duplicate_groups` | `pi.find_duplicate_groups(max_dist: int = 6) -> list` | Groups near-duplicates within `max_dist` using 4-band (`<= 3`), 8-band (`4..7`), or exact scan (`>= 8`); omits singletons |

### Multi-Band Pigeonhole Acceleration (Zero False Negatives)

- **Queries with `max_dist <= 3` (4-Band Index)**: Any two 64-bit hashes differing in at most `3` bits must share at least one identical 16-bit (4-char) band. `PhashIndex` probes only those four buckets, deduplicates candidate indices, and runs exact `hamming_hex` verification.
- **Duplicate Grouping with `4 <= max_dist <= 7` (8-Band Index)**: `find_duplicate_groups()` builds an `O(N)` 8-band table over 8-bit (2-char) hex slices. Because 7 bit flips across 8 disjoint slices leave at least one slice untouched, candidate pruning avoids `O(N^2)` brute force while preserving **100% exact recall** — even for pairs differing by 1 bit in each of the four 16-bit bands (`distance = 4`).
- **Thresholds `>= 8`**: Falls back cleanly to exact comparison so zero matches are missed.

### Complete `PhashIndex` Example

```kirana
# kirana: language=en
from kiranavec import create_phash_index

pi = create_phash_index()
pi.add("IMG_001", "a1b2c3d4e5f60708")
pi.add("IMG_002", "a1b2c3d4e5f60709")  # 1 bit away
pi.add("IMG_003", "a1b2c3d4e5f6070b")  # 2 bits away
pi.add("IMG_099", "1122334455667788")  # unrelated frame

# 4-band pigeonhole query (sorted closest first)
exact_hits = pi.query_within("a1b2c3d4e5f60708", max_dist=2)
for hit in exact_hits:
    print("Match:", hit["id"], "Hamming:", hit["distance"])

# Band-accelerated duplicate grouping (omits singletons)
groups = pi.find_duplicate_groups(max_dist=4)
for grp in groups:
    print("Duplicate group:", grp)
# Output: Duplicate group: ["IMG_001", "IMG_002", "IMG_003"]
```

---

## Temporal-Semantic Burst Clustering (`cluster_temporal_graph`)

Perceptual hashes alone miss continuous-shutter bursts when subjects blink, turn, or walk across the frame. Conversely, naive single-linkage clustering on embeddings suffers from **chaining drift**, collapsing entire event sequences into one giant cluster.

`cluster_temporal_graph()` combines **EXIF timestamp proximity**, **unit-normalized visual similarity**, **cross-camera separation**, and **exact incremental average-linkage (UPGMA) agglomerative merging**.

### Function Signature & Input Schema

```kirana
from kiranavec import cluster_temporal_graph

clusters = cluster_temporal_graph(
    items,                  # list[dict]
    sim_threshold=0.84,     # float, minimum average-linkage affinity to merge
    time_window_ms=15000.0  # float, max capture gap in ms (<= 0.0 disables cutoff)
)
```

Each dictionary in `items` must provide:

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `"id"` | `str` | Yes | Unique item identifier returned inside the output clusters |
| `"ts_ms"` or `"ts"` | `int` or `float` | Yes | Capture timestamp in milliseconds (`"ts_ms"` checked first, `"ts"` accepted as fallback) |
| `"vec"` | `f32` buffer or numeric `list` | Yes | Embedding vector (normalized internally; all items must share the same dimension) |
| `"camera"` | `str` | No | Optional camera body identifier (e.g., `"Canon R5"`, `"Sony A7IV"`) |

Returns `list[list[str]]`: a list of clusters, where each cluster is a list of grouped `"id"` values (including singletons `[id]` for standalone frames). Missing required fields or mismatched vector dimensions raise `ValueError`.

---

### Inside `cluster_temporal_graph()` — Step-by-Step Internals

1. **Validation & Unit Normalization**: Validates every item dictionary, normalizes every `"vec"` once via `normalize_f32()`, and enforces consistent vector dimensionality across all items.
2. **`O(N log N)` Iterative Merge Sort**: Sorts indices chronologically by capture timestamp without recursion limits.
3. **Strict Temporal-Gap Segmentation**: Splits the sorted timeline strictly where `(cur_ts - prev_ts) > time_window_ms`. Continuous 40-shot or 80-shot bursts are never artificially split at an arbitrary small slice cap.
4. **Upper-Triangle Pairwise Affinity**:
   - **Hard Temporal Cutoff (`-2.0` sentinel)**: When `time_window_ms > 0.0` and `dt > time_window_ms`, pairwise affinity is `-2.0`. Average-linkage merging vetoes any cluster pair containing an affinity `< -1.5`, strictly preventing clusters from stretching across time windows while never misclassifying legitimate negative cosine similarities (`[-1.0, -0.5)`).
   - **Base Visual Cosine Similarity**: `dot(vec_a, vec_b)` clamped to `[-1.0, 1.0]`.
   - **Cross-Camera Penalty (`-0.08`)**: Applied when both items provide different non-empty `"camera"` values.
   - **Temporal Proximity Bonus (`+0.00` to `+0.05`)**: When `time_window_ms > 0.0`, adds `(1.0 - (dt / time_window_ms)) * 0.05`, favoring rapid consecutive frames.
5. **Incremental UPGMA Merging (`O(W^2)`) & Boundary-Overlap Merging**:
   - Maintains cluster-pair affinity sums and veto flags incrementally via the Lance-Williams update (`O(W)` per merge) so exact average linkage runs cleanly without `O(W^4)` nested rescanning.
   - If a single unbroken temporal segment exceeds 96 items, it is clustered in 96-item chunks and reconciled across overlapping chunk boundaries using the same exact average-linkage merge pass — keeping huge continuous bursts intact without quadratic blowup.

---

### Tuning `sim_threshold` and `time_window_ms`

| Photography / Media Scenario | Recommended `sim_threshold` | Recommended `time_window_ms` | Notes |
| :--- | :---: | :---: | :--- |
| **Strict burst culling (10–30 fps continuous shutter)** | `0.88` – `0.92` | `3000.0` – `5000.0` | Groups only tight identical-pose frames for eye-sharpness picking |
| **General event & wedding photography (default)** | **`0.84`** | **`15000.0`** | Balanced default for posed portrait & ceremony sequences |
| **Portrait session / posed group shots** | `0.80` – `0.85` | `30000.0` – `60000.0` | Allows slower pose adjustments between frames |
| **Fast sports / wildlife bursts** | `0.82` – `0.86` | `2000.0` – `4000.0` | Tighter time cutoff compensates for rapid background panning |
| **Multi-camera dual-shooter event** | `0.84` – `0.88` | `10000.0` – `15000.0` | Pass `"camera"` EXIF body name so the `-0.08` penalty separates angles |
| **Pure visual clustering (ignore timestamps)** | `0.86` – `0.90` | `0.0` | Setting `time_window_ms <= 0.0` disables time cutoff and time bonus |

> [!WARNING]
> Because simultaneous same-camera shots (`dt ≈ 0`) receive a `+0.05` proximity bonus, `sim_threshold = 0.84` merges back-to-back frames with raw cosine similarity `>= 0.79`, frames 14.9 seconds apart require `>= 0.84`, and frames from different `"camera"` bodies require `>= 0.87` even when shot simultaneously.

---

### Complete Multi-Camera Burst Clustering Example

```kirana
# kirana: language=en
from kiranavec import cluster_temporal_graph

bride_a = [1.00, 0.10, 0.00, 0.00]
bride_b = [0.98, 0.20, 0.00, 0.00]
cake    = [0.00, 0.00, 1.00, 0.10]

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
# Burst cluster: ["R5_0001", "R5_0002"]
# Burst cluster: ["R5_0003"]
# Burst cluster: ["R5_0090"]
```

---

## Next Steps

- Build persistent semantic search indexes in [Vector Search, Distance Metrics & Persistence](vector-search-and-metrics.md).
- Read algorithm complexity and module details in [Architecture & Algorithms](architecture.md).
- Browse every exported signature in the [API Reference](../api/kiranavec/).
