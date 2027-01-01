# Tutorial 2: Photo Deduplication and Burst Clustering

Combine 64-bit PhashIndex near-duplicate detection with temporal-semantic burst clustering to organize a multi-camera photo shoot in KiranaVec.

In real photo libraries, two problems show up back to back: exact or recompressed duplicate copies of the same frame, and rapid continuous-shutter bursts where the subject blinks or shifts pose across shots. This tutorial builds a two-stage pipeline using `PhashIndex` and `cluster_temporal_graph()` to handle both cleanly.

## Prerequisites

- Completed [Tutorial 1: Semantic Vector Search](01-semantic-vector-search.md) or basic familiarity with KiranaLang imports and lists.
- KiranaLang CLI (`kirana`) installed.

## Pipeline Overview

```mermaid
flowchart LR
    Ingest["Photo Records (id, phash, vec, ts_ms, camera)"] --> Dedup["Stage 1: PhashIndex.find_duplicate_groups"]
    Dedup --> Keep["Keep One Representative per Duplicate Group"]
    Keep --> Burst["Stage 2: cluster_temporal_graph"]
    Burst --> Clusters["Non-Chaining Burst Clusters"]
```

## Step 1: Define Sample Shoot Metadata

Each photo record carries an identifier, a 16-character 64-bit perceptual hash (such as the string produced by `KiranaIMG.phash_hex()`), an embedding vector, a capture timestamp in milliseconds (`ts_ms`), and an optional camera body tag (`camera`).

```kirana
# kirana: language=en
from kiranavec import create_phash_index, hamming_hex, cluster_temporal_graph

photos = [
    # Exact/recompressed duplicate pair (1 bit apart in pHash)
    {
        "id": "R5_001_orig",
        "phash": "a1b2c3d4e5f60708",
        "ts_ms": 1000,
        "camera": "Canon R5",
        "vec": [1.00, 0.10, 0.00, 0.00]
    },
    {
        "id": "R5_001_copy",
        "phash": "a1b2c3d4e5f60709",
        "ts_ms": 1000,
        "camera": "Canon R5",
        "vec": [1.00, 0.10, 0.00, 0.00]
    },
    # Next frame in the same burst (200 ms later, slightly different pose)
    {
        "id": "R5_002",
        "phash": "a1b2c3d4e5f69999",
        "ts_ms": 1200,
        "camera": "Canon R5",
        "vec": [0.98, 0.20, 0.00, 0.00]
    },
    # Different scene captured 100 ms later (cake table)
    {
        "id": "R5_003_cake",
        "phash": "1122334455667788",
        "ts_ms": 1300,
        "camera": "Canon R5",
        "vec": [0.00, 0.00, 1.00, 0.10]
    },
    # Similar portrait taken 89 seconds later (outside burst window)
    {
        "id": "R5_090_later",
        "phash": "a1b2c3d4e5f607ff",
        "ts_ms": 90000,
        "camera": "Canon R5",
        "vec": [1.00, 0.10, 0.00, 0.00]
    }
]
```

## Step 2: Detect Near-Duplicate Copies with `PhashIndex`

Insert every 16-character hex hash into `PhashIndex`, verify an individual lookup with `query_within()`, and batch-group near-duplicates with `find_duplicate_groups()`.

```kirana
ph = create_phash_index()
for p in photos:
    ph.add(p["id"], p["phash"])

print("Indexed pHashes:", ph.count())
print("Bit distance (orig vs copy):", hamming_hex(photos[0]["phash"], photos[1]["phash"]))

# Sub-millisecond 4-band pigeonhole lookup (max_dist <= 3)
near = ph.query_within("a1b2c3d4e5f60708", max_dist=3)
print("Matches within 3 bits:", near)

# Batch grouping (omits singletons; uses 4-band for <= 3 and 8-band for 4..7)
dup_groups = ph.find_duplicate_groups(max_dist=4)
print("Duplicate groups:", dup_groups)
```

Expected output:

```text
Indexed pHashes: 5
Bit distance (orig vs copy): 1
Matches within 3 bits: [{"id": "R5_001_orig", "distance": 0}, {"id": "R5_001_copy", "distance": 1}]
Duplicate groups: [["R5_001_orig", "R5_001_copy"]]
```

## Step 3: Filter Redundant Duplicates Before Clustering

Mark secondary copies from each duplicate group so only unique frames move into temporal-semantic burst clustering:

```kirana
skip_ids = {}
for grp in dup_groups:
    # Keep grp[0] as the representative; skip grp[1..]
    j = 1
    while j < grp.length():
        skip_ids[grp[j]] = true
        j = j + 1

unique_photos = []
for p in photos:
    if not skip_ids.contains(p["id"]):
        unique_photos.append(p)

print("Unique frames for burst clustering:", unique_photos.length())
```

Expected output:

```text
Unique frames for burst clustering: 4
```

## Step 4: Group Remaining Frames into Camera Bursts

Pass the deduplicated records into `cluster_temporal_graph()` with `sim_threshold=0.85` and `time_window_ms=10000.0` (10 seconds). The function sorts by `ts_ms`, splits strictly on gaps exceeding `time_window_ms`, and merges visually coherent frames using incremental average-linkage (UPGMA) clustering.

```kirana
clusters = cluster_temporal_graph(
    unique_photos,
    sim_threshold=0.85,
    time_window_ms=10000.0
)

print("Burst clusters:")
for cl in clusters:
    print(" ", cl)
```

Expected output:

```text
Burst clusters:
  ["R5_001_orig", "R5_002"]
  ["R5_003_cake"]
  ["R5_090_later"]
```

Why the output partitions into three clusters:
- `R5_001_orig` and `R5_002` are 200 ms apart on the same camera with high cosine similarity (`~0.995`), so average linkage merges them into one burst.
- `R5_003_cake` is within the 10-second window, but its embedding is orthogonal to the portrait (`~0.0`), so it stays a singleton.
- `R5_090_later` has the same vector as `R5_001_orig`, but its timestamp gap (`89,000 ms`) exceeds `time_window_ms` (`10,000 ms`), so the temporal cutoff splits it into its own cluster.

## Next Steps

- Tune Hamming thresholds for JPEG recompression vs crops in [Tune pHash Hamming Thresholds](../how-to/tune-phash-hamming-thresholds.md).
- Configure multi-camera penalties, time windows, and hero-frame picking in [Cluster Bursts and Events](../how-to/cluster-bursts-and-events.md).
- Connect `KiranaIMG`, `KiranaONNX`, and `KiranaDB` in [Combine KiranaVec with KiranaONNX and KiranaDB](../how-to/combine-with-kiranaonnx-and-kiranadb.md).
