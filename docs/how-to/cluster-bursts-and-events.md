# Cluster Camera Bursts and Events with Temporal Graphs

Configure time windows, similarity thresholds, and camera tags in cluster_temporal_graph, prevent chaining drift, and select a hero frame per cluster.

Grouping event or wedding photography requires balancing visual similarity against capture timing and multi-camera angles. `cluster_temporal_graph()` uses incremental average-linkage (UPGMA) agglomerative clustering inside gap-segmented bursts instead of single-linkage connected components (union-find), preventing unrelated scenes from chaining together.

## Understanding the Effective Merge Threshold

Before tuning `sim_threshold`, account for the two adjustments inside `_pair_affinity()`:

1. **Cross-camera penalty (`-0.08`)**: subtracted whenever both items provide non-empty, differing `"camera"` strings.
2. **Temporal proximity bonus (`+0.00` to `+0.05`)**: when `time_window_ms > 0.0`, adds `(1.0 - dt / time_window_ms) * 0.05`.
3. **Hard window cutoff (`-2.0` veto)**: when `time_window_ms > 0.0` and `abs(ts_a - ts_b) > time_window_ms`, the pair is vetoed and no merge containing both items is allowed.

With the default `sim_threshold = 0.84` and `time_window_ms = 15000.0`:

| Capture Pair | Bonus / Penalty | Minimum Raw Cosine Needed to Merge |
| :--- | :---: | :---: |
| Same camera, simultaneous (`dt = 0 ms`) | `+0.05` | `0.79` |
| Same camera, half window (`dt = 7,500 ms`) | `+0.025` | `0.815` |
| Same camera, edge of window (`dt = 14,999 ms`) | `~0.00` | `0.84` |
| Different `"camera"`, simultaneous (`dt = 0 ms`) | `-0.08 + 0.05 = -0.03` | `0.87` |
| Different `"camera"`, edge of window (`dt = 14,999 ms`) | `-0.08` | `0.92` |
| Any pair with `dt > 15,000 ms` | Hard veto (`-2.0`) | Never merged |

## Recommended Presets by Scenario

| Scenario | `sim_threshold` | `time_window_ms` | Notes |
| :--- | :---: | :---: | :--- |
| **High-speed continuous shutter (10–30 fps)** | `0.88` – `0.92` | `3000.0` – `5000.0` | Tight pose grouping for blink/sharpness picking |
| **General wedding & event photography (default)** | `0.84` | `15000.0` | Balanced default for ceremony and reception bursts |
| **Posed portrait & family group sessions** | `0.80` – `0.85` | `30000.0` – `60000.0` | Tolerates slower posing adjustments between frames |
| **Sports & wildlife panning bursts** | `0.82` – `0.86` | `2000.0` – `4000.0` | Short window offsets rapid background changes |
| **Multi-camera dual-shooter coverage** | `0.84` – `0.88` | `10000.0` – `15000.0` | Populate `"camera"` from EXIF body/serial so angles stay separate |
| **Pure visual clustering (ignore timestamps)** | `0.86` – `0.90` | `0.0` | `time_window_ms <= 0.0` disables both time cutoff and time bonus |

## Recipe 1: Separating Multi-Camera Angles During Simultaneous Coverage

When two photographers shoot the same moment with different bodies, pass the EXIF camera model or serial number in `"camera"`. Identical scenes stay separated unless visual similarity exceeds `sim_threshold + 0.03` (at `dt = 0`) to `sim_threshold + 0.08` (near `time_window_ms`):

```kirana
# kirana: language=en
from kiranavec import cluster_temporal_graph

shots = [
    {"id": "R5_01", "ts_ms": 5000, "camera": "Canon R5", "vec": [0.95, 0.30, 0.05, 0.0]},
    {"id": "R5_02", "ts_ms": 5250, "camera": "Canon R5", "vec": [0.94, 0.33, 0.06, 0.0]},
    {"id": "A7_01", "ts_ms": 5100, "camera": "Sony A7IV", "vec": [0.85, 0.50, 0.15, 0.0]},
    {"id": "A7_02", "ts_ms": 5300, "camera": "Sony A7IV", "vec": [0.84, 0.52, 0.14, 0.0]}
]

clusters = cluster_temporal_graph(shots, sim_threshold=0.86, time_window_ms=10000.0)
for cl in clusters:
    print("Cluster:", cl)
# Keeps Canon R5 burst and Sony A7IV burst in distinct clusters
```

## Recipe 2: Selecting a Hero Frame per Burst Cluster

`cluster_temporal_graph()` returns clusters as lists of item IDs (including singletons `[id]`). Combine the returned cluster IDs with sharpness scores (for example from `KiranaIMG.sharpness()`) or aesthetic scores to pick one hero frame per burst:

```kirana
# kirana: language=en
from kiranavec import cluster_temporal_graph

def pick_hero_frames(shots: list, sharpness_by_id: dict, sim_thr: float, win_ms: float) -> list:
    clusters = cluster_temporal_graph(shots, sim_threshold=sim_thr, time_window_ms=win_ms)
    picks = []
    for cl in clusters:
        best_id = cl[0]
        best_score = sharpness_by_id[best_id] if sharpness_by_id.contains(best_id) else 0.0
        i = 1
        while i < cl.length():
            cid = cl[i]
            sc = sharpness_by_id[cid] if sharpness_by_id.contains(cid) else 0.0
            if sc > best_score:
                best_score = sc
                best_id = cid
            i = i + 1
        picks.append({"hero": best_id, "sharpness": best_score, "members": cl})
    return picks

shots = [
    {"id": "f1", "ts_ms": 1000, "camera": "R5", "vec": [1.0, 0.10, 0.0, 0.0]},
    {"id": "f2", "ts_ms": 1150, "camera": "R5", "vec": [0.99, 0.14, 0.0, 0.0]},
    {"id": "f3", "ts_ms": 1300, "camera": "R5", "vec": [0.98, 0.18, 0.0, 0.0]},
    {"id": "f4", "ts_ms": 25000, "camera": "R5", "vec": [0.0, 0.0, 1.0, 0.1]}
]
sharpness = {"f1": 142.5, "f2": 318.0, "f3": 205.4, "f4": 275.0}

for p in pick_hero_frames(shots, sharpness, 0.85, 10000.0):
    print("Hero:", p["hero"], "| burst size:", p["members"].length())
# Hero: f2 | burst size: 3
# Hero: f4 | burst size: 1
```

## Recipe 3: Why Average Linkage Beats Single-Linkage Union-Find for Events

In a union-find / connected-component graph, if Frame A matches Frame B (`0.86`) and Frame B matches Frame C (`0.86`), A and C merge into one component even if `cosine_sim(A, C)` is `0.55`. Over a 10-minute wedding walk, that single-linkage chaining merges the entire ceremony into one cluster.

`cluster_temporal_graph()` avoids chaining in two ways:
- **Average linkage (UPGMA)**: two clusters merge only when the *mean* pairwise affinity across every `(u, v)` pair between them reaches `sim_threshold`.
- **Pairwise time-window veto**: if *any* pair `(u, v)` across two clusters exceeds `time_window_ms`, the clusters are vetoed from merging—even if intermediate frames bridged the gap step by step.

## Handling Huge Continuous Bursts and Input Validation

- **Bursts exceeding 96 frames**: Segments with more than 96 continuous frames are automatically sub-partitioned into 96-frame chunks and reconciled across chunk boundaries with the same average-linkage merge pass, keeping 100+ frame bursts intact without quadratic blowup.
- **Timestamp key fallback**: Each item must include `"ts_ms"` or `"ts"` (numeric `int` or `float`). If both are present, `"ts_ms"` takes precedence.
- **Uniform dimensions**: Every item's `"vec"` must share the exact same length; mixing 384-dim and 512-dim vectors raises `ValueError`.

## Related Guides

- Algorithm derivation and Lance-Williams math: [Banded pHash and Clustering Math](../topics/banded-phash-and-clustering-math.md).
- Full specification: [Clustering API Reference](../reference/clustering-api.md).
- End-to-end walkthrough: [Tutorial 2: Photo Deduplication and Burst Clustering](../tutorials/02-photo-dedup-and-burst-clustering.md).
