# Vector Search, Perceptual Hashing & Burst Clustering Cookbook

**KiranaVec** is a **100% pure KiranaLang** library (zero external DLLs) that compiles directly to native machine code via `kirana build`. It provides cosine/L2 vector similarity search, 64-bit Hamming perceptual hash indexing, and temporal graph burst clustering.

```mermaid
flowchart LR
    Emb["ONNX f32 Embeddings"] --> VIdx["VectorIndex (Cosine / L2 Top-K)"]
    Hash["KiranaIMG pHash64 Hex"] --> PIdx["PhashIndex (Hamming <= K)"]
    Time["EXIF Timestamps + Similarity"] --> Clust["cluster_temporal_graph()"]
    Clust --> Groups["Burst Photo Clusters"]
```

## 1. Semantic Vector Search (`VectorIndex`)

```kirana
from kiranavec import create_vector_index, cosine_sim

idx = create_vector_index(4)
idx.add("hampi_chariot", [0.92, 0.14, 0.35, 0.08])
idx.add("mysore_palace", [0.89, 0.21, 0.39, 0.11])
idx.add("coorg_coffee",  [0.12, 0.94, 0.20, 0.25])

hits = idx.search([0.90, 0.18, 0.37, 0.10], 2)
for h in hits:
    print(h["id"], "score =", h["score"])
```

## 2. Near-Duplicate Photo Indexing (`PhashIndex`)

```kirana
from kiranavec import create_phash_index, hamming_hex

pidx = create_phash_index()
pidx.add("shot_001", "e56e0cb2bee14518")
pidx.add("shot_002", "e56e0cb2bee14519")
pidx.add("shot_099", "1122334455667788")

dupes = pidx.find_within("e56e0cb2bee14518", 6)
print("Near-duplicates:", dupes)
print("Exact Hamming distance:", hamming_hex("e56e0cb2bee14518", "e56e0cb2bee14519"))
```

## 3. Temporal Burst Clustering

Group rapid camera burst shots using combined capture timestamp proximity and perceptual hash similarity:

```kirana
from kiranavec import cluster_temporal_graph

items = [
    {"id": "IMG_101", "ts": 1000, "phash": "e56e0cb2bee14518"},
    {"id": "IMG_102", "ts": 1001, "phash": "e56e0cb2bee14519"},
    {"id": "IMG_200", "ts": 1240, "phash": "1122334455667788"}
]
clusters = cluster_temporal_graph(items, 5, 10)
print("Detected clusters:", clusters.length())
```
