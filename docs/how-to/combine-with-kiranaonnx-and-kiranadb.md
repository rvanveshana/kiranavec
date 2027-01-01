# Combine KiranaVec with KiranaONNX and KiranaDB

Index CLIP image embeddings from KiranaONNX directly into VectorIndex, persist vectors and 64-bit pHashes in KiranaDB, and hydrate indexes fast at startup.

`VectorIndex` and `PhashIndex` operate in memory so searches finish in single-digit milliseconds without disk I/O. In desktop apps—such as photo managers or offline semantic search tools—pair KiranaVec with **KiranaIMG** (decoding + `phash_hex()` + tensor export), **KiranaONNX** (local GPU/CPU embeddings), and **KiranaDB** (SQLite WAL persistence).

## End-to-End Architecture

```mermaid
flowchart LR
    Img["KiranaIMG (decode, phash_hex, to_tensor_f32)"] --> ONNX["KiranaONNX (bind_f32 -> run_f32)"]
    Img --> DB["KiranaDB (SQLite WAL catalog)"]
    ONNX --> Norm["KiranaVec normalize_f32"]
    Norm --> DB
    DB --> Hydrate["Startup Hydration"]
    Hydrate --> VIdx["VectorIndex (Top-K Cosine)"]
    Hydrate --> PIdx["PhashIndex (64-Bit Dedup)"]
    Hydrate --> Clust["cluster_temporal_graph (Bursts)"]
```

## Step 1: Extract Embeddings from KiranaONNX into `VectorIndex`

`KiranaONNX`'s `sess.run_f32()` returns a contiguous `kirana.buffers` `f32` buffer. Passing that buffer directly to `normalize_f32()` or `VectorIndex.add()` takes KiranaVec's zero-copy `_to_f32_buf()` fast path without allocating an intermediate list:

```kirana
# kirana: language=en
from kiranaimg import create_image_context
from kiranaonnx import create_runtime
from kiranavec import create_vector_index, create_phash_index, normalize_f32

def extract_asset_features(img_ctx, sess, image_path: str) -> dict:
    meta = img_ctx.probe_exif(image_path)
    img_ctx.decode(image_path, 960)

    phash = img_ctx.phash_hex()
    sharp = img_ctx.sharpness()
    tensor = img_ctx.to_tensor_f32(224)

    sess.bind_f32("image", [1, 3, 224, 224], tensor)
    raw_emb = sess.run_f32("image_embeddings", 512)
    unit_emb = normalize_f32(raw_emb)

    cam = meta["model"] if meta.contains("model") else ""
    return {
        "phash": phash,
        "sharpness": sharp,
        "camera": cam,
        "vec": unit_emb
    }
```

## Step 2: Persist Unit Vectors and 64-Bit pHashes in KiranaDB

Define a `KiranaDB` model that stores each asset's ID, camera tag, capture timestamp, 16-character perceptual hash, vector dimension, and serialized unit vector. Pre-normalizing with `normalize_f32()` before saving ensures stored vectors are clean and finite.

```kirana
# kirana: language=en
from kirana.buffers import get as buf_get
from kiranadb import open_db, define_model, TextField, IntField, FloatField, JsonField
from kiranavec import create_vector_index, create_phash_index, normalize_f32

AssetVec = define_model("asset_vectors", {
    "id": TextField(primary_key=true),
    "camera": TextField(default=""),
    "ts_ms": FloatField(default=0.0, index=true),
    "phash": TextField(index=true),
    "dim": IntField(index=true),
    "values": JsonField(default=[])
})

def f32_buf_to_list(buf, dim: int) -> list:
    out = []
    i = 0
    while i < dim:
        out.append(buf_get(buf, i))
        i = i + 1
    return out

async def save_asset_vector(
    db,
    item_id: str,
    camera: str,
    ts_ms: float,
    phash: str,
    raw_vec,
    dim: int
):
    unit = normalize_f32(raw_vec)
    await db.objects(AssetVec).create({
        "id": item_id,
        "camera": camera,
        "ts_ms": ts_ms,
        "phash": phash,
        "dim": dim,
        "values": f32_buf_to_list(unit, dim)
    })
```

## Step 3: Hydrate `VectorIndex` and `PhashIndex` on Startup

At application startup, query `KiranaDB` for all rows matching your model's embedding dimension and populate both in-memory indexes in a single pass. `VectorIndex.add()` accepts the decoded numeric list directly.

```kirana
async def hydrate_indexes(db, dim: int) -> dict:
    rows = await db.objects(AssetVec).filter("dim", "=", dim).all()
    vidx = create_vector_index(dim)
    pidx = create_phash_index()
    for row in rows:
        item_id = row.get("id")
        vidx.add(item_id, row.get("values"))
        pidx.add(item_id, row.get("phash"))
    return {"vectors": vidx, "phash": pidx}

async def run_catalog_demo():
    db = await open_db("catalog.db", readers=4)
    try:
        await db.auto_migrate([AssetVec])
        await save_asset_vector(
            db, "shot_001", "Canon R5", 1000.0,
            "a1b2c3d4e5f60708", [0.92, 0.14, 0.35, 0.08], 4
        )
        indexes = await hydrate_indexes(db, 4)
        hits = indexes["vectors"].search([0.90, 0.16, 0.36, 0.10], top_k=5, min_score=0.80)
        dups = indexes["phash"].query_within("a1b2c3d4e5f60709", max_dist=3)
        print("Semantic top hit:", hits[0]["id"], hits[0]["score"])
        print("Near-duplicate hits:", dups)
    finally:
        await db.close()
```

## Step 4: Handling Deletions and Re-Indexing

Both `VectorIndex` and `PhashIndex` are append-only in-memory structures. When a user deletes or updates assets in `KiranaDB`:

1. **Immediate UI updates**: keep a `deleted_ids` dict in memory and filter deleted IDs out of `.search()` or `.query_within()` results (requesting `top_k + deleted_count` if needed).
2. **Periodic or background compaction**: rebuild a fresh `VectorIndex` / `PhashIndex` from `KiranaDB` and swap the reference once the deleted ratio exceeds a threshold (for example 10%).

## Scaling Tips for Larger Catalogs

- **Partition by embedding model / dimension**: store `"dim"` (or a `"model_id"` column) in `KiranaDB` and filter by it before hydrating `VectorIndex(dim)` so a model upgrade never triggers a `ValueError` dimension mismatch.
- **Avoid JSON parsing overhead above 50,000 × 512-dim vectors**: for very large archives, store raw packed `f32` bytes in `KiranaDB`'s `BlobField` or `BlobCache` and hydrate into `alloc("f32", dim)` buffers directly.
- **Guard against failed inference outputs**: check `l2_norm(raw_emb) > 0.0000001` before persisting so zero or `NaN` tensors from a corrupted image file are logged and skipped instead of polluting your index.

## Related Guides

- Performance and memory sizing: [Architecture and AOT Performance](../topics/architecture-and-aot-performance.md).
- Metric and normalization details: [Choose Cosine vs L2 and Normalize Embeddings](choose-cosine-vs-l2-and-normalize.md).
- Full API contracts: [Vector Index API Reference](../reference/vector-index-api.md) and [PhashIndex API Reference](../reference/phash-index-api.md).
