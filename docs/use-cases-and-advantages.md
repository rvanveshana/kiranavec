# KiranaVec Use Cases & Advantages

## Key Advantages

1. **Zero Packaging Friction**: Because KiranaVec is 100% pure KiranaLang, there are no platform-specific C++ wheels, OpenMP runtimes, or ABI mismatches on Windows, Linux, or macOS.
2. **Exact Recall at Desktop Scale**: Sub-10 ms exact top-K cosine search over tens of thousands of local embeddings—no index corruption, no graph rebuild pauses.
3. **Eliminates Burst Chaining Bugs**: Average-linkage temporal-semantic clustering cleanly separates consecutive scenes even during rapid multi-camera event shooting.
4. **Drop-In Pair with KiranaONNX & KiranaIMG**: Consumes `f32` embedding buffers from `KiranaONNX` and 64-bit `phash_hex()` strings from `KiranaIMG` with zero conversion glue.

## Ideal Use Cases

- **Event & Wedding Photo Burst Grouping**: Group rapid continuous-shutter bursts accurately before side-by-side eye-sharpness comparison.
- **Local Semantic Search & Desktop RAG**: Search thousands of local notes, code snippets, or CLIP image embeddings completely offline.
- **Exact & Near-Duplicate Media Deduplication**: Flag identical and slightly cropped/recompressed duplicates in milliseconds with `PhashIndex`.
