# KiranaVec

100% pure-KiranaLang AOT vector similarity search (`cosine`, `L2`), 64-bit perceptual hash (`pHash`/`dHash`) Hamming indexing, and temporal-semantic average-linkage agglomerative graph clustering over zero-copy `kirana.buffers`.

## Features

- **Zero C Dependencies**: Pure `.krn` compiled directly to native machine code via `kirana build`.
- **`VectorIndex`**: L2-normalized top-K cosine similarity search over `f32` embeddings.
- **`PhashIndex`**: 64-bit Hamming distance & 4-band multi-index near-duplicate grouping.
- **`cluster_temporal_graph`**: Average-linkage agglomerative clustering fusing cosine similarity, sub-second EXIF capture time windows, and camera affinity (eliminating greedy first-anchor chaining defects).

## Test

```powershell
$env:KIRANA_LIB_DIRS = "bindings/kirana"
kirana run tests/kiranavec_test.krn
kirana build tests/kiranavec_test.krn -o zig-out/kiranavec_test.exe
.\zig-out\kiranavec_test.exe
```
