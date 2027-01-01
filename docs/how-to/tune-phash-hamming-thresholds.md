# Tune pHash Hamming Thresholds and Banded Lookups

Pick the right 64-bit Hamming distance threshold for exact copies, recompression, or crops, and use PhashIndex banded paths for fast near-duplicate lookups.

`PhashIndex` compares 64-bit perceptual hashes using exact Hamming distance while accelerating candidate lookup with pigeonhole banding. Choosing `max_dist` affects both visual recall and which internal lookup path executes.

## Practical Threshold Guide for 64-Bit Perceptual Hashes

For 64-bit hashes (16 hex characters, such as `KiranaIMG.phash_hex()`), the bit distance ranges from `0` to `64`:

| `max_dist` | Typical Image Difference | `query()` / `query_within()` Path | `find_duplicate_groups()` Path |
| :---: | :--- | :--- | :--- |
| **`0`** | Identical hash / lossless re-save | 4-band pigeonhole (`O(candidates)`) | 4-band pigeonhole |
| **`1` – `3`** | JPEG recompression, EXIF rewrite, minor exposure shift | 4-band pigeonhole (`O(candidates)`) | 4-band pigeonhole |
| **`4` – `7`** | Resize, subtle crop, small watermark, slight handheld shake | Full exact linear scan (`O(N)`) | 8-band pigeonhole (`O(N + candidates)`) |
| **`8` – `12`** | Similar framing with noticeable lighting or subject movement | Full exact linear scan (`O(N)`) | Full exact linear scan (`O(N^2)` worst case) |
| **`> 12`** | Different shots or unrelated scenes (high false-positive risk) | Full exact linear scan | Full exact linear scan |

## Recipe 1: Fast Upload Gatekeeping (`max_dist <= 3`)

When checking each incoming image against an existing catalog of tens of thousands of hashes, keep `max_dist <= 3` so `query_within()` uses the persistent four 16-bit band tables (`self.bands`) and avoids scanning the entire index:

```kirana
# kirana: language=en
from kiranavec import create_phash_index

def is_duplicate_upload(index, incoming_hash: str) -> list:
    # max_dist=3 stays on the 4-band pigeonhole fast path (zero false negatives)
    return index.query_within(incoming_hash, max_dist=3)

ph = create_phash_index()
ph.add("asset_001", "e56e0cb2bee14518")
ph.add("asset_002", "1122334455667788")

hits = is_duplicate_upload(ph, "e56e0cb2bee14519")
if hits.length() > 0:
    print("Duplicate of", hits[0]["id"], "at Hamming distance", hits[0]["distance"])
```

## Recipe 2: Catching Crops and Resizes in Batch Deduplication (`4 <= max_dist <= 7`)

Resized or lightly cropped variants frequently differ by 4 to 6 bits, often spread across all four 16-bit bands (for example, `0000000000000000` vs `0001000100010001`, which has distance `4` with 1 bit flipped in every 4-char band).

Calling `find_duplicate_groups(max_dist=6)` automatically builds a temporary 8-band (8-bit, 2-char hex) index in `O(N)` time, catching cross-4-band duplicates with **zero false negatives** and avoiding `O(N^2)` brute force:

```kirana
# kirana: language=en
from kiranavec import PhashIndex

ph = PhashIndex()
ph.add("orig", "0000000000000000")
ph.add("reencoded", "0001000100010001")  # 4 bits across all 4 16-bit bands
ph.add("unrelated", "5555aaaa5555aaaa")

# max_dist=3 misses distance-4 pair by design; max_dist=4..7 uses 8-band index
print("Tight (<=3):", ph.find_duplicate_groups(max_dist=3))  # []
print("Medium (<=6):", ph.find_duplicate_groups(max_dist=6)) # [["orig", "reencoded"]]
```

## Recipe 3: Mixing 64-Bit Integers and 16-Char Hex Strings

`PhashIndex` canonicalizes both 64-bit integers and case-insensitive 16-character hex strings into lowercase 16-char hex internally. You can ingest hashes from heterogeneous sources and query with either format:

```kirana
# kirana: language=en
from kiranavec import create_phash_index

ph = create_phash_index()
ph.add("from_int", 255)
ph.add("from_upper_hex", "00000000000000FE")

# Both queries return both entries sorted by ascending distance
print(ph.query(255, max_dist=1))
print(ph.query_within("00000000000000ff", max_dist=1))
```

## Recipe 4: Two-Tier Check for Heavily Edited Variants (`max_dist > 8`)

Setting `max_dist` above `10` on perceptual hashes increases false positives between visually unrelated photos that happen to share bright skies or dark backgrounds. Instead of raising `max_dist` above `8`, run a two-stage check:

1. Use `PhashIndex.query_within(h, max_dist=6)` to catch exact/recompressed/lightly-cropped copies.
2. Fall back to `VectorIndex.search(clip_embedding, top_k=5, min_score=0.92)` for heavy crops, color grades, or aspect-ratio changes where perceptual hash distance exceeds `8`.

## Common Pitfalls and Error Recovery

- **Short or non-hex strings**: `PhashIndex.add()` and `.query()` require exactly 16 valid hex characters (`0-9`, `a-f`, `A-F`) when given a string. Pad shorter hex strings with leading zeros (`0`) before insertion, or validate untrusted inputs inside `try / except`.
- **Order sensitivity in `find_duplicate_groups()`**: Grouping is **seed-based** in insertion order (each unvisited item becomes a seed and absorbs all unvisited items within `max_dist` of that seed). Insert highest-resolution originals before lower-resolution thumbnails so `group[0]` naturally becomes your preferred keeper.
- **Negative `max_dist`**: Raises `ValueError`; clamp user-supplied thresholds with `max_dist = 0 if max_dist < 0 else max_dist`.

## Related Guides

- Math behind 4-band and 8-band pigeonhole guarantees: [Banded pHash and Clustering Math](../topics/banded-phash-and-clustering-math.md).
- Complete API reference: [PhashIndex API Reference](../reference/phash-index-api.md).
- Full workflow example: [Tutorial 2: Photo Deduplication and Burst Clustering](../tutorials/02-photo-dedup-and-burst-clustering.md).
