# PhashIndex and Hamming Distance API Reference

Complete reference for kiranavec.phash: hamming_distance, hamming_hex, PhashIndex, and create_phash_index, including band thresholds, sorting, and error codes.

All symbols below are implemented in `src/kiranavec/phash.krn` and re-exported from the top-level `kiranavec` module (`src/kiranavec.krn`).

```kirana
from kiranavec import (
    hamming_distance,
    hamming_hex,
    PhashIndex,
    create_phash_index
)
```

## Canonical 64-Bit Hash Representation

`PhashIndex` canonicalizes every hash passed to `.add()`, `.query()`, or `.query_within()` into a **16-character lowercase hexadecimal string** (`0-9a-f`):

- **`str` inputs**: must have length exactly `16` and contain only `0-9`, `a-f`, or `A-F` (lowercased internally).
- **`int` inputs**: converted across all 16 nibbles (64 bits, big-endian hex, supporting two's-complement negative integers).
- **Any other type, length, or character**: raises `ValueError`.

---

## Functions

### `hamming_distance(a: int, b: int) -> int`

Computes the bitwise Hamming distance between two 64-bit integer hashes across all 16 nibbles (64 bits) in `O(1)` time.

- **Parameters**:
  - `a` (`int`): First 64-bit integer hash.
  - `b` (`int`): Second 64-bit integer hash.
- **Returns**: `int` in `[0, 64]`.
- **Edge cases**:
  - Handles negative two's-complement 64-bit integers across all 64 bits (for example, `hamming_distance(-1, 0) == 64`, `hamming_distance(-1, -2) == 1`).
- **Raises**:
  - `ValueError`: if `a` or `b` is not an `int`.

---

### `hamming_hex(a: str, b: str) -> int`

Computes the bitwise Hamming distance between two equal-length hexadecimal strings in `O(len(a))` time.

- **Parameters**:
  - `a` (`str`): First hexadecimal hash string (case-insensitive).
  - `b` (`str`): Second hexadecimal hash string of identical length.
- **Returns**: `int` in `[0, 4 * len(a)]` (`[0, 64]` for 16-character 64-bit hashes).
- **Edge cases**:
  - Accepts any equal string length (not limited to 16 chars); `hamming_hex("", "") == 0`.
  - Case-insensitive (`"a1b2..."` and `"A1B2..."` have distance `0`).
- **Raises**:
  - `ValueError`: if either input is not a `str`, if `a.length() != b.length()`, or if any character is not in `0-9a-fA-F`.

---

### `create_phash_index() -> PhashIndex`

Convenience factory returning `PhashIndex()`.

- **Returns**: Empty `PhashIndex`.

---

## Class: `PhashIndex`

In-memory append-only 64-bit perceptual hash index backed by four persistent 16-bit (4-character hex) band hash tables (`h[0:4]`, `h[4:8]`, `h[8:12]`, `h[12:16]`).

### `PhashIndex()`

Initializes an empty `PhashIndex` with four empty band tables.

### `pi.count() -> int`

Returns the number of hashes stored in the index in `O(1)` time.

- **Returns**: Non-negative `int`.

### `pi.add(item_id: str, h) -> PhashIndex`

Canonicalizes `h` into a 16-character lowercase hex string, appends `item_id` and the hash, and inserts the item index into all four 16-bit band tables in `O(1)` average time.

- **Parameters**:
  - `item_id` (`str`): Identifier associated with the hash (duplicate IDs are permitted and stored as separate entries).
  - `h` (`str` or `int`): 16-character hex string (case-insensitive) or 64-bit integer.
- **Returns**: `self` (supports method chaining).
- **Raises**:
  - `ValueError`: if `h` is not a valid 16-char hex string or `int`.

### `pi.query(h, max_dist: int = 8) -> list`

Finds all indexed items whose Hamming distance from `h` is `<= max_dist`, sorted by ascending `"distance"`.

- **Parameters**:
  - `h` (`str` or `int`): Query 16-character hex string (case-insensitive) or 64-bit integer.
  - `max_dist` (`int`, default `8`): Maximum inclusive Hamming distance (`>= 0`).
- **Returns**: `list[dict]`, sorted ascending by `"distance"`, where each entry contains:
  - `"id"`: stored item identifier.
  - `"distance"`: exact `int` Hamming distance in `[0, max_dist]`.
- **Internal lookup path**:
  - `max_dist <= 3`: probes the four persistent 16-bit band buckets (pigeonhole exact filter, zero false negatives), deduplicates candidates, verifies with `hamming_hex`.
  - `max_dist >= 4`: scans all stored hashes linearly with exact `hamming_hex`.
- **Raises**:
  - `ValueError`: if `max_dist` is not a non-negative `int`, or `h` is invalid.

### `pi.query_within(hash_val, max_dist: int = 8) -> list`

Alias for `pi.query(hash_val, max_dist)` with identical parameters, return shape, banding behavior, and validation.

- **Parameters**:
  - `hash_val` (`str` or `int`): Query 16-character hex string or 64-bit integer.
  - `max_dist` (`int`, default `8`): Maximum inclusive Hamming distance (`>= 0`).
- **Returns**: `list[dict]` sorted ascending by `"distance"`.
- **Raises**:
  - `ValueError`: if `max_dist < 0`, non-integer `max_dist`, or invalid `hash_val`.

### `pi.find_duplicate_groups(max_dist: int = 6) -> list`

Groups indexed items within `max_dist` bits of a group seed using insertion-order greedy seed clustering. Only groups of size `>= 2` are returned; singletons are omitted.

- **Parameters**:
  - `max_dist` (`int`, default `6`): Maximum inclusive Hamming distance from each seed item (`>= 0`).
- **Returns**: `list[list[str]]`, where each inner list has length `>= 2`, starting with the seed ID followed by matched item IDs in ascending insertion order.
- **Internal lookup path**:
  - `pi.count() < 2`: returns `[]` immediately.
  - `max_dist <= 3`: reuses persistent 4-band (16-bit) tables.
  - `4 <= max_dist <= 7`: builds temporary `O(N)` 8-band (8-bit, 2-char hex) tables.
  - `max_dist >= 8`: exact linear scan over unvisited items `j > i`.
- **Raises**:
  - `ValueError`: if `max_dist` is not a non-negative `int`.

---

## Error Reference

| Raised Error Pattern | Cause |
| :--- | :--- |
| `ValueError: hamming_distance expects two integers` | Non-`int` passed to `hamming_distance` |
| `ValueError: hamming_hex expects two strings` | Non-`str` passed to `hamming_hex` |
| `ValueError: hex hash length mismatch (<a> != <b>)` | `hamming_hex` given strings of different lengths |
| `ValueError: invalid hexadecimal character '<ch>'` | Character outside `0-9a-fA-F` in `hamming_hex` or `PhashIndex` |
| `ValueError: hash must be a 16-char hex string or int, got <type>` | Unsupported hash type passed to `PhashIndex` |
| `ValueError: expected 16-character hex hash, got length <n>` | Hex string length `!= 16` passed to `PhashIndex` |
| `ValueError: max_dist must be a non-negative integer, got <val>` | Negative or non-`int` `max_dist` passed to `query`, `query_within`, or `find_duplicate_groups` |

## See Also

- [Tutorial 2: Photo Deduplication and Burst Clustering](../tutorials/02-photo-dedup-and-burst-clustering.md)
- [Tune pHash Hamming Thresholds](../how-to/tune-phash-hamming-thresholds.md)
- [Banded pHash and Clustering Math](../topics/banded-phash-and-clustering-math.md)
