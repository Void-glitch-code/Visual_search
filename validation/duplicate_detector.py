from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def difference_hash(path: str | Path, hash_size: int = 8) -> int:
    """Return a 64-bit dHash. Similarity is assessed by Hamming distance."""
    with Image.open(path) as image:
        gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.uint8)
    bits = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    return (hash_a ^ hash_b).bit_count()


def find_duplicate(
    candidate_hash: int,
    known_hashes: dict[str, int],
    max_distance: int = 5,
) -> str | None:
    """Return matching known path when within threshold; otherwise None."""
    for path, known_hash in known_hashes.items():
        if hamming_distance(candidate_hash, known_hash) <= max_distance:
            return path
    return None
