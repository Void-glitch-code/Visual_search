
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 checksum of a file."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def difference_hash(path: str | Path, hash_size: int = 8) -> int:
    """Return a difference hash. Default size produces a 64-bit hash."""
    if hash_size < 1:
        raise ValueError("hash_size must be positive")

    with Image.open(path) as image:
        gray = image.convert("L").resize(
            (hash_size + 1, hash_size),
            Image.Resampling.LANCZOS,
        )
        pixels = np.asarray(gray, dtype=np.uint8)

    bits = pixels[:, 1:] > pixels[:, :-1]
    value = 0

    for bit in bits.flatten():
        value = (value << 1) | int(bit)

    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    return (hash_a ^ hash_b).bit_count()


def find_duplicate(
    candidate_path: str | Path,
    candidate_hash: int,
    candidate_checksum: str,
    known_hashes: dict[str, int],
    known_checksums: dict[str, str],
    max_distance: int = 5,
) -> str | None:
    """
    Find an exact or perceptual duplicate among verified references.

    Returns the matching reference path, otherwise None.
    """
    if not 0 <= max_distance <= 64:
        raise ValueError("max_distance must be between 0 and 64")

    candidate = Path(candidate_path).resolve()

    for reference_path, reference_hash in known_hashes.items():
        reference = Path(reference_path).resolve()

        # Never compare a file against itself.
        if candidate == reference:
            continue

        try:
            if candidate.samefile(reference):
                continue
        except OSError:
            pass

        # Exact content match.
        if candidate_checksum == known_checksums.get(reference_path):
            return reference_path

        # Perceptual similarity.
        if hamming_distance(candidate_hash, reference_hash) <= max_distance:
            return reference_path

    return None
