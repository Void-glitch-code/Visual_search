
from __future__ import annotations

import argparse
import csv
import shutil
from datetime import datetime, timezone
from pathlib import Path

from models.embedding import CLIPEmbedder
from validation.config import (
    APPROVED_ROOT,
    CANDIDATE_ROOT,
    METADATA_ROOT,
    REJECTED_ROOT,
    REVIEW_ROOT,
    PERCEPTUAL_HASH_DISTANCE,
)
from validation.duplicate_detector import (
    difference_hash,
    file_sha256,
    find_duplicate,
)
from validation.image_quality import check_image_quality
from validation.semantic_validator import SemanticValidator


LOG_PATH = METADATA_ROOT / "classification_log.csv"

# Only human-verified references are eligible for duplicate matching.
VERIFIED_REFERENCE_ROOT = APPROVED_ROOT / "_human_verified"

LOG_FIELDS = [
    "relative_path",
    "decision",
    "reason",
    "footwear_score",
    "non_footwear_score",
    "margin",
    "best_footwear_group",
    "best_non_footwear_group",
    "duplicate_of",
    "processed_at_utc",
]


def _normalise_path(value: str) -> str:
    return value.replace("\\", "/").casefold()


def _read_logged_sources() -> set[str]:
    if not LOG_PATH.exists():
        return set()

    processed = set()

    with LOG_PATH.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            value = row.get("relative_path")
            if value:
                processed.add(_normalise_path(value))

    return processed


def _append_log(row: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    exists = LOG_PATH.exists()

    with LOG_PATH.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)

        if not exists:
            writer.writeheader()

        writer.writerow(row)


def _load_verified_references() -> tuple[dict[str, int], dict[str, str]]:
    known_hashes: dict[str, int] = {}
    known_checksums: dict[str, str] = {}

    if not VERIFIED_REFERENCE_ROOT.exists():
        return known_hashes, known_checksums

    for path in VERIFIED_REFERENCE_ROOT.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue

        try:
            resolved = str(path.resolve())
            known_hashes[resolved] = difference_hash(path)
            known_checksums[resolved] = file_sha256(path)
        except Exception as exc:
            print(f"[reference_error] {path}: {exc}")

    return known_hashes, known_checksums


def _copy_to_bucket(
    source: Path,
    bucket_root: Path,
    relative_path: Path,
) -> Path:
    destination = bucket_root / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Avoid silently overwriting an existing file.
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")

    shutil.copy2(source, destination)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Review candidate images using shared CLIP."
    )

    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--include-reviewed",
        action="store_true",
        help="Reprocess candidates already present in the classification log.",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")

    if not CANDIDATE_ROOT.exists():
        print(f"Candidate directory not found: {CANDIDATE_ROOT}")
        return 1

    candidates = sorted(
        path for path in CANDIDATE_ROOT.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )

    already_processed = (
        set() if args.include_reviewed else _read_logged_sources()
    )

    candidates = [
        path for path in candidates
        if _normalise_path(
            path.relative_to(CANDIDATE_ROOT).as_posix()
        ) not in already_processed
    ]

    if args.limit is not None:
        candidates = candidates[:args.limit]

    if not candidates:
        print("No unprocessed candidate images found.")
        return 0

    known_hashes, known_checksums = _load_verified_references()

    print(f"Human-verified duplicate references: {len(known_hashes)}")

    if not known_hashes:
        print(
            "No verified reference images found. "
            "Perceptual duplicate rejection is effectively disabled."
        )

    print("Loading shared CLIP model...")
    embedder = CLIPEmbedder()
    validator = SemanticValidator(embedder)

    processed = 0

    for path in candidates:
        relative_path = path.relative_to(CANDIDATE_ROOT)
        relative_source = relative_path.as_posix()

        try:
            quality = check_image_quality(path)

            if not quality.valid:
                decision = "rejected"
                reason = quality.reason
                footwear_score = non_score = margin = ""
                best_footwear = best_non = ""
                duplicate_of = ""

            else:
                image_hash = difference_hash(path)
                checksum = file_sha256(path)

                duplicate_of = find_duplicate(
                    path,
                    image_hash,
                    checksum,
                    known_hashes,
                    known_checksums,
                    PERCEPTUAL_HASH_DISTANCE,
                )

                if duplicate_of:
                    decision = "rejected"
                    reason = "near_duplicate_of_verified_image"
                    footwear_score = non_score = margin = ""
                    best_footwear = best_non = ""

                else:
                    embedding = embedder.encode_image(path)
                    result = validator.score_embedding(embedding)

                    decision = result.decision
                    reason = result.reason
                    footwear_score = f"{result.footwear_score:.6f}"
                    non_score = f"{result.non_footwear_score:.6f}"
                    margin = f"{result.margin:.6f}"
                    best_footwear = result.best_footwear_group
                    best_non = result.best_non_footwear_group

            if decision == "approved":
                _copy_to_bucket(path, APPROVED_ROOT, relative_path)

            elif decision == "rejected":
                _copy_to_bucket(path, REJECTED_ROOT, relative_path)

            else:
                _copy_to_bucket(path, REVIEW_ROOT, relative_path)

            _append_log({
                "relative_path": relative_source,
                "decision": decision,
                "reason": reason,
                "footwear_score": footwear_score,
                "non_footwear_score": non_score,
                "margin": margin,
                "best_footwear_group": best_footwear,
                "best_non_footwear_group": best_non,
                "duplicate_of": duplicate_of or "",
                "processed_at_utc": datetime.now(timezone.utc).isoformat(),
            })

            print(f"[{decision}] {relative_path} — {reason}")
            processed += 1

        except Exception as exc:
            print(
                f"[error] {relative_path}: "
                f"{type(exc).__name__}: {exc}"
            )

    print(f"Finished. Processed {processed} candidate(s).")
    print("Source candidate files were not moved or deleted.")
    print(f"Classification log: {LOG_PATH}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
