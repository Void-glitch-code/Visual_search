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
from validation.duplicate_detector import difference_hash, find_duplicate
from validation.image_quality import check_image_quality
from validation.semantic_validator import SemanticValidator

LOG_PATH = METADATA_ROOT / "classification_log.csv"
LOG_FIELDS = [
    "relative_path", "decision", "reason", "footwear_score",
    "non_footwear_score", "margin", "best_footwear_group",
    "best_non_footwear_group", "duplicate_of", "processed_at_utc",
]


def _read_logged_sources() -> set[str]:
    """Return source paths already processed, normalised for Windows/Unix."""
    if not LOG_PATH.exists():
        return set()

    processed = set()
    with LOG_PATH.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            value = row.get("relative_path")
            if value:
                processed.add(value.replace("\\", "/").casefold())
    return processed


def _append_log(row: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    exists = LOG_PATH.exists()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _load_approved_hashes() -> dict[str, int]:
    """
    Only human-approved images are eligible as duplicate references.
    Review and rejected folders are deliberately excluded.
    """
    known: dict[str, int] = {}
    if APPROVED_ROOT.exists():
        for path in APPROVED_ROOT.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                try:
                    known[str(path)] = difference_hash(path)
                except Exception:
                    continue
    return known


def _copy_to_bucket(source: Path, bucket_root: Path, relative_path: Path) -> Path:
    destination = bucket_root / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description="Review candidate images using shared CLIP.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--include-reviewed",
        action="store_true",
        help="Reprocess candidates already present in classification_log.csv.",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")

    if not CANDIDATE_ROOT.exists():
        print(f"Candidate directory not found: {CANDIDATE_ROOT}")
        return 1

    candidates = sorted(
        path for path in CANDIDATE_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )

    already_processed = set() if args.include_reviewed else _read_logged_sources()
    if already_processed:
        candidates = [
            path for path in candidates
            if path.as_posix().casefold() not in already_processed
            and str(path).replace("\\", "/").casefold() not in already_processed
        ]

    if args.limit is not None:
        candidates = candidates[:args.limit]

    if not candidates:
        print("No unprocessed candidate images found.")
        if not args.include_reviewed:
            print("Use --include-reviewed only when you intentionally want to rerun logged candidates.")
        return 0

    print("Loading shared CLIP model and caching prompt embeddings...")
    embedder = CLIPEmbedder()
    validator = SemanticValidator(embedder)

    # Build duplicate references once, from approved images only.
    known_hashes = _load_approved_hashes()
    print(f"Loaded {len(known_hashes)} approved-image hash(es) for duplicate checking.")

    processed = 0
    for path in candidates:
        relative_path = path.relative_to(CANDIDATE_ROOT)
        relative_source = path.relative_to(CANDIDATE_ROOT).as_posix()

        quality = check_image_quality(path)
        if not quality.valid:
            _copy_to_bucket(path, REJECTED_ROOT, relative_path)
            _append_log({
                "relative_path": relative_source,
                "decision": "rejected",
                "reason": quality.reason,
                "footwear_score": "",
                "non_footwear_score": "",
                "margin": "",
                "best_footwear_group": "",
                "best_non_footwear_group": "",
                "duplicate_of": "",
                "processed_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            print(f"[rejected] {relative_path} — {quality.reason}")
            processed += 1
            continue

        try:
            image_hash = difference_hash(path)
            duplicate_of = find_duplicate(
                image_hash, known_hashes, PERCEPTUAL_HASH_DISTANCE
            )

            if duplicate_of:
                _copy_to_bucket(path, REJECTED_ROOT, relative_path)
                decision = "rejected"
                reason = "near_duplicate_of_approved_image"
                footwear_score = non_score = margin = ""
                best_footwear = best_non = ""
            else:
                # Exactly one image-encoder pass; validator compares this vector
                # against prompt embeddings cached during initialisation.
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
                    destination = _copy_to_bucket(path, APPROVED_ROOT, relative_path)
                    # Only approved outputs become references for later candidates
                    # in this same run. In normal calibrated operation these should
                    # be high-confidence approvals.
                    known_hashes[str(destination)] = image_hash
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
            print(f"[error] {relative_path}: {type(exc).__name__}: {exc}")

    print(f"Finished. Processed {processed} candidate(s).")
    print("Source candidate files were not moved or deleted.")
    print(f"Classification log: {LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
