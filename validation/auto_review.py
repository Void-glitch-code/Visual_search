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


def _append_log(row: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    exists = LOG_PATH.exists()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _load_known_hashes() -> dict[str, int]:
    known = {}
    for root in (APPROVED_ROOT, REVIEW_ROOT):
        if root.exists():
            for path in root.rglob("*"):
                if path.is_file():
                    try:
                        known[str(path)] = difference_hash(path)
                    except Exception:
                        continue
    return known


def main() -> int:
    parser = argparse.ArgumentParser(description="Review candidate images using shared CLIP.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include-reviewed", action="store_true")
    args = parser.parse_args()

    if not CANDIDATE_ROOT.exists():
        print(f"Candidate directory not found: {CANDIDATE_ROOT}")
        return 1

    candidates = sorted(
        p for p in CANDIDATE_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if args.limit is not None:
        candidates = candidates[:args.limit]
    if not candidates:
        print("No candidate images found.")
        return 0

    print("Loading shared CLIP model and caching prompt embeddings...")
    embedder = CLIPEmbedder()
    validator = SemanticValidator(embedder)
    known_hashes = _load_known_hashes()

    processed = 0
    for path in candidates:
        quality = check_image_quality(path)
        rel = path.relative_to(CANDIDATE_ROOT)
        if not quality.valid:
            destination = REJECTED_ROOT / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            _append_log({
                "relative_path": path.as_posix(), "decision": "rejected",
                "reason": quality.reason, "footwear_score": "", "non_footwear_score": "",
                "margin": "", "best_footwear_group": "", "best_non_footwear_group": "",
                "duplicate_of": "", "processed_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            processed += 1
            continue

        try:
            image_hash = difference_hash(path)
            duplicate_of = find_duplicate(
                image_hash, known_hashes, PERCEPTUAL_HASH_DISTANCE
            )
            if duplicate_of:
                destination = REJECTED_ROOT / rel
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                decision, reason = "rejected", "near_duplicate"
                footwear_score = non_score = margin = ""
                best_footwear = best_non = ""
            else:
                # Single image-encoder pass. Semantic scoring reuses this vector.
                embedding = embedder.encode_image(path)
                result = validator.score_embedding(embedding)
                decision, reason = result.decision, result.reason
                footwear_score = f"{result.footwear_score:.6f}"
                non_score = f"{result.non_footwear_score:.6f}"
                margin = f"{result.margin:.6f}"
                best_footwear = result.best_footwear_group
                best_non = result.best_non_footwear_group

                if decision == "approved":
                    destination_root = APPROVED_ROOT
                elif decision == "rejected":
                    destination_root = REJECTED_ROOT
                else:
                    destination_root = REVIEW_ROOT
                destination = destination_root / rel
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                known_hashes[str(destination)] = image_hash

            _append_log({
                "relative_path": path.as_posix(), "decision": decision,
                "reason": reason, "footwear_score": footwear_score,
                "non_footwear_score": non_score, "margin": margin,
                "best_footwear_group": best_footwear,
                "best_non_footwear_group": best_non,
                "duplicate_of": duplicate_of or "",
                "processed_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            print(f"[{decision}] {rel} — {reason}")
            processed += 1
        except Exception as exc:
            print(f"[error] {rel}: {exc}")

    print(f"Finished. Processed {processed} candidate(s).")
    print("With thresholds uncalibrated, semantic candidates go to manual_review.")
    print(f"Classification log: {LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
