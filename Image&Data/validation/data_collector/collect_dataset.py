from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from validation.data_collector.commons_client import CommonsClient, CommonsFile
from validation.data_collector.downloader import prepare_image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VALIDATION_ROOT = PROJECT_ROOT / "Image&Data" / "validation"
CANDIDATE_ROOT = VALIDATION_ROOT / "candidates"
CANDIDATE_CSV = VALIDATION_ROOT / "metadata" / "candidates.csv"

# Targets are the final labelled examples we want. The collector downloads a
# review buffer (default 1.5x) because search results include unsuitable images.
CATEGORY_CONFIG: dict[str, dict[str, object]] = {
    "footwear/worn": {
        "target": 25,
        "queries": [
            "person wearing shoes",
            "person wearing boots",
            "person wearing sandals",
            "person wearing sneakers",
        ],
    },
    "footwear/lifestyle": {
        "target": 15,
        "queries": [
            "footwear lifestyle photography",
            "shoes outdoors photography",
            "shoes street fashion photography",
        ],
    },
    "footwear/mixed": {
        "target": 10,
        "queries": [
            "shoes with other objects photography",
            "footwear fashion outfit photography",
            "shoes on floor objects photography",
        ],
    },
    "non_footwear/people": {
        "target": 25,
        "queries": [
            "portrait photography person",
            "person sitting portrait photograph",
            "head and shoulders portrait",
        ],
    },
    "non_footwear/objects": {
        "target": 25,
        "queries": [
            "laptop computer photograph",
            "smartphone product photograph",
            "furniture chair photograph",
            "handbag product photograph",
        ],
    },
    "non_footwear/scenes": {
        "target": 25,
        "queries": [
            "natural landscape photograph",
            "architecture building photograph",
            "city skyline photograph",
            "mountain landscape photograph",
        ],
    },
    "non_footwear/food_animals": {
        "target": 25,
        "queries": [
            "food photography meal",
            "fruit still life photograph",
            "dog animal photograph",
            "cat animal photograph",
        ],
    },
}

CSV_FIELDS = [
    "filename",
    "relative_path",
    "category",
    "subcategory",
    "search_term",
    "commons_page_id",
    "commons_title",
    "page_url",
    "download_url",
    "original_url",
    "author",
    "credit",
    "license",
    "license_url",
    "attribution_required",
    "source_sha1",
    "source_sha256",
    "width",
    "height",
    "review_status",
    "collected_at_utc",
]


def load_existing_records() -> tuple[set[int], set[str], set[str], dict[str, int]]:
    page_ids: set[int] = set()
    source_sha1s: set[str] = set()
    source_sha256s: set[str] = set()
    counts: dict[str, int] = {}

    if not CANDIDATE_CSV.exists():
        return page_ids, source_sha1s, source_sha256s, counts

    with CANDIDATE_CSV.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != CSV_FIELDS:
            raise RuntimeError(
                f"Unexpected CSV schema in {CANDIDATE_CSV}. "
                "Back it up and rename it before running the collector."
            )
        for row in reader:
            try:
                if row.get("commons_page_id"):
                    page_ids.add(int(row["commons_page_id"]))
            except ValueError:
                pass
            if row.get("source_sha1"):
                source_sha1s.add(row["source_sha1"])
            if row.get("source_sha256"):
                source_sha256s.add(row["source_sha256"])
            key = f"{row.get('category', '')}/{row.get('subcategory', '')}"
            counts[key] = counts.get(key, 0) + 1
    return page_ids, source_sha1s, source_sha256s, counts


def ensure_csv() -> None:
    CANDIDATE_CSV.parent.mkdir(parents=True, exist_ok=True)
    if not CANDIDATE_CSV.exists():
        with CANDIDATE_CSV.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()


def append_record(record: dict[str, object]) -> None:
    with CANDIDATE_CSV.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writerow(record)


def candidate_path(category_key: str, filename: str) -> Path:
    category, subcategory = category_key.split("/", 1)
    return CANDIDATE_ROOT / category / subcategory / filename


def collect_category(
    client: CommonsClient,
    category_key: str,
    config: dict[str, object],
    goal: int,
    existing_page_ids: set[int],
    existing_sha1s: set[str],
    existing_sha256s: set[str],
) -> int:
    current = sum(1 for _ in (CANDIDATE_ROOT / category_key).glob("*.jpg")) if (CANDIDATE_ROOT / category_key).exists() else 0
    needed = max(0, goal - current)
    if needed == 0:
        print(f"[skip] {category_key}: already has {current} candidates (goal {goal})")
        return 0

    added = 0
    seen_in_run: set[int] = set()
    print(f"\n[{category_key}] existing={current}, goal={goal}, need={needed}")

    queries = list(config["queries"])
    for search_term in queries:
        if added >= needed:
            break
        print(f"  Searching Commons: {search_term}")
        try:
            results = client.search_files(str(search_term), limit=50)
        except Exception as exc:
            print(f"  [warning] Search failed: {exc}")
            continue

        for item in results:
            if added >= needed:
                break
            if item.page_id in existing_page_ids or item.page_id in seen_in_run:
                continue
            if item.source_sha1 and item.source_sha1 in existing_sha1s:
                continue
            seen_in_run.add(item.page_id)

            try:
                downloaded = client.download_bytes(item.download_url)
                prepared = prepare_image(downloaded)
            except Exception as exc:
                print(f"  [skip] {item.title}: {exc}")
                continue

            local_hash = prepared.source_sha256
            if local_hash in existing_sha256s:
                print(f"  [skip] duplicate content: {item.title}")
                continue

            filename = f"commons_{item.page_id}_{local_hash[:10]}.jpg"
            destination = candidate_path(category_key, filename)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(prepared.jpeg_bytes)

            category, subcategory = category_key.split("/", 1)
            relative_path = destination.relative_to(PROJECT_ROOT).as_posix()
            record = {
                "filename": filename,
                "relative_path": relative_path,
                "category": category,
                "subcategory": subcategory,
                "search_term": search_term,
                "commons_page_id": item.page_id,
                "commons_title": item.title,
                "page_url": item.page_url,
                "download_url": item.download_url,
                "original_url": item.original_url,
                "author": item.author,
                "credit": item.credit,
                "license": item.license_name,
                "license_url": item.license_url,
                "attribution_required": item.attribution_required,
                "source_sha1": item.source_sha1,
                "source_sha256": local_hash,
                "width": prepared.width,
                "height": prepared.height,
                "review_status": "pending_review",
                "collected_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            append_record(record)

            existing_page_ids.add(item.page_id)
            if item.source_sha1:
                existing_sha1s.add(item.source_sha1)
            existing_sha256s.add(local_hash)
            added += 1
            print(f"  [saved {added}/{needed}] {relative_path}")

    if added < needed:
        print(f"  [notice] collected {added}; short by {needed - added}. Try another search term later.")
    return added


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect review-only image candidates from Wikimedia Commons."
    )
    parser.add_argument(
        "--category",
        choices=sorted(CATEGORY_CONFIG),
        action="append",
        help="Collect only this category. Repeat the option to select several.",
    )
    parser.add_argument(
        "--per-category",
        type=int,
        default=None,
        help="Override candidate goal per selected category (use 2 for a small smoke test).",
    )
    parser.add_argument(
        "--buffer",
        type=float,
        default=1.5,
        help="Candidate multiplier over final target. Default: 1.5.",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=None,
        help="Seconds between HTTP requests. Default is conservative and based on User-Agent.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the collection plan without making network requests.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.buffer < 1:
        print("--buffer must be >= 1", file=sys.stderr)
        return 2
    if args.per_category is not None and args.per_category < 1:
        print("--per-category must be >= 1", file=sys.stderr)
        return 2

    selected = args.category or list(CATEGORY_CONFIG)
    goals: dict[str, int] = {}
    for key in selected:
        target = int(CATEGORY_CONFIG[key]["target"])
        goals[key] = args.per_category if args.per_category is not None else math.ceil(target * args.buffer)

    print("Wikimedia Commons candidate collection")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Candidate root: {CANDIDATE_ROOT}")
    print(f"Metadata CSV: {CANDIDATE_CSV}")
    print("Images are saved as pending_review candidates; labels.csv is not modified.")
    for key, goal in goals.items():
        print(f"  {key}: {goal} candidate(s)")

    if args.dry_run:
        return 0

    try:
        client = CommonsClient(request_delay=args.request_delay)
    except Exception as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        ensure_csv()
        page_ids, sha1s, sha256s, _ = load_existing_records()
        total_added = 0
        for key in selected:
            total_added += collect_category(
                client,
                key,
                CATEGORY_CONFIG[key],
                goals[key],
                page_ids,
                sha1s,
                sha256s,
            )
        print(f"\nFinished. Added {total_added} candidate image(s).")
        print("Review every file before moving it into the final labelled dataset.")
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
