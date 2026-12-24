from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from validation.data_collector.commons_client import CommonsClient, CommonsFile
from validation.data_collector.downloader import prepare_image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VALIDATION_ROOT = PROJECT_ROOT / "Image&Data" / "validation"
CANDIDATE_ROOT = VALIDATION_ROOT / "candidates"
METADATA_ROOT = VALIDATION_ROOT / "metadata"
CANDIDATE_CSV = METADATA_ROOT / "candidates.csv"
REJECTED_CSV = METADATA_ROOT / "rejected_candidates.csv"

CATEGORY_CONFIG: dict[str, dict[str, Any]] = {
    "footwear/worn": {
        "target": 25,
        "queries": [
            "person wearing sneakers", "shoes on feet walking",
            "person wearing boots", "person wearing sandals",
            "feet wearing shoes outdoor",
        ],
        "required_any": ["shoe", "shoes", "sneaker", "sneakers", "boot", "boots",
                         "sandal", "sandals", "footwear", "trainer", "trainers"],
        "preferred_any": ["person", "people", "wear", "wearing", "feet", "foot", "walking"],
    },
    "footwear/lifestyle": {
        "target": 20,
        "queries": [
            "sneaker street style", "walking shoes outdoor",
            "footwear fashion street photography", "person walking shoes street",
            "hiking boots outdoor",
        ],
        "required_any": ["shoe", "shoes", "sneaker", "sneakers", "boot", "boots",
                         "sandal", "sandals", "footwear", "trainer", "trainers"],
        "preferred_any": ["street", "outdoor", "walking", "fashion", "person", "people",
                          "hiking", "wearing"],
    },
    "footwear/mixed": {
        "target": 15,
        "queries": [
            "shoes with clothing outfit", "footwear with accessories",
            "shoes beside bag", "sneakers fashion accessories", "boots clothing fashion",
        ],
        "required_any": ["shoe", "shoes", "sneaker", "sneakers", "boot", "boots",
                         "sandal", "sandals", "footwear", "trainer", "trainers"],
        "preferred_any": ["bag", "clothing", "outfit", "accessory", "accessories",
                          "fashion", "object", "objects"],
    },
    "footwear/product": {
    "target": 40,
    "queries": [
        "sneakers isolated product photography",
        "running shoes product photograph",
        "leather boots product photography",
        "sandals isolated product image",
        "casual shoes studio product photography",
        "footwear catalogue photography",
    ],
    "required_any": [
        "shoe", "shoes", "sneaker", "sneakers",
        "boot", "boots", "sandal", "sandals",
        "footwear", "trainer", "trainers",
    ],
    "preferred_any": [
        "product", "isolated", "studio", "catalogue",
        "catalog", "product photography", "white background",
    ],
},
    "non_footwear/people": {
        "target": 25,
        "queries": [
            "portrait photography person", "person sitting portrait photograph",
            "head and shoulders portrait", "people group photograph", "human face portrait",
        ],
        "required_any": ["person", "people", "portrait", "man", "woman", "child",
                         "human", "group", "face", "photograph"],
        "preferred_any": ["portrait", "person", "people", "face", "man", "woman"],
    },
    "non_footwear/objects": {
        "target": 25,
        "queries": [
            "laptop computer photograph", "smartphone product photograph",
            "furniture chair photograph", "handbag product photograph",
            "glass bottle still life",
        ],
        "required_any": ["laptop", "computer", "smartphone", "phone", "furniture",
                         "chair", "handbag", "bag", "bottle", "object", "camera",
                         "keyboard", "table", "cup"],
        "preferred_any": ["product", "photograph", "still life", "computer", "phone",
                          "furniture", "handbag", "bottle"],
    },
    "non_footwear/scenes": {
        "target": 25,
        "queries": [
            "natural landscape photograph", "architecture building photograph",
            "city skyline photograph", "mountain landscape photograph", "river landscape",
        ],
        "required_any": ["landscape", "architecture", "building", "city", "skyline",
                         "mountain", "river", "forest", "street", "castle", "capitol"],
        "preferred_any": ["landscape", "architecture", "building", "city", "mountain"],
    },
    "non_footwear/food_animals": {
        "target": 25,
        "queries": [
            "food photography meal", "fruit still life photograph",
            "dog animal photograph", "cat animal photograph", "wildlife animal photography",
        ],
        "required_any": ["food", "meal", "fruit", "vegetable", "dog", "cat", "animal",
                         "wildlife", "bird", "horse", "fish", "dish", "cuisine"],
        "preferred_any": ["food", "meal", "fruit", "dog", "cat", "animal", "wildlife"],
    },
}

CSV_FIELDS = [
    "filename", "relative_path", "category", "subcategory", "search_term",
    "commons_page_id", "commons_title", "description", "page_url", "download_url",
    "original_url", "author", "credit", "license", "license_url",
    "attribution_required", "source_sha1", "source_sha256", "width", "height",
    "review_status", "relevance_terms", "collected_at_utc",
]
REJECTED_FIELDS = [
    "commons_page_id", "commons_title", "category", "subcategory", "search_term",
    "reason", "page_url", "source_sha1", "rejected_at_utc",
]
FOOTWEAR_TERMS = {
    "shoe", "shoes", "sneaker", "sneakers", "boot", "boots",
    "sandal", "sandals", "footwear", "trainer", "trainers",
}


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _ensure_csv(path: Path, fields: list[str]) -> None:
    """Create the CSV or safely migrate an older header while preserving rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=fields).writeheader()
        return

    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        existing_fields = reader.fieldnames or []
        if existing_fields == fields:
            return
        existing_rows = list(reader)

    # Preserve all existing columns and append newly introduced columns.
    migrated_fields = list(existing_fields)
    for field in fields:
        if field not in migrated_fields:
            migrated_fields.append(field)

    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=migrated_fields)
        writer.writeheader()
        for row in existing_rows:
            writer.writerow(row)
    temporary.replace(path)


def _append_csv(path: Path, fields: list[str], record: dict[str, object]) -> None:
    _ensure_csv(path, fields)
    with path.open("a", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore").writerow(record)


def load_existing_records() -> tuple[set[int], set[str], set[str], set[int]]:
    page_ids: set[int] = set()
    sha1s: set[str] = set()
    sha256s: set[str] = set()
    rejected_ids: set[int] = set()

    for row in _read_rows(CANDIDATE_CSV):
        try:
            page_ids.add(int(row.get("commons_page_id", "")))
        except (TypeError, ValueError):
            pass
        if row.get("source_sha1"):
            sha1s.add(row["source_sha1"])
        if row.get("source_sha256"):
            sha256s.add(row["source_sha256"])

    for row in _read_rows(REJECTED_CSV):
        try:
            rejected_ids.add(int(row.get("commons_page_id", "")))
        except (TypeError, ValueError):
            pass
    return page_ids, sha1s, sha256s, rejected_ids


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def relevance_check(item: CommonsFile, category_key: str, config: dict[str, Any]) -> tuple[bool, str]:
    """Metadata gate only; all downloaded candidates still require visual review."""
    text = _normalise(f"{item.title} {item.description}")
    padded = f" {text} "
    if category_key.startswith("non_footwear/") and any(
        f" {term} " in padded for term in FOOTWEAR_TERMS
    ):
        return False, "metadata_mentions_footwear"

    required_hits = [term for term in config["required_any"] if term in text]
    preferred_hits = [term for term in config["preferred_any"] if term in text]
    if not required_hits:
        return False, "no_category_keyword_in_title_or_description"
    if category_key.startswith("footwear/") and not any(
        f" {term} " in padded for term in FOOTWEAR_TERMS
    ):
        return False, "no_footwear_keyword"
    if category_key.startswith("footwear/") and not preferred_hits:
        return False, "no_subcategory_context_keyword"

    # Product images need explicit product/studio/catalogue context.
    # This prevents worn-footwear and lifestyle photographs from being
    # accepted into the footwear/product candidate category.
    if category_key == "footwear/product":
        product_context_terms = {
            "product",
            "isolated",
            "studio",
            "catalogue",
            "catalog",
            "white background",
            "product photography",
        }
        product_context_hits = [
            term for term in product_context_terms
            if f" {term} " in padded
        ]
        if not product_context_hits:
            return False, "no_product_photography_context"
        preferred_hits.extend(product_context_hits)

    return True, ",".join((required_hits + preferred_hits)[:12])


def _candidate_count(category_key: str) -> int:
    count = 0
    for row in _read_rows(CANDIDATE_CSV):
        key = f"{row.get('category', '')}/{row.get('subcategory', '')}"
        status = (row.get("review_status") or "pending_review").strip().lower()
        if key == category_key and status in {"pending_review", "approved"}:
            count += 1
    return count


def candidate_path(category_key: str, filename: str) -> Path:
    category, subcategory = category_key.split("/", 1)
    return CANDIDATE_ROOT / category / subcategory / filename


def collect_category(
    client: CommonsClient,
    category_key: str,
    config: dict[str, Any],
    goal: int,
    page_ids: set[int],
    sha1s: set[str],
    sha256s: set[str],
    rejected_ids: set[int],
    limit: int,
) -> int:
    current = _candidate_count(category_key)
    needed = max(0, goal - current)
    if not needed:
        print(f"[skip] {category_key}: {current} pending/approved candidates (goal {goal})")
        return 0

    added = 0
    seen: set[int] = set()
    print(f"\n[{category_key}] pending/approved={current}, goal={goal}, need={needed}")
    for search_term in config["queries"]:
        if added >= needed:
            break
        print(f"  Searching Commons: {search_term}")
        try:
            results = client.search_files(search_term, limit=limit)
        except Exception as exc:
            print(f"  [warning] Search failed after retries: {exc}")
            continue

        for item in results:
            if added >= needed:
                break
            if item.page_id in page_ids or item.page_id in rejected_ids or item.page_id in seen:
                continue
            if item.source_sha1 and item.source_sha1 in sha1s:
                continue

            relevant, reason = relevance_check(item, category_key, config)
            seen.add(item.page_id)
            if not relevant:
                _append_csv(REJECTED_CSV, REJECTED_FIELDS, {
                    "commons_page_id": item.page_id,
                    "commons_title": item.title,
                    "category": category_key.split("/", 1)[0],
                    "subcategory": category_key.split("/", 1)[1],
                    "search_term": search_term,
                    "reason": reason,
                    "page_url": item.page_url,
                    "source_sha1": item.source_sha1,
                    "rejected_at_utc": datetime.now(timezone.utc).isoformat(),
                })
                rejected_ids.add(item.page_id)
                print(f"  [filtered] {item.title}: {reason}")
                continue

            try:
                prepared = prepare_image(client.download_bytes(item.download_url))
            except Exception as exc:
                print(f"  [skip] {item.title}: {exc}")
                continue

            if prepared.source_sha256 in sha256s:
                print(f"  [skip] duplicate content: {item.title}")
                continue

            filename = f"commons_{item.page_id}_{prepared.source_sha256[:10]}.jpg"
            destination = candidate_path(category_key, filename)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(prepared.jpeg_bytes)
            category, subcategory = category_key.split("/", 1)
            _append_csv(CANDIDATE_CSV, CSV_FIELDS, {
                "filename": filename,
                "relative_path": destination.relative_to(PROJECT_ROOT).as_posix(),
                "category": category,
                "subcategory": subcategory,
                "search_term": search_term,
                "commons_page_id": item.page_id,
                "commons_title": item.title,
                "description": item.description,
                "page_url": item.page_url,
                "download_url": item.download_url,
                "original_url": item.original_url,
                "author": item.author,
                "credit": item.credit,
                "license": item.license_name,
                "license_url": item.license_url,
                "attribution_required": item.attribution_required,
                "source_sha1": item.source_sha1,
                "source_sha256": prepared.source_sha256,
                "width": prepared.width,
                "height": prepared.height,
                "review_status": "pending_review",
                "relevance_terms": reason,
                "collected_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            page_ids.add(item.page_id)
            if item.source_sha1:
                sha1s.add(item.source_sha1)
            sha256s.add(prepared.source_sha256)
            added += 1
            print(f"  [saved {added}/{needed}] {destination.relative_to(PROJECT_ROOT)}")

    if added < needed:
        print(f"  [notice] collected {added}; short by {needed - added}.")
    return added


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect review-only Wikimedia Commons candidates.")
    parser.add_argument("--category", choices=sorted(CATEGORY_CONFIG), action="append")
    parser.add_argument("--per-category", type=int, default=None)
    parser.add_argument("--buffer", type=float, default=1.5)
    parser.add_argument("--request-delay", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=50)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.buffer < 1 or (args.per_category is not None and args.per_category < 1):
        print("--buffer must be >= 1 and --per-category must be >= 1", file=sys.stderr)
        return 2
    if not 1 <= args.limit <= 50:
        print("--limit must be between 1 and 50", file=sys.stderr)
        return 2

    selected = args.category or list(CATEGORY_CONFIG)
    goals = {
        key: args.per_category if args.per_category is not None
        else math.ceil(int(CATEGORY_CONFIG[key]["target"]) * args.buffer)
        for key in selected
    }
    print("Wikimedia Commons candidate collection (metadata-filtered)")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Candidate root: {CANDIDATE_ROOT}")
    print(f"Metadata CSV: {CANDIDATE_CSV}")
    print(f"Rejected audit CSV: {REJECTED_CSV}")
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
        _ensure_csv(CANDIDATE_CSV, CSV_FIELDS)
        _ensure_csv(REJECTED_CSV, REJECTED_FIELDS)
        page_ids, sha1s, sha256s, rejected_ids = load_existing_records()
        total = 0
        for key in selected:
            total += collect_category(
                client, key, CATEGORY_CONFIG[key], goals[key],
                page_ids, sha1s, sha256s, rejected_ids, args.limit,
            )
            time.sleep(1.0)
        print(f"\nFinished. Added {total} candidate image(s).")
        print("All candidates remain pending_review until visually approved.")
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
