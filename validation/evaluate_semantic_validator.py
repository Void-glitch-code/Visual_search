
from __future__ import annotations

import csv
from pathlib import Path
from collections import defaultdict

from models.embedding import CLIPEmbedder
from validation.semantic_validator import SemanticValidator


PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_PATH = (
    PROJECT_ROOT
    / "Image&Data"
    / "validation"
    / "metadata"
    / "candidates.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "Image&Data"
    / "validation"
    / "metadata"
    / "calibration_scores.csv"
)

TARGET_SPLIT = "calibration"


def load_calibration_records():
    with METADATA_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        records = list(csv.DictReader(file))

    records = [
        record for record in records
        if record["split"] == TARGET_SPLIT
    ]

    if not records:
        raise ValueError("No calibration records found.")

    for record in records:
        if record["label"] not in {"footwear", "non_footwear"}:
            raise ValueError(
                f"Invalid label: {record['label']}"
            )

        image_path = (
            PROJECT_ROOT
            / "Image&Data"
            / "validation"
            / "candidates"
            / record["relative_path"]
        )

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        record["absolute_path"] = str(image_path)

    return records


def main():
    records = load_calibration_records()

    print(f"Calibration images: {len(records)}")
    print("Loading CLIP model...")

    embedder = CLIPEmbedder()
    validator = SemanticValidator(embedder)

    print(f"Device: {embedder.device}")
    print("Scoring calibration images...")

    results = []
    summaries = defaultdict(list)

    for index, record in enumerate(records, start=1):
        image_path = Path(record["absolute_path"])

        # Encode each image exactly once.
        embedding = embedder.encode_image(image_path)

        # Reuse the existing image embedding for all text groups.
        score = validator.score_embedding(embedding)

        result = {
            "filename": record["filename"],
            "relative_path": record["relative_path"],
            "label": record["label"],
            "subcategory": record["subcategory"],
            "footwear_score": score.footwear_score,
            "non_footwear_score": score.non_footwear_score,
            "margin": score.margin,
            "best_footwear_group": score.best_footwear_group,
            "best_non_footwear_group": score.best_non_footwear_group,
        }

        results.append(result)
        summaries[record["label"]].append(score.margin)

        if index % 10 == 0 or index == len(records):
            print(f"Processed {index}/{len(records)}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nCalibration scoring complete.")
    print(f"Results saved to: {OUTPUT_PATH}")

    for label, margins in summaries.items():
        mean_margin = sum(margins) / len(margins)

        print(
            f"{label}: "
            f"count={len(margins)}, "
            f"mean_margin={mean_margin:.4f}, "
            f"min={min(margins):.4f}, "
            f"max={max(margins):.4f}"
        )


if __name__ == "__main__":
    main()
