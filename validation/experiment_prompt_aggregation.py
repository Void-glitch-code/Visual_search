
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models.embedding import CLIPEmbedder
from validation.prompts import get_all_prompts
from validation.config import EMBEDDING_DIM


ROOT = Path(__file__).resolve().parent.parent

METADATA = (
    ROOT / "Image&Data" / "validation" / "metadata"
)

CANDIDATES = METADATA / "candidates.csv"

OUTPUT = METADATA / "aggregation_calibration_scores.csv"

METHODS = ("max", "mean", "top3")


def aggregate_scores(
    similarities: np.ndarray,
    method: str,
) -> float:
    similarities = np.asarray(similarities, dtype=np.float32).reshape(-1)

    if similarities.size == 0:
        raise ValueError("Cannot aggregate an empty similarity array.")

    if not np.isfinite(similarities).all():
        raise ValueError("Similarity scores contain NaN or infinity.")

    if method == "max":
        return float(np.max(similarities))

    if method == "mean":
        return float(np.mean(similarities))

    if method == "top3":
        if similarities.size < 3:
            raise ValueError("Top-3 aggregation requires at least 3 prompts.")

        top3 = np.partition(similarities, -3)[-3:]
        return float(np.mean(top3))

    raise ValueError(f"Unknown aggregation method: {method}")


def calculate_scores(
    image_embedding: np.ndarray,
    prompt_embeddings: dict[str, np.ndarray],
    embedder: CLIPEmbedder,
) -> dict:

    results = {}

    for method in METHODS:
        group_scores = {}

        for group_name, text_embeddings in prompt_embeddings.items():

            similarities = embedder.compare_embedding_to_text(
                image_embedding,
                text_embeddings,
            )

            group_scores[group_name] = aggregate_scores(
                similarities,
                method,
            )

        footwear_groups = {
            key: value
            for key, value in group_scores.items()
            if key.startswith("footwear_")
        }

        non_footwear_groups = {
            key: value
            for key, value in group_scores.items()
            if key.startswith("non_footwear_")
        }

        best_footwear = max(
            footwear_groups,
            key=footwear_groups.get,
        )

        best_non_footwear = max(
            non_footwear_groups,
            key=non_footwear_groups.get,
        )

        footwear_score = footwear_groups[best_footwear]
        non_footwear_score = non_footwear_groups[best_non_footwear]

        results[method] = {
            "footwear_score": footwear_score,
            "non_footwear_score": non_footwear_score,
            "margin": footwear_score - non_footwear_score,
            "best_footwear_group": best_footwear,
            "best_non_footwear_group": best_non_footwear,
        }

    return results


def main():

    records = pd.read_csv(CANDIDATES)

    required = {
        "filename",
        "relative_path",
        "label",
        "subcategory",
        "split",
    }

    missing = required - set(records.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if not records["label"].isin(
        ["footwear", "non_footwear"]
    ).all():
        raise ValueError("Invalid labels detected.")

    calibration = records[
        records["split"] == "calibration"
    ].copy()

    if calibration.empty:
        raise ValueError("No calibration records found.")

    print(f"Calibration images: {len(calibration)}")

    print("\nLoading CLIP model...")

    embedder = CLIPEmbedder()

    print("Loading and caching text embeddings...")

    prompt_groups = get_all_prompts()

    prompt_embeddings = {}

    for group_name, prompts in prompt_groups.items():

        embeddings = np.asarray(
            embedder.encode_texts(prompts),
            dtype=np.float32,
        )

        if embeddings.ndim != 2:
            raise ValueError(f"Invalid embedding shape: {group_name}")

        if embeddings.shape != (len(prompts), EMBEDDING_DIM):
            raise ValueError(f"Unexpected embedding dimensions: {group_name}")

        if not np.isfinite(embeddings).all():
            raise ValueError(f"Invalid text embeddings: {group_name}")

        prompt_embeddings[group_name] = embeddings

    results = []

    for index, record in enumerate(
        calibration.to_dict("records"),
        start=1,
    ):

        image_path = (
            ROOT
            / "Image&Data"
            / "validation"
            / "candidates"
            / record["relative_path"]
        )

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        # Exactly one image encoding per candidate.
        image_embedding = embedder.encode_image(image_path)

        image_embedding = np.asarray(
            image_embedding,
            dtype=np.float32,
        )

        if image_embedding.shape != (EMBEDDING_DIM,):
            raise ValueError(
                f"Unexpected image embedding shape: {image_path}"
            )

        if not np.isfinite(image_embedding).all():
            raise ValueError(
                f"Invalid image embedding: {image_path}"
            )

        scores = calculate_scores(
            image_embedding,
            prompt_embeddings,
            embedder,
        )

        row = {
            "filename": record["filename"],
            "relative_path": record["relative_path"],
            "label": record["label"],
            "subcategory": record["subcategory"],
        }

        for method, values in scores.items():

            for metric, value in values.items():

                row[f"{method}_{metric}"] = value

        results.append(row)

        if index % 10 == 0 or index == len(calibration):
            print(f"Processed {index}/{len(calibration)}")

    output = pd.DataFrame(results)

    output.to_csv(OUTPUT, index=False)

    print("\nPROMPT AGGREGATION EXPERIMENT COMPLETE")
    print("-------------------------------------")
    print(f"Images processed: {len(output)}")
    print("Methods evaluated: max, mean, top3")
    print("Image encodings per image: 1")
    print(f"Saved results: {OUTPUT}")


if __name__ == "__main__":
    main()
