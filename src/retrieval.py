
import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data" / "dataset" / "dataset"
RESULTS_FILE = ROOT / "data" / "processed" / "retrieval_evaluation.json"
OUTPUT_DIR = ROOT / "data" / "processed" / "evaluation_grids"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(RESULTS_FILE, "r", encoding="utf-8") as file:
    evaluations = json.load(file)


def load_image(relative_path):
    image_path = DATASET_DIR / relative_path
    with Image.open(image_path) as image:
        return image.convert("RGB")


for evaluation in evaluations:
    query_number = evaluation["query_number"]
    query_path = evaluation["query_path"]
    results = evaluation["results"][:5]

    fig, axes = plt.subplots(1, 6, figsize=(18, 5))

    query_image = load_image(query_path)
    axes[0].imshow(query_image)
    axes[0].set_title(
        f"QUERY\n{evaluation['query_category']}",
        fontsize=10,
    )
    axes[0].axis("off")

    for rank, result in enumerate(results, start=1):
        image = load_image(result["image_path"])
        axes[rank].imshow(image)

        axes[rank].set_title(
            f"Top {rank}\n"
            f"{result['category']}\n"
            f"{result['subcategory']}\n"
            f"Score: {result['similarity']:.3f}",
            fontsize=9,
        )
        axes[rank].axis("off")

    fig.suptitle(
        f"Retrieval Evaluation — Query {query_number}",
        fontsize=14,
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / f"query_{query_number:02d}.png"
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_path}")

print(f"\nVisual reports saved in: {OUTPUT_DIR}")
