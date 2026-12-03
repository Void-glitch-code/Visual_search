
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_FILE = ROOT / "data" / "processed" / "retrieval_evaluation.json"

with open(RESULTS_FILE, "r", encoding="utf-8") as file:
    evaluations = json.load(file)

for k in (5, 10):
    category_matches = 0
    subcategory_matches = 0
    brand_matches = 0
    total = 0

    for evaluation in evaluations:
        query_parts = Path(evaluation["query_path"]).parts

        query_category = query_parts[0]
        query_subcategory = query_parts[1]
        query_brand = query_parts[2]

        for result in evaluation["results"][:k]:
            total += 1

            if result["category"] == query_category:
                category_matches += 1

            if (
                result["category"] == query_category
                and result["subcategory"] == query_subcategory
            ):
                subcategory_matches += 1

            if (
                result["category"] == query_category
                and result["brand"] == query_brand
            ):
                brand_matches += 1

    print(f"\nMetadata consistency @ {k}")
    print(f"Category consistency:    {category_matches}/{total} ({category_matches / total:.2%})")
    print(f"Subcategory consistency: {subcategory_matches}/{total} ({subcategory_matches / total:.2%})")
    print(f"Brand consistency:       {brand_matches}/{total} ({brand_matches / total:.2%})")
