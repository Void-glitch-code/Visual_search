
from pathlib import Path

import pandas as pd

from models.embedding import CLIPEmbedder
from validation.semantic_validator import SemanticValidator


ROOT = Path(__file__).resolve().parent.parent

METADATA = (
    ROOT / "Image&Data" / "validation" / "metadata"
    / "candidates.csv"
)

THRESHOLDS = (
    ROOT / "Image&Data" / "validation" / "metadata"
    / "threshold_candidates.csv"
)

OUTPUT = (
    ROOT / "Image&Data" / "validation" / "metadata"
    / "test_results.csv"
)


def main():
    records = pd.read_csv(METADATA)
    threshold_data = pd.read_csv(THRESHOLDS)

    test_records = records[records["split"] == "test"].copy()

    if test_records.empty:
        raise ValueError("No test records found.")

    if len(threshold_data) != 1:
        raise ValueError("Expected exactly one threshold recommendation.")

    thresholds = threshold_data.iloc[0]

    approve_threshold = float(thresholds["approve_threshold"])
    reject_threshold = float(thresholds["reject_threshold"])
    margin_threshold = float(thresholds["margin_threshold"])

    print(f"Test images: {len(test_records)}")
    print("Loading CLIP model...")

    embedder = CLIPEmbedder()
    validator = SemanticValidator(embedder)

    results = []

    for index, record in enumerate(
        test_records.to_dict("records"), start=1
    ):
        image_path = (
            ROOT / "Image&Data" / "validation"
            / "candidates" / record["relative_path"]
        )

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        embedding = embedder.encode_image(image_path)
        score = validator.score_embedding(embedding)

        if (
            score.footwear_score >= approve_threshold
            and score.margin >= margin_threshold
        ):
            decision = "approved"

        elif (
            score.footwear_score <= reject_threshold
            and score.margin <= -margin_threshold
        ):
            decision = "rejected"

        else:
            decision = "manual_review"

        results.append({
            "filename": record["filename"],
            "relative_path": record["relative_path"],
            "label": record["label"],
            "subcategory": record["subcategory"],
            "footwear_score": score.footwear_score,
            "non_footwear_score": score.non_footwear_score,
            "margin": score.margin,
            "decision": decision,
        })

        if index % 10 == 0 or index == len(test_records):
            print(f"Processed {index}/{len(test_records)}")

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT, index=False)

    actual_footwear = df["label"] == "footwear"
    actual_non_footwear = df["label"] == "non_footwear"

    approved = df["decision"] == "approved"
    rejected = df["decision"] == "rejected"
    review = df["decision"] == "manual_review"

    true_approvals = int((approved & actual_footwear).sum())
    false_accepts = int((approved & actual_non_footwear).sum())

    true_rejections = int((rejected & actual_non_footwear).sum())
    false_rejects = int((rejected & actual_footwear).sum())

    total = len(df)
    automatic = int((approved | rejected).sum())

    print("\nHELD-OUT TEST RESULTS")
    print("---------------------")
    print(f"Total images: {total}")
    print(f"Correctly approved: {true_approvals}")
    print(f"False accepts: {false_accepts}")
    print(f"Correctly rejected: {true_rejections}")
    print(f"False rejects: {false_rejects}")
    print(f"Manual reviews: {int(review.sum())}")
    print(f"Automatic decisions: {automatic}")
    print(f"Automatic coverage: {automatic / total:.2%}")

    negative_count = int(actual_non_footwear.sum())
    positive_count = int(actual_footwear.sum())

    print("\nError rates:")
    print(
        "False acceptance rate: "
        f"{false_accepts / negative_count:.2%}"
    )
    print(
        "False rejection rate: "
        f"{false_rejects / positive_count:.2%}"
    )

    if true_approvals + false_accepts:
        print(
            "Approval precision: "
            f"{true_approvals / (true_approvals + false_accepts):.2%}"
        )

    print(f"\nSaved results: {OUTPUT}")


if __name__ == "__main__":
    main()
