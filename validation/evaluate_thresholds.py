from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models.embedding import CLIPEmbedder
from validation.config import FOOTWEAR_LABEL, NON_FOOTWEAR_LABEL
from validation.semantic_validator import SemanticValidator

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "Image&Data" / "validation" / "metadata"
CANDIDATES = META / "candidates.csv"
THRESHOLDS = META / "threshold_candidates.csv"
OUTPUT = META / "test_results.csv"
SUMMARY_OUTPUT = META / "test_summary.csv"
CATEGORY_OUTPUT = META / "test_category_metrics.csv"


def load_thresholds(df: pd.DataFrame):
    if len(df) != 1:
        raise ValueError("Expected exactly one threshold recommendation.")
    row = df.iloc[0]
    values = {}
    for key in ("approve_threshold", "reject_threshold", "margin_threshold"):
        if key not in row or pd.isna(row[key]):
            raise ValueError(f"Missing threshold: {key}")
        values[key] = float(row[key])
        if not np.isfinite(values[key]):
            raise ValueError(f"Threshold {key} must be finite.")
    if not -1 <= values["approve_threshold"] <= 1:
        raise ValueError("Approval threshold outside [-1, 1].")
    if not -1 <= values["reject_threshold"] <= 1:
        raise ValueError("Rejection threshold outside [-1, 1].")
    if not 0 < values["margin_threshold"] <= 2:
        raise ValueError("Margin threshold must be in (0, 2].")
    return values


def decide(score, t):
    approve = (
        score.footwear_score >= t["approve_threshold"]
        and score.margin >= t["margin_threshold"]
    )
    reject = (
        score.footwear_score <= t["reject_threshold"]
        and score.margin <= -t["margin_threshold"]
    )
    if approve and reject:
        raise AssertionError("Decision regions overlap.")
    if approve:
        return "approved"
    if reject:
        return "rejected"
    return "manual_review"


def ratio(a, b):
    return a / b if b else np.nan


def metrics(df: pd.DataFrame, segment: str) -> dict:
    pos = df["label"] == FOOTWEAR_LABEL
    neg = df["label"] == NON_FOOTWEAR_LABEL
    approved = df["decision"] == "approved"
    rejected = df["decision"] == "rejected"
    review = df["decision"] == "manual_review"

    tp = int((approved & pos).sum())
    fp = int((approved & neg).sum())
    tn = int((rejected & neg).sum())
    fn = int((rejected & pos).sum())
    automatic = int((approved | rejected).sum())
    errors = fp + fn

    return {
        "segment": segment,
        "total": len(df),
        "actual_footwear": int(pos.sum()),
        "actual_non_footwear": int(neg.sum()),
        "true_approvals": tp,
        "false_accepts": fp,
        "true_rejections": tn,
        "false_rejects": fn,
        "manual_reviews": int(review.sum()),
        "automatic_decisions": automatic,
        "automatic_coverage": ratio(automatic, len(df)),
        "correct_automatic_coverage": ratio(tp + tn, len(df)),
        "false_acceptance_rate": ratio(fp, int(neg.sum())),
        "false_rejection_rate": ratio(fn, int(pos.sum())),
        "approval_precision": ratio(tp, tp + fp),
        "rejection_precision": ratio(tn, tn + fn),
        "selective_error_rate": ratio(errors, automatic),
    }


def main():
    for path in (CANDIDATES, THRESHOLDS):
        if not path.is_file():
            raise FileNotFoundError(path)

    records = pd.read_csv(CANDIDATES)
    threshold_data = pd.read_csv(THRESHOLDS)
    required = {"split", "relative_path", "filename", "label", "subcategory"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Candidate metadata missing: {sorted(missing)}")
    if not records["label"].isin([FOOTWEAR_LABEL, NON_FOOTWEAR_LABEL]).all():
        raise ValueError("Candidate metadata contains invalid labels.")
    if records["relative_path"].isna().any() or records["relative_path"].duplicated().any():
        raise ValueError("Candidate paths must be present and unique.")

    t = load_thresholds(threshold_data)
    test = records.loc[records["split"] == "test"].copy()
    if test.empty or test["label"].nunique() != 2:
        raise ValueError("Test split must be non-empty and contain both classes.")

    print(f"Test images: {len(test)}")
    print("Loading CLIP model...")
    embedder = CLIPEmbedder()
    validator = SemanticValidator(embedder)
    candidate_root = ROOT / "Image&Data" / "validation" / "candidates"
    results = []

    for i, record in enumerate(test.to_dict("records"), start=1):
        image_path = candidate_root / str(record["relative_path"])
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        embedding = embedder.encode_image(image_path)
        score = validator.score_embedding(embedding)
        results.append({
            "filename": record["filename"],
            "relative_path": record["relative_path"],
            "label": record["label"],
            "subcategory": record["subcategory"],
            "footwear_score": score.footwear_score,
            "non_footwear_score": score.non_footwear_score,
            "margin": score.margin,
            "best_footwear_group": score.best_footwear_group,
            "best_non_footwear_group": score.best_non_footwear_group,
            "decision": decide(score, t),
        })
        if i % 10 == 0 or i == len(test):
            print(f"Processed {i}/{len(test)}")

    result_df = pd.DataFrame(results)
    summary = metrics(result_df, "overall")
    categories = [
        metrics(group.copy(), str(category))
        for category, group in result_df.groupby("subcategory", dropna=False)
    ]

    result_df.to_csv(OUTPUT, index=False)
    pd.DataFrame([summary]).to_csv(SUMMARY_OUTPUT, index=False)
    pd.DataFrame(categories).to_csv(CATEGORY_OUTPUT, index=False)

    print("\nHELD-OUT TEST RESULTS")
    print("---------------------")
    for key, value in summary.items():
        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.4%}" if np.isfinite(value) else f"{key}: N/A")
        else:
            print(f"{key}: {value}")
    print("\nPer-category metrics:")
    print(pd.DataFrame(categories).to_string(index=False))
    print(f"\nDetailed results: {OUTPUT}")
    print(f"Summary: {SUMMARY_OUTPUT}")
    print(f"Category metrics: {CATEGORY_OUTPUT}")
    print("Do not use these test results to tune thresholds.")


if __name__ == "__main__":
    main()
