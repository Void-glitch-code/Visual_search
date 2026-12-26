
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

INPUT = (
    ROOT / "Image&Data" / "validation" / "metadata"
    / "calibration_scores.csv"
)

OUTPUT = (
    ROOT / "Image&Data" / "validation" / "metadata"
    / "threshold_candidates.csv"
)

MAX_FALSE_ACCEPTS = 1
MAX_FALSE_REJECTS = 3


def main():
    df = pd.read_csv(INPUT)

    required = {
        "label",
        "footwear_score",
        "margin",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.empty or df[list(required)].isna().any().any():
        raise ValueError("Empty data or missing required values.")

    y = (df["label"] == "footwear").to_numpy()
    footwear_score = df["footwear_score"].to_numpy(dtype=float)
    margin = df["margin"].to_numpy(dtype=float)

    positive_count = int(y.sum())
    negative_count = int((~y).sum())

    if positive_count == 0 or negative_count == 0:
        raise ValueError("Both classes must be represented.")

    approve_candidates = np.unique(footwear_score)
    reject_candidates = np.unique(footwear_score)
    margin_candidates = np.unique(np.abs(margin))

    best = None

    for margin_threshold in margin_candidates:

        # Approval: high footwear score and positive margin.
        approve_options = []

        for threshold in approve_candidates:
            approved = (
                (footwear_score >= threshold)
                & (margin >= margin_threshold)
            )

            false_accepts = int((approved & ~y).sum())
            true_accepts = int((approved & y).sum())

            if false_accepts <= MAX_FALSE_ACCEPTS:
                approve_options.append(
                    (true_accepts, -false_accepts, threshold)
                )

        if not approve_options:
            continue

        best_approve = max(approve_options)

        # Rejection: low footwear score and negative margin.
        reject_options = []

        for threshold in reject_candidates:
            rejected = (
                (footwear_score <= threshold)
                & (margin <= -margin_threshold)
            )

            false_rejects = int((rejected & y).sum())
            true_rejects = int((rejected & ~y).sum())

            if false_rejects <= MAX_FALSE_REJECTS:
                reject_options.append(
                    (true_rejects, -false_rejects, threshold)
                )

        if not reject_options:
            continue

        best_reject = max(reject_options)

        approved_count = best_approve[0] + (-best_approve[1])
        rejected_count = best_reject[0] + (-best_reject[1])

        candidate = {
            "approve_threshold": best_approve[2],
            "reject_threshold": best_reject[2],
            "margin_threshold": margin_threshold,
            "true_approvals": best_approve[0],
            "false_accepts": -best_approve[1],
            "true_rejections": best_reject[0],
            "false_rejects": -best_reject[1],
            "manual_review": (
                len(df) - approved_count - rejected_count
            ),
            "automatic_decisions": approved_count + rejected_count,
        }

        if (
            best is None
            or candidate["automatic_decisions"]
            > best["automatic_decisions"]
        ):
            best = candidate

    if best is None:
        raise RuntimeError(
            "No threshold combination satisfies the error limits."
        )

    result = pd.DataFrame([best])
    result.to_csv(OUTPUT, index=False)

    print("\nCalibration threshold recommendation")
    print("------------------------------------")

    for key, value in best.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\nError rates:")
    print(
        "False acceptance rate: "
        f"{best['false_accepts'] / negative_count:.2%}"
    )
    print(
        "False rejection rate: "
        f"{best['false_rejects'] / positive_count:.2%}"
    )

    print(f"\nSaved to: {OUTPUT}")
    print("\nThese are calibration recommendations only.")
    print("Production configuration remains unchanged.")


if __name__ == "__main__":
    main()
