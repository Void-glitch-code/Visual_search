from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from validation.config import (
    FOOTWEAR_LABEL,
    NON_FOOTWEAR_LABEL,
    MAX_FALSE_ACCEPTS,
    MAX_FALSE_REJECTS,
)

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "Image&Data" / "validation" / "metadata"

INPUT = META / "aggregation_calibration_scores.csv"
RECOMMENDATIONS = META / "aggregation_threshold_recommendations.csv"
COMPARISON = META / "aggregation_comparison.csv"
SWEEP = META / "aggregation_margin_sweep.csv"

METHODS = ("max", "mean", "top3")


def load_scores() -> pd.DataFrame:
    if not INPUT.is_file():
        raise FileNotFoundError(f"Missing experiment scores: {INPUT}")

    df = pd.read_csv(INPUT)
    required = {"label", "relative_path"}
    for method in METHODS:
        required.update({
            f"{method}_footwear_score",
            f"{method}_non_footwear_score",
            f"{method}_margin",
        })

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Aggregation score file is empty.")
    if df["relative_path"].isna().any() or df["relative_path"].duplicated().any():
        raise ValueError("Relative paths must be present and unique.")
    if not df["label"].isin([FOOTWEAR_LABEL, NON_FOOTWEAR_LABEL]).all():
        raise ValueError("Unexpected label found.")

    for method in METHODS:
        cols = [
            f"{method}_footwear_score",
            f"{method}_non_footwear_score",
            f"{method}_margin",
        ]
        for col in cols:
            df[col] = pd.to_numeric(df[col], errors="raise")
            if not np.isfinite(df[col].to_numpy(float)).all():
                raise ValueError(f"{col} contains NaN or infinity.")

        if not df[f"{method}_footwear_score"].between(-1.0001, 1.0001).all():
            raise ValueError(f"{method} footwear scores outside cosine range.")
        if not df[f"{method}_non_footwear_score"].between(-1.0001, 1.0001).all():
            raise ValueError(f"{method} non-footwear scores outside cosine range.")
        calculated = (
            df[f"{method}_footwear_score"]
            - df[f"{method}_non_footwear_score"]
        )
        if not np.allclose(calculated, df[f"{method}_margin"], atol=1e-5):
            raise ValueError(f"{method} margin does not match score difference.")

    if df["label"].nunique() != 2:
        raise ValueError("Both classes must be represented.")
    return df


def best_approval(
    y: np.ndarray,
    footwear_score: np.ndarray,
    margin: np.ndarray,
    margin_threshold: float,
) -> dict:
    candidates = sorted(set(float(v) for v in footwear_score))
    candidates.append(float(np.nextafter(np.max(footwear_score), np.inf)))

    options = []
    for threshold in candidates:
        approved = (footwear_score >= threshold) & (margin >= margin_threshold)
        fa = int((approved & ~y).sum())
        ta = int((approved & y).sum())
        if fa <= MAX_FALSE_ACCEPTS:
            # Maximise correct approvals; then minimise false accepts;
            # then prefer the higher (more conservative) score threshold.
            options.append((ta, -fa, threshold, int(approved.sum())))

    if not options:
        raise RuntimeError("No feasible approval threshold.")
    ta, neg_fa, threshold, count = max(options)
    return {
        "approve_threshold": threshold,
        "true_approvals": ta,
        "false_accepts": -neg_fa,
        "approved_count": count,
    }


def best_rejection(
    y: np.ndarray,
    footwear_score: np.ndarray,
    margin: np.ndarray,
    margin_threshold: float,
) -> dict:
    candidates = [float(np.nextafter(np.min(footwear_score), -np.inf))]
    candidates += sorted(set(float(v) for v in footwear_score))

    options = []
    for threshold in candidates:
        rejected = (footwear_score <= threshold) & (margin <= -margin_threshold)
        fr = int((rejected & y).sum())
        tr = int((rejected & ~y).sum())
        if fr <= MAX_FALSE_REJECTS:
            # Maximise correct rejections; then minimise false rejects;
            # then prefer the lower (more conservative) score threshold.
            options.append((tr, -fr, -threshold, threshold, int(rejected.sum())))

    if not options:
        raise RuntimeError("No feasible rejection threshold.")
    tr, neg_fr, _, threshold, count = max(options)
    return {
        "reject_threshold": threshold,
        "true_rejections": tr,
        "false_rejects": -neg_fr,
        "rejected_count": count,
    }


def calibrate_method(df: pd.DataFrame, method: str):
    y = df["label"].to_numpy() == FOOTWEAR_LABEL
    f = df[f"{method}_footwear_score"].to_numpy(float)
    m = df[f"{method}_margin"].to_numpy(float)

    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    margin_candidates = sorted(set(float(abs(v)) for v in m if abs(v) > 0))
    if not margin_candidates:
        raise ValueError(f"No positive margin candidates for {method}.")

    rows = []
    for mt in margin_candidates:
        approval = best_approval(y, f, m, mt)
        rejection = best_rejection(y, f, m, mt)

        approved = (f >= approval["approve_threshold"]) & (m >= mt)
        rejected = (f <= rejection["reject_threshold"]) & (m <= -mt)
        if np.any(approved & rejected):
            raise AssertionError(f"Decision regions overlap for {method}.")

        fa = int((approved & ~y).sum())
        ta = int((approved & y).sum())
        fr = int((rejected & y).sum())
        tr = int((rejected & ~y).sum())
        automatic = int(approved.sum() + rejected.sum())
        correct = ta + tr

        rows.append({
            "method": method,
            "approve_threshold": approval["approve_threshold"],
            "reject_threshold": rejection["reject_threshold"],
            "margin_threshold": mt,
            "true_approvals": ta,
            "false_accepts": fa,
            "true_rejections": tr,
            "false_rejects": fr,
            "manual_review": len(df) - automatic,
            "automatic_decisions": automatic,
            "correct_automatic_decisions": correct,
            "automatic_coverage": automatic / len(df),
            "correct_automatic_coverage": correct / len(df),
            "false_acceptance_rate": fa / n_neg,
            "false_rejection_rate": fr / n_pos,
            "approval_precision": ta / int(approved.sum()) if approved.any() else np.nan,
            "rejection_precision": tr / int(rejected.sum()) if rejected.any() else np.nan,
            "selective_error_rate": (fa + fr) / automatic if automatic else np.nan,
            "feasible": fa <= MAX_FALSE_ACCEPTS and fr <= MAX_FALSE_REJECTS,
        })

    sweep = pd.DataFrame(rows)
    feasible = sweep[sweep["feasible"]].copy()
    if feasible.empty:
        raise RuntimeError(f"No feasible threshold combination for {method}.")

    # Primary objective: correct automatic decisions.
    # Tie-breakers: fewer false accepts/rejects, larger margin, then coverage.
    feasible = feasible.sort_values(
        [
            "correct_automatic_decisions",
            "false_accepts",
            "false_rejects",
            "margin_threshold",
            "automatic_decisions",
        ],
        ascending=[False, True, True, False, False],
        kind="stable",
    )
    return feasible.iloc[0].to_dict(), sweep


def main() -> None:
    df = load_scores()
    recommendations = []
    all_sweeps = []

    print(f"Calibration records: {len(df)}")
    print(
        f"Class counts: footwear={(df['label'] == FOOTWEAR_LABEL).sum()}, "
        f"non_footwear={(df['label'] == NON_FOOTWEAR_LABEL).sum()}"
    )

    for method in METHODS:
        best, sweep = calibrate_method(df, method)
        recommendations.append(best)
        all_sweeps.append(sweep)
        print(
            f"{method}: correct_auto={int(best['correct_automatic_decisions'])}, "
            f"coverage={best['automatic_coverage']:.2%}, "
            f"FA={int(best['false_accepts'])}, FR={int(best['false_rejects'])}, "
            f"review={int(best['manual_review'])}"
        )

    recommendation_df = pd.DataFrame(recommendations)
    sweep_df = pd.concat(all_sweeps, ignore_index=True)

    # This comparison is calibration-only. It does not select a production model.
    recommendation_df.to_csv(RECOMMENDATIONS, index=False)
    recommendation_df.to_csv(COMPARISON, index=False)
    sweep_df.to_csv(SWEEP, index=False)

    print("\\nAGGREGATION COMPARISON — CALIBRATION ONLY")
    print("----------------------------------------")
    columns = [
        "method",
        "correct_automatic_decisions",
        "automatic_decisions",
        "manual_review",
        "false_accepts",
        "false_rejects",
        "automatic_coverage",
        "correct_automatic_coverage",
        "approval_precision",
        "rejection_precision",
        "selective_error_rate",
    ]
    print(recommendation_df[columns].to_string(index=False))
    print(f"\\nRecommendations: {RECOMMENDATIONS}")
    print(f"Comparison: {COMPARISON}")
    print(f"Margin sweep: {SWEEP}")
    print(
        "\\nDo not choose a production aggregation method from calibration results "
        "alone. A fresh independent evaluation is required."
    )


if __name__ == "__main__":
    main()
