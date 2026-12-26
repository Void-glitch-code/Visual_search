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
INPUT = META / "calibration_scores.csv"
OUTPUT = META / "threshold_candidates.csv"
SWEEP_OUTPUT = META / "threshold_sweep.csv"

REQUIRED = {"label", "footwear_score", "margin"}


def load_calibration() -> pd.DataFrame:
    if not INPUT.is_file():
        raise FileNotFoundError(INPUT)
    df = pd.read_csv(INPUT)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty or df[list(REQUIRED)].isna().any().any():
        raise ValueError("Calibration data is empty or has missing required values.")
    valid = {FOOTWEAR_LABEL, NON_FOOTWEAR_LABEL}
    labels = set(df["label"].astype(str).unique())
    if labels - valid:
        raise ValueError(f"Invalid labels: {sorted(labels - valid)}")
    for col in ("footwear_score", "margin"):
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not np.isfinite(df[col].to_numpy(float)).all():
            raise ValueError(f"{col} contains NaN or infinity.")
    if not df["footwear_score"].between(-1.0001, 1.0001).all():
        raise ValueError("footwear_score outside cosine range.")
    if not df["margin"].between(-2.0001, 2.0001).all():
        raise ValueError("margin outside cosine-difference range.")
    if df["label"].nunique() != 2:
        raise ValueError("Both classes must be represented.")
    return df


def evaluate(y, f, m, approve_t, reject_t, margin_t):
    if margin_t <= 0:
        raise ValueError("Margin threshold must be strictly positive.")
    approved = (f >= approve_t) & (m >= margin_t)
    rejected = (f <= reject_t) & (m <= -margin_t)
    if np.any(approved & rejected):
        raise AssertionError("Approval and rejection regions overlap.")

    fa = int((approved & ~y).sum())
    ta = int((approved & y).sum())
    fr = int((rejected & y).sum())
    tr = int((rejected & ~y).sum())
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    auto = int(approved.sum() + rejected.sum())
    correct = ta + tr
    return {
        "approve_threshold": float(approve_t),
        "reject_threshold": float(reject_t),
        "margin_threshold": float(margin_t),
        "true_approvals": ta,
        "false_accepts": fa,
        "true_rejections": tr,
        "false_rejects": fr,
        "manual_review": len(y) - auto,
        "automatic_decisions": auto,
        "correct_automatic_decisions": correct,
        "automatic_coverage": auto / len(y),
        "correct_automatic_coverage": correct / len(y),
        "false_acceptance_rate": fa / n_neg,
        "false_rejection_rate": fr / n_pos,
        "approval_precision": ta / int(approved.sum()) if approved.any() else np.nan,
        "rejection_precision": tr / int(rejected.sum()) if rejected.any() else np.nan,
        "selective_error_rate": (fa + fr) / auto if auto else np.nan,
        "feasible": fa <= MAX_FALSE_ACCEPTS and fr <= MAX_FALSE_REJECTS,
    }


def main():
    df = load_calibration()
    y = df["label"].to_numpy() == FOOTWEAR_LABEL
    f = df["footwear_score"].to_numpy(float)
    m = df["margin"].to_numpy(float)

    # Thresholds at observed score boundaries; nextafter sentinels represent
    # a no-approval/no-rejection option. Positive margin prevents overlap.
    approve_candidates = sorted(set(f.tolist()))
    approve_candidates.append(float(np.nextafter(np.max(f), np.inf)))
    reject_candidates = [float(np.nextafter(np.min(f), -np.inf))]
    reject_candidates += sorted(set(f.tolist()))
    margin_candidates = sorted(set(float(abs(x)) for x in m if abs(x) > 0))
    if not margin_candidates:
        raise ValueError("No positive margin candidates found.")

    rows = []
    for mt in margin_candidates:
        for at in approve_candidates:
            for rt in reject_candidates:
                rows.append(evaluate(y, f, m, at, rt, mt))

    sweep = pd.DataFrame(rows)
    feasible = sweep[sweep["feasible"]].copy()
    if feasible.empty:
        raise RuntimeError("No threshold combination satisfies error constraints.")

    # Maximise correct automatic decisions. Tie-break conservatively.
    feasible = feasible.sort_values(
        ["correct_automatic_decisions", "false_accepts", "false_rejects",
         "margin_threshold", "automatic_decisions"],
        ascending=[False, True, True, False, False],
        kind="stable",
    )
    best = feasible.iloc[0]
    META.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(SWEEP_OUTPUT, index=False)
    pd.DataFrame([best]).to_csv(OUTPUT, index=False)

    print("\nCALIBRATION RECOMMENDATION")
    print("-------------------------")
    for key, value in best.items():
        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.6f}" if np.isfinite(value) else f"{key}: N/A")
        else:
            print(f"{key}: {value}")
    print(f"Feasible candidates: {len(feasible)} / {len(sweep)}")
    print(f"Recommendation: {OUTPUT}")
    print(f"Full sweep: {SWEEP_OUTPUT}")
    print("Calibration only; production automation remains disabled.")


if __name__ == "__main__":
    main()
