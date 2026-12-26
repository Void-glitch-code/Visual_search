
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT
    / "Image&Data"
    / "validation"
    / "metadata"
    / "calibration_scores.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "Image&Data"
    / "validation"
    / "plots"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_PATH)

required_columns = {
    "label",
    "subcategory",
    "margin",
    "footwear_score",
    "non_footwear_score",
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df.empty:
    raise ValueError("Calibration scores file is empty.")

if df["margin"].isna().any():
    raise ValueError("Margin column contains missing values.")

# Binary ground truth: footwear = 1, non-footwear = 0
y_true = (df["label"] == "footwear").astype(int).to_numpy()
scores = df["margin"].to_numpy()

if len(set(y_true)) != 2:
    raise ValueError("Both footwear classes are required.")

# --------------------------------------------------
# 1. Margin distribution
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.hist(
    df.loc[df["label"] == "footwear", "margin"],
    bins=15,
    alpha=0.65,
    label="Footwear",
)

plt.hist(
    df.loc[df["label"] == "non_footwear", "margin"],
    bins=15,
    alpha=0.65,
    label="Non-footwear",
)

plt.axvline(0, linestyle="--", label="Zero margin")

plt.title("CLIP Semantic Margin Distribution")
plt.xlabel("Footwear margin")
plt.ylabel("Number of images")
plt.legend()
plt.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "margin_distribution.png", dpi=200)
plt.close()


# --------------------------------------------------
# 2. ROC curve
# --------------------------------------------------

fpr, tpr, thresholds = roc_curve(y_true, scores)
roc_auc = roc_auc_score(y_true, scores)

plt.figure(figsize=(7, 6))

plt.plot(
    fpr,
    tpr,
    label=f"CLIP margin (AUC = {roc_auc:.3f})",
)

plt.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")

plt.title("ROC Curve — CLIP Semantic Validator")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=200)
plt.close()


# --------------------------------------------------
# 3. Precision–Recall curve
# --------------------------------------------------

precision, recall, pr_thresholds = precision_recall_curve(
    y_true,
    scores,
)

avg_precision = average_precision_score(y_true, scores)

plt.figure(figsize=(7, 6))

plt.plot(
    recall,
    precision,
    label=f"CLIP margin (AP = {avg_precision:.3f})",
)

plt.title("Precision–Recall Curve — CLIP Semantic Validator")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "precision_recall_curve.png", dpi=200)
plt.close()


# --------------------------------------------------
# 4. Category-wise margin boxplot
# --------------------------------------------------

category_order = [
    "product",
    "worn",
    "lifestyle",
    "mixed",
    "people",
    "objects",
    "scenes",
    "food_animals",
]

available_categories = [
    category for category in category_order
    if category in df["subcategory"].unique()
]

box_data = [
    df.loc[df["subcategory"] == category, "margin"].to_numpy()
    for category in available_categories
]

plt.figure(figsize=(11, 6))

plt.boxplot(
    box_data,
    tick_labels=available_categories,
    showmeans=True,
)

plt.axhline(0, linestyle="--", alpha=0.7)

plt.title("CLIP Margin by Image Category")
plt.xlabel("Image category")
plt.ylabel("Footwear margin")
plt.xticks(rotation=25)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "category_margin_boxplot.png", dpi=200)
plt.close()


print("\nCalibration plots generated successfully.")
print(f"ROC AUC: {roc_auc:.4f}")
print(f"Average Precision: {avg_precision:.4f}")
print(f"Output directory: {OUTPUT_DIR}")

for plot in [
    "margin_distribution.png",
    "roc_curve.png",
    "precision_recall_curve.png",
    "category_margin_boxplot.png",
]:
    print(f" - {plot}")
