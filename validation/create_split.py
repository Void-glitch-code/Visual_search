
import csv
import random
from collections import defaultdict
from pathlib import Path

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
    / "candidates.csv"
)

CALIBRATION_RATIO = 0.70
RANDOM_SEED = 42


def main():
    with METADATA_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("No candidate records found.")

    groups = defaultdict(list)

    for row in rows:
        key = (row["label"], row["subcategory"])
        groups[key].append(row)

    rng = random.Random(RANDOM_SEED)

    for group_rows in groups.values():
        rng.shuffle(group_rows)

        calibration_count = int(
            len(group_rows) * CALIBRATION_RATIO
        )

        for index, row in enumerate(group_rows):
            row["split"] = (
                "calibration"
                if index < calibration_count
                else "test"
            )

    with OUTPUT_PATH.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

    calibration = sum(
        row["split"] == "calibration" for row in rows
    )
    test = sum(row["split"] == "test" for row in rows)

    print(f"Total records: {len(rows)}")
    print(f"Calibration: {calibration}")
    print(f"Test: {test}")
    print("Split generation complete.")


if __name__ == "__main__":
    main()
