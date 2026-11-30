"""Parse and validate the raw multi-section Titanic dataset."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATASET_PATH = DATA_DIR / "raw_dataset.csv"
PASSENGERS_CSV_PATH = DATA_DIR / "titanic_passengers.csv"
SUMMARY_CSV_PATH = DATA_DIR / "age_group_summary.csv"

PASSENGER_HEADERS = [
    "PassengerId",
    "Survived",
    "Pclass",
    "Name",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Ticket",
    "Fare",
    "Cabin",
    "Embarked",
]
SUMMARY_HEADERS = ["Age Group", "Female", "Male", "Total"]


def assign_age_group(age_str: str) -> str:
    """Map a passenger age string to its corresponding dataset age bucket."""
    cleaned = age_str.strip()
    if not cleaned:
        return "Age missing"
    age = float(cleaned)
    lower = int(age // 10) * 10
    return f"{lower}-{lower + 10}"


def parse_raw_dataset(raw_path: Path = RAW_DATASET_PATH) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Read the combined summary + multi-header passenger CSV into structured rows."""
    summary_rows: list[dict[str, str]] = []
    passenger_rows: list[dict[str, str]] = []

    section = "summary"
    with raw_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for line_num, row in enumerate(reader, start=1):
            if not row:
                continue
            if row == SUMMARY_HEADERS:
                section = "summary"
                continue
            if row == PASSENGER_HEADERS:
                section = "passengers"
                continue

            if section == "summary":
                if len(row) != len(SUMMARY_HEADERS):
                    raise ValueError(f"Line {line_num}: expected {len(SUMMARY_HEADERS)} summary columns, got {len(row)}")
                summary_rows.append(dict(zip(SUMMARY_HEADERS, row)))
            else:
                if len(row) != len(PASSENGER_HEADERS):
                    raise ValueError(
                        f"Line {line_num}: expected {len(PASSENGER_HEADERS)} passenger columns, got {len(row)}: {row}"
                    )
                record = dict(zip(PASSENGER_HEADERS, row))
                record["AgeGroup"] = assign_age_group(record["Age"])
                passenger_rows.append(record)

    return summary_rows, passenger_rows


def validate_counts(summary_rows: Iterable[dict[str, str]], passenger_rows: list[dict[str, str]]) -> None:
    """Verify that parsed passengers match every count in the summary table."""
    seen_ids = [int(r["PassengerId"]) for r in passenger_rows]
    if len(seen_ids) != len(set(seen_ids)):
        raise ValueError("Duplicate PassengerId values detected.")

    counts: dict[str, dict[str, int]] = {}
    for row in passenger_rows:
        group = row["AgeGroup"]
        sex = row["Sex"].strip().lower()
        bucket = counts.setdefault(group, {"female": 0, "male": 0, "total": 0})
        if sex not in ("female", "male"):
            raise ValueError(f"Unexpected sex value {sex!r} for PassengerId {row['PassengerId']}")
        bucket[sex] += 1
        bucket["total"] += 1

    for s_row in summary_rows:
        group = s_row["Age Group"]
        expected_f = int(s_row["Female"])
        expected_m = int(s_row["Male"])
        expected_t = int(s_row["Total"])

        if group == "Total":
            actual_f = sum(v["female"] for v in counts.values())
            actual_m = sum(v["male"] for v in counts.values())
            actual_t = len(passenger_rows)
        else:
            bucket = counts.get(group, {"female": 0, "male": 0, "total": 0})
            actual_f, actual_m, actual_t = bucket["female"], bucket["male"], bucket["total"]

        if (actual_f, actual_m, actual_t) != (expected_f, expected_m, expected_t):
            raise ValueError(
                f"Count mismatch for {group!r}: expected (F={expected_f}, M={expected_m}, T={expected_t}), "
                f"got (F={actual_f}, M={actual_m}, T={actual_t})"
            )


def write_outputs(
    summary_rows: list[dict[str, str]],
    passenger_rows: list[dict[str, str]],
    summary_path: Path = SUMMARY_CSV_PATH,
    passengers_path: Path = PASSENGERS_CSV_PATH,
) -> None:
    """Write normalized summary and passenger CSV files."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_HEADERS)
        writer.writeheader()
        writer.writerows(summary_rows)

    sorted_passengers = sorted(passenger_rows, key=lambda r: int(r["PassengerId"]))
    fieldnames = [*PASSENGER_HEADERS, "AgeGroup"]
    with passengers_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted_passengers)


def main() -> None:
    """Parse raw dataset, validate summary totals, and export clean CSVs."""
    summary_rows, passenger_rows = parse_raw_dataset()
    validate_counts(summary_rows, passenger_rows)
    write_outputs(summary_rows, passenger_rows)
    print(f"Validated and exported {len(passenger_rows)} passenger rows -> {PASSENGERS_CSV_PATH}")
    print(f"Exported {len(summary_rows)} summary rows -> {SUMMARY_CSV_PATH}")


if __name__ == "__main__":
    main()
