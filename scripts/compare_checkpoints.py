"""Compare clip-level score ranking and calibration on an untouched test split."""
import argparse
import json
from pathlib import Path
from statistics import median

from fine_tune_video import metrics


def select_threshold(items):
    real = [median(r["scores"]) for r in items if r["label"] == "REAL" and r["scores"]]
    fake = [median(r["scores"]) for r in items if r["label"] == "FAKE" and r["scores"]]
    if len(real) < 3 or len(fake) < 3:
        raise ValueError("Need at least three scored samples per label in calibration.")
    # The lowest threshold giving zero false flags on this small calibration split.
    # A score must be strictly higher to be flagged.
    return max(real)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.evaluation.read_text())
    output = {}
    for name in ("baseline", "fine_tuned"):
        data = [dict(row, scores=row[name + "_scores"]) for row in rows]
        cal = [row for row in data if row["split"] == "calibration"]
        test = [row for row in data if row["split"] == "test"]
        threshold = select_threshold(cal)
        output[name] = {"calibration_threshold": threshold,
                        "calibration_at_threshold": metrics(cal, threshold),
                        "test_at_half": metrics(test),
                        "test_at_calibrated_threshold": metrics(test, threshold)}
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
