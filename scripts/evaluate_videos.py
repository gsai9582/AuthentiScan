"""Evaluate labeled clips without uploading them or updating prediction history."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys


def pct(numerator, denominator):
    return round(100 * numerator / denominator, 1) if denominator else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV with path,label; paths relative to the CSV")
    parser.add_argument("--output", type=Path, required=True, help="Per-clip CSV output")
    args = parser.parse_args()
    if args.output.resolve() == args.manifest.resolve():
        parser.error("Output cannot overwrite the input manifest.")
    with args.manifest.open(newline="", encoding="utf-8-sig") as stream:
        source = list(csv.DictReader(stream))
    if not source or not {"path", "label"} <= source[0].keys():
        parser.error("Expected a non-empty CSV with path,label columns.")
    samples = []
    seen = set()
    for row in source:
        label = (row["label"] or "").strip().upper()
        if label not in {"REAL", "FAKE"}:
            parser.error("Each label must be REAL or FAKE.")
        path = (args.manifest.parent / (row["path"] or "")).resolve()
        if not path.is_file() or path in seen:
            parser.error("Every row must reference a different existing video file.")
        seen.add(path)
        samples.append((path, label))
    if {label for _, label in samples} != {"REAL", "FAKE"}:
        parser.error("Include at least one labeled REAL and one FAKE video.")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml-service"))
    os.environ["DATABASE_URL"] = "sqlite://"
    from main import FAKE_MIN_SCORE, REAL_MAX_SCORE, analyze_video_file

    from fine_tune_video import metrics

    results = []
    scored_rows = []
    for path, label in samples:
        try:
            verdict, scores = analyze_video_file(str(path))
        except ValueError as exc:
            verdict, scores = {"prediction": "INCONCLUSIVE", "reason": str(exc)}, []
        scored_rows.append({"label": label, "scores": scores})
        results.append({
            "path": os.path.relpath(path, args.manifest.parent.resolve()),
            "label": label,
            "prediction": verdict["prediction"],
            "window_scores": ";".join(f"{s:.5f}" for s in scores),
            "reason": verdict.get("reason", ""),
        })
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    counts = {
        actual: {pred: sum(r["label"] == actual and r["prediction"] == pred for r in results)
                 for pred in ("REAL", "FAKE", "INCONCLUSIVE")}
        for actual in ("REAL", "FAKE")
    }
    ranking = metrics(scored_rows)
    real, fake = counts["REAL"], counts["FAKE"]
    decisive = sum(r["prediction"] != "INCONCLUSIVE" for r in results)
    print(json.dumps({
        "sample_count": len(results),
        "thresholds": {"real_max": REAL_MAX_SCORE, "fake_min": FAKE_MIN_SCORE},
        "counts": counts,
        "scored_clips": ranking["scored"],
        "quality_abstentions": ranking["quality_abstentions"],
        "roc_auc_on_scored_clips": ranking["roc_auc_on_scored_clips"],
        "inconclusive_pct_by_class": {
            label: pct(row["INCONCLUSIVE"], sum(row.values()))
            for label, row in counts.items()
        },
        "real_incorrectly_flagged_pct": pct(real["FAKE"], sum(real.values())),
        "fake_detected_pct": pct(fake["FAKE"], sum(fake.values())),
        "decisive_coverage_pct": pct(decisive, len(results)),
        "accuracy_among_decisions_pct": pct(real["REAL"] + fake["FAKE"], decisive),
        "per_clip_csv": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
