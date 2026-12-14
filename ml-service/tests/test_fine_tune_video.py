import csv
import importlib.util
from pathlib import Path

import pytest


def evaluation_tools():
    path = Path(__file__).resolve().parents[2] / "scripts/fine_tune_video.py"
    spec = importlib.util.spec_from_file_location("train_video_for_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reject_group_leakage(tmp_path):
    data = tmp_path / "clips.csv"
    (tmp_path / "a.mp4").touch()
    (tmp_path / "b.mp4").touch()
    with data.open("w", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerows([("path", "label", "group", "split"),
                        ("a.mp4", "REAL", "same-source", "train"),
                        ("b.mp4", "FAKE", "same-source", "test")])
    with pytest.raises(ValueError, match="more than one split"):
        evaluation_tools().load_manifest(data)


def test_metrics_count_quality_abstentions_and_video_level_errors():
    rows = [
        {"label": "REAL", "scores": [.25, .4]},
        {"label": "REAL", "scores": [.6]},
        {"label": "REAL", "error": "No usable face"},
        {"label": "FAKE", "scores": [.7, .75]},
    ]
    m = evaluation_tools().metrics(rows)
    assert (m["real_clips"], m["false_fake_flags"], m["detected_fakes"]) == (3, 1, 1)
    assert m["quality_abstentions"] == 1
    assert m["roc_auc_on_scored_clips"] == 1
