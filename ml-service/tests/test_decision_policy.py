import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision_policy import decide, validate_thresholds


@pytest.mark.parametrize(("scores", "expected"), [
    ([.05, .11, .2], "REAL"),
    ([.95, .96, .99], "FAKE"),
    ([.2, .5, .97], "INCONCLUSIVE"),
    ([.89, .87, .91], "INCONCLUSIVE"),
])
def test_conservative_window_agreement(scores, expected):
    assert decide(scores)["prediction"] == expected


def test_reject_invalid_scores_and_thresholds():
    with pytest.raises(ValueError):
        decide([float("nan")])
    with pytest.raises(ValueError):
        validate_thresholds(.8, .3)
