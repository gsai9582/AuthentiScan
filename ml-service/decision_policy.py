"""Conservative, provisional policy for a binary model's *uncalibrated* scores."""
import math
from statistics import median

DEFAULT_REAL_MAX = 0.20
DEFAULT_FAKE_MIN = 0.95


def validate_thresholds(real_max, fake_min):
    if not 0 <= real_max < 0.5 < fake_min <= 1:
        raise ValueError("Require 0 <= REAL_MAX_SCORE < 0.5 < FAKE_MIN_SCORE <= 1.")


def decide(scores, *, real_max=DEFAULT_REAL_MAX, fake_min=DEFAULT_FAKE_MIN):
    validate_thresholds(real_max, fake_min)
    scores = list(scores)
    if not scores or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError("Expected at least one finite model score from zero to one.")
    middle = float(median(scores))
    if max(scores) <= real_max:
        verdict = "REAL"
    elif min(scores) >= fake_min:
        verdict = "FAKE"
    else:
        return {
            "prediction": "INCONCLUSIVE",
            "reason": "The video segments do not consistently support a clear verdict.",
            "model_score": middle,
            "segments_checked": len(scores),
        }
    return {
        "prediction": verdict,
        "fake_probability": middle,
        "confidence": middle if verdict == "FAKE" else 1 - middle,
    }
