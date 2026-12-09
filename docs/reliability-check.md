# Reliability smoke check: December 9, 2026

Tested four labeled videos from [Deepfake-Eval-2024's video codebook](https://arxiv.org/html/2503.02857v3#A2.SS2) locally. The repository does not establish which camera recorded each clip, or that these clips do not overlap with training. Confirmed real footage may include conventional edits or overlays; the labels below refer to AI manipulation. These examples are for diagnosis, not an accuracy benchmark.

| Public sample | Codebook label | Original repository result | Reliability branch result |
| --- | --- | --- | --- |
| Example 5 | FAKE | FAKE (raw fake score 0.86708) | INCONCLUSIVE (three scores: 0.75662, 0.87452, 0.86000) |
| Example 7 | REAL | FAKE (0.88790) | INCONCLUSIVE (multiple faces detected) |
| Example 9 | REAL | REAL (0.46138) | INCONCLUSIVE (three scores: 0.76103, 0.79796, 0.81130) |
| Example 10 | REAL | FAKE (0.71928) | INCONCLUSIVE (multiple faces detected) |

The original model's score for a real clip was higher than its score for this fake clip. Raising only a single threshold cannot separate those two observations. The candidate policy removes the two false accusations in this tiny sample **by abstaining on all four clips**: its definitive coverage and deepfake recall are both zero here. This is not evidence of better accuracy and is not a recommendation to deploy these provisional thresholds. No weights were retrained, and no production changes were made.

Next: recover the training label map and preprocessing code; verify decoded-video RGB crops against the original training inputs; build a source-disjoint set of consented raw phone recordings and known facial manipulations; report real false positives, fake recall, and abstentions on a held-out test split. The included evaluator keeps clips local and does not write prediction history.
