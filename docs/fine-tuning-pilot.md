# RTFS-10K fine-tuning pilot

Source: [RTFS-10K by Kontur AI](https://huggingface.co/datasets/kontur-ai/rtfs-10k), snapshot `83063ae33220e8da968587d4365bd986c7005835`, CC BY-SA 4.0. The manifest retains source attribution for the selected clips. No videos, face embeddings, or source photos are included in the repository.

The pilot initially selected 42 real/face-swap pairs: 26 pairs for training, 8 for calibration and 8 for held-out testing. Related source groups and annotation donor IDs were not shared across splits. We did not verify whether independently recorded clips feature the same identity, or whether original pretrained weights saw any of the source recordings in an earlier dataset. This is a small matched talking-head evaluation, not a phone-video accuracy claim. The original training notebook and label map were not in the public repository.

Reproduce with the repository's Python dependencies:

```bash
python scripts/prepare_rtfs_pilot.py ./rtfs-pilot
python scripts/fine_tune_video.py ./rtfs-pilot/manifest.csv --output-dir ./local-pilot
python scripts/compare_checkpoints.py ./local-pilot/evaluation.json
```

Do not use the final test set to select the epoch or threshold. Compare both the old and candidate checkpoints on raw score AUC, false-fake flags, and successful fake detections, with quality abstentions reported separately. A final model also needs a fresh, consented phone-video set and more manipulation methods.

## Measured results

Completed a six-epoch CPU run and selected epoch five on the calibration split. Both clips in
19 of 26 training pairs passed face-quality checks, giving 38 training clips and 114 windows.
Four calibration clips did not pass quality checks; all 16 test clips did. Measurements use the
median uncalibrated fake score across the same preprocessing windows for both checkpoints.

| Held-out RTFS-10K test | Original checkpoint | Fine-tuned checkpoint |
| --- | ---: | ---: |
| ROC AUC | 0.719 | 0.953 |
| Real clips falsely flagged at 0.5 | 1/8 | 1/8 |
| Fake clips detected at 0.5 | 2/8 | 7/8 |
| Real clips falsely flagged with separate, calibration-only cutoffs | 1/8 | 0/8 |
| Fake clips detected with those calibration-only cutoffs | 2/8 | 5/8 |

The exploratory cutoffs were approximately 0.415 for the baseline and 0.726 for the candidate.
They are **not** production recommendations. Calibration used only six scored real clips and has
substantial uncertainty. The ROC AUC change measures ranking on this small test, not a real-world
accuracy guarantee. The app still uses the original weights and its separately documented
conservative policy; no live site or GitHub ref was changed.

Candidate checkpoint SHA-256:
`5692243b0bab2c4139059ebe8e8bfe8675614ff493718c9edc0e5c3e17e31f84`.
The checkpoint is an optional local experiment, kept outside the source bundle.

### Out-of-domain diagnostic

The saved candidate weights successfully reloaded in the service. On the four previously
used [Deepfake-Eval-2024 codebook clips](https://arxiv.org/html/2503.02857v3#A2.SS2),
the candidate with the branch's conservative decision policy returned INCONCLUSIVE
on the known fake and on two real multiple-face clips. It falsely flagged the remaining
real clip (Example 9; per-window fake scores 0.986, 0.965 and 0.964). These four clips are
a diagnostic, not an independent benchmark, but this is a concrete reason not to promote
the candidate to production. In particular, the candidate has not solved false accusations
on user uploads.
