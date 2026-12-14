# Kaggle training audit

The [version 1 notebook](https://www.kaggle.com/code/yaragutipriyanka/notebookbbb958d706?scriptVersionId=343529495) loads precomputed sequences from the [unified dataset](https://www.kaggle.com/datasets/yaragutipriyanka/unified-train-validation-dataset). Its exported final weights and the repository's ml-service checkpoint both have SHA-256 `d57a1ac5137aa57455ef771c764cdd6f98b66782c37b074fa7f8a0bee75f7f2b`.

## What the training log establishes

The highest validation AUC row in `checkpoints/phase2_history.csv` reports accuracy 0.9053030, AUC 0.9443771, precision 0.9566705 and recall 0.9311876. FAKE is the positive class. Assuming the notebook's expected 1,056 validation sequences and its default binary cutoff of 0.5, the following integer counts reproduce all three threshold metrics within 0.000001.

| Actual class | Predicted REAL | Predicted FAKE | Total |
| --- | ---: | ---: | ---: |
| REAL | 117 | 38 | 155 |
| FAKE | 62 | 839 | 901 |

The inferred false-positive rate is 38/155 (24.5%) and fake recall is 839/901 (93.1%). Fake sequences account for 85.3% of the expected split. Aggregate accuracy therefore gives limited information about errors on genuine examples. These counts are reconstructed from aggregate metrics. Independent verification requires the validation files. The figures describe historical sequence classification and cannot estimate phone-video performance or the multi-segment policy.

## Training and inference comparison

- Notebook cells 7 and 15 (zero-based) label real sequences 0 and fake sequences 1. Validation casts arrays to float32 and applies MobileNetV2 preprocessing. The service's division by 127.5 followed by subtraction of 1 produces the same values.
- The architecture matches the service. Each 20-frame sequence passes through a time-distributed MobileNetV2 with global average pooling, a 128-unit LSTM, dropout, a 64-unit ReLU layer, dropout and one sigmoid. Training starts with a frozen backbone, then fine-tunes from backbone layer 100. Cell 23 copies the best phase-two weights to the final filename.
- On the RTFS pilot test pair with group `PFeWCtEwLNA`, each of six app-generated sequences was saved in NumPy format and reloaded through the notebook's validation calculation. Tensors and raw scores agreed exactly on this CPU. The genuine clip scored 0.22092, 0.22711 and 0.23413. The manipulation scored 0.25390, 0.17381 and 0.16542. Both were inconclusive. The manipulation's lower median score illustrates a ranking error on this one pair.
- The app crops YuNet boxes, converts BGR to RGB and resamples up to three chronological segments. The notebook starts after sequence creation. Kaggle denied dataset access during this audit. The source crop margins, alignment, channel order, sampling, group overlap and license remain unverified. Compare a source video with its original array before changing those steps.

## Reproduction

From the repository root, run `python -m pytest ml-service/tests` with TensorFlow installed. To repeat the video check, use the two paths for group `PFeWCtEwLNA` from [the manifest](rtfs-pilot-manifest.csv) in a CSV beside the downloaded pilot data with columns `path,label`. Run `python scripts/evaluate_videos.py pair.csv --output scores.csv`. The evaluator reports median-score AUC on scored clips, quality exclusions, class-specific abstention and coverage. Keep this diagnostic pair outside future threshold selection.
