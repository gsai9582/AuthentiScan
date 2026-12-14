# AuthentiScan

AuthentiScan checks a video for signs of face manipulation. YuNet locates faces in 20 evenly spaced frames. The MobileNetV2 + LSTM classifier produces one prediction for the clip. The dashboard shows the verdict, model confidence, browser-scoped history and reports.

The service uses the highest-scoring detected face at each sampled position and fills missing positions from the nearest successful detection. A video with no usable face receives an explanation and creates no history entry.

## Quick start

Use Python 3.11 or 3.12 and Node.js 22.12+ (or Node 24 LTS).

On Windows, use a short checkout path such as `C:\src\AuthentiScan`. TensorFlow includes deeply nested headers, and its installation can exceed the Windows path limit. From the repository root:

```powershell
py -3.11 -m venv ml-service/.venv
ml-service/.venv/Scripts/python.exe -m pip install -r ml-service/requirements.txt
ml-service/.venv/Scripts/python.exe ml-service/setup_detector.py
npm --prefix frontend ci
./run_all.ps1
```

On macOS or Linux, run the backend and frontend in separate terminals from the repo root:

```bash
python3 -m venv ml-service/.venv
ml-service/.venv/bin/python -m pip install -r ml-service/requirements.txt
ml-service/.venv/bin/python ml-service/setup_detector.py
ml-service/.venv/bin/python -m uvicorn --app-dir ml-service main:app --host 127.0.0.1 --port 8000
```

```bash
npm --prefix frontend ci
npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open http://127.0.0.1:5173. API docs: http://127.0.0.1:8000/docs. The first analysis loads the model. Setup installs a checksum-verified copy of OpenCV's face detector. The service runs inference locally.

## One API, one history writer

`frontend` calls `ml-service` directly. The API performs inference and writes exactly one history row per successful request. The `api-gateway`, `history-service`, and `ml-inference-service` directories are legacy prototypes retained for reference; do not run or expose them alongside the supported API.

- Set `VITE_API_BASE` to the URL of the API when building a hosted frontend. See [frontend/.env.example](frontend/.env.example).
- Set `CORS_ORIGINS` on the backend to the exact frontend origin(s), comma-separated. Use HTTPS for publicly hosted frontends and APIs.
- SQLite is the local default. For hosting, set `DATABASE_URL` to a persistent database. A configured database failure stops startup rather than writing to another database. The existing `ml-service/Dockerfile` runs this API on port 7860 by default.
- Start one API instance for the first migration of an existing database. Startup adds the history owner column without deleting old rows. Old rows have no owner and are deliberately not exposed via the upgraded API. Back up the database before deployment.
- Set a request-body limit (slightly above 50 MB to allow multipart overhead) and rate limits at the hosting proxy before opening uploads to the public.

## Data and API

The browser creates a random history key and stores it locally. The API stores only its hash, and returns or deletes only predictions for that key. History isn’t an account: it doesn’t sync to other devices, and clearing browser data loses access. Temporary video files are removed after analysis. Successful records retain filename, score, label, and timestamp. Do not upload sensitive footage to a shared demo. Add accounts, expiry, and a retention policy if using this beyond a demo.

- `GET /health`: check the API. `model_loaded` is false before the first inference.
- `POST /predict/video`: supported video formats up to 50 MB; may return `INCONCLUSIVE` and a reason.
- `POST /predict/npy`: a numeric NumPy array of shape `(20, 224, 224, 3)` containing RGB pixels from 0 to 255.
- `GET /predictions`: up to 500 records for the browser key.
- `GET /predictions/{id}`, `DELETE /predictions/{id}`: read or delete one owned record.

Prediction and history calls require the browser's bearer key. The frontend supplies it automatically.

## Model notes

The [Kaggle training audit](docs/training-audit.md) links **90.53% validation accuracy** to an estimated **24.5% false-positive rate on genuine validation sequences**. This checkout contains trained weights but not the original evaluation split or training notebook, so treat that number as a historical validation result, not an accuracy claim for new videos. Before publishing a benchmark, document the split (keep sources or identities out of both train and test), threshold, confusion matrix, ROC-AUC, and results on a separate dataset. The UI's confidence is a model score, not a calibrated probability.

YuNet comes from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) and is distributed under its [MIT license](ml-service/model/YuNet-LICENSE.txt). SHA-256 for the pinned detector: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.

## Checks

```bash
python -m pip install pytest httpx
python -m pytest ml-service/tests
npm --prefix frontend run lint
npm --prefix frontend run build
```

The API tests use an isolated temporary database. The regression tests stub inference where they check API behavior; they do not establish model accuracy.

## Video classification

The classifier returns FAKE for a sigmoid score above 0.5 and REAL otherwise. Confidence is 100 times the larger of the score and its complement. It is an uncalibrated model score. The NumPy endpoint uses the same rule.

The historical evaluation and fine-tuning reports describe earlier experiments. Measure generalization on held-out original recordings and their manipulated counterparts before making accuracy claims.

Use a CSV with columns `path,label`, with relative paths and labels REAL or FAKE:

```bash
python scripts/evaluate_videos.py path/to/manifest.csv --output results.csv
```

The evaluator runs the same video pipeline locally and reports false fake flags, deepfake detection rate, coverage, and per-window scores. Inspect all metrics together: a system that abstains on every clip has zero false flags but detects no deepfakes.

## Offline fine-tuning experiment

The optional `scripts/fine_tune_video.py` fine-tunes the temporal classifier while freezing
MobileNetV2. It uses the app's video preprocessing, explicitly maps REAL to 0 and FAKE to 1,
rejects source groups or annotated donor IDs shared across splits, selects an epoch on a
calibration split, and reports the original and fine-tuned checkpoints on the untouched test
split. It does not replace service weights or contact a deployment.

Provide a CSV with `path,label,group,split` and an optional `donor` column. Paths are relative
to the CSV; splits are `train`, `calibration`, and `test`. Use the same group for the original
recording and every manipulated, cropped, or compressed derivative. Repeated identities in
different source recordings also need to be grouped for stricter identity-held-out testing.

```bash
python scripts/fine_tune_video.py path/to/grouped_manifest.csv --output-dir ./local-pilot
```

Treat the candidate checkpoint as experimental unless it improves performance on a sufficiently
large and diverse untouched test set. Scores are not calibrated percentages. Review false-fake
flags and detection rate together with how many clips cleared the quality checks.
