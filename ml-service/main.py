"""Canonical AuthentiScan API: inference and per-browser prediction history."""
import hashlib
import os
import re
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Header, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from database import PredictionRecord, get_db, init_db
from decision_policy import DEFAULT_FAKE_MIN, DEFAULT_REAL_MAX, decide, validate_thresholds
from video_preprocessing import extract_face_windows

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH") or BASE_DIR / "model/deepfake_detector_final.weights.h5")
if not MODEL_PATH.is_absolute():
    MODEL_PATH = BASE_DIR / MODEL_PATH
INPUT_SHAPE = (20, 224, 224, 3)
REAL_MAX_SCORE = float(os.getenv("REAL_MAX_SCORE") or DEFAULT_REAL_MAX)
FAKE_MIN_SCORE = float(os.getenv("FAKE_MIN_SCORE") or DEFAULT_FAKE_MIN)
validate_thresholds(REAL_MAX_SCORE, FAKE_MIN_SCORE)
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v"}
MAX_VIDEO_BYTES = 50 * 1024 * 1024
MAX_ARRAY_BYTES = 13 * 1024 * 1024
MODEL_LOCK = Lock()
origins = os.getenv("CORS_ORIGINS") or "http://localhost:5173,http://127.0.0.1:5173"
app = FastAPI(title="AuthentiScan AI API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[v.strip() for v in origins.split(",") if v.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)
init_db()


def owner_key(authorization: str | None = Header(default=None)) -> str:
    match = re.fullmatch(r"Bearer ([a-f0-9]{64})", authorization or "")
    if not match:
        raise HTTPException(401, "A browser history key is required.", {"WWW-Authenticate": "Bearer"})
    return hashlib.sha256(bytes.fromhex(match[1])).hexdigest()


@lru_cache(maxsize=1)
def load_model():
    import tensorflow as tf
    from tensorflow.keras import layers, models

    base = tf.keras.applications.MobileNetV2(
        input_shape=INPUT_SHAPE[1:], include_top=False, weights=None, pooling="avg"
    )
    base.trainable = False
    inputs = layers.Input(shape=INPUT_SHAPE)
    x = layers.TimeDistributed(base)(inputs)
    x = layers.LSTM(128)(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    model = models.Model(inputs, layers.Dense(1, activation="sigmoid")(x))
    model.load_weights(str(MODEL_PATH))
    return model


def score_window(frames):
    if frames.shape != INPUT_SHAPE or frames.dtype.kind not in "uif":
        raise ValueError("Expected 20 RGB frames, each 224 × 224 pixels.")
    if not np.isfinite(frames).all() or frames.min() < 0 or frames.max() > 255:
        raise ValueError("Frame pixels must be finite values from 0 to 255.")
    normalized = frames.astype("float32") / 127.5 - 1.0
    with MODEL_LOCK:
        probability = float(load_model()(normalized[None, ...], training=False).numpy()[0, 0])
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise RuntimeError("Model returned an invalid score.")
    return probability


def classify_scores(scores):
    return decide(scores, real_max=REAL_MAX_SCORE, fake_min=FAKE_MIN_SCORE)


def analyze_video_file(path):
    windows = extract_face_windows(path)
    scores = [score_window(window) for window in windows]
    return classify_scores(scores), scores


def validate_upload(file, max_bytes, suffixes):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in suffixes:
        raise HTTPException(415, "Unsupported file format.")
    if file.size is None or file.size == 0:
        raise HTTPException(422, "The uploaded file is empty.")
    if file.size > max_bytes:
        raise HTTPException(413, f"File exceeds the {max_bytes // (1024 * 1024)} MB limit.")
    return suffix


def view(record):
    return {
        "id": record.id, "filename": record.filename, "prediction": record.prediction,
        "confidence": record.confidence, "fake_probability": record.fake_probability,
        "created_at": record.created_at,
    }


def persist(db, owner, filename, result):
    record = PredictionRecord(owner_key=owner, filename=Path(filename).name[:255], **result)
    db.add(record)
    db.commit()
    db.refresh(record)
    return view(record)


@app.get("/")
def root():
    return {"status": "ok", "service": "AuthentiScan AI API"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": bool(load_model.cache_info().currsize)}


@app.post("/predict/npy")
def predict_npy(file: UploadFile = File(...), owner: str = Depends(owner_key), db: Session = Depends(get_db)):
    validate_upload(file, MAX_ARRAY_BYTES, {".npy"})
    try:
        if file.file.read(6) != b"\x93NUMPY":
            raise ValueError("Expected a NumPy .npy file.")
        file.file.seek(0)
        frames = np.load(file.file, allow_pickle=False)
        result = classify_scores([score_window(frames)])
    except (ValueError, EOFError) as exc:
        raise HTTPException(422, "Invalid face sequence. Use a numeric (20, 224, 224, 3) array with pixels from 0 to 255.") from exc
    if result["prediction"] == "INCONCLUSIVE":
        return result
    return persist(db, owner, file.filename, result)


@app.post("/predict/video")
def predict_video(file: UploadFile = File(...), owner: str = Depends(owner_key), db: Session = Depends(get_db)):
    suffix = validate_upload(file, MAX_VIDEO_BYTES, VIDEO_SUFFIXES)
    with tempfile.TemporaryDirectory(prefix="authentiscan-") as folder:
        path = Path(folder) / f"input{suffix}"
        with path.open("wb") as temp_file:
            shutil.copyfileobj(file.file, temp_file, length=1024 * 1024)
        try:
            result, _ = analyze_video_file(str(path))
        except ValueError as exc:
            # Inconclusive clips are not saved as a classification.
            return {"prediction": "INCONCLUSIVE", "reason": str(exc)}
    if result["prediction"] == "INCONCLUSIVE":
        return result
    return persist(db, owner, file.filename, result)


@app.get("/predictions")
def list_predictions(response: Response, owner: str = Depends(owner_key), db: Session = Depends(get_db)):
    response.headers["Cache-Control"] = "private, no-store"
    rows = (db.query(PredictionRecord).filter_by(owner_key=owner)
            .order_by(PredictionRecord.created_at.desc(), PredictionRecord.id.desc()).limit(500))
    return [view(record) for record in rows]


def owned_record(db, owner, record_id):
    record = db.query(PredictionRecord).filter_by(id=record_id, owner_key=owner).first()
    if not record:
        raise HTTPException(404, "Prediction not found.")
    return record


@app.get("/predictions/{prediction_id}")
def get_prediction(prediction_id: int, response: Response, owner: str = Depends(owner_key), db: Session = Depends(get_db)):
    response.headers["Cache-Control"] = "private, no-store"
    return view(owned_record(db, owner, prediction_id))


@app.delete("/predictions/{prediction_id}")
def delete_prediction(prediction_id: int, owner: str = Depends(owner_key), db: Session = Depends(get_db)):
    db.delete(owned_record(db, owner, prediction_id))
    db.commit()
    return {"deleted": True, "id": prediction_id}
