"""Functional API regression checks using a temporary SQLite database."""
import importlib
import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def service(tmp_path, monkeypatch):
    db_path = tmp_path / "predictions.db"
    # An existing database created by the old release has no owner column.
    with sqlite3.connect(db_path) as db:
        db.executescript("""
            CREATE TABLE predictions (id INTEGER PRIMARY KEY, filename VARCHAR(255),
            fake_probability FLOAT, prediction VARCHAR(10), confidence FLOAT, created_at DATETIME);
            INSERT INTO predictions VALUES (1, 'legacy.mp4', 0.2, 'REAL', 0.8, CURRENT_TIMESTAMP);
        """)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    for name in ("database", "video_preprocessing", "main"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    main = importlib.import_module("main")
    with TestClient(main.app) as client:
        yield main, client, db_path
    for name in ("database", "video_preprocessing", "main"):
        sys.modules.pop(name, None)


def auth(character):
    return {"Authorization": "Bearer " + character * 64}


def test_prediction_is_saved_once_and_scoped_to_its_browser(service, monkeypatch):
    main, client, path = service
    monkeypatch.setattr(main, "extract_face_sequence", lambda _: None)
    monkeypatch.setattr(main, "score_window", lambda _: .1)
    owner = auth("a")
    other = auth("b")
    assert client.get("/predictions", headers=owner).json() == []
    response = client.post("/predict/video", headers=owner, files={"file": ("video.mp4", b"stub")})
    assert response.status_code == 200
    prediction_id = response.json()["id"]
    assert [item["id"] for item in client.get("/predictions", headers=owner).json()] == [prediction_id]
    assert client.get("/predictions", headers=other).json() == []
    assert client.get(f"/predictions/{prediction_id}", headers=owner).status_code == 200
    assert client.get(f"/predictions/{prediction_id}", headers=other).status_code == 404
    assert client.delete(f"/predictions/{prediction_id}", headers=other).status_code == 404
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM predictions").fetchone() == (2,)
        owner_value = db.execute("SELECT owner_key FROM predictions WHERE id=?", (prediction_id,)).fetchone()[0]
        assert len(owner_value) == 64 and owner_value != "a" * 64
    assert client.delete(f"/predictions/{prediction_id}", headers=owner).json()["deleted"] is True
    assert client.get("/predictions", headers=owner).json() == []


def test_inconclusive_is_not_saved(service, monkeypatch):
    main, client, _ = service
    def insufficient(_):
        raise ValueError("Not enough usable face frames.")
    monkeypatch.setattr(main, "extract_face_sequence", insufficient)
    response = client.post("/predict/video", headers=auth("a"), files={"file": ("video.mp4", b"stub")})
    assert response.json() == {"prediction": "INCONCLUSIVE", "reason": "Not enough usable face frames."}
    assert client.get("/predictions", headers=auth("a")).json() == []


def test_checks_file_type_and_history_key(service):
    _, client, _ = service
    assert client.get("/predictions").status_code == 401
    assert client.post("/predict/video", headers=auth("a"), files={"file": ("readme.txt", b"hello")}).status_code == 415
    assert client.post("/predict/npy", headers=auth("a"), files={"file": ("broken.npy", b"hello")}).status_code == 422



@pytest.mark.parametrize(("score", "label"), [(.49, "REAL"), (.5, "REAL"), (.51, "FAKE")])
def test_binary_video_decision(service, monkeypatch, score, label):
    main, client, _ = service
    monkeypatch.setattr(main, "extract_face_sequence", lambda _: None)
    monkeypatch.setattr(main, "score_window", lambda _: score)
    response = client.post("/predict/video", headers=auth("a"), files={"file": ("video.mp4", b"stub")})
    assert response.json()["prediction"] == label
    assert response.json()["confidence"] == max(score, 1 - score)
    assert len(client.get("/predictions", headers=auth("a")).json()) == 1


def test_video_size_limit(service, monkeypatch):
    main, client, _ = service
    monkeypatch.setattr(main, "MAX_VIDEO_BYTES", 4)
    response = client.post("/predict/video", headers=auth("a"), files={"file": ("clip.mp4", b"12345")})
    assert response.status_code == 413
    assert client.get("/predictions", headers=auth("a")).json() == []


def test_score_window_matches_kaggle_validation_input(service, monkeypatch):
    import numpy as np
    tf = pytest.importorskip("tensorflow")
    main, _, _ = service
    frames = np.arange(np.prod(main.INPUT_SHAPE), dtype=np.uint8).reshape(main.INPUT_SHAPE)
    expected = tf.keras.applications.mobilenet_v2.preprocess_input(frames.astype("float32"))

    def capture(batch, training):
        assert training is False
        np.testing.assert_array_equal(batch, expected[None, ...])
        return tf.constant([[0.98]])

    monkeypatch.setattr(main, "load_model", lambda: capture)
    score = main.score_window(frames)
    assert main.classify_score(score)["prediction"] == "FAKE"
