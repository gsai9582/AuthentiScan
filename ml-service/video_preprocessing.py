"""Extract RGB sequences from separate time windows in a single-face clip."""
from pathlib import Path

import cv2
import numpy as np

FACE_DETECTOR_PATH = Path(__file__).resolve().parent / "model/face_detection_yunet_2023mar.onnx"
NUM_FRAMES = 20
FRAME_SIZE = 224
MIN_FACE_FRAMES = 12
WINDOW_COUNT = 3


def detect_and_crop_face(detector, frame):
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    if faces is None or not len(faces):
        return None, False
    if len(faces) != 1:
        return None, True
    x, y, box_width, box_height = faces[0][:4].astype(int)
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + box_width), min(height, y + box_height)
    if min(right - left, bottom - top) < 32:
        return None, False
    crop = cv2.resize(frame[top:bottom, left:right], (FRAME_SIZE, FRAME_SIZE))
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), False


def extract_face_sequence(video_path):
    """Sample one sequence for the paper's clip-level classifier."""
    cap = cv2.VideoCapture(video_path)
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 1:
            raise ValueError("The video has no readable frames.")
        indices = np.linspace(0, total - 1, NUM_FRAMES, dtype=int)
        detector = cv2.FaceDetectorYN_create(str(FACE_DETECTOR_PATH), "", (320, 320), score_threshold=0.5)
        crops = {}
        for index in np.unique(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok:
                continue
            height, width = frame.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(frame)
            if faces is None or not len(faces):
                continue
            x, y, w, h = faces[np.argmax(faces[:, -1]), :4].astype(int)
            crop = frame[max(0, y):min(height, max(0, y + h)), max(0, x):min(width, max(0, x + w))]
            if crop.size:
                resized = cv2.resize(crop, (FRAME_SIZE, FRAME_SIZE))
                crops[index] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        if not crops:
            raise ValueError("No face was detected. Upload a video with a visible face.")
        return np.stack([crops[min(crops, key=lambda found: abs(found - index))] for index in indices])
    finally:
        cap.release()


def extract_face_windows(video_path):
    cap = cv2.VideoCapture(video_path)
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 2 * MIN_FACE_FRAMES:
            raise ValueError("Video is unreadable or too short. Try a longer clip with one clear face.")
        detector = cv2.FaceDetectorYN_create(str(FACE_DETECTOR_PATH), "", (320, 320), score_threshold=0.6)
        windows = min(WINDOW_COUNT, total // MIN_FACE_FRAMES)
        edges = np.linspace(0, total, windows + 1, dtype=int)
        sequences = []
        next_index = 0
        for start, end in zip(edges[:-1], edges[1:]):
            indices = np.unique(np.linspace(start, end - 1, NUM_FRAMES, dtype=int))
            crops = []
            for frame_index in indices:
                while next_index < frame_index:
                    if not cap.grab():
                        raise ValueError("Video decoding ended before enough frames could be read.")
                    next_index += 1
                ok, frame = cap.read()
                next_index += 1
                if not ok:
                    raise ValueError("Video decoding ended before enough frames could be read.")
                face, multiple = detect_and_crop_face(detector, frame)
                if multiple:
                    raise ValueError("Multiple faces were detected. Try a clip with one visible face.")
                if face is not None:
                    crops.append(face)
            if len(crops) < MIN_FACE_FRAMES:
                raise ValueError(
                    f"Only {len(crops)} usable face frames in one segment. Try a clearer clip with one visible face."
                )
            grid = np.linspace(0, len(crops) - 1, NUM_FRAMES).round().astype(int)
            sequences.append(np.stack([crops[i] for i in grid]))
        return sequences
    finally:
        cap.release()
