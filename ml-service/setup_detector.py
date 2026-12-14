"""Install the pinned OpenCV YuNet detector before starting the service."""
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen


DESTINATION = Path(__file__).resolve().parent / "model/face_detection_yunet_2023mar.onnx"
SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
URL = (
    "https://huggingface.co/opencv/face_detection_yunet/resolve/"
    "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx"
)


def install():
    if DESTINATION.is_file() and hashlib.sha256(DESTINATION.read_bytes()).hexdigest() == SHA256:
        return
    with tempfile.TemporaryDirectory(dir=DESTINATION.parent) as folder:
        download = Path(folder) / "detector.onnx"
        with urlopen(URL, timeout=60) as response, download.open("wb") as output:
            shutil.copyfileobj(response, output)
        if hashlib.sha256(download.read_bytes()).hexdigest() != SHA256:
            raise ValueError("The downloaded detector failed its SHA-256 check.")
        download.replace(DESTINATION)


if __name__ == "__main__":
    install()
