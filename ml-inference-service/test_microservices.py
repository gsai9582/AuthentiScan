from pathlib import Path
import requests

url = "http://127.0.0.1:8002/predict/npy"

samples_dir = Path(__file__).resolve().parent / "samples"
real_path = samples_dir / "sample_real.npy"
fake_path = samples_dir / "sample_fake.npy"

with open(real_path, "rb") as f:
    response = requests.post(url, files={"file": f})
print("REAL sample result:", response.json())

with open(fake_path, "rb") as f:
    response = requests.post(url, files={"file": f})
print("FAKE sample result:", response.json())