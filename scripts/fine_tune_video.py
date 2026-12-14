"""Fine-tune the existing temporal detection head on source-grouped video labels."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys

import numpy as np

SPLITS = ("train", "calibration", "test")


def load_manifest(path):
    """Use predeclared groups, so a source or matched donor does not cross splits."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    ownership = {}
    files = set()
    for row in rows:
        row["label"] = row["label"].strip().upper()
        if row["label"] not in {"REAL", "FAKE"} or row["split"] not in SPLITS or not row["group"]:
            raise ValueError("Manifest requires a REAL/FAKE label, a source group and a valid split.")
        for prefix, value in [("source", row["group"]), ("donor", row.get("donor", ""))]:
            if value and ownership.setdefault((prefix, value), row["split"]) != row["split"]:
                raise ValueError(f"{prefix.capitalize()} appears in more than one split.")
        row["file"] = (path.parent / row["path"]).resolve()
        if row["file"] in files or not row["file"].is_file():
            raise ValueError("Every manifest row must reference a different existing file.")
        files.add(row["file"])
    if not rows:
        raise ValueError("Empty manifest.")
    return rows


def metrics(data, threshold=.5):
    """Use one score per clip; failed quality checks are not silently dropped."""
    accepted = [row for row in data if row.get("scores")]
    real = [median(row["scores"]) for row in accepted if row["label"] == "REAL"]
    fake = [median(row["scores"]) for row in accepted if row["label"] == "FAKE"]
    auc = (sum((f > r) + .5 * (f == r) for f in fake for r in real) / (len(real) * len(fake))
           if real and fake else None)
    nr = sum(row["label"] == "REAL" for row in data)
    nf = len(data) - nr
    fp = sum(s > threshold for s in real)
    tp = sum(s > threshold for s in fake)
    return {
        "clips": len(data), "scored": len(accepted), "roc_auc_on_scored_clips": auc,
        "quality_abstentions": len(data) - len(accepted),
        "threshold": threshold, "false_fake_flags": fp, "real_clips": nr,
        "detected_fakes": tp, "fake_clips": nf,
        "scored_real_clips": len(real), "scored_fake_clips": len(fake),
    }


def add_predictions(head, items):
    for item in items:
        item["scores"] = (
            np.asarray(head(item["features"], training=False)).reshape(-1).astype(float).tolist()
            if item.get("features") is not None else []
        )


def training_set(items):
    # Keep each pair together. If only one clip passes quality, do not train on that pair.
    groups = defaultdict(list)
    for item in items:
        groups[item["group"]].append(item)
    paired = [group for group in groups.values()
              if {row["label"] for row in group} == {"REAL", "FAKE"}
              and all(row.get("features") is not None for row in group)]
    good = [item for group in paired for item in group]
    if len(paired) < 5:
        raise RuntimeError("Need at least five usable paired training source groups for a pilot.")
    features = np.concatenate([item["features"] for item in good], axis=0)
    targets = np.repeat([float(item["label"] == "FAKE") for item in good],
                        [len(item["features"]) for item in good]).astype("float32")
    return features, targets, len(paired)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path, help="CSV columns: path,label,group,split[,donor]")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()
    if args.epochs < 1:
        ap.error("epochs must be positive")
    rows = load_manifest(args.manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output_dir / "features"
    cache_dir.mkdir(exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "ml-service"))
    os.environ["DATABASE_URL"] = "sqlite://"
    import cv2
    import tensorflow as tf
    cv2.setNumThreads(1)
    from main import MODEL_PATH, load_model
    from video_preprocessing import FACE_DETECTOR_PATH, extract_face_windows

    tf.keras.utils.set_random_seed(args.seed)
    model = load_model()
    backbone = next(layer for layer in model.layers if isinstance(layer, tf.keras.layers.TimeDistributed))
    downstream = model.layers[model.layers.index(backbone) + 1:]
    head = tf.keras.Sequential([tf.keras.Input(shape=backbone.output.shape[1:])] +
                               [layer.__class__.from_config(layer.get_config()) for layer in downstream])
    for source, target in zip(downstream, head.layers):
        target.set_weights(source.get_weights())

    fingerprint = hashlib.sha256()
    for path in [MODEL_PATH, FACE_DETECTOR_PATH, root / "ml-service/video_preprocessing.py", root / "ml-service/main.py"]:
        fingerprint.update(path.read_bytes())
    def prepare(row):
        clip = row.pop("file")
        key = hashlib.sha256(fingerprint.digest() + clip.read_bytes()).hexdigest()
        cache = cache_dir / f"{key}.npy"
        item = dict(row)
        try:
            if cache.is_file():
                item["features"] = np.load(cache, allow_pickle=False)
            elif cache.with_suffix(".skip").is_file():
                item["error"] = cache.with_suffix(".skip").read_text()
            else:
                return item, cache, np.stack(extract_face_windows(str(clip)))
        except ValueError as exc:
            item["error"] = str(exc)
            cache.with_suffix(".skip").write_text(str(exc))
        return item, cache, None

    data = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(rows), 8):
            for item, cache, windows in pool.map(prepare, rows[start:start+8]):
                if windows is not None:
                    # TimeDistributed applies the same frozen layer per frame.
                    # Batch all frames of each window to reduce CPU dispatch overhead.
                    features = np.stack([np.asarray(backbone.layer(window.astype("float32") / 127.5 - 1,
                                                                   training=False)) for window in windows])
                    np.save(cache, features, allow_pickle=False)
                    item["features"] = features
                data.append(item)
            print(f"Prepared {len(data)}/{len(rows)} clips", flush=True)

    by_split = {split: [row for row in data if row["split"] == split] for split in SPLITS}
    for split in ("calibration", "test"):
        available = Counter(row["label"] for row in by_split[split] if row.get("features") is not None)
        if min(available["REAL"], available["FAKE"]) < 3:
            raise RuntimeError(f"Need at least three usable clips per label in {split}.")
    x_train, y_train, group_count = training_set(by_split["train"])
    add_predictions(head, data)
    baseline = {split: metrics(items) for split, items in by_split.items() if split != "train"}
    baseline_scores = {row["path"]: row["scores"] for row in data}
    head.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4), loss="binary_crossentropy")
    rng = np.random.default_rng(args.seed)
    best = None
    for epoch in range(1, args.epochs + 1):
        for batch in np.array_split(rng.permutation(len(y_train)), max(1, len(y_train) // 8)):
            head.train_on_batch(x_train[batch], y_train[batch])
        add_predictions(head, by_split["calibration"])
        calibration = metrics(by_split["calibration"])
        criterion = (calibration["roc_auc_on_scored_clips"], -calibration["false_fake_flags"],
                     calibration["detected_fakes"])
        if best is None or criterion > best[0]:
            best = criterion, epoch, head.get_weights()
        print(f"Epoch {epoch}: calibration AUC {criterion[0]:.3f}", flush=True)

    _, best_epoch, best_weights = best
    head.set_weights(best_weights)
    add_predictions(head, data)
    for target, trained in zip(downstream, head.layers):
        target.set_weights(trained.get_weights())
    candidate = args.output_dir / "candidate.weights.h5"
    model.save_weights(candidate)
    report = {
        "scope": "Exploratory fine-tune of the temporal head; MobileNetV2 frozen. Not production validation.",
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "base_weights_sha256": hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
        "candidate_weights_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
        "training_source_groups": group_count, "training_windows": len(y_train),
        "selected_epoch_by_calibration": best_epoch, "baseline": baseline,
        "fine_tuned": {split: metrics(items) for split, items in by_split.items() if split != "train"},
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    rows_out = []
    for item in data:
        if item["split"] == "train":
            continue
        rows_out.append({k: v for k, v in item.items() if k not in {"features", "scores"}} |
                        {"baseline_scores": baseline_scores[item["path"]], "fine_tuned_scores": item["scores"]})
    (args.output_dir / "evaluation.json").write_text(json.dumps(rows_out, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
