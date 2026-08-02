"""Run common ByteTrack, SORT, and DeepSORT evaluation for external baselines."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import evaluate_tracking as tracking


SOURCE = ROOT / "data/nuScenes-v1.0-mini/images/val"
GT = ROOT / "data/nuScenes-v1.0-mini/mot_gt/val"
OUTPUT = ROOT / "evaluation/results/external_baselines/tracking"
TRACKERS = ["ByteTrack", "SORT", "DeepSORT"]
ULTRALYTICS_MODELS = {
    "RT-DETR": ROOT / "runs/rt_detr/bdd100k_finetune/weights/best.pt",
    "YOLO-World": ROOT / "runs/yolo_world/bdd100k_finetune/weights/best.pt",
}


def run_dfine(tracker_name: str) -> dict:
    adapter = tracking.make_tracker(tracker_name)
    method = f"D-FINE+{tracker_name}"
    method_dir = OUTPUT / tracking.safe_name(method)
    parts, frame_count = [], 0
    started = time.perf_counter()
    for sequence in tracking.iter_sequences(SOURCE):
        adapter.reset()
        frames = json.loads((ROOT / "evaluation/results/external_baselines/dfine_tracking_detections" / f"{sequence.name}.json").read_text())
        rows = []
        for frame_id, frame in enumerate(frames, 1):
            detections = np.asarray(frame["detections"], dtype=np.float32).reshape(-1, 6)
            image = np.asarray(Image.open(sequence / frame["image"]).convert("RGB"))
            tracks = adapter.update(detections, image)
            rows.extend(tracking.rows_from_xyxy_tracks(frame_id, tracks))
            frame_count += 1
        tracking.write_mot_txt(method_dir / "mot" / f"{sequence.name}.txt", rows)
        pred = {}
        for row in rows:
            pred.setdefault(int(row[0]), []).append({"id": int(row[1]), "box": row[2:6], "cls": int(row[7])})
        gt = tracking.read_mot_txt(GT / sequence.name / "gt/gt.txt")
        parts.append(tracking.compute_mot_metrics(gt, pred))
    elapsed = time.perf_counter() - started
    metrics = tracking.aggregate_metric_parts(parts)
    return {
        "Method": method, "Detector": "D-FINE", "Tracker": tracker_name,
        "TrackerSource": adapter.source, "Weights": str(ROOT / "runs/d_fine/bdd100k_finetune/best_stg1.pth"), "Frames": frame_count, "Seconds": elapsed,
        "FPS": frame_count / elapsed, **metrics,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for model_name, weights in ULTRALYTICS_MODELS.items():
        for tracker_name in TRACKERS:
            print(f"[TrackEval] {model_name}+{tracker_name}", flush=True)
            rows.append(tracking.run_detection_adapter_tracker(
                model_name, tracker_name, weights, SOURCE, GT, OUTPUT, smoke_test=False
            ))
    for tracker_name in TRACKERS:
        print(f"[TrackEval] D-FINE+{tracker_name}", flush=True)
        rows.append(run_dfine(tracker_name))
    csv_path = OUTPUT / "external_tracking_summary.csv"
    tracking.write_csv(csv_path, rows)
    (OUTPUT / "external_tracking_detail.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
