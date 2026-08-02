"""Evaluate RT-DETR and YOLO-World on all configured DriveDet datasets."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "evaluation/.ultralytics"))

from ultralytics import YOLO
from ultralytics.models import RTDETR


MODELS = {
    "RT-DETR": ROOT / "runs/rt_detr/bdd100k_finetune/weights/best.pt",
    "YOLO-World": ROOT / "runs/yolo_world/bdd100k_finetune/weights/best.pt",
}
DATASETS = {
    "BDD100K": ROOT / "evaluation/configs/bdd100k.yaml",
    "KITTI": ROOT / "evaluation/configs/kitti.yaml",
    "nuImages": ROOT / "evaluation/configs/nuimages.yaml",
}
OUTPUT = ROOT / "evaluation/results/external_baselines/detection_ultralytics.csv"


def main() -> None:
    rows = []
    for model_name, weights in MODELS.items():
        model = RTDETR(str(weights)) if model_name == "RT-DETR" else YOLO(str(weights))
        for dataset_name, data in DATASETS.items():
            print(f"[Eval] {model_name} on {dataset_name}", flush=True)
            metrics = model.val(
                data=str(data), split="val", imgsz=640, batch=8, device="0", workers=0,
                verbose=False, plots=False,
                project=str(ROOT / "evaluation/results/external_baselines/val_runs"),
                name=f"{model_name}_{dataset_name}", exist_ok=True,
            )
            row = {
                "model": model_name,
                "dataset": dataset_name,
                "precision": float(metrics.box.mp),
                "recall": float(metrics.box.mr),
                "map50": float(metrics.box.map50),
                "map50_95": float(metrics.box.map),
                "speed_preprocess_ms": float(metrics.speed["preprocess"]),
                "speed_inference_ms": float(metrics.speed["inference"]),
                "speed_postprocess_ms": float(metrics.speed["postprocess"]),
                "weights": str(weights),
            }
            rows.append(row)
            print("RESULT " + json.dumps(row, ensure_ascii=False), flush=True)
            OUTPUT.parent.mkdir(parents=True, exist_ok=True)
            with OUTPUT.open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
