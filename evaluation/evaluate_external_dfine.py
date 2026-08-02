"""Evaluate the fine-tuned D-FINE checkpoint on all DriveDet datasets."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
DFINE = ROOT / "3rdparty/third_party/D-FINE"
WEIGHTS = ROOT / "runs/d_fine/bdd100k_finetune/best_stg1.pth"
BASE_CONFIG = DFINE / "configs/dfine/dfine_hgnetv2_l_coco.yml"
OUTPUT = ROOT / "evaluation/results/external_baselines"
DATASETS = {
    "BDD100K": (ROOT / "data/bdd100k/images/val", ROOT / "data/bdd100k/labels/val"),
    "KITTI": (ROOT / "data/kitti/images/train", ROOT / "data/kitti/labels/train"),
    "nuImages": (ROOT / "data/nuImages-v1.0-mini/images/val", ROOT / "data/nuImages-v1.0-mini/labels/val"),
}


def convert_yolo_to_coco(images_dir: Path, labels_dir: Path, output: Path) -> None:
    from PIL import Image

    image_files = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    images, annotations = [], []
    annotation_id = 1
    for image_id, image_path in enumerate(image_files, 1):
        with Image.open(image_path) as image:
            width, height = image.size
        relative = image_path.relative_to(images_dir)
        images.append({"id": image_id, "file_name": relative.as_posix(), "width": width, "height": height})
        label_path = (labels_dir / relative).with_suffix(".txt")
        if not label_path.is_file():
            continue
        for line in label_path.read_text(encoding="utf-8").splitlines():
            values = line.split()
            if len(values) < 5:
                continue
            cls, cx, cy, bw, bh = map(float, values[:5])
            bw, bh = bw * width, bh * height
            if bw <= 0 or bh <= 0:
                continue
            x, y = cx * width - bw / 2, cy * height - bh / 2
            annotations.append({
                "id": annotation_id, "image_id": image_id, "category_id": int(cls),
                "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0,
            })
            annotation_id += 1
    payload = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 0, "name": "vehicle"}, {"id": 1, "name": "pedestrian"}],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload), encoding="utf-8")


def operating_point(eval_data: dict) -> tuple[float, float]:
    # IoU=.50, area=all, maxDets=100; average both classes at each recall sample.
    precision = np.asarray(eval_data["precision"])[0, :, :, 0, 2]
    precision[precision < 0] = np.nan
    p = np.nanmean(precision, axis=1)
    r = np.linspace(0.0, 1.0, len(p))
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    index = int(np.nanargmax(f1))
    return float(p[index]), float(r[index])


def main() -> None:
    rows = []
    for dataset_name, (images_dir, labels_dir) in DATASETS.items():
        run_dir = OUTPUT / "dfine_runs" / dataset_name
        annotation = run_dir / "instances_val.json"
        convert_yolo_to_coco(images_dir, labels_dir, annotation)
        config = {
            "__include__": [str(BASE_CONFIG)],
            "output_dir": str(run_dir),
            "num_classes": 2,
            "remap_mscoco_category": False,
            "HGNetv2": {"pretrained": False},
            "val_dataloader": {
                "total_batch_size": 8,
                "num_workers": 0,
                "dataset": {
                    "img_folder": str(images_dir), "ann_file": str(annotation),
                    "remap_mscoco_category": False,
                },
            },
        }
        config_path = run_dir / "eval.yml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        print(f"[Eval] D-FINE on {dataset_name}", flush=True)
        command = [
            sys.executable, str(DFINE / "train.py"), "-c", str(config_path),
            "-r", str(WEIGHTS), "-d", "cuda", "--test-only",
        ]
        environment = dict(os.environ)
        environment["CUDA_VISIBLE_DEVICES"] = "0"
        completed = subprocess.run(command, cwd=DFINE, env=environment, text=True, capture_output=True)
        (run_dir / "evaluation.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(f"D-FINE evaluation failed for {dataset_name}; see {run_dir / 'evaluation.log'}")
        eval_data = torch.load(run_dir / "eval.pth", map_location="cpu", weights_only=False)
        precision, recall = operating_point(eval_data)
        p = np.asarray(eval_data["precision"])
        r = np.asarray(eval_data["recall"])
        ap = float(np.mean(p[:, :, :, 0, 2][p[:, :, :, 0, 2] > -1]))
        ap50 = float(np.mean(p[0, :, :, 0, 2][p[0, :, :, 0, 2] > -1]))
        ar100 = float(np.mean(r[:, :, 0, 2][r[:, :, 0, 2] > -1]))
        row = {
            "model": "D-FINE", "dataset": dataset_name,
            "precision_f1_iou50": precision, "recall_f1_iou50": recall,
            "map50": ap50, "map50_95": ap, "ar100": ar100,
            "weights": str(WEIGHTS),
        }
        rows.append(row)
        print("RESULT " + json.dumps(row), flush=True)
        csv_path = OUTPUT / "detection_dfine.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
