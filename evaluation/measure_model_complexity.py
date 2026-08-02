"""Measure parameter counts and FLOPs for all formally evaluated detectors."""

from __future__ import annotations

import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DFINE_ROOT = ROOT / "3rdparty/third_party/D-FINE"
OUTPUT = ROOT / "evaluation/results/model_complexity_640.csv"
IMAGE_SIZE = 640

ULTRALYTICS_MODELS = {
    "train": ROOT / "runs/detect/train/weights/best.pt",
    "Constraint": ROOT / "runs/detect/Constraint/weights/best.pt",
    "finetune": ROOT / "runs/detect/finetune/weights/best.pt",
    "MGD-only": ROOT / "runs/detect/MGD-only/weights/best.pt",
    "student+PPSA": ROOT / "runs/detect/student+PPSA/weights/best.pt",
    "student+CA": ROOT / "runs/detect/student+CA/weights/best.pt",
    "student+EMA": ROOT / "runs/detect/student+EMA/weights/best.pt",
    "student+ECA": ROOT / "runs/detect/student+ECA/weights/best.pt",
    "student+SimAM": ROOT / "runs/detect/student+SimAM/weights/best.pt",
    "RT-DETR": ROOT / "runs/rt_detr/bdd100k_finetune/weights/best.pt",
    "YOLO-World": ROOT / "runs/yolo_world/bdd100k_finetune/weights/best.pt",
}


def measure_ultralytics() -> list[dict]:
    sys.path.insert(0, str(SRC))
    from ultralytics import YOLO
    from ultralytics.models import RTDETR
    from ultralytics.utils.torch_utils import get_flops, get_num_params

    rows = []
    for name, weights in ULTRALYTICS_MODELS.items():
        if not weights.is_file():
            raise FileNotFoundError(weights)
        wrapper = RTDETR(str(weights)) if name == "RT-DETR" else YOLO(str(weights))
        model = wrapper.model.float().eval()
        rows.append(
            {
                "model": name,
                "parameters": get_num_params(model),
                "params_m": get_num_params(model) / 1e6,
                "gflops": get_flops(model, imgsz=IMAGE_SIZE),
                "input_shape": f"1x3x{IMAGE_SIZE}x{IMAGE_SIZE}",
                "convention": "THOP; 1 MAC = 2 FLOPs",
                "weights": str(weights),
            }
        )
        print(rows[-1])
    return rows


def measure_dfine() -> dict:
    import torch.nn as nn
    from calflops import calculate_flops

    sys.path.insert(0, str(DFINE_ROOT))
    from src.core import YAMLConfig

    config = DFINE_ROOT / "configs/dfine/dfine_hgnetv2_l_coco.yml"
    weights = ROOT / "runs/d_fine/bdd100k_finetune/best_stg1.pth"
    cfg = YAMLConfig(str(config), resume=None, num_classes=2)

    class FlopsModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()

        def forward(self, images):
            return self.model(images)

    model = FlopsModel().eval()
    flops, _, _ = calculate_flops(
        model=model,
        input_shape=(1, 3, IMAGE_SIZE, IMAGE_SIZE),
        output_as_string=False,
        output_precision=6,
        print_results=False,
    )
    row = {
        "model": "D-FINE",
        "parameters": sum(p.numel() for p in model.parameters()),
        "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
        "gflops": flops / 1e9,
        "input_shape": f"1x3x{IMAGE_SIZE}x{IMAGE_SIZE}",
        "convention": "calflops; 1 MAC = 2 FLOPs",
        "weights": str(weights),
    }
    print(row)
    return row


def main() -> None:
    rows = measure_ultralytics()
    rows.append(measure_dfine())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
