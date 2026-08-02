from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from common.dataset import class_names, load_data_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supervised YOLO-World fine-tuning on BDD100K.")
    parser.add_argument("--data", default=None, help="Dataset YAML or directory (default: data/bdd100K).")
    parser.add_argument("--model", default="yolov8s-worldv2.pt", help="YOLO-World checkpoint.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", default="runs/yolo_world")
    parser.add_argument("--name", default="bdd100k_finetune")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from ultralytics import YOLOWorld
    except ImportError as error:
        raise SystemExit("Install dependencies with: pip install ultralytics PyYAML") from error

    data_yaml, data_config = load_data_yaml(args.data)
    model = YOLOWorld(args.model)
    model.set_classes(class_names(data_config))
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        resume=args.resume,
        cache=args.cache,
    )


if __name__ == "__main__":
    main()
