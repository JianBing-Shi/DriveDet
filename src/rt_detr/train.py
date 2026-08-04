from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_data_yaml(data: str | Path | None = None) -> Path:
    candidate = Path(data).expanduser() if data else PROJECT_ROOT / "data" / "bdd100k"
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    candidate = candidate.resolve()
    if candidate.is_file():
        return candidate
    for name in ("data.yaml", "bdd100k.yaml", "dataset.yaml"):
        yaml_path = candidate / name
        if yaml_path.is_file():
            return yaml_path
    raise FileNotFoundError(f"No dataset YAML found under {candidate}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supervised RT-DETR fine-tuning on BDD100K.")
    parser.add_argument("--data", default=None, help="Dataset YAML or directory (default: data/bdd100K).")
    parser.add_argument("--model", default="rtdetr-l.pt", help="Ultralytics RT-DETR checkpoint.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="CUDA index, comma-separated indices, or cpu.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", default="runs/rt_detr")
    parser.add_argument("--name", default="bdd100k_finetune")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from ultralytics import RTDETR
    except ImportError as error:
        raise SystemExit("Install dependencies with: pip install ultralytics PyYAML") from error

    data_yaml = resolve_data_yaml(args.data)
    model = RTDETR(args.model)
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
