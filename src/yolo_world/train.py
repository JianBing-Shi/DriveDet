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


def load_data_yaml(data: str | Path | None = None) -> tuple[Path, dict[str, Any]]:
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("PyYAML is required: pip install PyYAML") from error
    yaml_path = resolve_data_yaml(data)
    with yaml_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if "train" not in config or "val" not in config:
        raise ValueError(f"Dataset YAML must define train and val: {yaml_path}")
    return yaml_path, config


def class_names(config: dict[str, Any]) -> list[str]:
    names = config.get("names")
    if isinstance(names, dict):
        return [str(names[index]) for index in sorted(names, key=lambda value: int(value))]
    if isinstance(names, list):
        return [str(name) for name in names]
    raise ValueError("Dataset YAML must contain a list or integer-keyed mapping named 'names'.")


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
