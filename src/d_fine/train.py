from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supervised D-FINE fine-tuning on BDD100K.")
    parser.add_argument("--data", default=None, help="Dataset YAML or directory (default: data/bdd100K).")
    parser.add_argument("--repo", default="third_party/D-FINE", help="Path to the official D-FINE repository.")
    parser.add_argument("--base-config", default="configs/dfine/dfine_hgnetv2_l_coco.yml")
    parser.add_argument("--output-dir", default="runs/d_fine/bdd100k_finetune")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", default=None, help="D-FINE checkpoint to resume from.")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def absolute_path(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def resolve_data_yaml(data: str | Path | None = None) -> Path:
    candidate = absolute_path(data or PROJECT_ROOT / "data" / "bdd100k", PROJECT_ROOT)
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


def split_image_dir(yaml_path: Path, config: dict[str, Any], split: str) -> Path:
    dataset_root = absolute_path(config.get("path", yaml_path.parent), yaml_path.parent)
    value = config[split]
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError(f"D-FINE adapter expects one image directory for '{split}'.")
        value = value[0]
    image_dir = absolute_path(value, dataset_root)
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")
    return image_dir


def label_path(image_path: Path, image_dir: Path) -> Path:
    relative = image_path.relative_to(image_dir)
    if image_dir.name == "images":
        labels_root = image_dir.parent / "labels"
    elif image_dir.parent.name == "images":
        labels_root = image_dir.parent.parent / "labels" / image_dir.name
    else:
        labels_root = image_dir.parent / "labels" / image_dir.name
    return (labels_root / relative).with_suffix(".txt")


def yolo_to_coco(image_dir: Path, names: list[str], destination: Path) -> Path:
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError("Pillow is required: pip install Pillow") from error
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_paths = sorted(path for path in image_dir.rglob("*") if path.suffix.lower() in extensions)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    annotation_id = 1
    for image_id, image_path in enumerate(image_paths, start=1):
        with Image.open(image_path) as image:
            width, height = image.size
        images.append({"id": image_id, "file_name": image_path.relative_to(image_dir).as_posix(), "width": width, "height": height})
        labels = label_path(image_path, image_dir)
        if not labels.is_file():
            continue
        for line in labels.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) < 5:
                continue
            category, x_center, y_center, box_width, box_height = map(float, fields[:5])
            box_width *= width
            box_height *= height
            x_min = x_center * width - box_width / 2
            y_min = y_center * height - box_height / 2
            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": int(category),
                "bbox": [x_min, y_min, box_width, box_height],
                "area": box_width * box_height,
                "iscrowd": 0,
            })
            annotation_id += 1

    payload = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": index, "name": name} for index, name in enumerate(names)],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return destination


def write_config(
    repo: Path,
    base_config: Path,
    output_dir: Path,
    train_images: Path,
    val_images: Path,
    train_json: Path,
    val_json: Path,
    num_classes: int,
    epochs: int,
    batch: int,
) -> Path:
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("PyYAML is required: pip install PyYAML") from error
    generated = output_dir / "dfine_bdd100k.yml"
    config = {
        "__include__": [str(base_config)],
        "output_dir": str(output_dir),
        "num_classes": num_classes,
        "remap_mscoco_category": False,
        "epoches": epochs,
        "train_dataloader": {
            "total_batch_size": batch,
            "dataset": {"img_folder": str(train_images), "ann_file": str(train_json), "remap_mscoco_category": False},
        },
        "val_dataloader": {
            "total_batch_size": batch,
            "dataset": {"img_folder": str(val_images), "ann_file": str(val_json), "remap_mscoco_category": False},
        },
    }
    generated.parent.mkdir(parents=True, exist_ok=True)
    generated.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return generated


def main() -> None:
    args = parse_args()
    data_yaml, data_config = load_data_yaml(args.data)
    names = class_names(data_config)
    repo = absolute_path(args.repo, PROJECT_ROOT)
    official_train = repo / "train.py"
    base_config = absolute_path(args.base_config, repo)
    output_dir = absolute_path(args.output_dir, PROJECT_ROOT)
    if not official_train.is_file() or not base_config.is_file():
        raise SystemExit(
            "Official D-FINE repository/config not found. Clone it to third_party/D-FINE "
            "or pass --repo and --base-config explicitly."
        )

    train_images = split_image_dir(data_yaml, data_config, "train")
    val_images = split_image_dir(data_yaml, data_config, "val")
    annotation_dir = output_dir / "coco_annotations"
    train_json = yolo_to_coco(train_images, names, annotation_dir / "instances_train.json")
    val_json = yolo_to_coco(val_images, names, annotation_dir / "instances_val.json")
    generated_config = write_config(
        repo, base_config, output_dir, train_images, val_images, train_json, val_json,
        len(names), args.epochs, args.batch,
    )

    command = [sys.executable, str(official_train), "-c", str(generated_config), "--seed", str(args.seed)]
    if not args.no_amp:
        command.append("--use-amp")
    if args.resume:
        command.extend(["-r", str(absolute_path(args.resume, PROJECT_ROOT))])
    environment = dict(__import__("os").environ)
    environment["CUDA_VISIBLE_DEVICES"] = args.device
    subprocess.run(command, cwd=repo, env=environment, check=True)


if __name__ == "__main__":
    main()
