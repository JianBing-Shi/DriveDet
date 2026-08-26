import argparse
"""Evaluate detector accuracy, complexity, and inference speed.

The paper-facing summary contains Precision, Recall, mAP50, mAP50--95,
parameters, FLOPs, model size, latency, and FPS. Per-class AP is retained in
the accompanying JSON file.
"""

import csv
import json
import os
import sys
import multiprocessing
import time
from pathlib import Path

import numpy as np

if not hasattr(np, "trapz") and hasattr(np, "trapezoid"):
    np.trapz = np.trapezoid


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

DATA_PATH = ROOT / "data/nuImages-v1.0-mini/data.yaml"
OUTPUT_DIR = ROOT / "evaluation/results/Detecting"
DEFAULT_MODELS = [
    ("train", ROOT / "runs/detect/train/weights/best.pt"),
    ("Constraint", ROOT / "runs/detect/Constraint/weights/best.pt"),
    ("finetune", ROOT / "runs/detect/finetune/weights/best.pt"),
    ("MGD-only", ROOT / "runs/detect/MGD-only/weights/best.pt"),
    ("student+PPSA", ROOT / "runs/detect/student+PPSA/weights/best.pt"),
    ("student+CA", ROOT / "runs/detect/student+CA/weights/best.pt"),
    ("student+EMA", ROOT / "runs/detect/student+EMA/weights/best.pt"),
    ("student+ECA", ROOT / "runs/detect/student+ECA/weights/best.pt"),
    ("student+SimAM", ROOT / "runs/detect/student+SimAM/weights/best.pt"),
]

YOLOV8N_CHECKPOINT = ROOT / "runs/detect/yolov8n_bdd100k/weights/best.pt"
if YOLOV8N_CHECKPOINT.is_file():
    DEFAULT_MODELS.append(("YOLOv8n", YOLOV8N_CHECKPOINT))

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate YOLO detection checkpoints and export paper-ready metrics "
            "including accuracy, model complexity, latency, and FPS."
        )
    )
    parser.add_argument("--names", nargs="+", default=None, help="Model aliases shown in the exported CSV/JSON tables.")
    parser.add_argument("--device", default="auto", help="Evaluation device. Use auto to select CUDA when available, otherwise CPU.")
    parser.add_argument("--weights", nargs="+", default=None, help="Checkpoint paths to evaluate. If omitted, DEFAULT_MODELS is used.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"], help="Dataset split defined in DATA_PATH.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size for validation and speed profiling.")
    parser.add_argument("--batch", type=int, default=32, help="Validation batch size used for metric computation.")
    parser.add_argument("--no-benchmark", action="store_true", help="Disable latency/FPS profiling and report accuracy metrics only.")
    parser.add_argument("--warmup", type=int, default=10, help="Warm-up inference iterations excluded from timing statistics.")
    parser.add_argument("--benchmark-images", type=int, default=200, help="Maximum number of images sampled for latency/FPS profiling.")
    parser.add_argument("--data", default=str(DATA_PATH), help="Dataset YAML used for validation.")
    parser.add_argument(
        "--ultralytics-root",
        default=None,
        help="Optional local Ultralytics repository root. Required for checkpoints unsupported by src.ultralytics, such as YOLO26.",
    )
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help="Directory for CSV/JSON evaluation outputs.")
    return parser.parse_args()


def select_runtime_device(device):
    if str(device).lower() != "auto":
        return device
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"

def resolve_model_inputs(args):
    if args.weights is None:
        names = [name for name, _ in DEFAULT_MODELS]
        weights = [str(path) for _, path in DEFAULT_MODELS]
    else:
        weights = args.weights
        names = args.names or []

    if names and len(names) != len(weights):
        raise ValueError("--names length must match --weights length.")
    return names, weights


def load_model(weight_path, ultralytics_root=None):
    """Load through either the project fork or an explicitly selected local Ultralytics checkout."""
    if ultralytics_root:
        local_root = Path(ultralytics_root).resolve()
        if not (local_root / "ultralytics").is_dir():
            raise FileNotFoundError(f"Ultralytics package directory not found: {local_root}")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "evaluation" / ".ultralytics"))
        sys.path.insert(0, str(local_root))
        for module_name in list(sys.modules):
            if module_name == "ultralytics" or module_name.startswith("ultralytics."):
                del sys.modules[module_name]
        from ultralytics import YOLO

        return YOLO(str(weight_path))

    from src.ultralytics import YOLO

    return YOLO(str(weight_path))


def load_dataset_yaml(data_path):
    import yaml

    with open(data_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    base = Path(data.get("path", Path(data_path).parent))
    if not base.is_absolute():
        base = (Path(data_path).parent / base).resolve()
    return data, base


def resolve_split_images(data_path, split):
    data, base = load_dataset_yaml(data_path)
    split_value = data.get(split)
    if split_value is None:
        return []

    split_path = Path(split_value)
    if not split_path.is_absolute():
        split_path = base / split_path

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if split_path.is_file():
        with open(split_path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    if split_path.is_dir():
        return [str(p) for p in split_path.rglob("*") if p.suffix.lower() in exts]
    return []


def safe_float(value):
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def get_model_stats(model, weight_path, imgsz):
    params = sum(p.numel() for p in model.model.parameters())
    trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    size_mb = Path(weight_path).stat().st_size / (1024 * 1024)
    flops = None
    try:
        info = model.model.info(verbose=False, imgsz=imgsz)
        if isinstance(info, (tuple, list)) and len(info) >= 4:
            flops = safe_float(info[3])
    except Exception:
        pass

    return {
        "params": params,
        "trainable_params": trainable_params,
        "weight_size_mb": size_mb,
        "flops_g": flops,
    }


def sync_cuda(device):
    try:
        import torch

        if torch.cuda.is_available() and str(device).lower() != "cpu":
            torch.cuda.synchronize()
    except Exception:
        pass


def extract_validation_metrics(metrics):
    box = getattr(metrics, "box", None)
    speed = getattr(metrics, "speed", {}) or {}
    rows = {
        "precision": safe_float(getattr(box, "mp", None)),
        "recall": safe_float(getattr(box, "mr", None)),
        "map50": safe_float(getattr(box, "map50", None)),
        "map50_95": safe_float(getattr(box, "map", None)),
        "fitness": safe_float(getattr(metrics, "fitness", None)),
        "speed_preprocess_ms": safe_float(speed.get("preprocess")),
        "speed_inference_ms": safe_float(speed.get("inference")),
        "speed_loss_ms": safe_float(speed.get("loss")),
        "speed_postprocess_ms": safe_float(speed.get("postprocess")),
    }

    per_class = {}
    names = getattr(metrics, "names", {}) or {}
    maps = getattr(box, "maps", None)
    if maps is not None:
        for class_id, class_map in enumerate(maps):
            class_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else str(class_id)
            per_class[class_name] = safe_float(class_map)
    return rows, per_class


def benchmark_model(model, images, imgsz, device, warmup, max_images):
    if not images:
        return {"benchmark_images": 0, "latency_ms": None, "fps": None}

    selected = images[:max_images]
    warmup_images = selected[: max(1, min(warmup, len(selected)))]

    for img in warmup_images:
        model.predict(img, imgsz=imgsz, device=device, verbose=False)

    sync_cuda(device)
    start = time.perf_counter()
    for img in selected:
        model.predict(img, imgsz=imgsz, device=device, verbose=False)
    sync_cuda(device)
    elapsed = time.perf_counter() - start

    return {
        "benchmark_images": len(selected),
        "latency_ms": elapsed * 1000 / len(selected),
        "fps": len(selected) / elapsed if elapsed > 0 else None,
    }


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    multiprocessing.freeze_support()
    args = parse_args()
    names, weights = resolve_model_inputs(args)
    runtime_device = select_runtime_device(args.device)
    data_path = Path(args.data).resolve()
    output_dir = Path(args.output_dir).resolve()
    benchmark_images = resolve_split_images(data_path, args.split) if not args.no_benchmark else []
    summary_rows = []
    detail = {}

    for index, weight in enumerate(weights):
        weight_path = Path(weight).resolve()
        model_name = names[index] if names else weight_path.parents[1].name
        print(f"[Eval] {model_name}: {weight_path}")

        model = load_model(weight_path, args.ultralytics_root)
        stats = get_model_stats(model, weight_path, args.imgsz)

        val_kwargs = {
            "data": str(data_path),
            "split": args.split,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": runtime_device,
            "workers": 0,
            "verbose": False,
            "plots": False,
            "project": str(output_dir / "ultralytics_val"),
            "name": model_name,
            "exist_ok": True,
        }

        metrics = model.val(**val_kwargs)
        val_metrics, per_class = extract_validation_metrics(metrics)
        bench = benchmark_model(
            model=model,
            images=benchmark_images,
            imgsz=args.imgsz,
            device=runtime_device,
            warmup=args.warmup,
            max_images=args.benchmark_images,
        ) if not args.no_benchmark else {}

        row = {
            "model": model_name,
            "weights": str(weight_path),
            "split": args.split,
            "imgsz": args.imgsz,
            "batch": args.batch,
            **stats,
            **val_metrics,
            **bench,
        }
        summary_rows.append(row)
        detail[model_name] = {"summary": row, "per_class_map50_95": per_class}

    csv_path = output_dir / "detection_summary.csv"
    json_path = output_dir / "detection_detail.json"
    write_csv(csv_path, summary_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(detail, f, indent=2, ensure_ascii=False)

    print(f"[Done] CSV: {csv_path}")
    print(f"[Done] JSON: {json_path}")


if __name__ == "__main__":
    main()
