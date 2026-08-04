import argparse
import csv
import json
import os
import platform
import sys
import time

try:
    from pathlib import Path
except ImportError:
    from pathlib2 import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
IMAGE_ROOT = ROOT / "data/nuImages-v1.0-mini/images"
WEIGHTS_DIR = ROOT / "weights_torchscript"
OUTPUT_DIR = ROOT / "results"


def parse_args():
    parser = argparse.ArgumentParser(description="Jetson TX2 CPU/GPU TorchScript benchmark.")
    parser.add_argument("--images", default=None, help="Image directory or image list.")
    parser.add_argument("--weights", nargs="+", default=None, help="TorchScript weights. Defaults to weights_torchscript/*.pt.")
    parser.add_argument("--names", nargs="+", default=None, help="Model names matching --weights.")
    parser.add_argument("--devices", nargs="+", default=["cpu", "cuda"], help="Devices to benchmark: cpu cuda auto.")
    parser.add_argument("--imgsz", type=int, default=640, help="Square input size.")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations per model/device.")
    parser.add_argument("--benchmark-images", type=int, default=200, help="Number of images to time.")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat selected images.")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help="Output directory.")
    return parser.parse_args()


def normalize_device_name(device_name):
    name = str(device_name).lower()
    if name == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if name in ("cuda", "gpu", "0"):
        return "cuda:0"
    return name


def resolve_devices(device_names):
    devices = []
    seen = set()
    for item in device_names:
        name = normalize_device_name(item)
        if name.startswith("cuda") and not torch.cuda.is_available():
            print("[Skip] CUDA requested but torch.cuda.is_available() is False.")
            continue
        if name not in seen:
            seen.add(name)
            devices.append(torch.device(name))
    if not devices:
        devices = [torch.device("cpu")]
    return devices


def discover_weights():
    patterns = ["*.torchscript.pt", "*.torchscript", "*.pt"]
    files = []
    for pattern in patterns:
        files.extend(sorted(WEIGHTS_DIR.rglob(pattern)))
    unique = []
    seen = set()
    for path in files:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def clean_model_name(path):
    stem = path.stem
    for suffix in ("-best.torchscript", ".torchscript", "-torchscript", "_torchscript", "-best"):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
    return stem


def resolve_weights(args):
    if args.weights:
        weights = []
        for item in args.weights:
            raw = Path(item)
            candidates = [raw]
            if not raw.is_absolute():
                candidates.extend([ROOT / raw, WEIGHTS_DIR / raw])
            found = None
            for candidate in candidates:
                if candidate.exists():
                    found = candidate.resolve()
                    break
            if found is None:
                raise FileNotFoundError("Weight not found: {}".format(item))
            weights.append(found)
    else:
        weights = discover_weights()
    if not weights:
        raise FileNotFoundError("No TorchScript weights found in {}".format(WEIGHTS_DIR))
    names = args.names or [clean_model_name(path) for path in weights]
    if len(names) != len(weights):
        raise ValueError("--names length must match --weights length.")
    return names, weights


def image_candidates(image_source):
    candidates = []
    if image_source:
        raw = Path(image_source)
        candidates.append(raw)
        if not raw.is_absolute():
            candidates.extend([ROOT / raw, Path.cwd() / raw])
    candidates.extend([IMAGE_ROOT / "val", IMAGE_ROOT, ROOT / "images", Path.cwd() / "images"])
    unique = []
    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def resolve_images(image_source):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for candidate in image_candidates(image_source):
        if candidate.is_file():
            if candidate.suffix.lower() in exts:
                return [str(candidate)], candidate
            with open(str(candidate), "r") as f:
                images = [line.strip() for line in f if line.strip()]
            if images:
                return images, candidate
        if candidate.is_dir():
            images = [str(path) for path in sorted(candidate.rglob("*")) if path.suffix.lower() in exts]
            if images:
                return images, candidate
    return [], None


def load_image(path, imgsz):
    try:
        import cv2

        image = cv2.imread(str(path))
        if image is None:
            raise ValueError("cv2 failed to read image")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (imgsz, imgsz))
    except Exception:
        from PIL import Image

        image = Image.open(str(path)).convert("RGB").resize((imgsz, imgsz))
        image = np.asarray(image)
    image = image.astype(np.float32) / 255.0
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(image).unsqueeze(0)


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def model_stats(model, weight_path):
    params = None
    try:
        params = int(sum(parameter.numel() for parameter in model.parameters()))
    except Exception:
        pass
    return {
        "params": params,
        "weight_size_mb": Path(weight_path).stat().st_size / (1024 * 1024),
    }


def benchmark(model, images, imgsz, device, warmup, benchmark_images, repeat):
    selected = images[:benchmark_images] * max(1, repeat)
    tensors = [load_image(path, imgsz).to(device) for path in selected]
    model.eval()
    with torch.no_grad():
        for tensor in tensors[:max(1, min(warmup, len(tensors)))]:
            model(tensor)
        sync_device(device)
        start = time.time()
        for tensor in tensors:
            model(tensor)
        sync_device(device)
    elapsed = time.time() - start
    return {
        "benchmark_images": min(len(images), benchmark_images),
        "timed_inferences": len(tensors),
        "total_time_s": elapsed,
        "latency_ms": elapsed * 1000.0 / len(tensors),
        "fps": len(tensors) / elapsed if elapsed > 0 else None,
    }


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(str(path), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def environment_info():
    info = {
        "platform": platform.platform(),
        "python": sys.version.replace("\n", " "),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["cuda_device"] = torch.cuda.get_device_name(0)
    return info


def main():
    os.environ.setdefault("OPENBLAS_CORETYPE", "ARMV8")
    args = parse_args()
    devices = resolve_devices(args.devices)
    names, weights = resolve_weights(args)
    images, image_source = resolve_images(args.images)
    if not images:
        tried = "\n".join("  - {}".format(path) for path in image_candidates(args.images))
        raise FileNotFoundError("No benchmark images found. Tried:\n{}".format(tried))

    rows = []
    details = {
        "environment": environment_info(),
        "image_source": str(image_source),
        "devices": [str(device) for device in devices],
        "models": [],
    }
    for device in devices:
        for name, weight in zip(names, weights):
            print("[Benchmark] device={} model={} weight={}".format(device, name, weight))
            model = torch.jit.load(str(weight), map_location=device)
            row = {
                "model": name,
                "weights": str(weight),
                "device": str(device),
                "imgsz": args.imgsz,
            }
            row.update(model_stats(model, weight))
            row.update(benchmark(model, images, args.imgsz, device, args.warmup, args.benchmark_images, args.repeat))
            rows.append(row)
            details["models"].append(row)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "tx2_benchmark_summary.csv"
    json_path = output_dir / "tx2_benchmark_detail.json"
    write_csv(csv_path, rows)
    with open(str(json_path), "w") as f:
        json.dump(details, f, indent=2)
    print("[Done] CSV: {}".format(csv_path))
    print("[Done] JSON: {}".format(json_path))


if __name__ == "__main__":
    main()
