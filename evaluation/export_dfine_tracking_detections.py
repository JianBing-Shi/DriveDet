"""Export D-FINE detections for the common nuScenes-mini tracking evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DFINE = ROOT / "3rdparty/third_party/D-FINE"
sys.path.insert(0, str(DFINE))

from src.core import YAMLConfig


CONFIG = ROOT / "evaluation/dfine_complexity_bdd100k_no_pretrain.yml"
WEIGHTS = ROOT / "runs/d_fine/bdd100k_finetune/best_stg1.pth"
SOURCE = ROOT / "data/nuScenes-v1.0-mini/images/val"
OUTPUT = ROOT / "evaluation/results/external_baselines/dfine_tracking_detections"
CONF = 0.25


class InferenceModel(nn.Module):
    def __init__(self, config: YAMLConfig):
        super().__init__()
        self.model = config.model.deploy()
        self.postprocessor = config.postprocessor.deploy()

    def forward(self, images, sizes):
        return self.postprocessor(self.model(images), sizes)


def main() -> None:
    cfg = YAMLConfig(str(CONFIG), resume=str(WEIGHTS))
    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    state = checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]
    cfg.model.load_state_dict(state)
    device = torch.device("cuda")
    model = InferenceModel(cfg).to(device).eval()
    preprocess = transforms.Compose([transforms.Resize((640, 640)), transforms.ToTensor()])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for sequence in sorted(path for path in SOURCE.iterdir() if path.is_dir()):
            frames = []
            for image_path in sorted(path for path in sequence.iterdir() if path.is_file()):
                image = Image.open(image_path).convert("RGB")
                width, height = image.size
                tensor = preprocess(image).unsqueeze(0).to(device)
                size = torch.tensor([[width, height]], device=device)
                labels, boxes, scores = model(tensor, size)
                keep = (scores[0] >= CONF) & (labels[0] >= 0) & (labels[0] <= 1)
                detections = []
                for label, box, score in zip(labels[0][keep], boxes[0][keep], scores[0][keep]):
                    detections.append([*map(float, box.tolist()), float(score), int(label)])
                frames.append({"image": image_path.name, "detections": detections})
            destination = OUTPUT / f"{sequence.name}.json"
            destination.write_text(json.dumps(frames), encoding="utf-8")
            print(f"Saved {sequence.name}: {len(frames)} frames", flush=True)


if __name__ == "__main__":
    main()
