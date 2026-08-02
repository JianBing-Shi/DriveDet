# Evaluation Scripts

This directory contains reusable scripts for paper experiments.

## Environment

Use the `CarDetector` environment for this project:

```powershell
conda activate CarDetector
pip install -r requirements.txt
```

The scripts import YOLO the same way as `train.py`:

```python
from src.ultralytics import YOLO
```

## Detection Evaluation

Edit the configuration block at the top of `evaluation/evaluate_detection.py`, then run:

```powershell
python evaluation/evaluate_detection.py
```

The script currently evaluates:

- `runs/detect/train/weights/best.pt`
- `runs/detect/Constraint/weights/best.pt`
- `runs/detect/finetune/weights/best.pt`
- `runs/detect/student/weights/best.pt`

Key settings live in the script:

- `DATA_PATH`
- `MODELS`
- `SPLIT`
- `DEVICE`
- `RUN_BENCHMARK`

Outputs:

- `evaluation/results/detection_summary.csv`
- `evaluation/results/detection_detail.json`

Recommended paper columns:

- `precision`
- `recall`
- `map50`
- `map50_95`
- `params`
- `flops_g`
- `weight_size_mb`
- `latency_ms`
- `fps`

## Tracking Export

Run ByteTrack or BoT-SORT and export MOT-format tracking results:

```powershell
python evaluation/evaluate_tracking.py `
  --weights runs/detect/student/weights/best.pt `
  --source path/to/video.mp4 `
  --tracker bytetrack.yaml `
  --classes 0 `
  --imgsz 640 `
  --device 0
```

```powershell
python evaluation/evaluate_tracking.py `
  --weights runs/detect/student/weights/best.pt `
  --source path/to/video.mp4 `
  --tracker botsort.yaml `
  --classes 0 `
  --imgsz 640 `
  --device 0
```

Outputs:

- `evaluation/results/tracking/<source>_<tracker>.txt`
- `evaluation/results/tracking/<source>_<tracker>_summary.csv`

The `.txt` file follows MOTChallenge format:

```text
frame,id,x,y,w,h,score,class,-1,-1
```

When MOT ground-truth annotations are available, use the exported files with TrackEval or motmetrics to report MOTA, IDF1, HOTA, IDS, FP, FN and FPS.
