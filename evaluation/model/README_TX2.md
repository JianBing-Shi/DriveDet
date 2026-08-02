# Jetson TX2 Model Benchmark

This folder is the complete TX2 benchmark package. Copy the whole `model` folder to the Jetson TX2 and run commands from inside it.

Confirmed target environment:

```text
NVIDIA Jetson TX2
L4T R32.7.6
CUDA 10.2
Python 3.6.9
aarch64
```

## Folder Layout

```text
model/
|-- benchmark.py
|-- requirements_tx2.txt
|-- README_TX2.md
|-- weights_torchscript/
|   |-- MGD-only-best.torchscript.pt
|   |-- student_CA-best.torchscript.pt
|   |-- student_ECA-best.torchscript.pt
|   |-- student_EMA-best.torchscript.pt
|   |-- student_SimAM-best.torchscript.pt
|   `-- YOLOv11n-best.torchscript.pt
|-- data/
|   `-- nuImages-v1.0-mini/images/
`-- results/
```

Only `benchmark.py` is the test script. Do not run the old Ultralytics `.pt` evaluation script on TX2.

## Dependencies

Do not install `torch`, `torchvision`, or `opencv-python` from normal PyPI on TX2. Use NVIDIA Jetson-compatible PyTorch and JetPack/system OpenCV.

Install helper dependencies:

```bash
export OPENBLAS_CORETYPE=ARMV8
python3 -m pip install -r requirements_tx2.txt
```

If `cv2` is missing:

```bash
sudo apt-get update
sudo apt-get install -y python3-opencv
```

## Environment Check

```bash
python3 --version
python3 -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
python3 -c "import cv2; print(cv2.__version__)"
```

## Run Both CPU And GPU

From inside the copied `model` folder:

```bash
export OPENBLAS_CORETYPE=ARMV8
python3 benchmark.py --devices cpu cuda --imgsz 640 --benchmark-images 50 --warmup 10 --repeat 3
```

If CUDA is unavailable, the script will skip GPU and still run CPU.

## Run CPU Only

```bash
python3 benchmark.py --devices cpu --imgsz 640 --benchmark-images 50 --warmup 10 --repeat 3
```

## Run GPU Only

```bash
python3 benchmark.py --devices cuda --imgsz 640 --benchmark-images 50 --warmup 10 --repeat 3
```

## Outputs

```text
results/tx2_benchmark_summary.csv
results/tx2_benchmark_detail.json
```

Key columns:

```text
model
device
params
weight_size_mb
benchmark_images
timed_inferences
total_time_s
latency_ms
fps
```
