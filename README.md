# DriveDet: A Multidimensional Evaluation of Detector--Tracker Adaptation for Vehicle-Camera Perception

DriveDet is an experimental framework for studying detector--tracker adaptation in vehicle-camera perception. It provides a YOLO-based model-compression pipeline and evaluation tools for detection accuracy, tracking quality, computational complexity, inference speed, and edge-device performance.

The current benchmark covers:

- **Datasets:** BDD100K, KITTI, nuImages, and nuScenes.
- **Detection:** training, structured pruning, fine-tuning, knowledge distillation, and attention modules.
- **Tracking:** ByteTrack, SORT, and BoT-SORT.
- **Metrics:** precision, recall, mAP, parameters, FLOPs, latency, FPS, MOTA, IDF1, ID switches, and HOTA.
- **Edge deployment:** CPU and CUDA TorchScript benchmarking on NVIDIA Jetson TX2.

## Installation

Python 3.10 is recommended. Clone the repository with its tracker and detector submodules, then create a Conda environment:

```bash
git clone --recurse-submodules https://github.com/JianBing-Shi/DriveDet.git
cd DriveDet
conda create -n DriveDet python=3.10
conda activate DriveDet
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
pip install -r requirements.txt
```

If the repository was cloned without `--recurse-submodules`, initialize the dependencies separately:

```bash
git submodule update --init --recursive
```

Select a CUDA-specific PyTorch wheel from the [official installation guide](https://pytorch.org/get-started/locally/) when required by your system.

## Dataset Preparation

Download BDD100K, KITTI, nuImages, and nuScenes from their official sources and place the converted data under `data/`. The evaluation scripts expect the following layout:

```text
data/
|-- bdd100k/
|   |-- data.yaml
|   |-- images/{train,val,test}/
|   `-- labels/{train,val,test}/
|-- kitti/
|-- nuImages-v1.0-mini/
|   |-- data.yaml
|   `-- images/{train,val,test}/
`-- nuScenes-v1.0-mini/
    |-- images/val/<sequence>/
    `-- mot_gt/val/<sequence>/gt/gt.txt
```

Dataset YAML files use two unified classes: `vehicle` (class 0) and `pedestrian` (class 1). Update each YAML file's `path` field if the dataset is stored elsewhere. The tracking evaluator expects annotations in MOTChallenge text format.

## Training

The pipeline in `train.py` contains five stages:

1. Train a YOLO11 detector on the target dataset.
2. Apply constraint training to learn a pruning-friendly representation.
3. Perform structured detector pruning at the configured pruning rate.
4. Fine-tune the pruned model to recover accuracy.
5. Distill a teacher model into the pruned student and add an attention module.

Before running, edit the configuration block at the top of `train.py` to set the dataset YAML, checkpoints, output paths, pruning rate, GPU, batch size, and other hyperparameters. Then uncomment the stage to execute in the `if __name__ == '__main__':` block. The stages are dependent and should normally be run in order.

```bash
python train.py
```

The repository is currently configured for the final distillation stage with an ECA-enhanced student. Training artifacts are written under `runs/detect/`; ensure that each stage's required input checkpoint exists before starting it.

## Evaluation

### Detection

`evaluation/evaluate_detecting.py` evaluates accuracy and model complexity and can benchmark latency and FPS. Its default dataset is `data/nuImages-v1.0-mini/data.yaml`.

Evaluate one checkpoint:

```bash
python evaluation/evaluate_detecting.py \
  --weights runs/detect/student+ECA/weights/best.pt \
  --names DriveDet-ECA \
  --device 0 --split val --imgsz 640 --batch 32
```

Evaluate all checkpoints configured in the script:

```bash
python evaluation/evaluate_detecting.py --device auto
```

Use `--no-benchmark` to skip latency profiling. Results are exported to `evaluation/results/Detecting/detection_summary.csv` and `detection_detail.json`.

### Multi-Object Tracking

The tracking evaluator combines the configured detectors with ByteTrack, SORT, and BoT-SORT, then reports MOTA, IDF1, ID switches, HOTA, and FPS. Run a five-frame sanity check first:

```bash
python evaluation/evaluate_tracking.py --smoke-test --force-run
```

Run the complete evaluation with the default nuScenes paths:

```bash
python evaluation/evaluate_tracking.py --force-run
```

Custom sequence and annotation locations can be supplied with `--source` and `--gt`. Results are written to `evaluation/results/tracking/`. Detector checkpoints and experiment names are defined in `EXPERIMENTS` near the top of the script.

### Jetson TX2 Benchmark

The edge benchmark uses exported TorchScript weights to measure CPU/GPU latency and throughput. Copy `evaluation/edge device evaluation/`, the `weights_torchscript/` directory, and evaluation images to the Jetson. After installing a Jetson-compatible PyTorch build, run:

```bash
cd "evaluation/edge device evaluation"
python3 -m pip install -r requirements_tx2.txt
python3 benchmark.py --devices cpu cuda --imgsz 640 \
  --benchmark-images 50 --warmup 10 --repeat 3
```

Detailed setup and output descriptions are available in [`evaluation/edge device evaluation/README_TX2.md`](evaluation/edge%20device%20evaluation/README_TX2.md).

## Acknowledgements
## License
