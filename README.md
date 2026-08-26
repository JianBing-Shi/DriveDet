# DICER: Detector--Tracker Integration Compatibility Evaluation for Reliable Vehicle-Camera Perception

### [Paper](paper/DICER.pdf) | [Source](paper/DICER.tex) | [Repository](https://github.com/JianBing-Shi/DICER)

> **DICER: Detector--Tracker Integration Compatibility Evaluation for Reliable Vehicle-Camera Perception**  
> Jialiang Shi, Xiaoyan Jiang, and Gaojian Li

![DICER workflow](paper/Image/dicer_protocol_flow.png)

DICER is a diagnostic framework for evaluating whether a detector output stream remains compatible with a declared, unchanged tracking-by-detection backend. It separates pre-association evidence from post-association trajectory errors and uses controlled replay to isolate tracker sensitivity to box geometry and confidence scores.

The vehicle-camera case study covers BDD100K, KITTI, nuImages, and nuScenes; ByteTrack, SORT, and BoT-SORT; and vehicle/pedestrian classes. DICER reports image accuracy, coverage, ambiguity, temporal stability, trajectory metrics, replay sensitivity, and embedded-device cost.

## Quick start

```bash
git clone --recurse-submodules https://github.com/JianBing-Shi/DICER.git
cd DICER

conda create -n DICER python=3.10
conda activate DICER

# Install the PyTorch build matching your CUDA environment first.
python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
python -m pip install -r requirements.txt
```

If the repository was cloned without submodules:

```bash
git submodule update --init --recursive
```

For CPU-only execution or another CUDA version, select the correct PyTorch wheel from the [official installation guide](https://pytorch.org/get-started/locally/). CUDA is recommended for training and full evaluation; CPU execution is suitable for smoke tests.

## Data preparation

Download the source datasets from their official websites. Dataset licenses,
accounts, and access procedures are managed by the respective providers.

1. [BDD100K](https://bair.berkeley.edu/blog/2018/05/30/bdd/)  
   Download the 100K images and detection labels. The repository provides
   `tools/bdd100k2yolo_converter/bdd100k2yolo.py` for mapping the supported
   road-user categories to the DICER two-class YOLO format.
2. [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d)  
   Download the object-detection left color images and training labels. Use
   `tools/kitti2yolo_converter/kitti2yolo.py` to generate two-class YOLO
   annotations.
3. [nuScenes and nuImages](https://www.nuscenes.org/download)  
   Download nuImages for image-level evaluation and nuScenes for continuous
   camera sequences. The provided converters generate YOLO labels, sequence
   folders, and MOTChallenge ground truth.

After extracting the official archives, arrange the raw files under `data/`
and run the appropriate conversion tools from the repository root:

```bash
conda activate DICER

# BDD100K: edit imgRootPath and labelPath in the script first.
python tools/bdd100k2yolo_converter/bdd100k2yolo.py

# KITTI: edit KITTI_IMG_DIR, KITTI_LBL_DIR, and YOLO_OUT_DIR if needed.
python tools/kitti2yolo_converter/kitti2yolo.py

# nuImages: expects data/nuImages-v1.0-mini and writes data.yaml/YOLO labels.
python tools/nuscenes2yolo_converter/nuimages2yolo.py

# nuScenes: expects data/nuScenes-v1.0-mini and creates sequence images,
# YOLO labels, and mot_gt/<split>/<sequence>/gt/gt.txt.
python tools/nuscenes2yolo_converter/nuscenes2yolo_tracking.py
```

The BDD100K and KITTI converters contain editable path constants near their
`__main__` blocks. The nuImages and nuScenes converters resolve paths from the
repository root. By default, they create symbolic links for images when the
operating system permits it and fall back to copying otherwise.

The converted layout should be:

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

All converters use the paper's unified mapping: `vehicle` is class 0 and
`pedestrian` is class 1. Inspect each generated `conversion_summary.json`
where available before starting evaluation. The detection YAML files must
point to the converted dataset root and declare:

```yaml
names: [vehicle, pedestrian]
```

## DICER evaluations

All commands below are run from the repository root. Outputs are written under `evaluation/results/`.

### 1. Train the YOLO11-derived detectors

Set the dataset YAML, checkpoints, device, batch size, output directories, and pruning/distillation parameters in `train.py`. The configured stages are base training, constraint training, structured pruning, fine-tuning, and representation recovery with MGD or attention.

```bash
conda activate DICER
python train.py
```

### 2. Evaluate image-level detection

```bash
python evaluation/evaluate_detecting.py \
  --data data/nuImages-v1.0-mini/data.yaml \
  --weights runs/detect/student+ECA/weights/best.pt \
  --names YOLO11n-ECA \
  --device auto --split val --imgsz 640 --batch 32
```

Run `python evaluation/evaluate_detecting.py` without `--weights` to evaluate all available default checkpoints. Add `--no-benchmark` to skip latency profiling.

Outputs:

- `evaluation/results/Detecting/detection_summary.csv`
- `evaluation/results/Detecting/detection_detail.json`

### 3. Evaluate fixed trackers

Run a five-frame smoke test first:

```bash
python evaluation/evaluate_tracking.py --smoke-test --force-run
```

Run all configured detector--tracker paths:

```bash
python evaluation/evaluate_tracking.py --force-run
```

Or evaluate selected checkpoints:

```bash
python evaluation/evaluate_tracking.py \
  --weights runs/detect/student+ECA/weights/best.pt \
  --names YOLO11n-ECA \
  --trackers ByteTrack SORT BoT-SORT \
  --source data/nuScenes-v1.0-mini/images/val \
  --gt data/nuScenes-v1.0-mini/mot_gt/val \
  --force-run
```

The evaluator exports MOTA, IDF1, HOTA, IDSW, FP, FN, FPS, and execution metadata to `evaluation/results/tracking/`. Without `--force-run`, compatible saved outputs may be restored.

### 4. Compute interface metrics

Each raw-detection directory must contain one CSV per sequence with these columns:

```text
frame,class_id,confidence,x,y,width,height
```

Run all available paper configurations:

```bash
python evaluation/evaluate_interface.py
```

Or provide named detection directories:

```bash
python evaluation/evaluate_interface.py \
  --detections YOLO11n=path/to/YOLO11n YOLO11n-ECA=path/to/YOLO11n-ECA \
  --gt data/nuScenes-v1.0-mini/mot_gt/val
```

The exported evidence includes GT coverage, unmatched candidates, raw-box jitter, localization-residual change, confidence variation, and all/common/model-specific support. Outputs are stored in `evaluation/results/interface/`.

### 5. Analyze controlled replay

The default input is:

```text
evaluation/results/raw_detection_replay_unified/replay_metrics_by_sequence.csv
```

It must contain aligned detector, tracker, sequence, control, and intervention rows.

```bash
python evaluation/evaluate_replay.py
```

The script reports paired changes, paired t-tests, Wilcoxon signed-rank checks, and Holm-adjusted results in `evaluation/results/replay_analysis/`. The historical tracking matrix remains descriptive because it does not share one controlled paired execution path.

<details>
<summary><strong>Jetson TX2 benchmark</strong></summary>

Install a Jetson-compatible PyTorch build, then copy `evaluation/edge device evaluation/`, TorchScript weights, and evaluation images to the device:

```bash
cd "evaluation/edge device evaluation"
python3 -m pip install -r requirements_tx2.txt
python3 benchmark.py --devices cpu cuda --imgsz 640 \
  --benchmark-images 50 --warmup 10 --repeat 3
```

See [`README_TX2.md`](evaluation/edge%20device%20evaluation/README_TX2.md) for device-specific setup and output definitions.

</details>

<!-- ## Citation

If you use DICER in your research, please cite the manuscript:

```bibtex
@article{shi2026dicer,
  title   = {{DICER}: Detector--Tracker Integration Compatibility Evaluation for Reliable Vehicle-Camera Perception},
  author  = {Shi, Jialiang and Jiang, Xiaoyan and Li, Gaojian},
  year    = {2026}
}
```

The venue, volume, pages, and DOI should be added after publication. -->

## License
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Acknowledgements

We would like to thank the authors of the following open-source repositories for their valuable contributions, which have inspired or supported this work:

- [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- [garlic-byte/yolov11_prune_distillation_v2](https://github.com/garlic-byte/yolov11_prune_distillation_v2)
- [FoundationVision/ByteTrack](https://github.com/FoundationVision/ByteTrack)
- [nwojke/deep_sort](https://github.com/nwojke/deep_sort)
- [abewley/sort](https://github.com/abewley/sort)
- [Peterande/D-FINE](https://github.com/Peterande/D-FINE)

We deeply appreciate the efforts of the research community in releasing high-quality codebases.
