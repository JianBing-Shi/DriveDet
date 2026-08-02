# Model-specific supervised training

All entry points default to `data/bdd100K`. The dataset directory must contain
`data.yaml`, `bdd100k.yaml`, or `dataset.yaml` in Ultralytics YOLO format.

```powershell
python src/rt_detr/train.py --epochs 100 --device 0
python src/yolo_world/train.py --epochs 100 --device 0
python src/d_fine/train.py --epochs 100 --device 0
```

RT-DETR and YOLO-World use Ultralytics checkpoints. Install their dependencies
with `pip install -r requirements-training.txt`.

D-FINE uses its official implementation. Clone the official repository into
`third_party/D-FINE`, install that repository's requirements, and then run the
model-specific command above. Its adapter converts YOLO detection labels under
`data/bdd100K` to COCO JSON inside `runs/d_fine` without changing the dataset.

Each command is a separate entry point. None imports or executes a project-root
`train.py`.
