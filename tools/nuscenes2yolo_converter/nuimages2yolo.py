import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = ROOT / "data/nuImages-v1.0-mini"
OUTPUT_ROOT = DATASET_ROOT
VERSION = "v1.0-mini"

COPY_IMAGES = False
MIN_BOX_SIZE = 2

CLASS_NAMES = ["vehicle", "pedestrian"]

VEHICLE_PREFIXES = (
    "vehicle.",
)
PEDESTRIAN_PREFIXES = (
    "human.pedestrian.",
)
IGNORED_VEHICLE_CATEGORIES = {
    "vehicle.ego",
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def category_to_class_id(category_name):
    if category_name in IGNORED_VEHICLE_CATEGORIES:
        return None
    if category_name.startswith(VEHICLE_PREFIXES):
        return 0
    if category_name.startswith(PEDESTRIAN_PREFIXES):
        return 1
    return None


def yolo_box_from_xyxy(box, width, height):
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = max(0.0, min(x1, width - 1.0))
    y1 = max(0.0, min(y1, height - 1.0))
    x2 = max(0.0, min(x2, width - 1.0))
    y2 = max(0.0, min(y2, height - 1.0))
    box_w = x2 - x1
    box_h = y2 - y1
    if box_w < MIN_BOX_SIZE or box_h < MIN_BOX_SIZE:
        return None
    x = x1 + box_w / 2.0
    y = y1 + box_h / 2.0
    return x / width, y / height, box_w / width, box_h / height


def write_data_yaml(output_root):
    yaml_text = (
        f"path: {output_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {CLASS_NAMES}\n"
    )
    (output_root / "data.yaml").write_text(yaml_text, encoding="utf-8")


def link_or_copy_image(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if COPY_IMAGES:
        shutil.copy2(src, dst)
    else:
        try:
            dst.symlink_to(src)
        except OSError:
            shutil.copy2(src, dst)


def main():
    metadata_root = DATASET_ROOT / VERSION
    output_root = OUTPUT_ROOT
    output_root.mkdir(parents=True, exist_ok=True)

    categories = {item["token"]: item["name"] for item in load_json(metadata_root / "category.json")}
    sample_data = {item["token"]: item for item in load_json(metadata_root / "sample_data.json")}
    annotations = load_json(metadata_root / "object_ann.json")

    anns_by_image = defaultdict(list)
    raw_counter = Counter()
    mapped_counter = Counter()
    for ann in annotations:
        category_name = categories[ann["category_token"]]
        class_id = category_to_class_id(category_name)
        raw_counter[category_name] += 1
        if class_id is None:
            continue
        anns_by_image[ann["sample_data_token"]].append((class_id, ann["bbox"], category_name))
        mapped_counter[CLASS_NAMES[class_id]] += 1

    converted_images = 0
    converted_labels = 0
    empty_images = 0

    for token, image in sample_data.items():
        if image.get("fileformat") not in {"jpg", "jpeg", "png"}:
            continue
        split = "val" if image.get("is_key_frame", True) else "train"
        image_path = DATASET_ROOT / image["filename"]
        if not image_path.exists():
            continue

        image_name = image_path.name
        out_image = output_root / "images" / split / image_name
        out_label = output_root / "labels" / split / f"{image_path.stem}.txt"

        lines = []
        for class_id, box, _ in anns_by_image.get(token, []):
            yolo_box = yolo_box_from_xyxy(box, image["width"], image["height"])
            if yolo_box is None:
                continue
            x, y, w, h = yolo_box
            lines.append(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

        link_or_copy_image(image_path.resolve(), out_image)
        out_label.parent.mkdir(parents=True, exist_ok=True)
        out_label.write_text("".join(lines), encoding="utf-8")
        converted_images += 1
        converted_labels += len(lines)
        if not lines:
            empty_images += 1

    write_data_yaml(output_root)

    summary = {
        "dataset": str(DATASET_ROOT),
        "output": str(output_root),
        "images": converted_images,
        "boxes": converted_labels,
        "empty_images": empty_images,
        "mapped_classes": dict(mapped_counter),
        "raw_categories": dict(raw_counter),
    }
    with open(output_root / "conversion_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
