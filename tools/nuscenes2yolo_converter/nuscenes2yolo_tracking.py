import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = ROOT / "data/nuScenes-v1.0-mini"
OUTPUT_ROOT = DATASET_ROOT
VERSION = "v1.0-mini"

COPY_IMAGES = False
MIN_BOX_SIZE = 2
CAMERA_CHANNELS = {
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
}

CLASS_NAMES = ["vehicle", "pedestrian"]


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def category_to_class_id(category_name):
    if category_name.startswith("vehicle.") and category_name != "vehicle.ego":
        return 0
    if category_name.startswith("human.pedestrian."):
        return 1
    return None


def quaternion_rotation_matrix(q):
    w, x, y, z = [float(v) for v in q]
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def transform_points(points, translation, rotation, inverse=False):
    rot = quaternion_rotation_matrix(rotation)
    trans = np.array(translation, dtype=np.float64).reshape(3, 1)
    if inverse:
        return rot.T @ (points - trans)
    return rot @ points + trans


def box_corners(center, size, rotation):
    width, length, height = [float(v) for v in size]
    x = length / 2.0
    y = width / 2.0
    z = height / 2.0
    corners = np.array(
        [
            [x, x, x, x, -x, -x, -x, -x],
            [y, -y, -y, y, y, -y, -y, y],
            [z, z, -z, -z, z, z, -z, -z],
        ],
        dtype=np.float64,
    )
    return transform_points(corners, center, rotation)


def project_3d_box_to_2d(annotation, sample_data, ego_pose, calibrated_sensor):
    corners = box_corners(annotation["translation"], annotation["size"], annotation["rotation"])
    corners = transform_points(corners, ego_pose["translation"], ego_pose["rotation"], inverse=True)
    corners = transform_points(
        corners,
        calibrated_sensor["translation"],
        calibrated_sensor["rotation"],
        inverse=True,
    )

    in_front = corners[2, :] > 0.1
    if not np.any(in_front):
        return None

    corners = corners[:, in_front]
    intrinsic = np.array(calibrated_sensor["camera_intrinsic"], dtype=np.float64)
    projected = intrinsic @ corners
    projected = projected[:2, :] / projected[2:3, :]

    x1 = max(0.0, float(projected[0, :].min()))
    y1 = max(0.0, float(projected[1, :].min()))
    x2 = min(float(sample_data["width"] - 1), float(projected[0, :].max()))
    y2 = min(float(sample_data["height"] - 1), float(projected[1, :].max()))

    if x2 <= x1 or y2 <= y1:
        return None
    if x2 - x1 < MIN_BOX_SIZE or y2 - y1 < MIN_BOX_SIZE:
        return None
    return x1, y1, x2, y2


def yolo_box_from_xyxy(box, width, height):
    x1, y1, x2, y2 = box
    box_w = x2 - x1
    box_h = y2 - y1
    x = x1 + box_w / 2.0
    y = y1 + box_h / 2.0
    return x / width, y / height, box_w / width, box_h / height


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


def frame_name(frame_id, image_path):
    return f"{frame_id:06d}{image_path.suffix.lower()}"


def main():
    metadata_root = DATASET_ROOT / VERSION
    output_root = OUTPUT_ROOT
    output_root.mkdir(parents=True, exist_ok=True)

    scenes = load_json(metadata_root / "scene.json")
    samples = {item["token"]: item for item in load_json(metadata_root / "sample.json")}
    sample_data = load_json(metadata_root / "sample_data.json")
    annotations = load_json(metadata_root / "sample_annotation.json")
    instances = {item["token"]: item for item in load_json(metadata_root / "instance.json")}
    categories = {item["token"]: item["name"] for item in load_json(metadata_root / "category.json")}
    sensors = {item["token"]: item for item in load_json(metadata_root / "sensor.json")}
    calibrated_sensors = {item["token"]: item for item in load_json(metadata_root / "calibrated_sensor.json")}
    ego_poses = {item["token"]: item for item in load_json(metadata_root / "ego_pose.json")}

    sample_order = {}
    sample_to_scene = {}
    for scene_index, scene in enumerate(scenes):
        split = "val" if scene_index == len(scenes) - 1 else "train"
        token = scene["first_sample_token"]
        frame_id = 1
        while token:
            sample_order[token] = (scene["name"], frame_id, split)
            sample_to_scene[token] = scene["name"]
            token = samples[token]["next"]
            frame_id += 1

    anns_by_sample = defaultdict(list)
    raw_counter = Counter()
    mapped_counter = Counter()
    for ann in annotations:
        instance = instances[ann["instance_token"]]
        category_name = categories[instance["category_token"]]
        raw_counter[category_name] += 1
        class_id = category_to_class_id(category_name)
        if class_id is None:
            continue
        anns_by_sample[ann["sample_token"]].append((class_id, ann, category_name))
        mapped_counter[CLASS_NAMES[class_id]] += 1

    camera_data = []
    for item in sample_data:
        sensor = sensors[calibrated_sensors[item["calibrated_sensor_token"]]["sensor_token"]]
        if sensor["modality"] == "camera" and sensor["channel"] in CAMERA_CHANNELS and item.get("is_key_frame", False):
            camera_data.append((item["sample_token"], sensor["channel"], item))
    camera_data.sort(key=lambda x: (sample_to_scene.get(x[0], ""), x[1], samples[x[0]]["timestamp"]))

    track_ids = {}
    next_track_id = 1
    mot_rows = defaultdict(list)
    mot_summary_rows = defaultdict(list)

    converted_images = 0
    converted_boxes = 0
    empty_images = 0

    for sample_token, channel, image_info in camera_data:
        scene_name, frame_id, split = sample_order[sample_token]
        image_path = DATASET_ROOT / image_info["filename"]
        if not image_path.exists():
            continue

        sequence = f"{scene_name}_{channel}"
        out_name = frame_name(frame_id, image_path)
        out_image = output_root / "images" / split / sequence / out_name
        out_label = output_root / "labels" / split / sequence / f"{Path(out_name).stem}.txt"

        ego_pose = ego_poses[image_info["ego_pose_token"]]
        calibrated_sensor = calibrated_sensors[image_info["calibrated_sensor_token"]]

        yolo_lines = []
        for class_id, ann, _ in anns_by_sample.get(sample_token, []):
            box = project_3d_box_to_2d(ann, image_info, ego_pose, calibrated_sensor)
            if box is None:
                continue

            if ann["instance_token"] not in track_ids:
                track_ids[ann["instance_token"]] = next_track_id
                next_track_id += 1
            track_id = track_ids[ann["instance_token"]]

            x, y, w, h = yolo_box_from_xyxy(box, image_info["width"], image_info["height"])
            yolo_lines.append(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

            x1, y1, x2, y2 = box
            mot_row = [
                frame_id,
                track_id,
                round(x1, 3),
                round(y1, 3),
                round(x2 - x1, 3),
                round(y2 - y1, 3),
                1,
                class_id,
                1,
                -1,
            ]
            mot_rows[(split, sequence)].append(mot_row)
            mot_summary_rows[split].append([sequence, *mot_row])

        link_or_copy_image(image_path.resolve(), out_image)
        out_label.parent.mkdir(parents=True, exist_ok=True)
        out_label.write_text("".join(yolo_lines), encoding="utf-8")

        converted_images += 1
        converted_boxes += len(yolo_lines)
        if not yolo_lines:
            empty_images += 1

    for (split, sequence), rows in mot_rows.items():
        gt_dir = output_root / "mot_gt" / split / sequence / "gt"
        gt_dir.mkdir(parents=True, exist_ok=True)
        rows.sort(key=lambda row: (row[0], row[1]))
        with open(gt_dir / "gt.txt", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(",".join(str(value) for value in row) + "\n")

    for split, rows in mot_summary_rows.items():
        summary_dir = output_root / "mot_gt" / split
        summary_dir.mkdir(parents=True, exist_ok=True)
        rows.sort(key=lambda row: (row[0], row[1], row[2]))
        with open(summary_dir / "MOT_GT.txt", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(",".join(str(value) for value in row) + "\n")

    write_data_yaml(output_root)

    summary = {
        "dataset": str(DATASET_ROOT),
        "output": str(output_root),
        "images": converted_images,
        "boxes": converted_boxes,
        "empty_images": empty_images,
        "tracks": len(track_ids),
        "mot_sequences": len(mot_rows),
        "mapped_classes": dict(mapped_counter),
        "raw_categories": dict(raw_counter),
        "note": "nuScenes 3D boxes were projected to camera planes to create 2D labels.",
    }
    with open(output_root / "conversion_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
