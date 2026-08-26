"""Evaluate detector outputs at the detector--tracker interface.

The implementation follows the definitions in the DICER paper.  Detections
are matched to same-class annotations with Hungarian assignment, and matches
below the declared IoU threshold are rejected.  The exported tables report
coverage, unmatched candidates, and temporal stability on all, common, and
model-specific support.

Raw detection CSV files must contain one file per sequence and the columns
``frame,class_id,confidence,x,y,width,height``.  Ground truth uses the usual
MOT layout ``<gt-root>/<sequence>/gt/gt.txt``.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GT_ROOT = ROOT / "data/nuScenes-v1.0-mini/mot_gt/val"
DEFAULT_OUTPUT_DIR = ROOT / "evaluation/results/interface"
DEFAULT_DETECTION_ROOTS = {
    "YOLO11n": ROOT / "evaluation/results/raw_detection_stability/raw_detections/YOLO11n",
    "YOLO11n-MGD": ROOT / "evaluation/results/raw_detection_stability/raw_detections/MGD-only",
    "YOLO11n-CA": ROOT / "evaluation/results/raw_detection_stability/raw_detections/CA",
    "YOLO11n-ECA": ROOT / "evaluation/results/raw_detection_stability/raw_detections/ECA",
    "YOLO11n-SimAM": ROOT / "evaluation/results/raw_detection_stability/raw_detections/SimAM",
    "RT-DETR-L": ROOT / "evaluation/results/external_interface_metrics/raw_detections/RT-DETR-L",
    "YOLO-World-v2": ROOT / "evaluation/results/external_interface_metrics/raw_detections/YOLO-World-v2",
    "D-FINE-L": ROOT / "evaluation/results/external_interface_metrics/raw_detections/D-FINE-L",
    "YOLO26n": ROOT / "evaluation/results/external_interface_metrics/raw_detections/YOLO26n",
}
DEFAULT_CLASSES = (0, 1)
DEFAULT_CONFIDENCE = 0.25
DEFAULT_MATCH_IOU = 0.50


@dataclass(frozen=True)
class Object:
    identity: int
    class_id: int
    score: float
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class Match:
    gt_box: tuple[float, float, float, float]
    detection_box: tuple[float, float, float, float]
    score: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute the pre-association interface metrics reported by DICER."
    )
    parser.add_argument(
        "--detections",
        nargs="+",
        metavar="NAME=DIR",
        help="Named raw-detection directories. Defaults to every available paper model.",
    )
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT_ROOT, help="MOT ground-truth root.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--match-iou", type=float, default=DEFAULT_MATCH_IOU)
    parser.add_argument("--classes", type=int, nargs="+", default=list(DEFAULT_CLASSES))
    return parser.parse_args()


def parse_detection_roots(values: list[str] | None) -> dict[str, Path]:
    if values is None:
        roots = {name: path for name, path in DEFAULT_DETECTION_ROOTS.items() if path.is_dir()}
        if not roots:
            raise FileNotFoundError("No default raw-detection directories were found.")
        return roots

    roots = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected NAME=DIR, received: {value}")
        name, directory = value.split("=", 1)
        if not name.strip():
            raise ValueError(f"Model name is empty in: {value}")
        roots[name.strip()] = Path(directory).expanduser().resolve()
    return roots


def iou_xywh(first: tuple[float, ...], second: tuple[float, ...]) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    intersection_width = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    intersection_height = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    intersection = intersection_width * intersection_height
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0.0 else 0.0


def localization_residual(
    ground_truth: tuple[float, float, float, float],
    detection: tuple[float, float, float, float],
) -> np.ndarray:
    gx, gy, gw, gh = ground_truth
    dx, dy, dw, dh = detection
    if min(gw, gh, dw, dh) <= 0.0:
        return np.full(4, np.nan)
    return np.asarray(
        [
            ((dx + dw / 2.0) - (gx + gw / 2.0)) / gw,
            ((dy + dh / 2.0) - (gy + gh / 2.0)) / gh,
            np.log(dw / gw),
            np.log(dh / gh),
        ],
        dtype=float,
    )


def read_ground_truth(path: Path, classes: set[int]) -> dict[int, list[Object]]:
    frames: dict[int, list[Object]] = defaultdict(list)
    if not path.is_file():
        raise FileNotFoundError(f"Ground-truth file not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if not row:
                continue
            class_id = int(float(row[7])) if len(row) > 7 else 0
            if class_id not in classes:
                continue
            frames[int(float(row[0]))].append(
                Object(
                    identity=int(float(row[1])),
                    class_id=class_id,
                    score=1.0,
                    box=tuple(float(value) for value in row[2:6]),
                )
            )
    return frames


def read_detections(
    path: Path, classes: set[int], confidence: float
) -> dict[int, list[Object]]:
    frames: dict[int, list[Object]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            class_id = int(row["class_id"])
            score = float(row["confidence"])
            if class_id not in classes or score < confidence:
                continue
            frames[int(row["frame"])].append(
                Object(
                    identity=index,
                    class_id=class_id,
                    score=score,
                    box=tuple(float(row[key]) for key in ("x", "y", "width", "height")),
                )
            )
    return frames


def match_frame(
    annotations: list[Object], detections: list[Object], classes: set[int], threshold: float
) -> list[tuple[Object, Object]]:
    matches = []
    for class_id in sorted(classes):
        gt_class = [item for item in annotations if item.class_id == class_id]
        det_class = [item for item in detections if item.class_id == class_id]
        if not gt_class or not det_class:
            continue
        costs = np.asarray(
            [[1.0 - iou_xywh(gt.box, det.box) for det in det_class] for gt in gt_class],
            dtype=float,
        )
        rows, columns = linear_sum_assignment(costs)
        matches.extend(
            (gt_class[row], det_class[column])
            for row, column in zip(rows, columns)
            if 1.0 - costs[row, column] >= threshold
        )
    return matches


def evaluate_model(
    name: str,
    detection_dir: Path,
    gt_root: Path,
    classes: set[int],
    confidence: float,
    match_iou: float,
) -> dict:
    files = sorted(detection_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No per-sequence CSV files found in: {detection_dir}")

    matched: dict[tuple[str, int, int, int], Match] = {}
    ground_truth_total = detection_total = 0
    sequence_names = []
    for detection_path in files:
        sequence = detection_path.stem
        sequence_names.append(sequence)
        ground_truth = read_ground_truth(gt_root / sequence / "gt" / "gt.txt", classes)
        detections = read_detections(detection_path, classes, confidence)
        for frame in sorted(set(ground_truth) | set(detections)):
            annotations = ground_truth.get(frame, [])
            candidates = detections.get(frame, [])
            ground_truth_total += len(annotations)
            detection_total += len(candidates)
            for annotation, detection in match_frame(annotations, candidates, classes, match_iou):
                matched[(sequence, annotation.identity, annotation.class_id, frame)] = Match(
                    annotation.box, detection.box, detection.score
                )

    adjacent = {}
    for key, current in matched.items():
        sequence, identity, class_id, frame = key
        previous = matched.get((sequence, identity, class_id, frame - 1))
        if previous is None:
            continue
        previous_residual = localization_residual(previous.gt_box, previous.detection_box)
        current_residual = localization_residual(current.gt_box, current.detection_box)
        adjacent[(sequence, identity, class_id, frame - 1, frame)] = {
            "jitter": 1.0 - iou_xywh(previous.detection_box, current.detection_box),
            "localization_delta": float(np.linalg.norm(current_residual - previous_residual)),
            "confidence_delta": abs(current.score - previous.score),
        }

    return {
        "model": name,
        "sequences": sequence_names,
        "ground_truth_boxes": ground_truth_total,
        "raw_detections": detection_total,
        "matched_detections": len(matched),
        "adjacent": adjacent,
    }


def mean_metric(values: dict, keys: set, metric: str) -> float:
    samples = np.asarray([values[key][metric] for key in keys], dtype=float)
    return float(np.nanmean(samples)) if len(samples) else float("nan")


def build_tables(evaluated: list[dict]) -> tuple[list[dict], list[dict]]:
    support_sets = [set(item["adjacent"]) for item in evaluated]
    common_support = set.intersection(*support_sets)
    union_support = set.union(*support_sets)
    summary_rows, support_rows = [], []

    for item, all_support in zip(evaluated, support_sets):
        model_only = all_support - common_support
        excluded = union_support - all_support
        base = {
            "model": item["model"],
            "sequences": len(item["sequences"]),
            "ground_truth_boxes": item["ground_truth_boxes"],
            "raw_detections": item["raw_detections"],
            "matched_detections": item["matched_detections"],
            "gt_coverage": item["matched_detections"] / item["ground_truth_boxes"],
            "unmatched_candidates": item["raw_detections"] - item["matched_detections"],
        }
        row = dict(base)
        for label, keys in (("all", all_support), ("common", common_support)):
            row[f"n_{label}"] = len(keys)
            row[f"j_{label}"] = mean_metric(item["adjacent"], keys, "jitter")
            row[f"localization_delta_{label}"] = mean_metric(
                item["adjacent"], keys, "localization_delta"
            )
            row[f"confidence_delta_{label}"] = mean_metric(
                item["adjacent"], keys, "confidence_delta"
            )
        summary_rows.append(row)
        support_rows.append(
            {
                "model": item["model"],
                "union_pairs": len(union_support),
                "common_pairs": len(common_support),
                "model_only_pairs": len(model_only),
                "excluded_pairs": len(excluded),
                "excluded_rate": len(excluded) / len(union_support) if union_support else float("nan"),
                "j_model_only": mean_metric(item["adjacent"], model_only, "jitter"),
                "localization_delta_model_only": mean_metric(
                    item["adjacent"], model_only, "localization_delta"
                ),
                "confidence_delta_model_only": mean_metric(
                    item["adjacent"], model_only, "confidence_delta"
                ),
            }
        )
    return summary_rows, support_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.confidence <= 1.0 or not 0.0 <= args.match_iou <= 1.0:
        raise ValueError("--confidence and --match-iou must lie in [0, 1].")

    detection_roots = parse_detection_roots(args.detections)
    classes = set(args.classes)
    evaluated = [
        evaluate_model(
            name,
            directory,
            args.gt.resolve(),
            classes,
            args.confidence,
            args.match_iou,
        )
        for name, directory in detection_roots.items()
    ]
    summary_rows, support_rows = build_tables(evaluated)
    output_dir = args.output_dir.resolve()
    write_csv(output_dir / "interface_summary.csv", summary_rows)
    write_csv(output_dir / "support_summary.csv", support_rows)
    protocol = {
        "matching": "same-class Hungarian assignment",
        "confidence_threshold": args.confidence,
        "match_iou_threshold": args.match_iou,
        "classes": sorted(classes),
        "models": {name: str(path) for name, path in detection_roots.items()},
        "ground_truth_root": str(args.gt.resolve()),
    }
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"Wrote interface evaluation to {output_dir}")


if __name__ == "__main__":
    main()
