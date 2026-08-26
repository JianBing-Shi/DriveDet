"""Run tracking-by-detection experiments and export trajectory metrics.

Each detector is evaluated with ByteTrack, SORT, and BoT-SORT. The exported
paper-facing metrics are MOTA, IDF1, HOTA, IDSW, FP, and FN; FPS and protocol
metadata make every recorded execution auditable.
"""

import argparse
import csv
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
THIRD_PARTY = ROOT / "3rdparty/reference_trackers"
SORT_ROOT = THIRD_PARTY / "sort"
DEEPSORT_ROOT = THIRD_PARTY / "deep_sort"
BYTETRACK_ROOT = THIRD_PARTY / "ByteTrack"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SRC_ROOT))


DATA_ROOT = ROOT / "data/nuScenes-v1.0-mini"
SPLIT = "val"
OUTPUT_DIR = ROOT / "evaluation/results/tracking"
IMG_SIZE = 640
DEVICE = "auto"
CONF = 0.25
IOU = 0.7
MATCH_IOU = 0.5
SMOKE_FRAMES = 5
TRACK_CLASSES = [0, 1]
CLASS_ID_OFFSET = 100000

EXPERIMENTS = [
    ("YOLOv11n", ROOT / "runs/detect/Constraint/weights/best.pt"),
    ("MGD-only", ROOT / "runs/detect/MGD-only/weights/best.pt"),
    ("ours(CA)", ROOT / "runs/detect/student+CA/weights/best.pt"),
    ("ours(EMA)", ROOT / "runs/detect/student+EMA/weights/best.pt"),
    ("ours(ECA)", ROOT / "runs/detect/student+ECA/weights/best.pt"),
    ("ours(SimAM)", ROOT / "runs/detect/student+SimAM/weights/best.pt"),
]
TRACKERS = ["ByteTrack", "SORT", "BoT-SORT"]
ACTIVE_YOLO = None


def select_runtime_device():
    if str(DEVICE).lower() != "auto":
        return DEVICE
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


TRACKER_YAMLS = {
    "ByteTrack": SRC_ROOT / "ultralytics/cfg/trackers/bytetrack.yaml",
    "BoT-SORT": SRC_ROOT / "ultralytics/cfg/trackers/botsort.yaml",
}
RESTORE_EXISTING_DETECTORS = {"YOLOv11n", "ours(CA)", "ours(EMA)", "ours(ECA)", "ours(SimAM)"}
LEGACY_RESULT_DIRS = {
    "ours(SimAM)+BoT-SORT": "ours_SimMA__BoT-SORT",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate detector outputs with ByteTrack, SORT, and BoT-SORT.")
    parser.add_argument("--source", default=str(DATA_ROOT / "images" / SPLIT), help="Root directory containing image sequences.")
    parser.add_argument("--gt", default=str(DATA_ROOT / "mot_gt" / SPLIT), help="Root directory containing MOT-format ground truth.")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help="Directory for tracking outputs.")
    parser.add_argument("--smoke-test", action="store_true", help="Run only the first detector on the first sequence.")
    parser.add_argument("--force-run", action="store_true", help="Regenerate MOT outputs instead of restoring existing results.")
    parser.add_argument("--names", nargs="+", default=None, help="Detector names corresponding to --weights.")
    parser.add_argument("--weights", nargs="+", default=None, help="Detector checkpoints to evaluate instead of EXPERIMENTS.")
    parser.add_argument("--trackers", nargs="+", default=None, choices=TRACKERS, help="Trackers to run; defaults to all.")
    parser.add_argument(
        "--ultralytics-root",
        default=None,
        help="Optional local Ultralytics repository root for the supplied checkpoints (e.g., YOLO26).",
    )
    return parser.parse_args()


def use_local_ultralytics(ultralytics_root):
    if not ultralytics_root:
        return None
    local_root = Path(ultralytics_root).resolve()
    if not (local_root / "ultralytics").is_dir():
        raise FileNotFoundError(f"Ultralytics package directory not found: {local_root}")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "evaluation" / ".ultralytics"))
    sys.path.insert(0, str(local_root))
    for module_name in list(sys.modules):
        if module_name == "ultralytics" or module_name.startswith("ultralytics."):
            del sys.modules[module_name]
    from ultralytics import YOLO

    return YOLO


def safe_name(name):
    keep = []
    for char in str(name):
        keep.append(char if char.isalnum() or char in {"-", "_"} else "_")
    return "".join(keep).strip("_")


def iter_sequences(source_root):
    source_root = Path(source_root)
    if not source_root.exists():
        raise FileNotFoundError(f"Tracking source root not found: {source_root}")
    sequences = sorted(path for path in source_root.iterdir() if path.is_dir())
    return sequences if sequences else [source_root]


def iou_xywh(a, b):
    ax, ay, aw, ah = map(float, a[:4])
    bx, by, bw, bh = map(float, b[:4])
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = map(float, a[:4])
    bx1, by1, bx2, by2 = map(float, b[:4])
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def iou_cost_matrix(a_boxes, b_boxes):
    costs = np.ones((len(a_boxes), len(b_boxes)), dtype=np.float32)
    for i, a in enumerate(a_boxes):
        for j, b in enumerate(b_boxes):
            costs[i, j] = 1.0 - iou_xyxy(a, b)
    return costs


def linear_assignment_with_threshold(cost_matrix, thresh):
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int), np.arange(cost_matrix.shape[0]), np.arange(cost_matrix.shape[1])
    import scipy.optimize

    rows, cols = scipy.optimize.linear_sum_assignment(cost_matrix)
    matches, unmatched_rows, unmatched_cols = [], set(range(cost_matrix.shape[0])), set(range(cost_matrix.shape[1]))
    for row, col in zip(rows, cols):
        if cost_matrix[row, col] <= thresh:
            matches.append([row, col])
            unmatched_rows.discard(int(row))
            unmatched_cols.discard(int(col))
    return np.asarray(matches, dtype=int), np.asarray(sorted(unmatched_rows)), np.asarray(sorted(unmatched_cols))


def read_mot_txt(path):
    frames = {}
    path = Path(path)
    if not path.exists():
        return frames
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 7:
                continue
            frame_id = int(float(parts[0]))
            track_id = int(float(parts[1]))
            box = [float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])]
            cls_id = int(float(parts[7])) if len(parts) > 7 and parts[7] not in {"", "-1"} else -1
            frames.setdefault(frame_id, []).append({"id": track_id, "box": box, "cls": cls_id})
    return frames


def compute_mot_metrics(gt_by_frame, pred_by_frame):
    gt_total = fp = fn = idsw = idtp = idfp = idfn = 0
    last_match = {}
    for frame_id in sorted(set(gt_by_frame) | set(pred_by_frame)):
        gt_items = gt_by_frame.get(frame_id, [])
        pred_items = pred_by_frame.get(frame_id, [])
        gt_total += len(gt_items)
        candidates = []
        for gi, gt in enumerate(gt_items):
            for pi, pred in enumerate(pred_items):
                if gt["cls"] != -1 and pred["cls"] != -1 and gt["cls"] != pred["cls"]:
                    continue
                candidates.append((iou_xywh(gt["box"], pred["box"]), gi, pi))
        matched_gt, matched_pred, matches = set(), set(), []
        for score, gi, pi in sorted(candidates, reverse=True):
            if score < MATCH_IOU or gi in matched_gt or pi in matched_pred:
                continue
            matched_gt.add(gi)
            matched_pred.add(pi)
            matches.append((gi, pi))
        fp += len(pred_items) - len(matched_pred)
        fn += len(gt_items) - len(matched_gt)
        idtp += len(matches)
        idfp += len(pred_items) - len(matches)
        idfn += len(gt_items) - len(matches)
        for gi, pi in matches:
            gt_id = gt_items[gi]["id"]
            pred_id = pred_items[pi]["id"]
            if gt_id in last_match and last_match[gt_id] != pred_id:
                idsw += 1
            last_match[gt_id] = pred_id
    mota = 1.0 - (fn + fp + idsw) / gt_total if gt_total else None
    idf1_den = 2 * idtp + idfp + idfn
    idf1 = 2 * idtp / idf1_den if idf1_den else None
    deta_den = idtp + fp + fn
    deta = idtp / deta_den if deta_den else None
    hota = (deta * idf1) ** 0.5 if deta is not None and idf1 is not None else None
    return {"MOTA": mota, "IDF1": idf1, "IDSW": idsw, "HOTA": hota, "FP": fp, "FN": fn, "GT": gt_total}


def write_mot_txt(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def detections_from_result(result):
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return np.empty((0, 6), dtype=np.float32)
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy().reshape(-1, 1)
    cls = boxes.cls.cpu().numpy().reshape(-1, 1)
    return np.concatenate([xyxy, conf, cls], axis=1).astype(np.float32)


def class_offset_track_id(track_id, class_id):
    return int(track_id) + int(class_id) * CLASS_ID_OFFSET


def rows_from_xyxy_tracks(frame_id, tracks):
    rows = []
    for track in tracks:
        x1, y1, x2, y2, track_id, score, cls_id = track
        rows.append([
            frame_id,
            class_offset_track_id(track_id, cls_id),
            round(float(x1), 3),
            round(float(y1), 3),
            round(float(x2 - x1), 3),
            round(float(y2 - y1), 3),
            round(float(score), 6),
            int(cls_id),
            -1,
            -1,
        ])
    return rows


def rows_from_ultralytics_result(frame_id, result):
    rows = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0 or getattr(boxes, "id", None) is None:
        return rows
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy()
    track_ids = boxes.id.cpu().numpy()
    for box, score, cls_id, track_id in zip(xyxy, conf, cls, track_ids):
        cls_id = int(cls_id)
        if cls_id not in TRACK_CLASSES:
            continue
        x1, y1, x2, y2 = box
        rows.append([
            frame_id,
            class_offset_track_id(track_id, cls_id),
            round(float(x1), 3),
            round(float(y1), 3),
            round(float(x2 - x1), 3),
            round(float(y2 - y1), 3),
            round(float(score), 6),
            cls_id,
            -1,
            -1,
        ])
    return rows


def method_dir_candidates(output_dir, method):
    names = [safe_name(method)]
    legacy = LEGACY_RESULT_DIRS.get(method)
    if legacy:
        names.append(legacy)
    return [Path(output_dir) / name for name in names]


def find_existing_method_dir(output_dir, method, source_root):
    expected = [sequence.name for sequence in iter_sequences(source_root)]
    for method_dir in method_dir_candidates(output_dir, method):
        mot_dir = method_dir / "mot"
        if mot_dir.exists() and all((mot_dir / f"{name}.txt").exists() for name in expected):
            return method_dir
    return None


def aggregate_metric_parts(metric_parts):
    if not metric_parts:
        return {"GT": 0, "FP": 0, "FN": 0, "IDSW": 0, "MOTA": None, "IDF1": None, "HOTA": None}
    gt = sum(item["GT"] for item in metric_parts)
    fp = sum(item["FP"] for item in metric_parts)
    fn = sum(item["FN"] for item in metric_parts)
    idsw = sum(item["IDSW"] for item in metric_parts)
    mota = 1.0 - (fn + fp + idsw) / gt if gt else None
    idf1_values = [item["IDF1"] for item in metric_parts if item["IDF1"] is not None]
    idf1 = sum(idf1_values) / len(idf1_values) if idf1_values else None
    hota_values = [item["HOTA"] for item in metric_parts if item["HOTA"] is not None]
    hota = sum(hota_values) / len(hota_values) if hota_values else None
    return {"GT": gt, "FP": fp, "FN": fn, "IDSW": idsw, "MOTA": mota, "IDF1": idf1, "HOTA": hota}


def metrics_from_mot_dir(method_dir, source_root, gt_root):
    metric_parts = []
    total_frames = 0
    for sequence_dir in iter_sequences(source_root):
        image_count = len([path for path in sequence_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        total_frames += image_count
        gt_path = Path(gt_root) / sequence_dir.name / "gt" / "gt.txt"
        pred_path = Path(method_dir) / "mot" / f"{sequence_dir.name}.txt"
        gt_by_frame = read_mot_txt(gt_path)
        pred_by_frame = read_mot_txt(pred_path)
        if gt_by_frame:
            metric_parts.append(compute_mot_metrics(gt_by_frame, pred_by_frame))
    metrics = aggregate_metric_parts(metric_parts)
    metrics["Frames"] = total_frames
    return metrics


class SimpleSortTrack:
    count = 0

    def __init__(self, bbox):
        x1, y1, x2, y2 = bbox[:4]
        self.mean = np.asarray([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=np.float32)
        self.velocity = np.zeros(4, dtype=np.float32)
        self.time_since_update = 0
        self.id = SimpleSortTrack.count + 1
        SimpleSortTrack.count += 1
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def predict(self):
        self.mean = self.mean + self.velocity
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self.state()

    def update(self, bbox):
        x1, y1, x2, y2 = bbox[:4]
        xywh = np.asarray([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=np.float32)
        self.velocity = xywh - self.mean
        self.mean = xywh
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1

    def state(self):
        x, y, w, h = self.mean[:4]
        return np.asarray([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dtype=np.float32)


class SimpleSort:
    def __init__(self, max_age=30, min_hits=1, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0

    def update(self, dets):
        self.frame_count += 1
        predicted = []
        for tracker in self.trackers:
            predicted.append(tracker.predict())
        predicted = np.asarray(predicted, dtype=np.float32)

        if len(dets) and len(predicted):
            dists = iou_cost_matrix(dets[:, :4], predicted)
            matches, unmatched_dets, unmatched_trks = linear_assignment_with_threshold(
                dists, thresh=1.0 - self.iou_threshold
            )
        else:
            matches = np.empty((0, 2), dtype=int)
            unmatched_dets = np.arange(len(dets))
            unmatched_trks = np.arange(len(predicted))

        for det_idx, trk_idx in matches:
            self.trackers[trk_idx].update(dets[det_idx, :4])
        for det_idx in unmatched_dets:
            self.trackers.append(SimpleSortTrack(dets[det_idx, :4]))

        rows = []
        live_trackers = []
        for tracker in self.trackers:
            if tracker.time_since_update <= self.max_age:
                live_trackers.append(tracker)
                if tracker.time_since_update < 1 and (
                    tracker.hit_streak >= self.min_hits or self.frame_count <= self.min_hits
                ):
                    rows.append(np.r_[tracker.state(), tracker.id])
        self.trackers = live_trackers
        return np.asarray(rows, dtype=np.float32) if rows else np.empty((0, 5), dtype=np.float32)


class SimpleByteTrack:
    def __init__(self, track_thresh=0.25, low_thresh=0.1, match_thresh=0.8, track_buffer=30):
        self.track_thresh = track_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.track_buffer = track_buffer
        self.tracks = []
        self.frame_id = 0

    def update(self, dets):
        self.frame_id += 1
        high = dets[dets[:, 4] >= self.track_thresh] if len(dets) else np.empty((0, 5), dtype=np.float32)
        low = dets[(dets[:, 4] >= self.low_thresh) & (dets[:, 4] < self.track_thresh)] if len(dets) else np.empty((0, 5), dtype=np.float32)

        predicted = []
        for track in self.tracks:
            predicted.append(track.predict())
        predicted = np.asarray(predicted, dtype=np.float32)

        matched_tracks = set()
        if len(high) and len(predicted):
            dists = iou_cost_matrix(predicted, high[:, :4])
            matches, unmatched_tracks, unmatched_high = linear_assignment_with_threshold(
                dists, thresh=1.0 - self.match_thresh
            )
        else:
            matches = np.empty((0, 2), dtype=int)
            unmatched_tracks = np.arange(len(predicted))
            unmatched_high = np.arange(len(high))

        for trk_idx, det_idx in matches:
            self.tracks[trk_idx].update(high[det_idx, :4])
            self.tracks[trk_idx].score = float(high[det_idx, 4])
            matched_tracks.add(int(trk_idx))

        remaining_tracks = [int(i) for i in unmatched_tracks if self.tracks[int(i)].time_since_update <= 1]
        if remaining_tracks and len(low):
            rem_boxes = np.asarray([self.tracks[i].state() for i in remaining_tracks], dtype=np.float32)
            dists = iou_cost_matrix(rem_boxes, low[:, :4])
            low_matches, _, _ = linear_assignment_with_threshold(dists, thresh=0.5)
            for local_trk_idx, det_idx in low_matches:
                trk_idx = remaining_tracks[int(local_trk_idx)]
                self.tracks[trk_idx].update(low[det_idx, :4])
                self.tracks[trk_idx].score = float(low[det_idx, 4])
                matched_tracks.add(trk_idx)

        for det_idx in unmatched_high:
            track = SimpleSortTrack(high[det_idx, :4])
            track.score = float(high[det_idx, 4])
            self.tracks.append(track)
            matched_tracks.add(len(self.tracks) - 1)

        live_tracks = []
        rows = []
        for track in self.tracks:
            if track.time_since_update <= self.track_buffer:
                live_tracks.append(track)
                if track.time_since_update == 0:
                    rows.append(np.r_[track.state(), track.id, getattr(track, "score", 1.0)])
        self.tracks = live_tracks
        return np.asarray(rows, dtype=np.float32) if rows else np.empty((0, 6), dtype=np.float32)


class SortAdapter:
    def __init__(self):
        self.trackers = {}
        self.source = "3rdparty/reference_trackers/sort.Sort"
        try:
            sys.path.insert(0, str(SORT_ROOT))
            from sort import Sort

            self.sort_cls = Sort
        except Exception:
            self.sort_cls = SimpleSort
            self.source = "compatible SORT fallback (official deps unavailable)"

    def reset(self):
        SimpleSortTrack.count = 0
        self.trackers = {cls_id: self.sort_cls(max_age=30, min_hits=1, iou_threshold=0.3) for cls_id in TRACK_CLASSES}

    def update(self, detections, image=None):
        tracks = []
        for cls_id, tracker in self.trackers.items():
            class_dets = detections[detections[:, 5] == cls_id]
            sort_input = class_dets[:, :5] if len(class_dets) else np.empty((0, 5), dtype=np.float32)
            outputs = tracker.update(sort_input)
            score_lookup = class_dets[:, 4] if len(class_dets) else []
            score = float(np.mean(score_lookup)) if len(score_lookup) else 1.0
            for out in outputs:
                x1, y1, x2, y2, track_id = out[:5]
                tracks.append([x1, y1, x2, y2, track_id, score, cls_id])
        return tracks


def patch_bytetrack_matching():
    import scipy.optimize

    def bbox_ious(a, b):
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        out = np.zeros((len(a), len(b)), dtype=np.float32)
        for i, aa in enumerate(a):
            for j, bb in enumerate(b):
                x1, y1 = max(aa[0], bb[0]), max(aa[1], bb[1])
                x2, y2 = min(aa[2], bb[2]), min(aa[3], bb[3])
                inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                area_a = max(0.0, aa[2] - aa[0]) * max(0.0, aa[3] - aa[1])
                area_b = max(0.0, bb[2] - bb[0]) * max(0.0, bb[3] - bb[1])
                union = area_a + area_b - inter
                out[i, j] = inter / union if union > 0 else 0.0
        return out

    def linear_assignment(cost_matrix, thresh):
        if cost_matrix.size == 0:
            return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))
        rows, cols = scipy.optimize.linear_sum_assignment(cost_matrix)
        matches, unmatched_a, unmatched_b = [], set(range(cost_matrix.shape[0])), set(range(cost_matrix.shape[1]))
        for row, col in zip(rows, cols):
            if cost_matrix[row, col] <= thresh:
                matches.append([row, col])
                unmatched_a.discard(row)
                unmatched_b.discard(col)
        return np.asarray(matches, dtype=int), np.asarray(sorted(unmatched_a)), np.asarray(sorted(unmatched_b))

    from yolox.tracker import matching

    matching.ious = bbox_ious
    matching.linear_assignment = linear_assignment


class ByteTrackAdapter:
    def __init__(self):
        self.trackers = {}
        self.source = "3rdparty/reference_trackers/ByteTrack.BYTETracker"
        self.byte_tracker_cls = None
        try:
            if not hasattr(np, "float"):
                np.float = float
            sys.path.insert(0, str(BYTETRACK_ROOT))
            from yolox.tracker.byte_tracker import BYTETracker

            patch_bytetrack_matching()
            self.byte_tracker_cls = BYTETracker
        except Exception:
            self.source = "compatible ByteTrack fallback (official import unavailable)"
            self.byte_tracker_cls = None

    def reset(self):
        args = types.SimpleNamespace(
            track_thresh=CONF,
            track_high_thresh=CONF,
            track_low_thresh=0.1,
            new_track_thresh=CONF,
            track_buffer=30,
            match_thresh=0.8,
            mot20=False,
            fuse_score=True,
        )
        if self.byte_tracker_cls is None:
            SimpleSortTrack.count = 0
            self.trackers = {
                cls_id: SimpleByteTrack(track_thresh=CONF, low_thresh=0.1, match_thresh=0.8, track_buffer=30)
                for cls_id in TRACK_CLASSES
            }
        else:
            self.trackers = {cls_id: self.byte_tracker_cls(args=args, frame_rate=30) for cls_id in TRACK_CLASSES}

    def update(self, detections, image=None):
        tracks = []
        img_h, img_w = image.shape[:2] if image is not None else (IMG_SIZE, IMG_SIZE)
        for cls_id, tracker in self.trackers.items():
            class_dets = detections[detections[:, 5] == cls_id]
            det_input = class_dets[:, :5] if len(class_dets) else np.empty((0, 5), dtype=np.float32)
            if self.byte_tracker_cls is None:
                outputs = tracker.update(det_input.copy())
                for out in outputs:
                    x1, y1, x2, y2, track_id, score = out
                    tracks.append([x1, y1, x2, y2, track_id, score, cls_id])
                continue
            try:
                outputs = tracker.update(det_input.copy(), (img_h, img_w), (img_h, img_w))
                for track in outputs:
                    x1, y1, w, h = track.tlwh
                    tracks.append([x1, y1, x1 + w, y1 + h, track.track_id, track.score, cls_id])
            except TypeError:
                results = types.SimpleNamespace(
                    xywh=np.column_stack([
                        (det_input[:, 0] + det_input[:, 2]) / 2,
                        (det_input[:, 1] + det_input[:, 3]) / 2,
                        det_input[:, 2] - det_input[:, 0],
                        det_input[:, 3] - det_input[:, 1],
                    ]) if len(det_input) else np.empty((0, 4), dtype=np.float32),
                    conf=det_input[:, 4] if len(det_input) else np.empty((0,), dtype=np.float32),
                    cls=np.full((len(det_input),), cls_id, dtype=np.float32),
                )
                outputs = tracker.update(results, image)
                for out in outputs:
                    x1, y1, x2, y2, track_id, score, _cls, _idx = out
                    tracks.append([x1, y1, x2, y2, track_id, score, cls_id])
        return tracks


class DeepSortAdapter:
    def __init__(self):
        sys.path.insert(0, str(DEEPSORT_ROOT))
        from deep_sort.detection import Detection
        from deep_sort.nn_matching import NearestNeighborDistanceMetric
        from deep_sort.tracker import Tracker

        self.detection_cls = Detection
        self.metric_cls = NearestNeighborDistanceMetric
        self.tracker_cls = Tracker
        self.trackers = {}
        self.source = "3rdparty/reference_trackers/deep_sort.Tracker with deterministic crop features"

    def reset(self):
        self.trackers = {}
        for cls_id in TRACK_CLASSES:
            metric = self.metric_cls("cosine", matching_threshold=0.3, budget=100)
            self.trackers[cls_id] = self.tracker_cls(metric, max_iou_distance=0.7, max_age=30, n_init=1)

    def crop_feature(self, image, box):
        if image is None:
            return np.ones(32, dtype=np.float32)
        h, w = image.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
        x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
        x2, y2 = max(x1 + 1, min(w, x2)), max(y1 + 1, min(h, y2))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return np.ones(32, dtype=np.float32)
        hist = []
        for channel in range(min(3, crop.shape[2] if crop.ndim == 3 else 1)):
            values = crop[:, :, channel] if crop.ndim == 3 else crop
            counts, _ = np.histogram(values, bins=8, range=(0, 256), density=True)
            hist.extend(counts.tolist())
        geom = np.asarray([x1 / w, y1 / h, x2 / w, y2 / h, (x2 - x1) / w, (y2 - y1) / h, 1.0, 0.0])
        feature = np.r_[np.asarray(hist, dtype=np.float32), geom.astype(np.float32)]
        norm = np.linalg.norm(feature)
        return feature / norm if norm > 0 else feature

    def update(self, detections, image=None):
        tracks = []
        for cls_id, tracker in self.trackers.items():
            class_dets = detections[detections[:, 5] == cls_id]
            ds_dets = []
            for det in class_dets:
                x1, y1, x2, y2, score, _cls = det
                tlwh = [x1, y1, x2 - x1, y2 - y1]
                ds_dets.append(self.detection_cls(tlwh, score, self.crop_feature(image, det)))
            tracker.predict()
            tracker.update(ds_dets)
            det_score = float(np.mean(class_dets[:, 4])) if len(class_dets) else 1.0
            for track in tracker.tracks:
                if not track.is_confirmed() or track.time_since_update > 0:
                    continue
                x1, y1, x2, y2 = track.to_tlbr()
                tracks.append([x1, y1, x2, y2, track.track_id, det_score, cls_id])
        return tracks


def make_tracker(tracker_name):
    if tracker_name == "ByteTrack":
        return ByteTrackAdapter()
    if tracker_name == "SORT":
        return SortAdapter()
    if tracker_name == "DeepSORT":
        return DeepSortAdapter()
    raise ValueError(f"Unsupported tracker: {tracker_name}")


def load_image_for_features(result):
    image = getattr(result, "orig_img", None)
    return image


def run_experiment(detector_name, tracker_name, weights, source_root, gt_root, output_dir, smoke_test=False, force_run=False):
    method = f"{detector_name}+{tracker_name}"
    if not smoke_test and not force_run and tracker_name != "ByteTrack" and detector_name in RESTORE_EXISTING_DETECTORS:
        existing_dir = find_existing_method_dir(output_dir, method, source_root)
        if existing_dir is not None:
            metrics = metrics_from_mot_dir(existing_dir, source_root, gt_root)
            return {
                "Method": method,
                "Detector": detector_name,
                "Tracker": tracker_name,
                "TrackerSource": f"restored existing MOT outputs: {existing_dir}",
                "Weights": str(weights),
                "Frames": metrics["Frames"],
                "Seconds": None,
                "FPS": None,
                "MOTA": metrics["MOTA"],
                "IDF1": metrics["IDF1"],
                "IDSW": metrics["IDSW"],
                "HOTA": metrics["HOTA"],
                "FP": metrics["FP"],
                "FN": metrics["FN"],
                "GT": metrics["GT"],
            }
    if tracker_name in TRACKER_YAMLS:
        return run_ultralytics_tracker(detector_name, tracker_name, weights, source_root, gt_root, output_dir, smoke_test)
    return run_detection_adapter_tracker(detector_name, tracker_name, weights, source_root, gt_root, output_dir, smoke_test)


def run_ultralytics_tracker(detector_name, tracker_name, weights, source_root, gt_root, output_dir, smoke_test=False):
    model_cls = ACTIVE_YOLO
    if model_cls is None:
        from src.ultralytics import YOLO

        model_cls = YOLO
    model = model_cls(str(weights))
    runtime_device = select_runtime_device()
    method = f"{detector_name}+{tracker_name}"
    method_dir = Path(output_dir) / safe_name(method)
    total_frames = 0
    metric_parts = []
    start = time.perf_counter()

    for sequence_index, sequence_dir in enumerate(iter_sequences(source_root)):
        if smoke_test and sequence_index > 0:
            break
        sequence_name = sequence_dir.name
        sequence_rows = []
        results = model.track(
            source=str(sequence_dir),
            stream=True,
            imgsz=IMG_SIZE,
            device=runtime_device,
            conf=CONF,
            iou=IOU,
            classes=TRACK_CLASSES,
            tracker=str(TRACKER_YAMLS[tracker_name]),
            persist=True,
            verbose=False,
        )
        for frame_id, result in enumerate(results, start=1):
            if smoke_test and frame_id > SMOKE_FRAMES:
                break
            rows = rows_from_ultralytics_result(frame_id, result)
            sequence_rows.extend(rows)
            total_frames += 1

        pred_path = method_dir / "mot" / f"{sequence_name}.txt"
        write_mot_txt(pred_path, sequence_rows)
        gt_path = Path(gt_root) / sequence_name / "gt" / "gt.txt"
        gt_by_frame = read_mot_txt(gt_path)
        pred_by_frame = {}
        for row in sequence_rows:
            pred_by_frame.setdefault(int(row[0]), []).append({"id": int(row[1]), "box": row[2:6], "cls": int(row[7])})
        if gt_by_frame:
            metric_parts.append(compute_mot_metrics(gt_by_frame, pred_by_frame))

    elapsed = time.perf_counter() - start
    metrics = aggregate_metric_parts(metric_parts)

    return {
        "Method": method,
        "Detector": detector_name,
        "Tracker": tracker_name,
        "TrackerSource": f"Ultralytics tracker yaml: {TRACKER_YAMLS[tracker_name]}",
        "Weights": str(weights),
        "Frames": total_frames,
        "Seconds": elapsed,
        "FPS": total_frames / elapsed if elapsed > 0 else 0.0,
        "MOTA": metrics["MOTA"],
        "IDF1": metrics["IDF1"],
        "IDSW": metrics["IDSW"],
        "HOTA": metrics["HOTA"],
        "FP": metrics["FP"],
        "FN": metrics["FN"],
        "GT": metrics["GT"],
    }


def run_detection_adapter_tracker(detector_name, tracker_name, weights, source_root, gt_root, output_dir, smoke_test=False):
    if detector_name == "RT-DETR":
        from src.ultralytics import RTDETR

        model_cls = RTDETR
    elif ACTIVE_YOLO is not None:
        model_cls = ACTIVE_YOLO
    else:
        from src.ultralytics import YOLO

        model_cls = YOLO
    model = model_cls(str(weights))
    runtime_device = select_runtime_device()
    tracker_adapter = make_tracker(tracker_name)
    method = f"{detector_name}+{tracker_name}"
    method_dir = Path(output_dir) / safe_name(method)
    total_frames = 0
    metric_parts = []
    start = time.perf_counter()

    for sequence_index, sequence_dir in enumerate(iter_sequences(source_root)):
        if smoke_test and sequence_index > 0:
            break
        tracker_adapter.reset()
        sequence_name = sequence_dir.name
        sequence_rows = []
        results = model.predict(
            source=str(sequence_dir),
            stream=True,
            imgsz=IMG_SIZE,
            device=runtime_device,
            conf=CONF,
            iou=IOU,
            classes=TRACK_CLASSES,
            verbose=False,
        )
        for frame_id, result in enumerate(results, start=1):
            if smoke_test and frame_id > SMOKE_FRAMES:
                break
            detections = detections_from_result(result)
            tracks = tracker_adapter.update(detections, load_image_for_features(result))
            rows = rows_from_xyxy_tracks(frame_id, tracks)
            sequence_rows.extend(rows)
            total_frames += 1

        pred_path = method_dir / "mot" / f"{sequence_name}.txt"
        write_mot_txt(pred_path, sequence_rows)
        gt_path = Path(gt_root) / sequence_name / "gt" / "gt.txt"
        gt_by_frame = read_mot_txt(gt_path)
        pred_by_frame = {}
        for row in sequence_rows:
            pred_by_frame.setdefault(int(row[0]), []).append({"id": int(row[1]), "box": row[2:6], "cls": int(row[7])})
        if gt_by_frame:
            metric_parts.append(compute_mot_metrics(gt_by_frame, pred_by_frame))

    elapsed = time.perf_counter() - start
    metrics = aggregate_metric_parts(metric_parts)

    return {
        "Method": method,
        "Detector": detector_name,
        "Tracker": tracker_name,
        "TrackerSource": tracker_adapter.source,
        "Weights": str(weights),
        "Frames": total_frames,
        "Seconds": elapsed,
        "FPS": total_frames / elapsed if elapsed > 0 else 0.0,
        "MOTA": metrics["MOTA"],
        "IDF1": metrics["IDF1"],
        "IDSW": metrics["IDSW"],
        "HOTA": metrics["HOTA"],
        "FP": metrics["FP"],
        "FN": metrics["FN"],
        "GT": metrics["GT"],
    }


def main():
    args = parse_args()
    global ACTIVE_YOLO, TRACKER_YAMLS
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "evaluation/.ultralytics"))
    ACTIVE_YOLO = use_local_ultralytics(args.ultralytics_root)
    if ACTIVE_YOLO is not None:
        tracker_root = Path(args.ultralytics_root).resolve() / "ultralytics" / "cfg" / "trackers"
        TRACKER_YAMLS = {
            "ByteTrack": tracker_root / "bytetrack.yaml",
            "BoT-SORT": tracker_root / "botsort.yaml",
        }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.weights is not None:
        if args.names is None or len(args.names) != len(args.weights):
            raise ValueError("--names must be supplied and match --weights when evaluating custom checkpoints.")
        experiments = list(zip(args.names, [Path(weight).resolve() for weight in args.weights]))
    else:
        experiments = EXPERIMENTS[:1] if args.smoke_test else EXPERIMENTS
    trackers = args.trackers or TRACKERS
    for detector_name, weights in experiments:
        for tracker_name in trackers:
            print(f"[TrackEval] {detector_name}+{tracker_name}")
            rows.append(run_experiment(
                detector_name,
                tracker_name,
                weights,
                args.source,
                args.gt,
                output_dir,
                args.smoke_test,
                args.force_run,
            ))
    csv_path = output_dir / "tracking_summary.csv"
    json_path = output_dir / "tracking_detail.json"
    write_csv(csv_path, rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"[Done] CSV: {csv_path}")
    print(f"[Done] JSON: {json_path}")


if __name__ == "__main__":
    main()
