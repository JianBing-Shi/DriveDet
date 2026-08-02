from __future__ import print_function

import csv
import json
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TRACKING_DIR = ROOT / "results" / "tracking"
SUMMARY_CSV = TRACKING_DIR / "tracking_summary.csv"


METHOD_DIRS = {
    ("YOLOv11n", "ByteTrack"): "YOLOv11n_ByteTrack",
    ("YOLOv11n", "SORT"): "YOLOv11n_SORT",
    ("YOLOv11n", "BoT-SORT"): "YOLOv11n_BoT-SORT",
    ("MGD-only", "ByteTrack"): "MGD-only_ByteTrack",
    ("MGD-only", "SORT"): "MGD-only_SORT",
    ("MGD-only", "BoT-SORT"): "MGD-only_BoT-SORT",
    ("CA", "ByteTrack"): "ours_CA__ByteTrack",
    ("CA", "SORT"): "ours_CA__SORT",
    ("CA", "BoT-SORT"): "ours_CA__BoT-SORT",
    ("ECA", "ByteTrack"): "ours_ECA__ByteTrack",
    ("ECA", "SORT"): "ours_ECA__SORT",
    ("ECA", "BoT-SORT"): "ours_ECA__BoT-SORT",
    ("EMA", "ByteTrack"): "ours_EMA__ByteTrack",
    ("EMA", "SORT"): "ours_EMA__SORT",
    ("EMA", "BoT-SORT"): "ours_EMA__BoT-SORT",
    ("SimAM", "ByteTrack"): "ours_SimAM__ByteTrack",
    ("SimAM", "SORT"): "ours_SimAM__SORT",
    # Historical folder typo kept for compatibility with existing results.
    ("SimAM", "BoT-SORT"): "ours_SimMA__BoT-SORT",
}


def mean(values):
    return sum(values) / len(values) if values else None


def stdev(values):
    if len(values) < 2:
        return 0.0 if values else None
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct / 100.0
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - k) + ordered[hi] * (k - lo)


def iou_xywh(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def read_tracking_metrics():
    if not SUMMARY_CSV.exists():
        return {}
    metrics = {}
    with SUMMARY_CSV.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            clean = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
            detector = clean.get("Detector", "")
            detector = detector.replace("ours(", "").replace(")", "")
            key = (detector, clean.get("Tracker", ""))
            metrics[key] = clean
    return metrics


def parse_mot_file(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 7:
                continue
            rows.append(
                {
                    "frame": int(float(parts[0])),
                    "track_id": int(float(parts[1])),
                    "box": tuple(float(x) for x in parts[2:6]),
                    "conf": float(parts[6]),
                }
            )
    return rows


def analyze_method(method_dir):
    mot_dir = method_dir / "mot"
    if not mot_dir.exists():
        return None

    by_track = defaultdict(list)
    total_boxes = 0
    for mot_file in sorted(mot_dir.glob("*.txt")):
        camera = mot_file.stem
        rows = parse_mot_file(mot_file)
        total_boxes += len(rows)
        for row in rows:
            by_track[(camera, row["track_id"])].append(row)

    jitters = []
    all_conf = []
    track_conf_stds = []
    track_conf_cvs = []
    adjacent_pairs = 0

    for _, rows in by_track.items():
        rows = sorted(rows, key=lambda r: r["frame"])
        confs = [r["conf"] for r in rows]
        all_conf.extend(confs)
        if len(confs) >= 2:
            s = stdev(confs)
            m = mean(confs)
            track_conf_stds.append(s)
            if m and abs(m) > 1e-12:
                track_conf_cvs.append(s / m)
        for prev, curr in zip(rows, rows[1:]):
            if curr["frame"] - prev["frame"] == 1:
                adjacent_pairs += 1
                jitters.append(1.0 - iou_xywh(curr["box"], prev["box"]))

    conf_std_all = stdev(all_conf)
    conf_mean_all = mean(all_conf)
    return {
        "tracks": len(by_track),
        "boxes": total_boxes,
        "adjacent_pairs": adjacent_pairs,
        "jitter_mean": mean(jitters),
        "jitter_std": stdev(jitters),
        "jitter_median": percentile(jitters, 50),
        "jitter_p90": percentile(jitters, 90),
        "conf_mean": conf_mean_all,
        "conf_std": conf_std_all,
        "conf_cv": (conf_std_all / conf_mean_all) if conf_mean_all else None,
        "track_conf_std_mean": mean(track_conf_stds),
        "track_conf_cv_mean": mean(track_conf_cvs),
    }


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    return "{:.6f}".format(float(value))


def main():
    tracking_metrics = read_tracking_metrics()
    rows = []
    for (model, tracker), dirname in METHOD_DIRS.items():
        method_dir = TRACKING_DIR / dirname
        stats = analyze_method(method_dir)
        metrics = tracking_metrics.get((model, tracker), {})
        row = {
            "model": model,
            "tracker": tracker,
            "source_dir": str(method_dir),
            "MOTA": metrics.get("MOTA", ""),
            "IDF1": metrics.get("IDF1", ""),
            "HOTA": metrics.get("HOTA", ""),
            "IDSW": metrics.get("IDSW", ""),
            "FP": metrics.get("FP", ""),
            "FN": metrics.get("FN", ""),
        }
        if stats is None:
            row.update({"status": "missing_mot_dir"})
        else:
            row.update({"status": "ok"})
            row.update(stats)
        rows.append(row)

    out_csv = TRACKING_DIR / "stability_summary.csv"
    fieldnames = [
        "model",
        "tracker",
        "status",
        "source_dir",
        "tracks",
        "boxes",
        "adjacent_pairs",
        "jitter_mean",
        "jitter_std",
        "jitter_median",
        "jitter_p90",
        "conf_mean",
        "conf_std",
        "conf_cv",
        "track_conf_std_mean",
        "track_conf_cv_mean",
        "MOTA",
        "IDF1",
        "HOTA",
        "IDSW",
        "FP",
        "FN",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(row.get(k, "")) if isinstance(row.get(k, ""), (float, int)) else row.get(k, "") for k in fieldnames})

    out_json = TRACKING_DIR / "stability_summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print("Wrote:", out_csv)
    print("Wrote:", out_json)


if __name__ == "__main__":
    main()
