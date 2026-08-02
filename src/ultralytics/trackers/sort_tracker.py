# Ultralytics YOLO, AGPL-3.0 license
"""SORT tracker adapter for Ultralytics Results objects.

This implementation follows the SORT evaluation path: one confidence-filtered
detection set, Kalman prediction, IoU-based linear assignment, and track aging.
It intentionally does not use ByteTrack's low-confidence second association or
BoT-SORT's global motion compensation / appearance features.
"""

import numpy as np

from .basetrack import BaseTrack
from .utils import matching
from .utils.kalman_filter import KalmanFilterXYWH


class SORTTrack(BaseTrack):
    """Single SORT track with an XYWH Kalman state."""

    def __init__(self, xywh, score, cls, idx):
        super().__init__()
        self._xywh = np.asarray(xywh, dtype=np.float32)
        self.score = float(score)
        self.cls = float(cls)
        self.idx = int(idx)
        self.mean = None
        self.covariance = None
        self.kalman_filter = None
        self.age = 0
        self.hits = 0
        self.hit_streak = 0
        self.time_since_update = 0

    def activate(self, kalman_filter, frame_id):
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        self.mean, self.covariance = self.kalman_filter.initiate(self._xywh)
        self.start_frame = frame_id
        self.frame_id = frame_id
        self.hits = 1
        self.hit_streak = 1
        self.time_since_update = 0
        self.is_activated = True

    def predict(self):
        self.mean, self.covariance = self.kalman_filter.predict(self.mean, self.covariance)
        self.age += 1
        self.time_since_update += 1
        if self.time_since_update > 0:
            self.hit_streak = 0

    def update(self, xywh, score, cls, idx, frame_id):
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, np.asarray(xywh, dtype=np.float32)
        )
        self.score = float(score)
        self.cls = float(cls)
        self.idx = int(idx)
        self.frame_id = frame_id
        self.hits += 1
        self.hit_streak += 1
        self.time_since_update = 0
        self.is_activated = True

    @property
    def xywh(self):
        return self.mean[:4].copy() if self.mean is not None else self._xywh.copy()

    @property
    def xyxy(self):
        x, y, w, h = self.xywh
        return np.asarray([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dtype=np.float32)

    @property
    def result(self):
        return self.xyxy.tolist() + [self.track_id, self.score, self.cls, self.idx]


class SORTTracker:
    """Simple Online and Realtime Tracking for Ultralytics model.track()."""

    def __init__(self, args, frame_rate=30):
        self.args = args
        self.frame_id = 0
        self.tracks = []
        self.kalman_filter = KalmanFilterXYWH()
        self.max_age = int(frame_rate / 30.0 * args.track_buffer)
        self.min_hits = int(getattr(args, "min_hits", 1))
        self.reset_id()

    def update(self, results, img=None):
        self.frame_id += 1
        scores = np.asarray(results.conf)
        bboxes = np.asarray(results.xywhr if hasattr(results, "xywhr") else results.xywh)
        cls = np.asarray(results.cls)

        keep = scores >= self.args.track_high_thresh
        dets = bboxes[keep]
        det_scores = scores[keep]
        det_cls = cls[keep]
        det_indices = np.arange(len(bboxes))[keep]

        for track in self.tracks:
            track.predict()

        track_boxes = [track.xyxy for track in self.tracks]
        det_boxes = [self.xywh_to_xyxy(det[:4]) for det in dets]
        dists = matching.iou_distance(track_boxes, det_boxes)
        matches, unmatched_tracks, unmatched_dets = matching.linear_assignment(
            dists, thresh=1.0 - self.args.match_thresh
        )

        for track_idx, det_idx in matches:
            self.tracks[track_idx].update(
                dets[det_idx][:4],
                det_scores[det_idx],
                det_cls[det_idx],
                det_indices[det_idx],
                self.frame_id,
            )

        for det_idx in unmatched_dets:
            if det_scores[det_idx] < self.args.new_track_thresh:
                continue
            track = SORTTrack(dets[det_idx][:4], det_scores[det_idx], det_cls[det_idx], det_indices[det_idx])
            track.activate(self.kalman_filter, self.frame_id)
            self.tracks.append(track)

        self.tracks = [track for track in self.tracks if track.time_since_update <= self.max_age]
        outputs = [
            track.result
            for track in self.tracks
            if track.time_since_update == 0
            and (track.hits >= self.min_hits or self.frame_id <= self.min_hits)
        ]
        return np.asarray(outputs, dtype=np.float32)

    @staticmethod
    def xywh_to_xyxy(xywh):
        x, y, w, h = xywh
        return np.asarray([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dtype=np.float32)

    @staticmethod
    def reset_id():
        BaseTrack.reset_id()

    def reset(self):
        self.frame_id = 0
        self.tracks = []
        self.kalman_filter = KalmanFilterXYWH()
        self.reset_id()
