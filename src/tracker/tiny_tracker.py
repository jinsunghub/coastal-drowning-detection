"""Online high/low confidence association and confirmed track export."""
from dataclasses import dataclass, asdict
from datetime import datetime
from itertools import groupby
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from .kalman import BoxFilter, measurement
from .metrics import costs, hard_nms
from .schema import validate_config, validate_detections
from .water_roi import point_in_polygon


@dataclass(frozen=True)
class Config:
    high_thresh: float = .20
    low_thresh: float = .12
    matching_metric: str = "diou"
    match_thresh: float = 1.15
    max_center_dist_px: float = 35.
    max_center_dist_ratio: float = 2.5
    min_hits: int = 3
    max_age: int = 30
    tentative_max_age: int = 2
    nms_iou: float = .45
    max_box_area_ratio: float = 1.
    max_box_height_ratio: float = 1.
    nms_center_dist_px: float = 0.


class Track:
    def __init__(self, number, det):
        self.number = number
        self.label = det["class_id"], det["class_name"]
        self.filter = BoxFilter(det["bbox_xyxy"])
        self.obs = []
        self.hits = self.missed = 0

    def record(self, idx, timestamp, box, det=None, stage="missed"):
        x1, y1, x2, y2 = map(float, box)
        self.obs.append(dict(frame_idx=idx, timestamp_sec=timestamp,
                             bbox_xyxy=[x1, y1, x2, y2], center_xy=[(x1+x2)/2, (y1+y2)/2],
                             wh=[x2-x1, y2-y1], score=det["score"] if det else 0.,
                             matched_stage=stage, is_observed=det is not None,
                             det_id=det["det_id"] if det else None))
        if det is None:
            self.missed += 1
        else:
            self.missed = 0
            self.hits += 1

    def export(self, *, trim_trailing=True):
        obs = self.obs[:len(self.obs) - self.missed] if trim_trailing else list(self.obs)
        start, end = obs[0], obs[-1]
        gaps = (sum(1 for _ in run) for observed, run in
                groupby(obs, key=lambda o: o["is_observed"]) if not observed)
        return dict(track_id=self.number, class_id=self.label[0], class_name=self.label[1],
                    start_frame=start["frame_idx"], end_frame=end["frame_idx"],
                    start_time_sec=start["timestamp_sec"], end_time_sec=end["timestamp_sec"],
                    duration_sec=end["timestamp_sec"] - start["timestamp_sec"],
                    total_hits=self.hits, total_missed=len(obs)-self.hits,
                    max_consecutive_missed=max(gaps, default=0),
                    mean_score=sum(o["score"] for o in obs if o["is_observed"])/self.hits,
                    observations=obs)


def associate(tracks, detections, cfg, idx, timestamp, stage):
    if not tracks or not detections:
        return tracks, detections
    matrix = costs([t.filter.box() for t in tracks], [d["bbox_xyxy"] for d in detections],
                   [t.missed for t in tracks], cfg.matching_metric,
                   cfg.max_center_dist_px, cfg.max_center_dist_ratio)
    compatible = [[t.label == (d["class_id"], d["class_name"]) for d in detections]
                  for t in tracks]
    valid = (matrix <= cfg.match_thresh) & compatible
    # One forbidden edge must cost more than every valid edge in an assignment.
    penalty = (matrix[valid].max(initial=0.) + 1) * (min(matrix.shape) + 1)
    rows, cols = linear_sum_assignment(np.where(valid, matrix, penalty))
    used_tracks, used_dets = set(), set()
    for row, col in zip(rows, cols):
        if valid[row, col]:
            track, det = tracks[row], detections[col]
            track.filter.update(det["bbox_xyxy"], track.missed)
            track.record(idx, timestamp, det["bbox_xyxy"], det, stage)
            used_tracks.add(row)
            used_dets.add(col)
    return ([t for i, t in enumerate(tracks) if i not in used_tracks],
            [d for i, d in enumerate(detections) if i not in used_dets])


def visible_prediction(track, video):
    box = track.filter.box()
    size = np.array([video["width"], video["height"]])
    # Keep a positive visible footprint even when extrapolation leaves the image.
    return np.r_[np.clip(box[:2], 0, size-1), np.clip(box[2:], 1, size)]


def timeline(data):
    """Insert omitted empty frames, preserving source timestamps on measured frames."""
    video = data["video"]
    last_idx, last_time = -1, -1 / video["fps"]
    for frame in data["frames"]:
        idx, stamp = frame["frame_idx"], frame["timestamp_sec"]
        for skipped in range(last_idx + 1, idx):
            fraction = (skipped - last_idx) / (idx - last_idx)
            yield skipped, max(0., last_time + fraction * (stamp - last_time)), []
        yield idx, stamp, frame["detections"]
        last_idx, last_time = idx, stamp
    for skipped in range(last_idx + 1, video["num_frames"]):
        yield skipped, last_time + (skipped - last_idx) / video["fps"], []


class OnlineTracker:
    """Stateful O(active_tracks) frame-by-frame ByteTrack tracker for streaming and batch use."""

    def __init__(self, video, cfg=Config(), water_polygon=None):
        self.video = dict(video)
        self.cfg = cfg
        self.water_polygon = water_polygon
        self.settings = dict(algorithm="bytetrack_tiny", **asdict(cfg))
        if water_polygon is not None:
            self.settings["water_polygon"] = water_polygon
        validate_config(self.settings)
        self.frame_height = video["height"]
        self.frame_area = video["width"] * self.frame_height
        self.active = []
        self.finished = []
        self.count = 0

    def _within_size_limit(self, box):
        x1, y1, x2, y2 = box
        height = y2 - y1
        return (height / self.frame_height <= self.cfg.max_box_height_ratio
                and (x2-x1) * height / self.frame_area <= self.cfg.max_box_area_ratio)

    def step(self, idx, timestamp, detections):
        """Advance tracking by a single frame. Returns tracks newly finalized on this frame."""
        cfg = self.cfg
        candidates = [d for d in detections if d["score"] >= cfg.low_thresh]
        if self.water_polygon is not None:
            candidates = [d for d in candidates if point_in_polygon(
                measurement(d["bbox_xyxy"])[:2], self.water_polygon)]
        if cfg.max_box_area_ratio < 1 or cfg.max_box_height_ratio < 1:
            candidates = [d for d in candidates if self._within_size_limit(d["bbox_xyxy"])]
        if (cfg.nms_iou < 1. or cfg.nms_center_dist_px > 0.) and len(candidates) > 1:
            candidates = hard_nms(candidates, cfg.nms_iou, cfg.nms_center_dist_px)
        high = [d for d in candidates if d["score"] >= cfg.high_thresh]
        low = [d for d in candidates if d["score"] < cfg.high_thresh]
        for t in self.active:
            t.filter.predict()
        confirmed = [t for t in self.active if t.hits >= cfg.min_hits]
        tentative = [t for t in self.active if t.hits < cfg.min_hits]
        unmatched, high = associate(confirmed, high, cfg, idx, timestamp, "high")
        unmatched, _ = associate(unmatched, low, cfg, idx, timestamp, "low")
        remaining, high = associate(tentative, high, cfg, idx, timestamp, "high")
        for t in unmatched + remaining:
            t.record(idx, timestamp, visible_prediction(t, self.video))
        survivors, newly_finished = [], []
        for t in self.active:
            confirmed_now = t.hits >= cfg.min_hits
            if t.missed <= (cfg.max_age if confirmed_now else cfg.tentative_max_age):
                survivors.append(t)
            elif confirmed_now:
                exported = t.export()
                self.finished.append(exported)
                newly_finished.append(exported)
        self.active = survivors
        for d in high:
            self.count += 1
            t = Track(self.count, d)
            t.record(idx, timestamp, d["bbox_xyxy"], d, "high")
            self.active.append(t)
        return newly_finished

    def snapshot_tracks(self, *, trim_trailing=True):
        """Return confirmed tracks so far, sorted by track_id."""
        tracks = list(self.finished)
        tracks.extend(t.export(trim_trailing=trim_trailing) for t in self.active if t.hits >= self.cfg.min_hits)
        tracks.sort(key=lambda t: t["track_id"])
        return tracks


def track_video(data, source_path, cfg=Config(), water_polygon=None):
    validate_detections(data)
    video = data["video"]
    tracker = OnlineTracker(video, cfg, water_polygon)
    start = perf_counter()
    for idx, timestamp, detections in timeline(data):
        tracker.step(idx, timestamp, detections)
    finished = tracker.snapshot_tracks(trim_trailing=True)
    fps = video["num_frames"] / (perf_counter()-start)
    detector = data["detector"]
    return dict(schema_version="1.0", video=video, source_detections=dict(
        path=str(source_path), model_tag=detector["model_tag"], checkpoint=detector["checkpoint"]),
        tracker=tracker.settings, stats=dict(raw_tracks_count=tracker.count, confirmed_tracks_count=len(finished),
                                             avg_fps=fps, created_at=datetime.now().astimezone().isoformat()),
        tracks=finished)
