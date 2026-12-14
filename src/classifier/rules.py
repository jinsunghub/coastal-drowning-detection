"""Transparent first-pass rules. Scores are heuristic, not probabilities."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import dist
from pathlib import Path

from .features import ended_early, extract, spatial_excursion, windows

LABELS = ("swimming", "drowning_suspect", "uncertain")


@dataclass(frozen=True)
class Settings:
    min_window_sec: float = 3.
    max_window_sec: float = 10.
    window_stride_sec: float = 1.
    drowning_thresh: float = .60
    swimming_thresh: float = .35


class BaseRoiVerifier(ABC):
    name: str

    @abstractmethod
    def verify(self, *, track: dict, roi_meta: Path | None) -> tuple[str, float, list[str]]:
        """Return the final label, risk and reasons given the rule result and crop manifest."""


class NullRoiVerifier(BaseRoiVerifier):
    name = "none"

    def verify(self, *, track, roi_meta):
        return track["label"], track["risk_score"], track["reasons"]


def clear_round_trip(obs, path_px):
    """Allow one clean lap even if the window starts midway along its first leg."""
    points = [o["center_xy"] for o in obs if o["is_observed"]]
    if len(points) < 3 or path_px <= 0:
        return False
    spans = [max(axis) - min(axis) for axis in zip(*points)]
    axis = spans.index(max(spans))
    def position(i):
        return points[i][axis]
    indices = range(len(points))
    turns = sorted((min(indices, key=position), max(indices, key=position)))
    stops = [points[0], points[turns[0]], points[turns[1]], points[-1]]
    leg_length = sum(dist(start, end) for start, end in zip(stops, stops[1:]))
    return leg_length >= .95 * path_px


def assess(f, duration, early, cfg, excursion_diag=0., ego_motion=False, observations=None):
    # A round trip can have nearly zero net displacement. Require spatial
    # excursion as well as path length so local box jitter cannot mimic one.
    travelling = (excursion_diag >= 2. and f["path_length_diag"] >= 3.
                  and f["mean_speed_diag_per_sec"] >= .35)
    stationary = f["net_displacement_diag"] < 1 or f["straightness_ratio"] < .35
    thrashing = (f["net_displacement_diag"] < 1.0 and f["straightness_ratio"] < .12
                 and f["heading_consistency"] < .25 and f["mean_speed_diag_per_sec"] >= .80)
    # A steady out-and-back swim also cancels its average heading and displacement.
    if thrashing and travelling and observations is not None:
        thrashing = not clear_round_trip(observations, f["path_length_px"])
    signals = (
        (thrashing, .25, "in_place_thrashing"),
        (stationary and not travelling, .20, "stationary_bobbing"),
        (f["heading_consistency"] < .5, .15, "low_heading_consistency"),
        (f["missing_episodes"] >= 2 and f["missing_ratio"] >= .08, .22, "repeated_submergence"),
        (f["max_missing_sec"] >= .5, .18, "prolonged_disappearance"),
        (f["low_conf_ratio"] >= .20 or f["score_trend_per_sec"] < -.03, .15, "low_confidence_fade"),
        (early, .10, "early_interior_disappearance"),
    )
    score = min(1.0, round(sum(weight for active, weight, _ in signals if active), 6))
    reasons = [reason for active, _, reason in signals if active]
    if duration < cfg.min_window_sec:
        return "uncertain", score, ["insufficient_duration"]
    if f["visible_ratio"] < .35:
        return "uncertain", score, ["insufficient_visibility", *reasons]
    if (ego_motion and score > cfg.swimming_thresh and f["net_displacement_diag"] >= 4.
            and f["straightness_ratio"] >= .60 and f["heading_consistency"] >= .55
            and f["mean_speed_diag_per_sec"] >= .60):
        return "swimming", cfg.swimming_thresh, [*reasons, "clear_forward_swim"]
    if score >= cfg.drowning_thresh:
        return "drowning_suspect", score, reasons
    if score <= cfg.swimming_thresh:
        return "swimming", score, reasons
    return "uncertain", score, reasons


def confidence(label, risk):
    if label == "uncertain":
        return 0.
    return risk if label == "drowning_suspect" else 1-risk


def classify_track(track, video, max_age, cfg, *, stabilized=None, content_bounds=None):
    early = ended_early(track, video, max_age, content_bounds)
    records = []
    for idx, raw in enumerate(windows(track, video["fps"], cfg.max_window_sec, cfg.window_stride_sec)):
        start = raw[0]["frame_idx"] - track["start_frame"]
        obs = raw if stabilized is None else stabilized[start:start+len(raw)]
        first, last = obs[0], obs[-1]
        duration = last["timestamp_sec"] - first["timestamp_sec"]
        features = extract(obs, video["fps"])
        interior_loss = early and last["frame_idx"] == track["end_frame"]
        label, risk, reasons = assess(features, duration, interior_loss, cfg,
                                      spatial_excursion(obs, features["mean_diag_px"]),
                                      ego_motion=stabilized is not None, observations=obs)
        # A person drifting in a current can travel in a straight line. When visibility
        # repeatedly breaks down and ends inside the frame, seek independent posture
        # evidence (an elongated side-on box) before clearing an existing alert.
        if (stabilized is not None and label != "drowning_suspect" and interior_loss
                and features["mean_aspect_ratio"] < 2. and "repeated_submergence" in reasons
                and "low_confidence_fade" in reasons):
            original = extract(raw, video["fps"])
            raw_label, raw_risk, _ = assess(original, duration, interior_loss, cfg,
                                            spatial_excursion(raw, original["mean_diag_px"]), observations=raw)
            if raw_label == "drowning_suspect":
                label, risk = raw_label, raw_risk
                reasons = [r for r in reasons if r != "clear_forward_swim"] + ["retained_interior_loss_alert"]
        records.append(dict(window_idx=idx, start_frame=first["frame_idx"], end_frame=last["frame_idx"],
                            start_time_sec=first["timestamp_sec"], end_time_sec=last["timestamp_sec"],
                            duration_sec=duration, features=features, label=label, risk_score=risk, reasons=reasons))
    # Select the highest-risk eligible window; retain an uncertain result if none qualify.
    valid = [r for r in records if r["duration_sec"] >= cfg.min_window_sec and r["features"]["visible_ratio"] >= .35]
    peak = max(valid or records, key=lambda r: r["risk_score"])
    return dict(track_id=track["track_id"], class_id=track["class_id"], class_name=track["class_name"],
                label=peak["label"], risk_score=peak["risk_score"], reasons=peak["reasons"],
                confidence=confidence(peak["label"], peak["risk_score"]), ended_early_interior=early,
                peak_window={k: peak[k] for k in ("start_frame", "end_frame", "start_time_sec", "end_time_sec", "risk_score")},
                roi_crops=dict(exported=False, dir=None, num_crops=0), windows=records)
