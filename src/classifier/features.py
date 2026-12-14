"""Windowed, scale-normalized motion and visibility features."""
from itertools import groupby
import numpy as np


def windows(track, fps, max_sec, stride_sec):
    obs = track["observations"]
    width = max(1, round(max_sec * fps))
    if track["duration_sec"] <= max_sec or len(obs) <= width:
        yield obs
        return
    step = max(1, min(width, round(stride_sec * fps)))
    last = len(obs) - width
    for start in range(0, last, step):
        yield obs[start:start + width]
    yield obs[last:]


def detect_content_bounds(frame, dark_threshold=12, min_active_ratio=0.5):
    """Return exclusive xyxy bounds after trimming contiguous near-black borders."""
    height, width = frame.shape[:2]
    full = (0, 0, width, height)
    if height < 16 or width < 16:
        return full
    intensity = frame.max(axis=2) if frame.ndim == 3 else frame
    active = intensity > dark_threshold
    # Allow isolated compression noise in a border, but keep dark scene detail.
    cols = np.flatnonzero(active.mean(axis=0) > .01)
    rows = np.flatnonzero(active.mean(axis=1) > .01)
    if not cols.size or not rows.size:
        return full
    left, right = int(cols[0]), int(cols[-1]) + 1
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    if right-left < 16 or bottom-top < 16 or active[top:bottom, left:right].mean() < min_active_ratio:
        return full
    return left, top, right, bottom


def ended_early(track, video, max_age, content_bounds=None):
    remaining = video["num_frames"] - 1 - track["end_frame"]
    x, y = track["observations"][-1]["center_xy"]
    left, top, right, bottom = content_bounds or (0, 0, video["width"], video["height"])
    margin = .05 * min(right-left, bottom-top)
    return (remaining >= max(1, max_age) and
            left + margin < x < right - margin and top + margin < y < bottom - margin)


def cv(values):
    return float(np.std(values) / max(np.mean(values), 1e-6)) if len(values) else 0.


def spatial_excursion(obs, mean_diag_px):
    centers = [o["center_xy"] for o in obs if o["is_observed"]]
    return max((max(axis) - min(axis) for axis in zip(*centers)), default=0.) / mean_diag_px


def extract(obs, fps):
    measured = [o for o in obs if o["is_observed"]]
    gaps = [sum(1 for _ in group) for seen, group in groupby(obs, lambda o: o["is_observed"])
            if not seen]
    visible = len(measured) / len(obs) if obs else 0.
    boxes = np.array([o["wh"] for o in measured]).reshape(-1, 2)
    centers = np.array([o["center_xy"] for o in measured]).reshape(-1, 2)
    times = np.array([o["timestamp_sec"] for o in measured])
    scores = np.array([o["score"] for o in measured])
    diags = np.linalg.norm(boxes, axis=1)
    diag = max(float(diags.mean()), 10.) if measured else 10.
    p75 = float(np.percentile(diags, 75)) if measured else 0.
    displacement = float(np.linalg.norm(centers[-1]-centers[0])) if measured else 0.
    delta = np.diff(centers, axis=0)
    distances = np.linalg.norm(delta, axis=1)
    path = float(distances.sum())
    moving = distances > 1e-6
    unit = delta[moving] / distances[moving, None]
    dt = np.diff(times)
    speeds = distances[dt > 0] / dt[dt > 0] / diag
    centered = times-times.mean() if measured else times
    variance = centered @ centered
    trend = float(centered @ (scores-scores.mean()) / variance) if variance > 1e-12 else 0.
    aspect_ratios = boxes[:, 0] / np.maximum(boxes[:, 1], 1e-6)
    return dict(mean_diag_px=diag, p75_diag_px=p75, net_displacement_px=displacement,
                net_displacement_diag=displacement/diag, path_length_px=path,
                path_length_diag=path/diag, straightness_ratio=min(1., displacement/max(path, 1e-6)),
                mean_speed_diag_per_sec=float(speeds.mean()) if speeds.size else 0.,
                speed_cv=cv(speeds), heading_consistency=min(1., float(np.linalg.norm(unit.mean(axis=0)))) if len(unit) else 0.,
                area_cv=cv(boxes.prod(axis=1)), aspect_ratio_cv=cv(aspect_ratios),
                mean_aspect_ratio=float(aspect_ratios.mean()) if measured else 0.,
                visible_ratio=visible, missing_ratio=1-visible, missing_episodes=len(gaps),
                max_missing_sec=max(gaps, default=0)/fps,
                low_conf_ratio=sum(o["matched_stage"] == "low" for o in measured)/max(1, len(measured)),
                score_trend_per_sec=trend)
