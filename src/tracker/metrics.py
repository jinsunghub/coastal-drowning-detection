"""Pairwise costs for predicted and measured xyxy boxes."""
from collections import defaultdict

import numpy as np


def hard_nms(detections, threshold, center_dist_px=0.0):
    """Greedy per-class suppression; keep original IDs and association order."""
    if not np.isfinite(center_dist_px) or center_dist_px < 0:
        raise ValueError("center_dist_px must be finite and nonnegative")
    if threshold >= 1 and center_dist_px == 0:
        return list(detections)
    groups = defaultdict(list)
    for det in detections:
        groups[det["class_id"], det["class_name"]].append(det)
    suppressed = set()
    for group in groups.values():
        if len(group) < 2:
            continue
        ranked = sorted(group, key=lambda d: (-d["score"], d["det_id"]))
        boxes = np.asarray([d["bbox_xyxy"] for d in ranked], dtype=float)
        areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2 if center_dist_px else None
        remaining = np.arange(len(ranked))
        while len(remaining) > 1:
            best, rest = remaining[0], remaining[1:]
            size = np.minimum(boxes[best, 2:], boxes[rest, 2:]) - np.maximum(boxes[best, :2], boxes[rest, :2])
            overlap = np.maximum(size, 0.).prod(axis=1)
            union = areas[best] + areas[rest] - overlap
            remove = (threshold < 1) & (overlap >= threshold * union)
            if centers is not None:
                remove |= np.linalg.norm(centers[rest] - centers[best], axis=1) <= center_dist_px
            suppressed.update(ranked[i]["det_id"] for i in rest[remove])
            remaining = rest[~remove]
    return [d for d in detections if d["det_id"] not in suppressed]


def costs(predicted, measured, missed, metric, radius_px, radius_ratio):
    a = np.asarray(predicted, dtype=float)[:, None, :]
    b = np.asarray(measured, dtype=float)[None, :, :]
    aw, bw = a[..., 2:] - a[..., :2], b[..., 2:] - b[..., :2]
    delta = (a[..., :2] - b[..., :2]) + (aw - bw) / 2
    distance = np.linalg.norm(delta, axis=-1)
    diag = np.maximum(np.linalg.norm(aw, axis=-1), np.linalg.norm(bw, axis=-1))
    normalized = distance / np.maximum(diag, 10.0)
    if metric == "center_dist":
        cost = normalized
    else:
        overlap = np.maximum(0, np.minimum(a[..., 2:], b[..., 2:]) -
                             np.maximum(a[..., :2], b[..., :2])).prod(axis=-1)
        union = aw.prod(axis=-1) + bw.prod(axis=-1) - overlap
        span = np.maximum(a[..., 2:], b[..., 2:]) - np.minimum(a[..., :2], b[..., :2])
        enclosing_diag_sq = np.maximum((span**2).sum(axis=-1), 1e-9)
        cost = 1 - overlap / np.maximum(union, 1e-9) + distance**2 / enclosing_diag_sq
        if metric == "hybrid":
            cost = (cost + normalized) / 2
        elif metric != "diou":
            raise ValueError(f"Unknown metric {metric}")
    radius = np.maximum(radius_px, radius_ratio * diag)
    radius *= 1 + 0.15 * np.minimum(np.asarray(missed)[:, None], 10)
    return np.where(distance <= radius, cost, np.inf)
