"""Measure object and surrounding water changes in exported peak-window crops."""
from dataclasses import dataclass
import json
from math import ceil, floor, isfinite
from pathlib import Path

import numpy as np

from output_files import save_json, staged_path
from .rules import BaseRoiVerifier, Settings


@dataclass
class Crop:
    frame_idx: int
    observed: bool
    image: np.ndarray
    box: tuple


def _load_crops(cv2, meta):
    try:
        entries = json.loads(meta.read_text(encoding="utf-8-sig"))["crops"]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    if not isinstance(entries, list):
        return []
    crops = {}
    for e in entries:
        try:
            idx, observed, name = e["frame_idx"], e["is_observed"], e["filename"]
            if type(idx) is not int or idx < 0 or type(observed) is not bool or Path(name).name != name:
                continue
            cx, cy, right, bottom = e["crop_xyxy"]
            x, y, xx, yy = e["bbox_xyxy"]
            if not all(map(isfinite, (cx, cy, right, bottom, x, y, xx, yy))):
                continue
            raw = (meta.parent / name).read_bytes()
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR) if raw else None
            if image is None or image.shape[:2] != (bottom-cy, right-cx):
                continue
            h, w = image.shape[:2]
            x, y = max(0, floor(x-cx)), max(0, floor(y-cy))
            xx, yy = min(w, ceil(xx-cx)), min(h, ceil(yy-cy))
            if x < xx and y < yy:
                crops[idx] = Crop(idx, observed, image, (x, y, xx, yy))
        except (KeyError, OSError, ValueError, TypeError, cv2.error):
            continue
    return [crops[i] for i in sorted(crops)]


def _motion_sample(cv2, crop):
    # Compare corresponding crop-relative positions even if the bounding box grows.
    size = (96, 96)
    image = cv2.resize(crop.image, size, interpolation=cv2.INTER_LINEAR)
    x, y, xx, yy = crop.box
    mask = np.zeros(crop.image.shape[:2], np.uint8)
    mask[y:yy, x:xx] = 1
    inner = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST).astype(bool)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] <= 50) & (hsv[:, :, 2] >= 200)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), inner, white


def _measure(cv2, crops):
    observed = [c for c in crops if c.observed]
    selected = observed if len(observed) >= 2 else crops
    previous = None
    measurements = []
    for crop in selected:
        current = _motion_sample(cv2, crop)
        if previous is not None:
            gray, mask, white = current
            prev_gray, prev_mask, prev_white = previous
            inner = mask & prev_mask
            outer = ~(mask | prev_mask)
            if inner.any() and outer.any():
                diff = cv2.absdiff(gray, prev_gray)
                splash = abs(white[inner].mean() - prev_white[inner].mean())
                measurements.append((diff[inner].mean(), diff[outer].mean(), splash))
        previous = current
    if not measurements:
        return None
    inner, outer, splash = map(float, np.mean(measurements, axis=0))
    return dict(inner_motion=inner, outer_motion=outer, motion_ratio=inner/max(outer, 1.),
                splash_delta=splash, valid_pairs=len(measurements), used_frames=[c.frame_idx for c in selected],
                observed_only=len(observed) >= 2)


class LocalMotionRoiVerifier(BaseRoiVerifier):
    name = "local_motion"

    def __init__(self, drowning_thresh=Settings().drowning_thresh, write_stats=True):
        self.drowning_thresh = drowning_thresh
        self.write_stats = write_stats

    def verify(self, *, track, roi_meta):
        label, risk, reasons = track["label"], track["risk_score"], track["reasons"]
        if (roi_meta is None or label == "swimming" or
                {"insufficient_duration", "insufficient_visibility"}.intersection(reasons)):
            return label, risk, reasons
        try:
            import cv2
        except (ImportError, OSError):
            return label, risk, reasons
        meta = Path(roi_meta)
        stats = _measure(cv2, _load_crops(cv2, meta))
        if stats is None:
            return label, risk, reasons
        inner, ratio, splash = stats["inner_motion"], stats["motion_ratio"], stats["splash_delta"]
        score = risk
        if inner <= 4. and ratio <= 1.15 and splash < .03:
            score = max(0., round(risk - .30, 6))
            reasons = [*reasons, "roi_static_background"]
            if label == "drowning_suspect" and score < self.drowning_thresh:
                label = "uncertain"
        elif ratio >= 1.6 and (inner >= 8. or splash >= .03):
            score = min(1., round(risk + .10, 6))
            reasons = [*reasons, "roi_active_splash"]
            if score >= self.drowning_thresh:
                label = "drowning_suspect"
        if self.write_stats:
            stats.update(track_id=track["track_id"], decision_delta=round(score-risk, 6),
                         original_label=track["label"], verified_label=label)
            save_json(meta.parent/"roi_verifier_stats.json", stats, indent=2)
        return label, score, reasons


def build_contact_sheet(roi_meta):
    """Place the full-frame context above up to twelve chronological annotated crops."""
    try:
        import cv2
    except (ImportError, OSError):
        return None
    meta = Path(roi_meta)
    crops = _load_crops(cv2, meta)
    if not crops:
        return None
    indices = np.linspace(0, len(crops)-1, min(12, len(crops))).round().astype(int)
    tile_w, tile_h, header = 160, 160, 22
    columns = min(4, len(indices))
    sheet = np.full((ceil(len(indices)/columns)*tile_h, columns*tile_w, 3), 24, np.uint8)
    for i, index in enumerate(indices):
        crop = crops[index]
        h, w = crop.image.shape[:2]
        scale = min(tile_w/w, (tile_h-header)/h)
        width, height = max(1, round(w*scale)), max(1, round(h*scale))
        tile = cv2.resize(crop.image, (width, height), interpolation=cv2.INTER_LINEAR)
        x, y, xx, yy = crop.box
        color = (100, 220, 100) if crop.observed else (50, 175, 255)
        cv2.rectangle(tile, (int(x*width/w), int(y*height/h)),
                      (min(width-1, ceil(xx*width/w)-1), min(height-1, ceil(yy*height/h)-1)), color, 1)
        left, top = (i % columns)*tile_w, (i // columns)*tile_h
        cv2.putText(sheet, f"{crop.frame_idx} {'obs' if crop.observed else 'miss'}", (left+5, top+16),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
        x0, y0 = left+(tile_w-width)//2, top+header+(tile_h-header-height)//2
        sheet[y0:y0+height, x0:x0+width] = tile
    destination = meta.parent/"contact_sheet.png"
    context_path = meta.parent/"context.png"
    if context_path.is_file():
        raw = np.frombuffer(context_path.read_bytes(), dtype=np.uint8)
        context = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
        if context is None:
            raise ValueError(f"Cannot decode {context_path}")
        h, w = context.shape[:2]
        width = max(w, sheet.shape[1])
        combined = np.full((h + sheet.shape[0], width, 3), 24, np.uint8)
        left = (width-w)//2
        combined[:h, left:left+w] = context
        left = (width-sheet.shape[1])//2
        combined[h:, left:left+sheet.shape[1]] = sheet
        sheet = combined
    with staged_path(destination) as tmp:
        ok, encoded = cv2.imencode(".png", sheet)
        if not ok:
            raise OSError(f"Cannot encode {destination}")
        tmp.write_bytes(encoded.tobytes())
    return destination
