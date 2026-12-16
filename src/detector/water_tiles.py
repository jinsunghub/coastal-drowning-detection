"""Filter SAHI tile grids against the estimated water polygon."""
import cv2
import numpy as np


def filter_water_tiles(bounds, width, height, water_polygon, margin_px=40):
    """Keep the full-frame entry and tiles intersecting the dilated water ROI."""
    bounds = list(bounds)
    if not bounds or water_polygon is None or len(water_polygon) < 3:
        return bounds
    if margin_px < 0:
        raise ValueError("margin_px must be nonnegative")
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.asarray(water_polygon, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts], 1)
    if not mask.any():
        return bounds
    kept = [bounds[0]]
    for crop in bounds[1:]:
        x1, y1, x2, y2 = crop
        ex1 = max(0, int(x1) - margin_px)
        ey1 = max(0, int(y1) - margin_px)
        ex2 = min(width, int(x2) + margin_px)
        ey2 = min(height, int(y2) + margin_px)
        if ex1 < ex2 and ey1 < ey2 and mask[ey1:ey2, ex1:ex2].any():
            kept.append(crop)
    return kept
