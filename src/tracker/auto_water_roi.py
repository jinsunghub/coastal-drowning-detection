"""Estimate a reviewable water polygon from uniformly spaced video samples."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from output_files import save_json, staged_path
from tracker.water_roi import validate_polygon


def sample_video(path, count):
    cap = cv2.VideoCapture(str(path))
    try:
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or length < 2 or count < 2:
            raise ValueError("At least two decodable video frames and two samples are required")
        samples = []
        indices = np.linspace(0, length-1, min(count, length)).round().astype(int)
        for i, idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {idx} of {path}")
            h, w = frame.shape[:2]
            if i == 0:
                shape = (h, w)
                scale = min(1., 480/max(h, w))
                size = (max(2, round(w*scale)), max(2, round(h*scale)))
            if (h, w) != shape or min(h, w) < 2:
                raise ValueError("Inconsistent or invalid video dimensions")
            if i == len(indices)//2:
                preview = frame
            samples.append(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
        return samples, preview
    finally:
        cap.release()


def water_mask(samples):
    reference = np.median(samples, axis=0).astype(np.uint8)
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in samples]
    motion = np.median([cv2.absdiff(a, b) for a, b in zip(grays, grays[1:])], axis=0)
    motion = cv2.blur(motion.astype(np.float32), (5, 5))
    gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    texture = cv2.blur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (5, 5))
    hue, sat, val = cv2.split(cv2.cvtColor(reference, cv2.COLOR_BGR2HSV))
    cool = (hue >= 65) & (hue <= 132) & (sat > 22)
    neutral = (sat < 58) & (val > 35)
    foam = (sat < 50) & (val > 175)
    warm_land = (hue < 64) & (sat > 55)
    moving = motion >= 3
    textured = texture >= 3
    # A flat blue sky and featureless still water look alike in a single frame.
    mask = (cool & (moving | textured)) | ((neutral | foam) & moving) | (~warm_land & (motion > 9))
    row_activity = (moving | textured).mean(axis=1)
    active_rows = np.flatnonzero(row_activity >= .12)
    horizon = int(active_rows[0]) if active_rows.size else 0
    if horizon >= max(2, int(.03*len(mask))):
        mask[:horizon] = False
    # Suppress thin bridges from people or trees before taking a hull. A bridge
    # to a single rooftop can otherwise expand the polygon over an entire beach.
    window = max(3, 2*round(min(mask.shape)*.02)+1)
    mask = cv2.blur(mask.astype(np.float32), (window, window)) >= .55
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)


def estimate(samples, width, height, margin):
    full = [[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]]
    validate_polygon(full)
    mask = water_mask(samples)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return full, 1., True
    component = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    if stats[component, cv2.CC_STAT_AREA] < .05*mask.size:
        return full, 1., True
    mask = (labels == component).astype(np.uint8)
    # A distance transform expands in source-pixel units without a large structuring element.
    radius = margin * mask.shape[1]/width
    if radius > 0:
        distance = cv2.distanceTransform(1-mask, cv2.DIST_L2, 5)
        mask = (distance <= radius).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    perimeter = cv2.arcLength(hull, True)
    points = hull
    for epsilon in (.002, .005, .01, .02, .04, .08):
        points = cv2.approxPolyDP(hull, epsilon*perimeter, True)
        if len(points) <= 16:
            break
    if not 4 <= len(points) <= 16:
        # Keep the detected component when simplification produces a triangle.
        x, y, w, h = cv2.boundingRect(hull)
        points = np.array([[x,y], [x+w-1,y], [x+w-1,y+h-1], [x,y+h-1]])
    factors = [(width-1)/(mask.shape[1]-1), (height-1)/(mask.shape[0]-1)]
    polygon = np.rint(points.reshape(-1, 2)*factors).astype(np.int32)
    area = cv2.contourArea(polygon)/((width-1)*(height-1))
    polygon = polygon.tolist()
    try:
        validate_polygon(polygon)
    except ValueError:
        return full, 1., True
    return (polygon, area, False) if area >= .05 else (full, 1., True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--sample-frames", type=int, default=16)
    parser.add_argument("--margin-px", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview-out", type=Path)
    args = parser.parse_args(argv)
    paths = [p.resolve() for p in (args.video, args.output, args.preview_out) if p]
    if len(set(paths)) != len(paths) or args.margin_px < 0 or args.sample_frames < 2:
        raise ValueError("Use distinct paths, at least two samples and a nonnegative margin")
    samples, preview = sample_video(args.video, args.sample_frames)
    h, w = preview.shape[:2]
    polygon, area, fallback = estimate(samples, w, h, args.margin_px)
    result = dict(polygon=polygon, video=str(args.video), width=w, height=h, water_area_ratio=area, fallback=fallback)
    if args.preview_out:
        overlay = preview.copy()
        points = np.asarray(polygon, np.int32)
        cv2.fillPoly(overlay, [points], (155, 185, 0))
        image = cv2.addWeighted(preview, .70, overlay, .30, 0.)
        cv2.polylines(image, [points], True, (0, 0, 255), 2, cv2.LINE_AA)
        label = f"Water ROI {area:.1%}" + (" (full-frame fallback)" if fallback else "")
        for color, thickness in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
            cv2.putText(image, label, (8, min(26, h-1)), cv2.FONT_HERSHEY_SIMPLEX, .65, color, thickness, cv2.LINE_AA)
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise OSError("Cannot encode water ROI preview")
        with staged_path(args.preview_out) as tmp:
            tmp.write_bytes(png.tobytes())
            save_json(args.output, result, indent=2)
    else:
        save_json(args.output, result, indent=2)
    return result


if __name__ == "__main__":
    main()
