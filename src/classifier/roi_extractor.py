"""Sample peak-window crops from unannotated video frames."""
from collections import defaultdict
import json
from math import ceil, floor, isfinite
import os
import shutil
from uuid import uuid4

from output_files import staged_path


def crop_box(box, width, height, pad_ratio, min_px):
    result = []
    for lo, hi, extent in zip(box[:2], box[2:], (width, height)):
        span = min(extent, max(min_px, ceil((hi-lo)*pad_ratio)))
        start = max(0, min(extent-span, floor((lo+hi-span)/2)))
        result.append((start, start+span))
    (x1, x2), (y1, y2) = result
    return [x1, y1, x2, y2]


def read_frames(cv2, source, video):
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {source}")
        for idx in range(video["num_frames"]):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (video["height"], video["width"]):
                raise ValueError(f"Source video differs from tracks at frame {idx}")
            yield idx, frame
    finally:
        cap.release()


def write_png(cv2, path, image):
    ok, png = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Cannot encode {path}")
    path.write_bytes(png.tobytes())


def context_image(cv2, frame, box):
    height, width = frame.shape[:2]
    w = min(width, 640)
    h = max(1, round(height*w/width))
    image = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = box
    left, top = floor(x1*w/width), floor(y1*h/height)
    right, bottom = ceil(x2*w/width)-1, ceil(y2*h/height)-1
    red = (0, 0, 255)
    cv2.rectangle(image, (left, top), (right, bottom), red, 1)
    cv2.circle(image, ((left+right)//2, (top+bottom)//2), max(8, (max(right-left, bottom-top)//2)+4), red, 2)
    return image


def clip_frame(cv2, frame, obs, pad_ratio, min_px, size):
    height, width = frame.shape[:2]
    box = obs["bbox_xyxy"]
    x, y, right, bottom = crop_box(box, width, height, max(3., pad_ratio), max(160, min_px))
    scale = size / max(right-x, bottom-y)
    w, h = max(1, round((right-x)*scale)), max(1, round((bottom-y)*scale))
    crop = cv2.resize(frame[y:bottom, x:right], (w, h))
    dx, dy = (size-w)//2, (size-h)//2
    canvas = cv2.copyMakeBorder(crop, dy, size-h-dy, dx, size-w-dx, cv2.BORDER_CONSTANT)

    def point(px, py):
        col = min(w-1, max(0, round((px-x)*w/(right-x))))
        row = min(h-1, max(0, round((py-y)*h/(bottom-y))))
        return dx + col, dy + row

    color = (0, 255, 0) if obs["is_observed"] else (0, 255, 255)
    cv2.rectangle(canvas, point(*box[:2]), point(*box[2:]), color, 1)
    cv2.putText(canvas, f"t={obs['timestamp_sec']:.1f}s", (5, 16), cv2.FONT_HERSHEY_SIMPLEX,
                .45, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def export_rois(cv2, source, data, result, root, labels, pad_ratio, min_px, sample_fps,
                export_clips=False, clip_fps=4.0, clip_size=320, max_clip_sec=8.0):
    video = data["video"]
    jobs = defaultdict(list)
    clips = defaultdict(list)
    if export_clips and (not isfinite(clip_fps) or clip_fps <= 0 or not isfinite(max_clip_sec)
                         or max_clip_sec <= 0 or type(clip_size) is not int or clip_size < 2 or clip_size % 2):
        raise ValueError("Clip rate and duration must be positive and finite, and mp4v size must be even")
    contexts = defaultdict(list)
    selected = {}
    for t, summary in zip(data["tracks"], result["tracks"]):
        if summary["label"] not in labels:
            continue
        tid = t["track_id"]
        peak = summary["peak_window"]
        offset = peak["start_frame"]-t["start_frame"]
        end = peak["end_frame"]-t["start_frame"]
        middle = t["observations"][(offset + end)//2]
        contexts[middle["frame_idx"]].append((tid, middle["bbox_xyxy"]))
        if export_clips:
            fps = video["fps"]
            duration = min((end-offset+1)/fps, max_clip_sec)
            start = offset + max(0., (end-offset+1-duration*fps)/2)
            count = max(1, min(ceil(duration*clip_fps), floor(max_clip_sec*clip_fps)))
            for i in range(count):
                obs = t["observations"][min(end, round(start+i*fps/clip_fps))]
                clips[obs["frame_idx"]].append((tid, obs, i == count-1))
        step = max(1., video["fps"]/sample_fps)
        n = 0
        while offset + round(n*step) <= end:
            obs = t["observations"][offset + round(n*step)]
            jobs[obs["frame_idx"]].append((tid, obs))
            n += 1
        selected[tid] = summary
    if not selected:
        return
    root.mkdir(parents=True, exist_ok=True)
    # Publish a whole crop set together; retain previous runs referenced by other JSON files.
    destination = root / f"{source.stem}_{uuid4().hex}"
    entries = defaultdict(list)
    staging = root / f".{destination.name}.tmp"
    staging.mkdir()
    writers = {}
    try:
        for tid in selected:
            (staging/f"track_{tid}").mkdir(parents=True)
        for idx, frame in read_frames(cv2, source, video):
            for tid, obs, last in clips.get(idx, ()):
                if tid not in writers:
                    path = staging/f"track_{tid}"/"clip.mp4"
                    writers[tid] = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                                   clip_fps, (clip_size, clip_size))
                    if not writers[tid].isOpened():
                        raise OSError(f"Cannot encode {path}")
                writers[tid].write(clip_frame(cv2, frame, obs, pad_ratio, min_px, clip_size))
                if last:
                    writers.pop(tid).release()
            for tid, box in contexts.get(idx, ()):
                write_png(cv2, staging/f"track_{tid}"/"context.png", context_image(cv2, frame, box))
            for tid, obs in jobs.get(idx, ()):
                coords = crop_box(obs["bbox_xyxy"], video["width"], video["height"], pad_ratio, min_px)
                x1, y1, x2, y2 = coords
                filename = f"frame_{idx:06d}.png"
                path = staging/f"track_{tid}"/filename
                write_png(cv2, path, frame[y1:y2, x1:x2])
                entries[tid].append(dict(filename=filename, frame_idx=idx, timestamp_sec=obs["timestamp_sec"],
                                         crop_xyxy=coords, bbox_xyxy=obs["bbox_xyxy"], is_observed=obs["is_observed"]))
        for tid, summary in selected.items():
            meta = dict(track_id=tid, video=source.as_posix(), peak_window=summary["peak_window"],
                        sample_fps=sample_fps, min_crop_px=min_px, pad_ratio=pad_ratio, crops=entries[tid],
                        context_image="context.png")
            if export_clips:
                meta["clip_video"] = "clip.mp4"
            (staging/f"track_{tid}"/"roi_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(staging, destination)
    finally:
        for writer in writers.values():
            writer.release()
        if staging.exists():
            shutil.rmtree(staging)
    for tid, summary in selected.items():
        summary["roi_crops"] = dict(exported=True, dir=(destination/f"track_{tid}").as_posix(), num_crops=len(entries[tid]))


def draw_alert_frame(cv2, frame, entries, idx):
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, .45
    height, width = frame.shape[:2]
    alerts = []
    for summary, obs in entries:
        x1, y1, x2, y2 = map(round, obs["bbox_xyxy"])
        if summary["label"] == "drowning_suspect":
            alerts.append((summary, (x1, y1, x2, y2)))
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (104, 117, 112), 1)

    # Wrap the active IDs on narrow frames. Measure the banner before placing alert labels.
    lines = [f"ALERTS: {len(alerts)}"]
    for i, (summary, _) in enumerate(alerts):
        item = ("[ID " if i == 0 else "") + str(summary["track_id"]) + ("]" if i == len(alerts)-1 else ",")
        line = lines[-1] + " " + item
        if cv2.getTextSize(line, font, scale, 1)[0][0] + 8 > width:
            lines.append(item)
        else:
            lines[-1] = line
    banner_height = 18 * len(lines)
    red = (20, 20, 245)
    for summary, (x1, y1, x2, y2) in alerts:
        peak = summary["peak_window"]
        text = f'ID {summary["track_id"]} DROWNING? {summary["risk_score"]:.2f}'
        if peak["start_frame"] <= idx <= peak["end_frame"]:
            text += " PEAK"
        cv2.rectangle(frame, (x1, y1), (x2, y2), red, 2)
        (w, h), baseline = cv2.getTextSize(text, font, scale, 1)
        x = max(0, min(x1, width-w-4))
        y = min(height-baseline-1, max(banner_height+h+3, y1-4))
        cv2.rectangle(frame, (x, y-h-2), (x+w+3, y+baseline), (15, 15, 110), -1)
        cv2.putText(frame, text, (x+1, y), font, scale, (245, 245, 255), 1, cv2.LINE_AA)
    for n, line in enumerate(lines):
        w = cv2.getTextSize(line, font, scale, 1)[0][0]
        cv2.rectangle(frame, (0, n*18), (w+8, (n+1)*18-1), (20, 20, 32), -1)
        cv2.putText(frame, line, (4, n*18+13), font, scale, (235, 235, 255), 1, cv2.LINE_AA)


def overlay(cv2, source, data, result, output, focus_alerts=False):
    video = data["video"]
    timeline = defaultdict(list)
    for t, summary in zip(data["tracks"], result["tracks"]):
        for obs in t["observations"]:
            timeline[obs["frame_idx"]].append((summary, obs))
    styles = {"swimming": ("SWIM", (20, 220, 20)), "drowning_suspect": ("DROWNING?", (20, 20, 235)),
              "uncertain": ("UNCERTAIN", (20, 220, 235))}
    with staged_path(output) as tmp:
        writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), video["fps"],
                                 (video["width"], video["height"]))
        try:
            if not writer.isOpened():
                raise OSError(f"Cannot encode {output}")
            for idx, frame in read_frames(cv2, source, video):
                if focus_alerts:
                    draw_alert_frame(cv2, frame, timeline.get(idx, ()), idx)
                    writer.write(frame)
                    continue
                for summary, obs in timeline.get(idx, ()):
                    label, color = styles[summary["label"]]
                    x1, y1, x2, y2 = map(round, obs["bbox_xyxy"])
                    text = f'{summary["track_id"]} {label} {summary["risk_score"]:.2f}'
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
                    cv2.putText(frame, text, (min(x1, max(0,video["width"]-135)), max(12,y1-3)),
                                cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
                writer.write(frame)
        finally:
            writer.release()
