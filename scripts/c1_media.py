"""Build the same short review media for each confirmed candidate window."""
import json
from math import ceil, floor
from pathlib import Path
import cv2
from classifier.roi_extractor import clip_frame, context_image, crop_box, write_png
from classifier.roi_verifier import build_contact_sheet
from classifier.vlm_verifier import transmission_image

def build_roi_from_memory(
    frame_buf, track, item, video_meta, video_path: Path, dest_dir: Path, *,
    pad_ratio=2.0, min_px=64, sample_fps=4.0, clip_fps=4.0, clip_size=320,
):
    dest_dir.mkdir(parents=True, exist_ok=True)
    tid = track["track_id"]
    peak = item["peak_window"]
    offset = peak["start_frame"] - track["start_frame"]
    end = peak["end_frame"] - track["start_frame"]
    obs_list = track["observations"]
    fps = video_meta["fps"]
    width, height = video_meta["width"], video_meta["height"]

    mid_obs = obs_list[(offset + end) // 2]
    mid_frame = frame_buf.get(mid_obs["frame_idx"])
    if mid_frame is not None:
        write_png(cv2, dest_dir / "context.png", context_image(cv2, mid_frame, mid_obs["bbox_xyxy"]))

    longest = end - offset + 1
    max_clip_sec = max(1.0, longest / fps + 1.0)
    duration = min(longest / fps, max_clip_sec)
    start = offset + max(0.0, (longest - duration * fps) / 2.0)
    count = max(1, min(ceil(duration * clip_fps), floor(max_clip_sec * clip_fps)))
    clip_path = dest_dir / "clip.mp4"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), clip_fps, (clip_size, clip_size))
    if not writer.isOpened():
        raise OSError(f"Cannot encode {clip_path}")
    try:
        for i in range(count):
            obs = obs_list[min(end, round(start + i * fps / clip_fps))]
            frame = frame_buf.get(obs["frame_idx"])
            if frame is not None:
                writer.write(clip_frame(cv2, frame, obs, pad_ratio, min_px, clip_size))
    finally:
        writer.release()

    entries = []
    step = max(1.0, fps / sample_fps)
    n = 0
    while offset + round(n * step) <= end:
        obs = obs_list[offset + round(n * step)]
        fidx = obs["frame_idx"]
        frame = frame_buf.get(fidx)
        if frame is not None:
            coords = crop_box(obs["bbox_xyxy"], width, height, pad_ratio, min_px)
            x1, y1, x2, y2 = coords
            fname = f"frame_{fidx:06d}.png"
            write_png(cv2, dest_dir / fname, frame[y1:y2, x1:x2])
            entries.append(dict(
                filename=fname, frame_idx=fidx, timestamp_sec=obs["timestamp_sec"],
                crop_xyxy=coords, bbox_xyxy=obs["bbox_xyxy"], is_observed=obs["is_observed"],
            ))
        n += 1

    meta = dict(
        track_id=tid, video=video_path.as_posix(), peak_window=peak, sample_fps=sample_fps,
        min_crop_px=min_px, pad_ratio=pad_ratio, crops=entries,
        context_image="context.png", clip_video="clip.mp4",
    )
    roi_meta_path = dest_dir / "roi_meta.json"
    roi_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sheet = build_contact_sheet(roi_meta_path)
    if sheet:
        mime, jpg = transmission_image(sheet.read_bytes())
        if mime == "image/jpeg":
            (dest_dir / "contact_sheet.jpg").write_bytes(jpg)
    return roi_meta_path
