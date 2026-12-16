"""Replay C1 RF-DETR detections alone and with SSPNet. Stops before ROI review."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import c1
from tracker.schema import (array, bbox, integer, near, numeric, require, strings,
                            validate_detections)
from tracker.water_roi import load_polygon


def read(path):
    return json.loads(path.read_bytes())


def load_rf(root):
    run = read(root / "run.json")
    video = read(root / "reviews.json")["video"]
    strings(video, "filename", "path")
    for field in ("width", "height", "num_frames"):
        integer(video, field, 1)
    fps = numeric(run, "source_fps")
    require(fps > 0, "source_fps")
    step = integer(run, "step", 1)
    expected = range(0, integer(run, "source_frames", 1), step)
    require(len(expected) == video["num_frames"] == run["frames"], "frame count")
    near(video["fps"], fps / step, "sampled video fps")
    near(run["sample_fps"], fps / step, "sample_fps")
    with (root / "detections.jsonl").open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream]
    require(len(rows) == len(expected), "RF frame count")
    for idx, row in zip(expected, rows):
        require(integer(row, "source") == idx, "RF source index")
        for det in array(row, "raw"):
            bbox(det, video)
            numeric(det, "score", 0, 1)
        row.pop("fused", None)
    return run, video, rows


def align_sspnet(doc, video, run, rows):
    """Match by original decoded frame, never by position in the sampled list."""
    validate_detections(doc)
    require("sspnet" in doc["detector"]["framework"].lower(), "SSPNet framework")
    other = doc["video"]
    for field in ("filename", "width", "height"):
        require(other[field] == video[field], field)
    require(other["num_frames"] == run["source_frames"], "SSPNet source frame count")
    near(other["fps"], run["source_fps"], "SSPNet fps")
    frames = {f["frame_idx"]: f for f in doc["frames"]}
    aligned = []
    for row in rows:
        idx = row["source"]
        require(idx in frames, f"SSPNet frame {idx}")
        frame = frames[idx]
        near(frame["timestamp_sec"], idx / run["source_fps"], f"timestamp at {idx}")
        aligned.append([d for d in frame["detections"]
                        if d["class_name"].lower() in ("person", "swimmer")])
    return aligned


def replay(dest, video, fps, rows, water, deep, profile, extra=None, detector=None):
    dest.mkdir()
    monitor = c1.Monitor(video, water, deep, profile)
    candidates = {}
    count = 0
    with (dest / "fused.jsonl").open("w", encoding="utf8") as stream:
        for i, row in enumerate(rows):
            idx = row["source"]
            boxes = None if extra is None else extra[i]
            fused, alerts = monitor.step(i, idx / fps, row["raw"], sspnet_boxes=boxes)
            count += len(fused)
            stream.write(json.dumps(dict(source=idx, fused=fused), allow_nan=False) + "\n")
            for key, _, item in alerts:
                candidates[key] = dict(item, source_frame=rows[item["first_alert_frame"]]["source"])
    tracks = monitor.tracks
    source = tracks["source_detections"]
    source["path"] = "fused.jsonl"
    if detector:
        source["model_tag"] += "+" + detector["model_tag"]
        source["checkpoint"] += "+" + Path(detector["checkpoint"]).name
    c1.write(dest / "tracks.json", tracks)
    c1.write(dest / "candidates.json", candidates)
    return dict(fused_boxes=count, tracks=len(tracks["tracks"]), candidates=len(candidates))


def compare(c1_dir, out, sspnet=None):
    run, video, rows = load_rf(c1_dir)
    water = load_polygon(c1_dir / "water.json")
    deep_path = c1_dir / "deep.json"
    deep = load_polygon(deep_path) if deep_path.exists() else None
    profile = c1.DetectionProfile(**run.get("detection_profile", {}))
    doc = read(sspnet) if sspnet else None
    extra = align_sspnet(doc, video, run, rows) if sspnet else None
    out.mkdir(parents=True, exist_ok=False)
    inputs = (video, run["source_fps"], rows, water, deep, profile)
    baseline = replay(out / "rf", *inputs)
    result = dict(filename=video["filename"], frames=len(rows), step=run["step"],
                  detection_profile=asdict(profile), rf=baseline, rf_sspnet=None,
                  candidate_delta=None, stage="before_review")
    if extra is not None:
        combined = replay(out / "rf_sspnet", *inputs, extra, doc["detector"])
        result.update(rf_sspnet=combined, sspnet=doc["detector"],
                      candidate_delta=combined["candidates"] - baseline["candidates"])
    c1.write(out / "comparison.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c1-dir", type=Path, required=True, help="Completed C1 output directory")
    parser.add_argument("--sspnet", type=Path, help="SSPNet detection JSON. Omit for baseline only.")
    parser.add_argument("--out", type=Path, required=True, help="New comparison directory")
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
