"""Relink observed track fragments across short gaps and retain explicit missing frames."""
import argparse
from bisect import bisect_right
from collections import defaultdict
from itertools import groupby
import json
from math import ceil, dist, floor, hypot, isclose, isfinite
from pathlib import Path
import sys

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "tracker"

from .schema import validate_tracks
from .water_roi import load_polygon
from beach_fusion import water_candidate
from output_files import save_json


def with_observations(track, obs):
    first, last = obs[0], obs[-1]
    scores = [o["score"] for o in obs if o["is_observed"]]
    gaps = (sum(1 for _ in run) for seen, run in groupby(obs, key=lambda o: o["is_observed"]) if not seen)
    return dict(track, observations=obs, start_frame=first["frame_idx"], end_frame=last["frame_idx"],
                start_time_sec=first["timestamp_sec"], end_time_sec=last["timestamp_sec"],
                duration_sec=last["timestamp_sec"]-first["timestamp_sec"], total_hits=len(scores),
                total_missed=len(obs)-len(scores), max_consecutive_missed=max(gaps, default=0),
                mean_score=sum(scores)/len(scores))


def trim(track):
    obs = track["observations"]
    if not obs or not any(o["is_observed"] for o in obs):
        raise ValueError("Confirmed track has no observations")
    if obs[0]["is_observed"] and obs[-1]["is_observed"]:
        return track
    start = next(i for i in range(len(obs)) if obs[i]["is_observed"])
    end = next(i for i in reversed(range(len(obs))) if obs[i]["is_observed"])
    return with_observations(track, obs[start:end+1])


def gap_observations(a, b):
    span = b["frame_idx"]-a["frame_idx"]
    for offset in range(1, span):
        fraction = offset/span
        box = [x + fraction*(y-x) for x, y in zip(a["bbox_xyxy"], b["bbox_xyxy"])]
        l, t, r, bottom = box
        yield dict(frame_idx=a["frame_idx"]+offset, bbox_xyxy=box,
                   timestamp_sec=a["timestamp_sec"]+fraction*(b["timestamp_sec"]-a["timestamp_sec"]),
                   center_xy=[(l+r)/2, (t+bottom)/2], wh=[r-l, bottom-t],
                   is_observed=False, matched_stage="missed", det_id=None, score=0.)


def endpoint_histograms(video_path, metadata, requests):
    cap = cv2.VideoCapture(str(video_path))
    histograms = {}
    try:
        if (not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) != metadata["width"]
                or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) != metadata["height"]
                or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != metadata["num_frames"]
                or not isclose(cap.get(cv2.CAP_PROP_FPS), metadata["fps"], abs_tol=.001)):
            raise ValueError("Video does not match track dimensions, frame count or FPS")
        for i in range(max(requests, default=-1)+1):
            if not cap.grab():
                raise ValueError(f"Cannot read video frame {i}")
            if i not in requests:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode video frame {i}")
            for key, box in requests[i].items():
                l,t,r,b = box
                dx, dy = .2*(r-l), .2*(b-t)
                crop = frame[ceil(t+dy):floor(b-dy), ceil(l+dx):floor(r-dx)]
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0,1], None, [24,16], [0,180,0,256])
                histograms[key] = cv2.normalize(hist, None, 1., 0., cv2.NORM_L1)
    finally:
        cap.release()
    return histograms


def unreliable_water_link(history_sec, missing_sec, size_a, size_b):
    """Use only the preceding fragment and the first returning box."""
    return (history_sec < 1.5 and missing_sec >= 2.5
            and max(size_a, size_b) > 2 * min(size_a, size_b))


def relink(data, *, polygon=None, shore_buffer_px=50., video=None, water_max_gap_sec=3.5,
           land_max_gap_sec=1.2, min_hist_corr=.45):
    if (not all(isfinite(x) and x >= 0 for x in (shore_buffer_px, water_max_gap_sec, land_max_gap_sec))
            or not -1 <= min_hist_corr <= 1):
        raise ValueError("Invalid relinking thresholds")
    tracks = [trim(t) for t in data["tracks"]]
    validate_tracks(dict(data, tracks=tracks))
    ordered = sorted(tracks, key=lambda t: t["start_frame"])
    starts = [t["start_frame"] for t in ordered]
    fps = data["video"]["fps"]
    contour = np.asarray(polygon, np.float32) if polygon is not None else None
    endpoints = {}
    for t in tracks:
        for side, o in (("end", t["observations"][-1]), ("start", t["observations"][0])):
            wet = contour is None or water_candidate(o["bbox_xyxy"], contour, shore_buffer_px)
            endpoints[t["track_id"], side] = (o, hypot(*o["wh"]), wet)
    requests = defaultdict(dict)
    candidates = []
    for before in tracks:
        a_id = before["track_id"]
        a, size_a, wet_a = endpoints[a_id, "end"]
        stop = bisect_right(starts, a["frame_idx"]+max(water_max_gap_sec,land_max_gap_sec)*fps+1e-8)
        for j in range(bisect_right(starts, a["frame_idx"]), stop):
            after = ordered[j]
            if (after["class_id"], after["class_name"]) != (before["class_id"], before["class_name"]):
                continue
            b_id = after["track_id"]
            b, size_b, wet_b = endpoints[b_id, "start"]
            gap = (b["frame_idx"]-a["frame_idx"])/fps
            wet = wet_a or wet_b
            limit = water_max_gap_sec if wet else land_max_gap_sec
            ratio = size_b/size_a
            mean = (size_a+size_b)/2
            if wet:
                radius = max(75., 2.2*mean+65.*gap)
                compatible = .35 <= ratio <= 2.8
            else:
                radius = max(45., 1.5*mean+80.*gap)
                compatible = .55 <= ratio <= 1.8
            distance = dist(a["center_xy"], b["center_xy"])
            if not compatible or gap > limit+1e-8 or distance > radius or limit == 0:
                continue
            if wet and a["matched_stage"] == "low":
                # The existing gap limit counts endpoint spacing, including the return frame.
                missing_sec = (b["frame_idx"] - a["frame_idx"] - 1) / fps
                if unreliable_water_link(before["duration_sec"], missing_sec, size_a, size_b):
                    continue
            appearance = video is not None and not wet and min(*a["wh"], *b["wh"]) >= 10
            if appearance:
                requests[a["frame_idx"]][a_id,"end"] = a["bbox_xyxy"]
                requests[b["frame_idx"]][b_id,"start"] = b["bbox_xyxy"]
            candidates.append((distance/radius+.5*gap/limit, a_id, b_id, wet, appearance))
    hist = endpoint_histograms(video, data["video"], requests) if video else {}
    ranked = []
    for cost, a_id, b_id, wet, appearance in candidates:
        if appearance:
            corr = cv2.compareHist(hist[a_id,"end"], hist[b_id,"start"], cv2.HISTCMP_CORREL)
            if not isfinite(corr) or corr < min_hist_corr:
                continue
            cost -= .25*corr
        ranked.append((cost, a_id, b_id, wet))

    following, incoming = {}, set()
    water_merges = 0
    for _, a_id, b_id, wet in sorted(ranked):
        if a_id not in following and b_id not in incoming:
            following[a_id] = b_id
            incoming.add(b_id)
            water_merges += int(wet)

    by_id = {t["track_id"]: t for t in tracks}
    merged = []
    for t in tracks:
        tid = t["track_id"]
        if tid in incoming:
            continue
        if tid not in following:
            merged.append(t)
            continue
        obs = list(t["observations"])
        members = list(t.get("source_track_ids", [tid]))
        while tid in following:
            tid = following[tid]
            fragment = by_id[tid]
            tail = fragment["observations"]
            obs.extend(gap_observations(obs[-1], tail[0]))
            obs.extend(tail)
            members.extend(fragment.get("source_track_ids", [tid]))
        merged.append(dict(with_observations(t, obs), source_track_ids=members))
    summary = dict(tracks_before=len(tracks), tracks_after=len(merged), merges_total=len(following),
                   water_merges=water_merges, land_merges=len(following)-water_merges)
    result = dict(data, tracks=merged, stats=dict(data["stats"], confirmed_tracks_count=len(merged)),
                  relink_summary=summary)
    validate_tracks(result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--water-polygon", type=Path)
    parser.add_argument("--shore-buffer-px", type=float, default=50.)
    parser.add_argument("--water-max-gap-sec", type=float, default=3.5)
    parser.add_argument("--land-max-gap-sec", type=float, default=1.2)
    parser.add_argument("--min-hist-corr", type=float, default=.45)
    args = parser.parse_args(argv)
    if args.output.resolve() in {p.resolve() for p in (args.tracks, args.water_polygon, args.video) if p}:
        raise ValueError("Output must differ from inputs")
    data = json.loads(args.tracks.read_text(encoding="utf-8-sig"))
    result = relink(data, polygon=load_polygon(args.water_polygon) if args.water_polygon else None,
                    shore_buffer_px=args.shore_buffer_px, video=args.video, water_max_gap_sec=args.water_max_gap_sec,
                    land_max_gap_sec=args.land_max_gap_sec, min_hist_corr=args.min_hist_corr)
    save_json(args.output, result)
    return result["relink_summary"]


if __name__ == "__main__":
    print(json.dumps(main()))
