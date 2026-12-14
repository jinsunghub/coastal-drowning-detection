"""Validation of Phase 1/2 JSON objects. Failures identify the offending field."""
from datetime import datetime
from math import isclose, isfinite

from .water_roi import validate_polygon


def require(condition, field):
    if not condition:
        raise ValueError(f"Invalid or missing {field}")


def obj(x, key):
    require(isinstance(x, dict) and isinstance(x.get(key), dict), key)
    return x[key]


def array(x, key, length=None):
    value = x.get(key)
    require(isinstance(value, list) and (length is None or len(value) == length), key)
    return value


def number(value):
    return type(value) in (float, int) and isfinite(value)


def numeric(x, key, minimum=0., maximum=float("inf")):
    value = x.get(key)
    require(number(value) and minimum <= value <= maximum, key)
    return value


def integer(x, key, minimum=0):
    value = x.get(key)
    require(type(value) is int and value >= minimum, key)
    return value


def strings(x, *keys):
    for key in keys:
        require(isinstance(x.get(key), str) and x[key].strip(), key)


def near(actual, expected, field):
    require(number(actual) and isclose(actual, expected, rel_tol=1e-8, abs_tol=.00101), field)


def common(data):
    require(isinstance(data, dict) and data.get("schema_version") == "1.0", "schema_version")
    video = obj(data, "video")
    strings(video, "filename", "path")
    integer(video, "width", 1)
    integer(video, "height", 1)
    integer(video, "num_frames")
    require(numeric(video, "fps") > 0, "fps")
    stats = obj(data, "stats")
    numeric(stats, "avg_fps")
    strings(stats, "created_at")
    datetime.fromisoformat(stats["created_at"])
    return video, stats


def bbox(item, video):
    coords = array(item, "bbox_xyxy", 4)
    require(all(map(number, coords)), "bbox_xyxy")
    x1, y1, x2, y2 = coords
    require(0 <= x1 < x2 <= video["width"] and 0 <= y1 < y2 <= video["height"], "bbox_xyxy")
    return coords


def validate_detections(data):
    video, stats = common(data)
    detector = obj(data, "detector")
    strings(detector, "framework", "model_tag", "config", "checkpoint")
    threshold = numeric(detector, "score_thr", 0, 1)
    require(all(type(n) is int and n > 0 for n in array(detector, "input_size", 2)), "input_size")
    last_idx, last_time, count = -1, -1., 0
    for frame in array(data, "frames"):
        require(isinstance(frame, dict), "frame")
        idx = integer(frame, "frame_idx")
        stamp = numeric(frame, "timestamp_sec")
        require(last_idx < idx < video["num_frames"] and stamp >= last_time, "frame order")
        last_idx, last_time = idx, stamp
        ids = []
        for det in array(frame, "detections"):
            require(isinstance(det, dict), "detection")
            ids.append(integer(det, "det_id"))
            bbox(det, video)
            numeric(det, "score", threshold, 1)
            integer(det, "class_id")
            strings(det, "class_name")
        require(sorted(ids) == list(range(len(ids))), "det_id sequence")
        count += len(ids)
    require(integer(stats, "total_detections") == count, "total_detections")


def validate_config(cfg):
    require(cfg.get("algorithm") == "bytetrack_tiny", "algorithm")
    high = numeric(cfg, "high_thresh", 0, 1)
    numeric(cfg, "low_thresh", 0, high)
    if "nms_iou" in cfg:
        require(numeric(cfg, "nms_iou", 0, 1) > 0, "nms_iou (0 < nms_iou <= 1)")
    if "nms_center_dist_px" in cfg:
        numeric(cfg, "nms_center_dist_px")
    if "water_polygon" in cfg:
        validate_polygon(cfg["water_polygon"])
    for key in ("max_box_area_ratio", "max_box_height_ratio"):
        if key in cfg:
            require(numeric(cfg, key, 0, 1) > 0, key)
    require(cfg.get("matching_metric") in ("diou", "center_dist", "hybrid"), "matching_metric")
    numeric(cfg, "match_thresh")
    numeric(cfg, "max_center_dist_px")
    if "max_center_dist_ratio" in cfg:
        numeric(cfg, "max_center_dist_ratio")
    integer(cfg, "min_hits", 1)
    integer(cfg, "max_age")
    if "tentative_max_age" in cfg:
        integer(cfg, "tentative_max_age")


def validate_tracks(data):
    video, stats = common(data)
    strings(obj(data, "source_detections"), "path", "model_tag", "checkpoint")
    cfg = obj(data, "tracker")
    validate_config(cfg)
    tracks = array(data, "tracks")
    require(integer(stats, "confirmed_tracks_count") == len(tracks), "confirmed_tracks_count")
    require(integer(stats, "raw_tracks_count") >= len(tracks), "raw_tracks_count")
    last_id = -1
    assigned = set()
    for t in tracks:
        require(isinstance(t, dict), "track")
        track_id = integer(t, "track_id")
        require(track_id > last_id, "track_id order")
        last_id = track_id
        integer(t, "class_id")
        strings(t, "class_name")
        start, end = integer(t, "start_frame"), integer(t, "end_frame")
        require(start <= end < video["num_frames"], "track frame range")
        obs = array(t, "observations", end-start+1)
        hits = gap = longest = 0
        score_sum, last_time = 0., -1.
        for idx, o in enumerate(obs, start):
            require(isinstance(o, dict), "observation")
            require(integer(o, "frame_idx") == idx, "observation frame_idx")
            stamp = numeric(o, "timestamp_sec")
            require(stamp >= last_time, "observation timestamp order")
            last_time = stamp
            x1, y1, x2, y2 = bbox(o, video)
            for field, expected in (("center_xy", [(x1+x2)/2, (y1+y2)/2]),
                                    ("wh", [x2-x1, y2-y1])):
                for actual, wanted in zip(array(o, field, 2), expected):
                    near(actual, wanted, field)
            score = numeric(o, "score", 0, 1)
            require(type(o.get("is_observed")) is bool and "det_id" in o, "observation flags")
            if o["is_observed"]:
                key = (idx, integer(o, "det_id"))
                require(key not in assigned, "duplicate detection assignment")
                assigned.add(key)
                stage = "high" if score >= cfg["high_thresh"] else "low"
                require(score >= cfg["low_thresh"] and o.get("matched_stage") == stage, "matched_stage")
                require(stage == "high" or hits >= cfg["min_hits"], "tentative low match")
                score_sum += score
                hits += 1
                gap = 0
            else:
                require(o.get("matched_stage") == "missed" and score == 0 and o["det_id"] is None,
                        "missed observation")
                gap += 1
                longest = max(longest, gap)
        require(obs[0]["is_observed"] and obs[-1]["is_observed"], "trimmed observations")
        require(integer(t, "total_hits", cfg["min_hits"]) == hits, "total_hits")
        require(integer(t, "total_missed") == len(obs)-hits, "total_missed")
        require(integer(t, "max_consecutive_missed") == longest, "max_consecutive_missed")
        near(numeric(t, "mean_score", 0, 1), score_sum/hits, "mean_score")
        for key, expected in (("start_time_sec", obs[0]["timestamp_sec"]),
                              ("end_time_sec", last_time),
                              ("duration_sec", last_time-obs[0]["timestamp_sec"])):
            near(numeric(t, key), expected, key)
