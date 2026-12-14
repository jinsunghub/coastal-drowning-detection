"""Synthetic acceptance cases. Run directly to write the 900-frame fixture."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracker.metrics import costs, hard_nms
from tracker.schema import validate_detections, validate_tracks
from tracker.tiny_tracker import Config, OnlineTracker, track_video
from tracker.water_roi import point_in_polygon


def det(x, y=40, score=.8):
    return dict(det_id=0, bbox_xyxy=[x, y, x+12., y+12.], score=score,
                class_id=0, class_name="person")


def fixture(series):
    frames = []
    for i, detections in enumerate(series):
        for j, d in enumerate(detections):
            d["det_id"] = j
        frames.append(dict(frame_idx=i, timestamp_sec=i/30, detections=detections))
    return dict(schema_version="1.0", video=dict(filename="synthetic_coastal.mp4",
                path="data/raw_videos/synthetic_coastal.mp4", width=320, height=144, fps=30.,
                num_frames=len(frames)), detector=dict(framework="synthetic", model_tag="fixture",
                config="synthetic", checkpoint="synthetic", score_thr=.1, input_size=[320, 144]),
                stats=dict(total_detections=sum(len(f["detections"]) for f in frames),
                           avg_fps=0., created_at="2026-12-07T00:00:00+09:00"), frames=frames)


def run(series, **kwargs):
    result = track_video(fixture(series), "fixture.json", Config(**kwargs))
    validate_tracks(result)
    return result


def test_center_nms_gates_and_tracker_compatibility():
    items = fixture([[det(10), det(28, score=.7), det(29), det(10)]])["frames"][0]["detections"]
    items[2]["class_name"] = "boat"
    items[3]["class_id"] = 1
    assert hard_nms(items, .45, 0) == items
    assert hard_nms(items, 1., 18) == [items[0], *items[2:]]
    assert hard_nms(items, .45, 17.99) == items
    tracked = run([[det(10), det(28)]], min_hits=1, nms_iou=1., nms_center_dist_px=18)
    assert len(tracked["tracks"]) == 1
    del tracked["tracker"]["nms_center_dist_px"]
    validate_tracks(tracked)


@pytest.mark.parametrize("radius", [-1., float("nan"), float("inf")])
def test_invalid_center_nms(radius):
    with pytest.raises(ValueError):
        hard_nms([], .45, radius)
    with pytest.raises(ValueError):
        run([], nms_center_dist_px=radius)


@pytest.mark.parametrize("metric", ["diou", "center_dist", "hybrid"])
def test_zero_iou(metric):
    xs = [20, 25, 33, 43, 55, 68, 81, 94]
    result = run([[det(x)] for x in xs], matching_metric=metric)
    assert any(b-a >= 12 for a, b in zip(xs, xs[1:]))
    assert result["stats"]["raw_tracks_count"] == 1
    assert result["tracks"][0]["total_hits"] == len(xs)


def test_occlusion():
    series = [[det(30+i)] for i in range(5)]
    series += [[det(35, score=.14)]] + [[] for _ in range(10)] + [[det(46)]]
    t, = run(series)["tracks"]
    assert [o["matched_stage"] for o in t["observations"]] == ["high"]*5+["low"]+["missed"]*10+["high"]
    assert t["total_hits"] == 7 and t["max_consecutive_missed"] == 10
    assert t["mean_score"] == pytest.approx((6*.8+.14)/7)


def test_foam():
    series = [[det(20)] for _ in range(9)]
    series[1].append(det(130, score=.35))
    series[2].append(det(130, score=.35))
    series[3].append(det(130, score=.14))
    series[7].append(det(230, score=.35))
    result = run(series)
    assert result["stats"]["raw_tracks_count"] == 3
    t, = result["tracks"]
    assert t["total_hits"] == 9


def test_zero_area_diou_cost():
    import numpy as np

    with np.errstate(divide="raise", invalid="raise"):
        cost = costs([[4, 5, 4, 5]], [[4, 5, 4, 5]], [0], "diou", 35., 2.5)
    assert cost[0, 0] == 1.


@pytest.mark.parametrize("flag,limit,oversized", [
    ("--max-box-area-ratio", .125, [0, 0, 81, 72]),
    ("--max-box-height-ratio", .5, [0, 0, 80, 73]),
])
def test_box_limit_before_nms(tmp_path, flag, limit, oversized):
    from tracker import run_tracker

    # 80 x 72 is exactly 1/8 of the 320 x 144 frame and half its height.
    data = fixture([[dict(det(0, score=.95), bbox_xyxy=oversized),
                     dict(det(0), bbox_xyxy=[0, 0, 80, 72]), det(160)] for _ in range(3)])
    src, out = tmp_path/"det.json", tmp_path/"out.json"
    src.write_text(json.dumps(data))
    result = run_tracker.run(run_tracker.parse_args(["--detections", str(src), "--output", str(out), flag, str(limit)]))
    assert result["tracker"][flag[2:].replace("-", "_")] == limit
    assert [[o["det_id"] for o in t["observations"]] for t in result["tracks"]] == [[1]*3, [2]*3]
    baseline = track_video(data, "det.json")
    assert baseline["tracks"][0]["observations"][0]["det_id"] == 0
    for key in ("max_box_area_ratio", "max_box_height_ratio"):
        del baseline["tracker"][key]
    validate_tracks(baseline)


@pytest.mark.parametrize("key", ["max_box_area_ratio", "max_box_height_ratio"])
@pytest.mark.parametrize("bad", [0, 1.1, float("nan")])
def test_invalid_box_limit(key, bad):
    data = fixture([[det(20)]])
    with pytest.raises(ValueError, match=key):
        track_video(data, "det.json", Config(**{key: bad}))
    tracks = track_video(data, "det.json")
    tracks["tracker"][key] = bad
    with pytest.raises(ValueError, match=key):
        validate_tracks(tracks)


@pytest.mark.parametrize("wrapped", [False, True])
def test_water_polygon_cli(tmp_path, wrapped):
    from tracker import run_tracker

    # The higher-scoring land box overlaps the water box enough to suppress it before filtering.
    data = fixture([[det(23, score=.95), det(26, score=.8), det(120)] for _ in range(5)])
    polygon = [[32, 30], [60, 30], [60, 60], [32, 60]]
    roi, source, output = tmp_path/"roi.json", tmp_path/"det.json", tmp_path/"tracks.json"
    roi.write_text(json.dumps({"polygon": polygon} if wrapped else polygon))
    source.write_text(json.dumps(data))
    run_tracker.run(run_tracker.parse_args(["--detections", str(source), "--output", str(output),
                                            "--water-polygon", str(roi)]))
    result = json.loads(output.read_bytes())
    validate_tracks(result)
    assert result["tracker"]["water_polygon"] == polygon and result["stats"]["raw_tracks_count"] == 1
    track, = result["tracks"]
    assert [o["det_id"] for o in track["observations"]] == [1]*5


def test_concave_polygon_and_boundary():
    polygon = [(0, 0), (6, 0), (6, 6), (3, 3), (0, 6)]
    for vertices in (polygon, polygon[::-1]):
        assert all(point_in_polygon(p, vertices) for p in [(0, 0), (3, 0), (4, 4), (3, 2)])
        assert not point_in_polygon((3, 4), vertices)
        assert not point_in_polygon((8, 0), vertices)


@pytest.mark.parametrize("polygon", [[[0, 0], [1, 1]], [[0, 0], [1, 2], [2, float("nan")]],
                                    [[0, 0], [1, 1], [2, 2]]])
def test_invalid_water_polygon(tmp_path, polygon):
    from tracker import run_tracker

    source, roi, output = tmp_path/"det.json", tmp_path/"roi.json", tmp_path/"tracks.json"
    source.write_text(json.dumps(fixture([[det(20)]])))
    roi.write_text(json.dumps(polygon))
    with pytest.raises(ValueError, match="water_polygon"):
        run_tracker.run(run_tracker.parse_args(["--detections", str(source), "--output", str(output),
                                                "--water-polygon", str(roi)]))
    assert not output.exists()


def test_nms_duplicate_tracks():
    data = fixture([[det(20+i, score=.92), det(21+i, score=.45), det(22+i, score=.25)] for i in range(12)])
    original = deepcopy(data)
    legacy = track_video(data, "fixture.json", Config(nms_iou=1.))
    assert legacy["stats"]["confirmed_tracks_count"] == 3
    del legacy["tracker"]["nms_iou"]
    validate_tracks(legacy)
    result = track_video(data, "fixture.json")
    validate_tracks(result)
    track, = result["tracks"]
    assert result["tracker"]["nms_iou"] == .45 and track["mean_score"] == pytest.approx(.92)
    assert all(o["det_id"] == 0 for o in track["observations"])
    assert data == original


def test_nms_class_and_greedy_ties():
    # Adjacent 12px-wide boxes offset by 4px have IoU exactly 0.5.
    frame = fixture([[det(20), det(24), det(28), dict(det(20), class_id=1),
                      dict(det(20), class_name="boat")]])["frames"][0]["detections"]
    assert [d["det_id"] for d in hard_nms(frame[::-1], .5)] == [4, 3, 2, 0]


def test_nms_crossing_reacquires_same_ids():
    frames = [[det(30 + 8*i, score=.92), det(110 - 8*i, score=.8)] for i in range(11)]
    result = run(frames)
    first, second = result["tracks"]
    assert first["total_hits"] == 11 and second["total_hits"] == 10
    for i, (a, b) in enumerate(zip(first["observations"], second["observations"])):
        assert a["det_id"] == 0 and b["det_id"] == (None if i == 5 else 1)
    assert second["max_consecutive_missed"] == 1


@pytest.mark.parametrize("threshold", ["0.0", "-0.1", "1.2"])
def test_cli_invalid_nms_iou(tmp_path, threshold):
    from tracker import run_tracker

    source, output = tmp_path/"det.json", tmp_path/"tracks.json"
    source.write_text(json.dumps(fixture([[det(20)]])))
    args = run_tracker.parse_args(["--detections", str(source), "--output", str(output), "--nms-iou", threshold])
    with pytest.raises(ValueError, match="nms_iou"):
        run_tracker.run(args)
    assert not output.exists()


@pytest.mark.parametrize("empty", [5, 40])
def test_trim(empty):
    t, = run([[det(20)] for _ in range(3)] + [[] for _ in range(empty)])["tracks"]
    assert t["end_frame"] == 2 and t["total_missed"] == 0
    assert len(t["observations"]) == 3 and t["observations"][-1]["is_observed"]


def swimmers(i):
    # Repeated crossings, only six pixels apart vertically. Reverse detection order.
    offset = 77*math.sin(i/48)
    return [det(144+offset, 62, .14 if i%80==50 else .79), det(144-offset, 68)]


def coastal():
    series = []
    for i in range(900):
        pair = swimmers(i)
        if 401 <= i <= 410:
            pair.pop(0)
        if i % 2:
            pair.reverse()
        if i % 100 in (24, 25):
            pair.append(det(25, 12, .35))
        series.append(pair)
    return fixture(series)


def test_crossing_cli(tmp_path):
    data = coastal()
    source, output = tmp_path/"detections.json", tmp_path/"tracks.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    cli = Path(__file__).with_name("run_tracker.py")
    subprocess.run([sys.executable, "-B", str(cli), "--detections", str(source),
                    "--output", str(output)], check=True)
    result = json.loads(output.read_text(encoding="utf-8"))
    validate_tracks(result)
    first, second = result["tracks"]
    assert result["stats"]["raw_tracks_count"] == 11 and result["stats"]["avg_fps"] > 0
    for n, t in enumerate((first, second)):
        assert (t["start_frame"], t["end_frame"]) == (0, 899)
        for o in t["observations"]:
            i = o["frame_idx"]
            if n == 0 and 401 <= i <= 410:
                assert not o["is_observed"]
            else:
                assert o["is_observed"] and o["bbox_xyxy"] == swimmers(i)[n]["bbox_xyxy"]
                assert data["frames"][i]["detections"][o["det_id"]]["bbox_xyxy"] == o["bbox_xyxy"]


def test_gate_and_miss_age():
    args = ([[0, 0, 12, 12]], [[55, 0, 67, 12]])
    for metric in ("diou", "center_dist", "hybrid"):
        assert math.isinf(costs(*args, [0], metric, 35, 2.5)[0, 0])
        assert math.isfinite(costs(*args, [3], metric, 35, 2.5)[0, 0])
    result = run([[det(10)], [], [], [], [det(10)], [det(10)], [det(10)]])
    assert result["stats"]["raw_tracks_count"] == 2
    assert result["tracks"][0]["start_frame"] == 4


def test_schema_rejects_corruption():
    data = fixture([[det(10)] for _ in range(4)])
    result = track_video(data, "fixture.json")
    for field, bad in (("end_frame", 10), ("mean_score", .5), ("total_hits", True)):
        invalid = deepcopy(result)
        invalid["tracks"][0][field] = bad
        with pytest.raises(ValueError):
            validate_tracks(invalid)
    data["frames"][0]["detections"][0]["bbox_xyxy"][0] = -1
    with pytest.raises(ValueError):
        validate_detections(data)


def test_online_tracker_matches_batch_track_video():
    series = [[det(30+i)] for i in range(5)]
    series += [[det(35, score=.14)]] + [[] for _ in range(10)] + [[det(46+i)] for i in range(6)]
    data = fixture(series)
    cfg = Config(max_age=25)
    batch = track_video(data, "fixture.json", cfg)
    online = OnlineTracker(data["video"], cfg)
    for f in data["frames"]:
        online.step(f["frame_idx"], f["timestamp_sec"], f["detections"])
    assert online.snapshot_tracks(trim_trailing=True) == batch["tracks"]
    assert online.count == batch["stats"]["raw_tracks_count"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", required=True, type=Path)
    parser.add_argument("--sample-video", type=Path)
    args = parser.parse_args()
    data = coastal()
    validate_detections(data)
    args.generate.parent.mkdir(parents=True, exist_ok=True)
    args.generate.write_text(json.dumps(data), encoding="utf-8")
    if args.sample_video:
        import cv2
        import numpy as np
        args.sample_video.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(args.sample_video), cv2.VideoWriter_fourcc(*"mp4v"),
                                 30., (320, 144))
        if not writer.isOpened():
            raise RuntimeError("Cannot create synthetic sample video")
        try:
            for f in data["frames"]:
                canvas = np.zeros((144, 320, 3), dtype=np.uint8)
                for d in f["detections"]:
                    x1, y1, x2, y2 = map(round, d["bbox_xyxy"])
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (100, 100, 100), -1)
                writer.write(canvas)
        finally:
            writer.release()
