from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classifier.beach_states import analyze
from tracker.relink_tracks import relink
from tracker.schema import validate_tracks
from tracker.test_tracker import det, fixture
from tracker.tiny_tracker import Config, track_video

WATER = [[0, 80], [319, 80], [319, 143], [0, 143]]


def fragments(series):
    data = fixture(series)
    data["video"]["fps"] = 10.
    for f in data["frames"]:
        f["timestamp_sec"] = f["frame_idx"]/10
    return track_video(data, "det.json", Config(min_hits=1, max_age=1))


def segment(n, x=120, y=100):
    return [[det(x, y)] for _ in range(n)]


def test_two_dives_restore_alert_and_preserve_observations():
    series = segment(21) + [[] for _ in range(18)] + segment(10,122) + [[] for _ in range(20)] + segment(20,124)
    data = fragments(series)
    assert not analyze(data, WATER)["summary"]["alert_tracks"]
    result = relink(data, polygon=WATER)
    validate_tracks(result)
    assert result["relink_summary"] == dict(tracks_before=3, tracks_after=1, merges_total=2, water_merges=2, land_merges=0)
    track, = result["tracks"]
    assert track["source_track_ids"] == [t["track_id"] for t in data["tracks"]]
    assert track["track_id"] == data["tracks"][0]["track_id"]
    assert (track["total_hits"], track["total_missed"], track["max_consecutive_missed"]) == (51,38,20)
    assert [o for o in track["observations"] if o["is_observed"]] == [
        o for t in data["tracks"] for o in t["observations"]]
    mid = track["observations"][29]
    assert mid["bbox_xyxy"][0] == pytest.approx(120+2*9/19)
    assert (mid["matched_stage"],mid["score"],mid["det_id"]) == ("missed",0.,None)
    alert, = analyze(result, WATER)["summary"]["alert_tracks"]
    assert alert["track_id"] == track["track_id"] and 49 <= alert["first_alert_frame"] < 69


@pytest.mark.parametrize("hits,missing,first,second,score,merge", [
    (10, 25, 10, 23, .15, False),  # 2.5 s missing, short history, abrupt growth
    (10, 25, 23, 10, .15, False),  # symmetric for shrinkage
    (10, 24, 10, 23, .15, True),   # endpoint spacing is 2.5 s, absence is only 2.4 s
    (10, 25, 10, 20, .15, True),   # exactly double
    (10, 29, 10, 11, .15, True),   # similar scale after a dive
    (16, 25, 10, 23, .15, True),   # established 1.5 s history
    (10, 25, 10, 23, .20, True),  # reliable final observation
])
def test_water_relink_uses_only_pre_gap_history_and_return_box(hits, missing, first, second, score, merge):
    def boxes(n, side):
        return [[dict(det(120, 100), bbox_xyxy=[120, 100, 120+side, 100+side])] for _ in range(n)]

    prefix = boxes(hits, first) + [[] for _ in range(missing)]
    prefix[hits-1][0]["score"] = score
    for length in (1, 20):
        data = fragments(prefix + boxes(length, second))
        result = relink(data, polygon=WATER)
        assert len(result["tracks"]) == (1 if merge else 2)
        if merge:
            track, = result["tracks"]
            assert track["total_hits"] == hits + length
            assert track["total_missed"] == missing
        else:
            assert result["tracks"] == data["tracks"]


def test_overlapping_neighbours_stay_distinct():
    data = fragments([[det(30),det(44)] for _ in range(12)])
    assert len(data["tracks"]) == 2
    result = relink(data)
    assert result["tracks"] == data["tracks"]


@pytest.mark.parametrize(("same_colour","expected"), [(False,2),(True,1)])
def test_land_appearance(tmp_path,same_colour,expected):
    data = fragments(segment(10,y=28) + [[] for _ in range(8)] + segment(10,y=28))
    video = tmp_path/"clothes.avi"
    w = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),10.,(320,144))
    assert w.isOpened()
    try:
        for i in range(28):
            frame = np.zeros((144,320,3),np.uint8)
            frame[28:40,120:132] = (0,0,245) if i < 10 or same_colour else (0,245,0)
            w.write(frame)
    finally:
        w.release()
    result = relink(data, polygon=WATER, shore_buffer_px=0, video=video)
    assert len(result["tracks"]) == expected
    assert result["relink_summary"]["land_merges"] == 2-expected
    validate_tracks(result)


def test_only_one_successor_and_observed_end_beats_coasting_tail():
    series = segment(5) + [[],[],[]] + [[det(121,100),det(145,100)] for _ in range(5)]
    data = fragments(series)
    first = data["tracks"][0]
    last = first["observations"][-1]
    for i in range(5,10):
        first["observations"].append(dict(last,frame_idx=i,timestamp_sec=i/10,is_observed=False,
                                          matched_stage="missed",score=0.,det_id=None))
    result = relink(data)
    assert result["relink_summary"]["merges_total"] == 1
    assert result["tracks"][0]["observations"][-1]["center_xy"][0] == pytest.approx(127.)
    assert result["tracks"][0]["total_missed"] == 3
    validate_tracks(result)


def test_shore_buffer_and_gap_cutoff():
    data = fragments(segment(5,y=40) + [[] for _ in range(19)] + segment(5,y=40))
    assert relink(data,polygon=WATER,shore_buffer_px=0)["relink_summary"]["merges_total"] == 0
    assert relink(data,polygon=WATER,shore_buffer_px=28)["relink_summary"]["water_merges"] == 1
    assert relink(data,water_max_gap_sec=1.9)["relink_summary"]["merges_total"] == 0
