import cv2
import numpy as np
import pytest

from tracker.auto_water_roi import estimate, main
from tracker.water_roi import load_polygon, point_in_polygon, validate_polygon


@pytest.mark.parametrize("coastal", [False, True])
def test_video_polygon_and_preview(tmp_path, coastal):
    w, h = 200, 120
    path = tmp_path/"coast.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
    rng = np.random.default_rng(18)
    try:
        assert writer.isOpened()
        for _ in range(20):
            frame = np.full((h,w,3), (210,165,100), np.uint8)
            if coastal:
                frame[35:65] = (70,155,190)
                frame[65:] = (np.array([140,125,50]) + rng.integers(-20,21,(55,w,1))).astype(np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    output = tmp_path/"water.json"
    preview = tmp_path/"preview.png"
    result = main(["--video", str(path), "--sample-frames", "8", "--output", str(output),
                   "--preview-out", str(preview), "--margin-px", "4"])
    points = load_polygon(output)
    validate_polygon(points)
    assert 4 <= len(points) <= 16
    assert result["fallback"] is (not coastal)
    assert point_in_polygon((100,100), points)
    assert point_in_polygon((100,12), points) is (not coastal)
    if coastal:
        assert .35 < result["water_area_ratio"] < .65
    else:
        assert points == [[0,0],[199,0],[199,119],[0,119]] and result["water_area_ratio"] == 1.
    assert cv2.imread(str(preview)).shape == (h,w,3)


def test_topdown_and_small_component():
    rng = np.random.default_rng(1)
    frames = [np.clip(np.array([145,120,75])+rng.integers(-22,23,(70,100,1)),0,255).astype(np.uint8) for _ in range(6)]
    _, ratio, fallback = estimate(frames, 100, 70, 0)
    assert not fallback and ratio > .9
    for frame in frames:
        frame[8:] = 60
        frame[:,8:] = 60
    assert estimate(frames, 100, 70, 0)[2]


def test_one_sample_rejected(tmp_path):
    with pytest.raises(ValueError):
        main(["--video", "input.mp4", "--sample-frames", "1", "--output", str(tmp_path/"roi.json")])
