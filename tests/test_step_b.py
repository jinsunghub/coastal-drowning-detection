"""CPU-only integration tests for the optional C1 stages."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import c1
import sspnet_replay as replay
from action_scorer import (ActionGate, ActionSample, MockActionScorer,
                           NoOpActionScorer, TwoDSeqTinyAdapter, load_scorer)


def box(x, det_id=0, name="person"):
    return dict(bbox_xyxy=[x, 80, x + 12, 96], score=.8, class_id=0,
                class_name=name, det_id=det_id)


WATER = [[0, 0], [319, 0], [319, 179], [0, 179]]


@pytest.fixture
def caches(tmp_path):
    root = tmp_path / "c1"
    root.mkdir()
    video = dict(path="test.avi", filename="test.avi", fps=8, width=320, height=180, num_frames=8)
    c1.write(root / "reviews.json", dict(video=video))
    c1.write(root / "water.json", dict(polygon=WATER))
    c1.write(root / "run.json", dict(frames=8, source_frames=24, step=3, source_fps=24, sample_fps=8))
    rows = [dict(source=i, raw=[box(80, name="swimmer")], fused=[]) for i in range(0, 24, 3)]
    (root / "detections.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    frames = [dict(frame_idx=i, timestamp_sec=i / 24,
                   detections=[box(81), box(160, 1), box(240, 2, "boat")] if i % 3 == 0 else [])
              for i in range(24)]
    doc = dict(schema_version="1.0", video=dict(video, fps=24, num_frames=24),
               detector=dict(framework="SSPNet", model_tag="ssp", checkpoint="epoch_10.pth",
                             config="test.py", input_size=[320, 180], score_thr=.1),
               stats=dict(total_detections=24, avg_fps=2, created_at="2026-12-01T00:00:00"),
               frames=frames)
    return root, doc


def test_replay_retracks_aligned_people_and_merges_overlap(caches, tmp_path):
    root, doc = caches
    ssp = tmp_path / "ssp.json"
    c1.write(ssp, doc)
    out = tmp_path / "ab"
    result = replay.compare(root, out, ssp)
    assert result["rf"]["fused_boxes"] == 8
    assert result["rf_sspnet"]["fused_boxes"] == 16
    assert result["rf"]["tracks"] == 1 and result["rf_sspnet"]["tracks"] == 2
    assert result["candidate_delta"] == 0
    assert replay.read(out / "comparison.json") == result
    with pytest.raises(FileExistsError):
        replay.compare(root, out)


def test_absent_sspnet_is_not_zero(caches, tmp_path):
    result = replay.compare(caches[0], tmp_path / "baseline")
    assert result["rf_sspnet"] is None and result["candidate_delta"] is None


@pytest.mark.parametrize("field", ["filename", "num_frames", "fps", "width", "timestamp", "missing"])
def test_reject_misaligned_sspnet(caches, field):
    root, doc = caches
    if field == "timestamp":
        doc["frames"][3]["timestamp_sec"] += .01
    elif field == "missing":
        doc["frames"].pop(3)
        doc["stats"]["total_detections"] -= 3
    else:
        doc["video"][field] = "other.avi" if field == "filename" else doc["video"][field] + 1
    run, video, rows = replay.load_rf(root)
    with pytest.raises(ValueError):
        replay.align_sspnet(doc, video, run, rows)


@pytest.mark.parametrize("field", ["source", "score", "bbox_xyxy"])
def test_corrupt_rf(caches, field):
    path = caches[0] / "detections.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if field == "source":
        rows[1]["source"] = 0
    else:
        rows[1]["raw"][0][field] = -1 if field == "score" else [0, 0, 999, 5]
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match=field):
        replay.load_rf(caches[0])


@pytest.mark.parametrize("score,status", [
    (.49, "filtered"), (.5, "pass"), (1, "pass"), (None, "deferred"),
    (True, "error"), (float("nan"), "error"), (1.1, "error"), (-1, "error")])
def test_action_gate(score, status):
    sample = ActionSample(Path("clip.mp4"), Path("roi_meta.json"), 1, 4)
    assert ActionGate(MockActionScorer(score)).assess(sample)["status"] == status


def test_plugin_loading_and_threshold(tmp_path):
    assert isinstance(load_scorer("action_scorer:NoOpActionScorer"), NoOpActionScorer)
    with pytest.raises(ValueError):
        load_scorer("invalid")
    with pytest.raises(ValueError):
        ActionGate(NoOpActionScorer(), float("nan"))
    with pytest.raises(SystemExit):
        c1.cli(["--video", "a", "--out", str(tmp_path / "out"), "--action-threshold", "1.1"])


@pytest.mark.parametrize("mode", ["filter", "error", "noop"])
def test_candidate_order_and_review_budget(tmp_path, monkeypatch, mode):
    video = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 24, (320, 180))
    for _ in range(24):
        writer.write(np.zeros((180, 320, 3), np.uint8))
    writer.release()
    water = tmp_path / "water.json"
    c1.write(water, dict(polygon=WATER))
    out = tmp_path / "out"
    monkeypatch.setenv("GEMINI_API_KEY", "unused")
    args = c1.cli(["--video", str(video), "--water", str(water), "--out", str(out),
                   "--no-render", "--gemini", "--max-reviews", "1", "--action-threshold", ".7"])
    original = c1.Monitor.step
    calls = []

    def step(self, i, ts, boxes):
        fused, candidates = original(self, i, ts, boxes)
        if i == 7:
            for tid in (1, 2):
                obs = [dict(frame_idx=j, timestamp_sec=j / 8, bbox_xyxy=box(80)["bbox_xyxy"],
                            is_observed=True) for j in range(8)]
                tr = dict(track_id=tid, start_frame=0, observations=obs)
                item = dict(track_id=tid, first_alert_frame=4, peak_window=dict(start_frame=0, end_frame=7))
                candidates.append((f"{tid}_4", tr, item))
        return fused, candidates

    def predict(sample):
        assert sample.clip.stat().st_size > 0
        assert replay.read(sample.roi_meta)["track_id"] == sample.track_id
        if mode == "error":
            raise RuntimeError("weights unavailable")
        return .6 if sample.track_id == 1 else .7

    def review(item, meta, height):
        calls.append(item["track_id"])
        return dict(status="incomplete", calls=[dict(ok=False)])

    monkeypatch.setattr(c1.Monitor, "step", step)
    monkeypatch.setattr(c1, "review", review)
    scorer = NoOpActionScorer() if mode == "noop" else TwoDSeqTinyAdapter(predict)
    summary = c1.run(args, cache=dict(indices=list(range(0, 24, 3)), raw=[[]] * 8), action_scorer=scorer)
    assert summary["candidates"] == 2 and summary["api_requests"] == 1
    assert calls == ([2] if mode == "filter" else [1])
    assert summary["pending"] == (1 if mode == "filter" else 2)
    if mode == "noop":
        assert "action" not in summary and not (out / "action_scores.json").exists()
    elif mode == "error":
        assert summary["action"]["errors"] == 2
        assert replay.read(out / "rois/1_4/action.json")["error"] == "RuntimeError"
    else:
        assert summary["action"]["filtered"] == 1
        assert replay.read(out / "reviews.json")["decisions"]["1_4"]["status"] == "action_filtered"
