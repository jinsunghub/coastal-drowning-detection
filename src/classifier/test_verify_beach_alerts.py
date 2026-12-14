import json
from copy import deepcopy
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classifier import beach_states, verify_beach_alerts as target
from classifier.vlm_verifier import VlmRoiVerifier, LocalVlmRoiVerifier
from tracker.test_tracker import fixture, det
from tracker.tiny_tracker import track_video

WATER = [[0,75],[319,75],[319,143],[0,143]]


def inputs(root, gaps=True, water_box=(110,82,162,105)):
    frames = []
    for i in range(90):
        found = [det(15,15)]
        if not gaps or not (24 <= i < 32 or 46 <= i < 55):
            found.append(dict(det(110,82),bbox_xyxy=list(water_box)))
        frames.append(found)
    detections = fixture(frames)
    video = root/"beach.mp4"
    detections["video"].update(fps=10., filename=video.name, path=str(video))
    for f in detections["frames"]:
        f["timestamp_sec"] = f["frame_idx"]/10
    tracks = track_video(detections,"det.json")
    tracks_path, poly = root/"tracks.json", root/"poly.json"
    tracks_path.write_text(json.dumps(tracks))
    poly.write_text(json.dumps(WATER))
    writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"mp4v"),10.,(320,144))
    assert writer.isOpened()
    try:
        for i in range(90):
            writer.write(np.full((144,320,3),i,np.uint8))
    finally:
        writer.release()
    args = ["--tracks",str(tracks_path),"--video",str(video),"--water-polygon",str(poly),
            "--output",str(root/"review.json"),"--roi-dir",str(root/"rois")]
    return tracks,args


def test_no_alerts_no_verifier_or_media(tmp_path,monkeypatch):
    _,args = inputs(tmp_path,gaps=False)
    monkeypatch.setattr(target,"verifier_for",lambda *_: pytest.fail("Unnecessary VLM call"))
    result = target.main(args + ["--deep-water-polygon", str(tmp_path/"poly.json")])
    assert result == json.loads((tmp_path/"review.json").read_text())
    assert not result["tracks"] and result["stats"]["selected_tracks"] == 0
    assert not (tmp_path/"rois").exists()


@pytest.mark.parametrize(("provider","behavior","context","expected_clear"), [
    ("vlm_gemini","swimming","none",True),
    ("vlm_local","swimming","none",True),
    ("vlm_gemini","drowning_suspect","none",False),
    ("vlm_gemini","swimming","rescue_tube_assisted",False),
])
def test_targeted_review_reaches_monitor_at_confirmation(tmp_path,monkeypatch,provider,behavior,context,expected_clear):
    data,args = inputs(tmp_path)
    before = beach_states.analyze(data,WATER)
    alert, = before["summary"]["alert_tracks"]
    calls = []
    def transport(url, payload, timeout):
        calls.append(url)
        decision = json.dumps(dict(object_type="swimmer",behavior=behavior,reason="visible movement",
                                   risk_score=.1 if behavior=="swimming" else .8,equipment_context=context))
        if provider=="vlm_local":
            return {"choices":[{"message":{"content":decision}}]}
        return {"candidates":[{"content":{"parts":[{"text":decision}]}}]}
    if provider=="vlm_local":
        monkeypatch.setattr(target,"LocalVlmRoiVerifier",lambda **kw: LocalVlmRoiVerifier(transport=transport,**kw))
    else:
        monkeypatch.setattr(target,"VlmRoiVerifier",lambda **kw: VlmRoiVerifier(transport=transport,**kw))

    result = target.main(args+["--provider",provider])
    row, = result["tracks"]
    assert len(calls)==1 and row["track_id"]==alert["track_id"]
    assert result["stats"]["parsed_reviews"]==1
    first = alert["first_alert_frame"]
    start,end = max(0,first-50),min(89,first+15)
    assert row["original_label"]=="drowning_suspect" and row["peak_window"]==dict(
        start_frame=start,end_frame=end,start_time_sec=start/10,end_time_sec=end/10)
    directory = Path(row["roi_crops"]["dir"])
    roi = json.loads((directory/"roi_meta.json").read_text())
    assert all(start <= o["frame_idx"] <= end for o in roi["crops"])
    fixed = tmp_path/"rois"/f"track_{row['track_id']}"
    assert (fixed/"contact_sheet.jpg").read_bytes().startswith(bytes.fromhex("ffd8"))
    assert (fixed/"context.png").is_file()
    cap = cv2.VideoCapture(str(fixed/"clip.mp4"))
    assert cap.read()[0]
    cap.release()
    assert json.loads((fixed/"vlm_verifier_result.json").read_text())["parsed"]["equipment_context"]==context
    decisions = beach_states.review_decisions(tmp_path/"review.json",data["video"])
    assert decisions[alert["track_id"]] == (end, "clear" if expected_clear else "confirm")
    gated = beach_states.analyze(data, WATER, decisions=decisions, alert_gate="vlm_confirm")
    assert gated["summary"]["checking_frames"] > 0
    assert [a["first_alert_frame"] for a in gated["summary"]["alert_tracks"]] == ([] if expected_clear else [end])
    after = beach_states.analyze(data,WATER,decisions=decisions)
    track = next(t for t in after["tracks"] if t["track_id"]==row["track_id"])
    orig = next(t for t in before["tracks"] if t["track_id"]==row["track_id"])
    assert track["frame_states"][:end]==orig["frame_states"][:end]
    assert orig["frame_states"][end]["state"]=="drowning_suspect"
    if expected_clear:
        assert all(s["state"]!="drowning_suspect" for s in track["frame_states"][end:])
    else:
        assert track["frame_states"]==orig["frame_states"]


@pytest.mark.parametrize(("diag", "options", "expected"), [
    (40, [], "swimming"), (28, [], "drowning_suspect"),
    (40, ["--vlm-min-downgrade-diag-px", "45"], "drowning_suspect"),
    (40, ["--vlm-max-downgrade-risk", "0.09"], "drowning_suspect"),
])
def test_fixed_beach_downgrade_thresholds(tmp_path, monkeypatch, diag, options, expected):
    _, args = inputs(tmp_path, water_box=(110, 82, 110 + .8*diag, 82 + .6*diag))
    decision = dict(object_type="swimmer", behavior="swimming", risk_score=.10,
                    equipment_context="none", reason="visible forward swimming")
    def transport(url, payload, timeout):
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(decision)}]}}]}
    monkeypatch.setattr(target, "VlmRoiVerifier", lambda **kw: VlmRoiVerifier(transport=transport, **kw))
    result = target.main(args + ["--no-scale-diag-by-resolution"] + options)
    assert result["stats"]["parsed_reviews"] == 1
    assert result["tracks"][0]["label"] == expected


def test_missing_key_leaves_audited_alert(tmp_path,monkeypatch):
    data,args = inputs(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY",raising=False)
    result = target.main(args)
    assert result["stats"]["review_status_counts"]=={"missing_key":1}
    assert result["tracks"][0]["label"]=="drowning_suspect"
    row, = result["tracks"]
    assert beach_states.review_decisions(tmp_path/"review.json",data["video"]) == {
        row["track_id"]: (row["peak_window"]["end_frame"], "confirm")}


@pytest.mark.parametrize(("budget","expected"), [([],12), (["--max-tracks","0"],13)])
def test_budget_over_twelve_incidents(tmp_path,monkeypatch,budget,expected):
    data, args = inputs(tmp_path)
    incidents = [dict(incident_idx=i, trigger_frame=i+10, alert_frame=i+12) for i in range(13)]
    track = dict(track_id=data["tracks"][1]["track_id"], incidents=incidents)
    monkeypatch.setattr(target.beach_states, "analyze", lambda *a, **kw: {"tracks":[track]})
    def record(args, data, rows, selected):
        for row in rows:
            row["review_status"] = "parsed"
    monkeypatch.setattr(target, "verify_selected", record)
    result = target.main(args + budget)
    assert len(result["tracks"]) == expected
    assert result["stats"]["skipped_by_budget"] == 13-expected


def test_unlimited_budget_and_window_clamped(tmp_path,monkeypatch):
    data,args = inputs(tmp_path)
    def record_reviews(args, data, rows, selected):
        assert len(rows) == len(selected) == 1
        rows[0]["review_status"] = "parsed"
    monkeypatch.setattr(target,"verify_selected",record_reviews)
    result = target.main(args+["--max-tracks","0"])
    assert result["stats"]["skipped_by_budget"] == 0 and len(result["tracks"]) == 1
    t = data["tracks"][1]
    window = target.alert_row(t,80,10.,20.,12.)["peak_window"]
    assert (window["start_frame"],window["end_frame"])==(t["start_frame"],t["end_frame"])


def test_budget_picks_earliest_alert_across_track_ids(tmp_path,monkeypatch):
    data,args = inputs(tmp_path)
    earlier = deepcopy(data["tracks"][1])
    earlier["track_id"] += 1
    later = data["tracks"][1]
    # Shift the smaller ID later without changing its movement or its occlusions.
    for obs in later["observations"]:
        obs["frame_idx"] += 10
        obs["timestamp_sec"] += 1.
    for key in ("start_frame","end_frame"):
        later[key] += 10
    for key in ("start_time_sec","end_time_sec"):
        later[key] += 1.
    for obs in earlier["observations"]:
        if obs["is_observed"]:
            obs["det_id"] += 100
    data["tracks"].append(earlier)
    data["video"]["num_frames"] += 10
    data["stats"]["confirmed_tracks_count"] += 1
    data["stats"]["raw_tracks_count"] += 1
    (tmp_path/"tracks.json").write_text(json.dumps(data))
    def check_selection(args,data,rows,selected):
        assert [t["track_id"] for t in selected]==[earlier["track_id"]]
        rows[0]["review_status"] = "unverified"
    monkeypatch.setattr(target,"verify_selected",check_selection)
    result = target.main(args+["--max-tracks","1"])
    assert result["stats"]["alert_tracks"]==2 and result["stats"]["skipped_by_budget"]==1


def test_multi_incident_same_track_first_cleared_second_confirmed(tmp_path, monkeypatch):
    missed = set(range(22, 30)) | set(range(40, 52)) | set(range(160, 169)) | set(range(180, 193))
    frames = []
    for i in range(260):
        frames.append([] if i in missed else [dict(det(110, 82), bbox_xyxy=[110, 82, 162, 105])])
    detections = fixture(frames)
    video = tmp_path / "two_inc.mp4"
    detections["video"].update(fps=10., filename=video.name, path=str(video))
    for f in detections["frames"]:
        f["timestamp_sec"] = f["frame_idx"] / 10.
    tracks_data = track_video(detections, "det.json")
    assert len(tracks_data["tracks"]) == 1
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10., (320, 144))
    for i in range(260):
        writer.write(np.full((144, 320, 3), 80 + (i % 40), np.uint8))
    writer.release()
    tracks_path = tmp_path / "tracks.json"
    poly_path = tmp_path / "water.json"
    review_path = tmp_path / "review.json"
    tracks_path.write_text(json.dumps(tracks_data), encoding="utf-8")
    poly_path.write_text(json.dumps(WATER), encoding="utf-8")

    responses = iter([
        dict(object_type="swimmer", behavior="swimming", risk_score=0.10, equipment_context="none", reason="calm swim"),
        dict(object_type="swimmer", behavior="drowning_suspect", risk_score=0.82, equipment_context="none", reason="repeated distress"),
    ])
    def transport(url, payload, timeout):
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(next(responses))}]}}]}
    monkeypatch.setattr(target, "VlmRoiVerifier", lambda **kw: VlmRoiVerifier(transport=transport, **kw))

    review = target.main([
        "--tracks", str(tracks_path), "--video", str(video), "--water-polygon", str(poly_path),
        "--output", str(review_path), "--roi-dir", str(tmp_path / "rois"),
        "--vlm-min-downgrade-diag-px", "20",
    ])
    assert len(review["tracks"]) == 2
    assert [r["label"] for r in review["tracks"]] == ["swimming", "drowning_suspect"]
    inc_decisions = beach_states.review_incidents(review_path, tracks_data["video"])
    final = beach_states.analyze(tracks_data, WATER, decisions=inc_decisions, alert_gate="vlm_confirm")
    trk = final["tracks"][0]
    assert all(s["state"] != "drowning_suspect" for s in trk["frame_states"][:180])
    assert trk["first_alert_frame"] is not None and trk["first_alert_frame"] >= 199



@pytest.mark.parametrize("scale,expected", [(True, 32*(720/1080)), (False, 32.)])
def test_720p_effective_threshold_in_stats(tmp_path, scale, expected):
    data, args = inputs(tmp_path, gaps=False)
    data["video"].update(width=1280, height=720)
    (tmp_path/"tracks.json").write_text(json.dumps(data))
    result = target.main(args if scale else args + ["--no-scale-diag-by-resolution"])
    assert result["stats"]["effective_min_downgrade_diag_px"] == expected
    assert result["stats"]["effective_min_board_downgrade_diag_px"] == pytest.approx(14*(720/1080) if scale else 14.)
    assert result["stats"]["min_buoy_downgrade_diag_px"] == 32.0
    assert result["stats"]["confirm_alert_votes"] == 1


def test_small_deep_water_target_protected_from_buoy_misclassification(tmp_path, monkeypatch):
    # 24px box inside deep water must not be cleared when Gemini mislabels it buoy_or_equipment.
    data, args = inputs(tmp_path, water_box=(110, 82, 130, 96))
    deep_path = tmp_path / "deep.json"
    deep_path.write_text(json.dumps(WATER))
    def transport(url, payload, timeout):
        prompt = payload["contents"][0]["parts"][0]["text"]
        assert json.loads(prompt.splitlines()[-1])["trajectory_summary"]["in_deep_water"] is True
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(dict(
            object_type="buoy_or_equipment", behavior="uncertain", risk_score=0.0,
            equipment_context="none", reason="unoccupied floating object"))}]}}]}
    monkeypatch.setattr(target, "VlmRoiVerifier", lambda **kw: VlmRoiVerifier(transport=transport, **kw))
    result = target.main(args + ["--deep-water-polygon", str(deep_path)])
    row, = result["tracks"]
    assert row["in_deep_water"] is True
    assert row["label"] == "drowning_suspect" and row["suppressed_downgrade"] is True
    decisions = beach_states.review_decisions(tmp_path/"review.json", data["video"])
    assert decisions[row["track_id"]][1] == "confirm"


def test_verify_beach_alerts_forwards_confirm_alert_votes(tmp_path, monkeypatch):
    _, args = inputs(tmp_path, water_box=(110, 82, 162, 105))
    replies = iter([
        dict(object_type="swimmer", behavior="drowning_suspect", risk_score=.70, equipment_context="none", reason="wave"),
        dict(object_type="swimmer", behavior="swimming", risk_score=.12, equipment_context="none", reason="wading"),
        dict(object_type="swimmer", behavior="swimming", risk_score=.15, equipment_context="none", reason="wading"),
    ])
    calls = []
    def transport(url, payload, timeout):
        calls.append(1)
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(next(replies))}]}}]}
    monkeypatch.setattr(target, "VlmRoiVerifier", lambda **kw: VlmRoiVerifier(transport=transport, **kw))
    result = target.main(args + ["--vlm-confirm-alert-votes", "3"])
    assert len(calls) == 3 and result["tracks"][0]["label"] == "swimming"
    assert result["stats"]["confirm_alert_votes"] == 3
