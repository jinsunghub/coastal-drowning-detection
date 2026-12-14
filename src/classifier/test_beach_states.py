import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from classifier.beach_states import OnlineBeachStateAnalyzer, analyze, label_position, main, review_decisions

WATER = [[0, 250], [1800, 250], [1800, 600], [0, 600]]
VIDEO = dict(filename="beach.mp4", width=1800, height=600, num_frames=150, fps=10.)


def observation(i, x=250, y=350, w=16, h=40, seen=True):
    return dict(frame_idx=i, timestamp_sec=i/10, bbox_xyxy=[x-w/2, y-h/2, x+w/2, y+h/2],
                center_xy=[x, y], wh=[w, h], is_observed=seen, score=.9 if seen else 0.,
                matched_stage="high" if seen else "missed")


def run(obs, **kwargs):
    return analyze(dict(video=VIDEO, tracks=[dict(track_id=42, observations=obs)]), WATER, **kwargs)


def repeated(n=82, y=350):
    return [observation(i, y=y, seen=not (22 <= i < 30 or 40 <= i < 52)) for i in range(n)]


def test_beach_to_standing_to_swimming_same_id():
    obs = [observation(i, y=100) for i in range(20)]
    obs += [observation(i) for i in range(20, 55)]
    obs += [observation(i, x=250+5*(i-55), y=480, w=36, h=20) for i in range(55, 100)]
    result = run(obs)
    track, = result["tracks"]
    assert track["track_id"] == 42
    assert track["states_seen"] == ["on_beach", "wading_standing", "swimming"]
    assert [t["to_state"] for t in track["transitions"]] == track["states_seen"][1:]
    assert track["transitions"][0]["frame_idx"] == 24
    assert result["summary"]["tracks_with_transitions"] == 1
    assert sum(result["summary"]["state_frame_counts"].values()) == len(obs)


def test_standing_and_swaying():
    track, = run([observation(i, x=250+i%3) for i in range(85)])["tracks"]
    assert track["states_seen"] == ["wading_standing"]


def test_swimmer_stands_up_on_first_observed_upright_frame():
    obs = [observation(i, x=200+4*i, w=40, h=20) for i in range(42)]
    obs += [observation(42, x=364, w=18, h=40)]
    states = run(obs)["tracks"][0]["frame_states"]
    assert [s["state"] for s in states[-2:]] == ["swimming", "wading_standing"]


def test_minimal_land_style_keeps_count_and_water_badges():
    from classifier.beach_states import annotated
    frame = np.zeros((320,640,3),np.uint8)
    dry = (1, dict(observation(0,x=90,y=180),state="on_beach"))
    wet = (2, dict(observation(0,x=400,y=180),state="wading_standing"))
    full = annotated(frame,[dry,wet],0,14)
    minimal = annotated(frame,[dry,wet],0,14,"minimal")
    assert np.array_equal(full[:50],minimal[:50])
    assert np.array_equal(full[80:,300:],minimal[80:,300:])
    assert minimal[160,82].any() and not minimal[161,83].any()
    assert full[100:160,:200].any() and not minimal[100:160,:200].any()


def test_one_brief_dive_during_swim():
    obs = [observation(i, x=200+4*i, w=40, h=20, seen=not 40 <= i < 52) for i in range(100)]
    result = run(obs)
    assert result["summary"]["alert_tracks"] == []
    assert result["tracks"][0]["states_seen"] == ["wading_standing", "swimming"]


def test_repeated_loss_and_prefix_causality():
    result = run(repeated())
    alert, = result["summary"]["alert_tracks"]
    idx = alert["first_alert_frame"]
    assert 40 <= idx < 52 and alert["first_alert_time_sec"] == idx/10
    assert run(repeated(idx))["summary"]["alert_tracks"] == []
    assert run(repeated(idx+1))["tracks"][0]["frame_states"] == result["tracks"][0]["frame_states"][:idx+1]


def test_beach_occlusion_and_shoreline_flicker():
    obs = repeated(y=100) + [observation(82, y=260), observation(83, y=100)]
    assert run(obs)["tracks"][0]["states_seen"] == ["on_beach"]
    mixed = repeated() + [observation(82, y=100)]
    assert run(mixed)["tracks"][0]["frame_states"][-1]["state"] == "on_beach"


def test_long_interior_loss_is_not_predicted_early():
    obs = [observation(i, seen=not 35 <= i < 67) for i in range(75)]
    alert, = run(obs)["summary"]["alert_tracks"]
    assert 59 <= alert["first_alert_frame"] < 67
    assert not run(obs[:59])["summary"]["alert_tracks"]


@pytest.mark.parametrize("label,reason", [("swimming", "vlm_video_swimming: normal"),
                                          ("uncertain", "vlm_on_shore_person")])
def test_review_clearance(tmp_path, label, reason):
    path = tmp_path/"classifications.json"
    path.write_text(json.dumps({"tracks": [dict(track_id=42, label=label, reasons=[reason],
                                                peak_window={"end_frame": 32})]}))
    result = run(repeated(), decisions=review_decisions(path, VIDEO))
    assert result["summary"]["alert_tracks"] == []


def test_applied_audit_promotion_at_peak_and_ignored_suppression(tmp_path):
    path = tmp_path/"classifications.json"
    path.write_text(json.dumps({"tracks": [dict(track_id=42, label="drowning_suspect", roi_crops={"dir": "."},
                                                peak_window={"end_frame": 41})]}))
    audit = dict(track_id=42, status="parsed", applied=True, original_label="uncertain",
                 final_label="drowning_suspect")
    audit_path = tmp_path/"vlm_verifier_result.json"
    audit_path.write_text(json.dumps(audit))
    obs = [observation(i) for i in range(80)]
    result = run(obs, decisions=review_decisions(path, VIDEO), min_state_sec=0)
    assert result["summary"]["alert_tracks"][0]["first_alert_frame"] == 41
    audit_path.write_text(json.dumps({**audit, "suppressed_downgrade": True}))
    assert review_decisions(path, VIDEO) == {}


@pytest.mark.parametrize("outcome", ["clear", "confirm", "promote", None])
def test_confirmation_gate_timing_and_counts(outcome):
    decision = {42: (62, outcome)} if outcome else {}
    result = run(repeated(), decisions=decision, alert_gate="vlm_confirm")
    states = result["tracks"][0]["frame_states"]
    pending = [s["frame_idx"] for s in states if s["state"] == "checking"]
    assert pending and len(pending) == result["summary"]["checking_frames"]
    deadline = 62 if outcome else pending[0] + 15
    assert pending == list(range(pending[0], deadline))
    assert set(result["summary"]["state_frame_counts"]) == {"on_beach","wading_standing","swimming","drowning_suspect"}
    if outcome == "clear":
        assert result["summary"]["alert_tracks"] == []
        assert states[deadline]["state"] == "wading_standing"
    else:
        assert result["summary"]["alert_tracks"][0]["first_alert_frame"] == deadline
        assert states[deadline]["state"] == "drowning_suspect"


def test_pending_review_survives_shoreline_crossing():
    obs = repeated(55) + [observation(i, y=100) for i in range(55, 80)]
    row, = run(obs, decisions={42:(65, "confirm")}, alert_gate="vlm_confirm")["tracks"]
    assert row["frame_states"][64]["state"] == "checking"
    assert row["first_alert_frame"] == 65
    assert row["frame_states"][66]["state"] == "on_beach"


def test_check_badge_renders_on_unobserved_track():
    from classifier.beach_states import annotated
    frame = np.zeros((320, 640, 3), np.uint8)
    entry = dict(observation(0, x=400, y=180, seen=False), state="checking", unobserved_sec=1.)
    rendered = annotated(frame, [(42, entry)], 0., 14)
    assert tuple(rendered[180,392]) == (0,140,255)


def test_deep_water_and_horizontal_center():
    deep = [[100, 300], [800, 300], [800, 450], [100, 450]]
    obs = [observation(i, x=200+2.4*i) for i in range(26)]
    assert run(obs)["tracks"][0]["states_seen"] == ["wading_standing"]
    assert "swimming" in run(obs, deep_polygon=deep)["tracks"][0]["states_seen"]
    coast = [[0, 250], [1800, 250], [1800, 360], [0, 360]]
    data = dict(video=VIDEO, tracks=[dict(track_id=42, observations=[observation(0, w=80)])])
    assert analyze(data, coast)["tracks"][0]["frame_states"][0]["in_water"]


def test_crowded_labels_leave_room_for_existing_alert():
    canvas = Image.new("RGB", (400, 300))
    tile = Image.new("RGBA", (90, 25))
    box = (190, 125, 220, 145)
    first = label_position(canvas, tile, box, [])
    second = label_position(canvas, tile, box, [first])
    assert first[2] <= second[0] or second[2] <= first[0] or first[3] <= second[1] or second[3] <= first[1]


def test_cli_renders_synced_movies_and_json(tmp_path):
    width, height, n = 640, 360, 24
    video = tmp_path/"beach.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10., (width, height))
    assert writer.isOpened()
    for i in range(n):
        writer.write(np.full((height, width, 3), 40+4*i, np.uint8))
    writer.release()
    data = dict(video=dict(VIDEO, width=width, height=height, num_frames=n),
                tracks=[dict(track_id=42, observations=[observation(i, y=220) for i in range(n)])])
    tracks, polygon = tmp_path/"tracks.json", tmp_path/"water.json"
    tracks.write_text(json.dumps(data))
    polygon.write_text(json.dumps(WATER))
    states, monitor, comparison = [tmp_path/f for f in ("states.json", "monitor.mp4", "compare.mp4")]
    with pytest.raises(ValueError, match="distinct"):
        main(["--tracks", str(tracks), "--video", str(video), "--water-polygon", str(polygon),
              "--deep-water-polygon", str(polygon), "--output", str(polygon)])
    main(["--tracks", str(tracks), "--video", str(video), "--water-polygon", str(polygon),
          "--deep-water-polygon", str(polygon),
          "--output", str(states), "--vis-out", str(monitor), "--side-by-side-out", str(comparison)])
    assert json.loads(states.read_text("utf-8"))["summary"]["state_frame_counts"]["on_beach"] == n
    for file, expected_width in ((monitor, width), (comparison, width*2)):
        cap = cv2.VideoCapture(str(file))
        assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(10.)
        for i in range(n):
            ok, frame = cap.read()
            assert ok and frame.shape[:2] == (height, expected_width)
            # Both panels have the correct time-varying background. Only the monitor has a HUD.
            assert abs(frame[160, 130].mean() - (40+4*i)) < 16
            assert frame[:30, -width:-width+220].max() > 170
            if expected_width > width:
                assert frame[:30, :220].max() < 170
                assert abs(frame[160, width+130].mean() - frame[160, 130].mean()) < 8
        assert not cap.read()[0]
        cap.release()


def test_upright_walking_in_shallow_water_stays_wading():
    # Tall upright person (w=16, h=40, ar=0.40) walking swiftly through shallow water stays wading_standing.
    obs = [observation(i, x=200 + 6 * i, y=350, w=16, h=40) for i in range(60)]
    result = run(obs)
    assert result["tracks"][0]["states_seen"] == ["wading_standing"]
    assert result["summary"]["alert_tracks"] == []


def test_brief_detector_flickers_do_not_trigger_drowning():
    # Three short 0.3s detector flickers (3 frames each at 10fps) in ripples must not alert.
    missed = set(range(20, 23)) | set(range(35, 38)) | set(range(50, 53))
    obs = [observation(i, y=350, seen=i not in missed) for i in range(70)]
    result = run(obs)
    assert result["summary"]["alert_tracks"] == []


def test_unobserved_coasting_from_beach_cannot_enter_water():
    obs = [observation(i, y=100, seen=True) for i in range(25)]
    obs += [observation(i, y=350, seen=False) for i in range(25, 75)]
    result = run(obs)
    assert result["tracks"][0]["states_seen"] == ["on_beach"]
    assert result["summary"]["alert_tracks"] == []


def two_incident_obs(n=260):
    # Episode 1: submergences at 22..29 (0.8s) and 40..51 (1.2s) -> sustained at f=48.
    # Calm recovery from f=52..159 -> 8s risk window clears at f=106, rearms after >=2.0s calm (f=126).
    # Episode 2: submergences at 160..168 (0.9s) and 180..192 (1.3s) -> sustained again at f=188.
    missed = set(range(22, 30)) | set(range(40, 52)) | set(range(160, 169)) | set(range(180, 193))
    return [observation(i, y=350, seen=i not in missed) for i in range(n)]


def run_long(obs, **kwargs):
    video = dict(VIDEO, num_frames=len(obs))
    return analyze(dict(video=video, tracks=[dict(track_id=42, observations=obs)]), WATER, **kwargs)


def test_second_incident_rearms_after_first_clear_with_confirm():
    obs = two_incident_obs()
    decisions = {
        42: [
            dict(trigger_frame=48, end_frame=59, action="clear"),
            dict(trigger_frame=188, end_frame=199, action="confirm"),
        ]
    }
    result = run_long(obs, decisions=decisions, alert_gate="vlm_confirm")
    track = result["tracks"][0]
    # Episode 1 (48..105) cleared at 59 must NOT re-check or alert while same incident persists.
    ep1_after = [s["state"] for s in track["frame_states"][59:160]]
    assert "drowning_suspect" not in ep1_after
    assert "checking" not in ep1_after
    # Episode 2 (188..) MUST re-enter checking and confirm alert at 199!
    assert track["frame_states"][188]["state"] == "checking"
    assert track["first_alert_frame"] == 199
    assert len(result["summary"]["alert_tracks"]) == 1


def test_second_incident_rearms_and_failsafe_alerts_when_vlm_missing():
    obs = two_incident_obs()
    # Only Episode 1 was cleared; Episode 2 has NO VLM response -> must fail-safe alert after 1.5s.
    decisions = {42: [dict(trigger_frame=48, end_frame=59, action="clear")]}
    result = run_long(obs, decisions=decisions, alert_gate="vlm_confirm", confirm_delay_sec=1.5)
    track = result["tracks"][0]
    assert track["frame_states"][188]["state"] == "checking"
    assert track["first_alert_frame"] == 203


def test_late_first_incident_clear_cannot_suppress_second_incident():
    obs = two_incident_obs()
    # Episode 1's clear arrives very late at f=195 (DURING Episode 2!) -> must NOT clear Episode 2.
    decisions = {42: [dict(trigger_frame=48, end_frame=195, action="clear")]}
    result = run_long(obs, decisions=decisions, alert_gate="vlm_confirm", confirm_delay_sec=1.5)
    track = result["tracks"][0]
    assert track["frame_states"][188]["state"] == "checking"
    assert track["frame_states"][203]["state"] == "drowning_suspect"
    assert any(inc["alert_frame"] == 203 for inc in track["incidents"])


def test_legacy_single_tuple_clear_also_rearms_for_second_incident():
    obs = two_incident_obs()
    # Even a legacy 2-tuple clear for Episode 1 must NOT permanently immunize Episode 2!
    result = run_long(obs, decisions={42: (59, "clear")}, alert_gate="vlm_confirm", confirm_delay_sec=1.5)
    track = result["tracks"][0]
    assert all(s["state"] != "drowning_suspect" for s in track["frame_states"][:180])
    assert track["frame_states"][188]["state"] == "checking"
    assert track["first_alert_frame"] == 203

@pytest.mark.parametrize("gate", ["immediate", "vlm_confirm"])
def test_short_risk_blip_never_opens_incident(monkeypatch, gate):
    hits = []
    def brief_risk(evidence, history, obs, last_seen, video):
        if 40 <= obs["frame_idx"] <= 42:
            hits.append(obs["frame_idx"])
            return True
        return False
    monkeypatch.setattr("classifier.beach_states.risk_signals", brief_risk)
    result = run([observation(i, y=350) for i in range(80)], decisions={}, alert_gate=gate)
    assert hits == [40, 41, 42]
    if gate == "vlm_confirm":
        assert result["summary"]["checking_frames"] == 0
    assert result["summary"]["alert_tracks"] == []
    assert result["tracks"][0]["incidents"] == []


@pytest.mark.parametrize("gate", ["immediate", "vlm_confirm"])
def test_online_matches_batch_at_every_frame(gate):
    options = dict(deep_polygon=WATER, alert_gate=gate, decisions={42: (62, "clear")})
    analyzer = OnlineBeachStateAnalyzer(WATER, **options)
    wet = repeated(67) + [observation(i, y=100) for i in range(67, 71)]
    moving = [observation(i, x=200 + 4*i, seen=i >= 8) for i in range(5, len(wet))]
    for n in range(len(wet) + 1):
        tracks = [dict(track_id=42, observations=wet[:n])] if n else []
        if n > 5:
            tracks.insert(0, dict(track_id=7, observations=moving[:n-5]))
        data = dict(video=dict(VIDEO, num_frames=n), tracks=tracks)
        assert analyzer.update(data) == analyze(data, WATER, **options)


def test_online_live_alert_rows_through_rearm_and_timeout():
    options = dict(alert_gate="vlm_confirm", confirm_delay_sec=.8, rearm_calm_sec=1.,
                   decisions={9: (59, "clear"), 42: (59, "confirm")})
    analyzer = OnlineBeachStateAnalyzer(WATER, **options)
    observations = two_incident_obs(215)
    for n in (1, 48, 49, 59, 60, 121, 188, 189, 196, 197, 215):
        data = dict(video=dict(VIDEO, num_frames=n), tracks=[
            dict(track_id=tid, observations=observations[:n]) for tid in (42, 9)])
        expected = analyze(data, WATER, **options)
        rows = sorted((inc["alert_frame"], t["track_id"], inc["incident_idx"], inc["trigger_frame"])
                      for t in expected["tracks"] for inc in t["incidents"] if inc["alert_frame"] is not None)
        assert analyzer.update_incidents(data) == rows
        assert analyzer.update(data) == expected
    assert rows == [(59, 42, 0, 48), (196, 9, 1, 188), (196, 42, 1, 188)]


def test_online_relink_revisions_and_track_removal():
    analyzer = OnlineBeachStateAnalyzer(WATER)
    first = dict(track_id=42, observations=repeated())
    second = dict(track_id=7, observations=[observation(i, y=100) for i in range(8)])
    data = dict(video=VIDEO.copy(), tracks=[first, second])
    initial = analyzer.update(data)
    assert initial["summary"]["alert_tracks"]
    # The relinker can change an interior gap while retaining the same ID and endpoints.
    first["observations"][22:30] = [observation(i) for i in range(22, 30)]
    second["observations"][0]["bbox_xyxy"][3] = 400
    data["tracks"].reverse()
    assert analyzer.update(data) == analyze(data, WATER)
    assert analyzer.update_incidents(data) == []
    assert initial["tracks"][1]["frame_states"][0]["bbox_xyxy"][3] == 120
    first["observations"] = first["observations"][:30]
    for tracks in ([first], [], [second, first]):
        data["tracks"] = tracks
        assert analyzer.update(data) == analyze(data, WATER)


def test_online_processes_only_new_or_revised_observations(monkeypatch):
    from classifier import beach_states
    calls = []
    original = beach_states._TrackState.step

    def counted(state, obs, *args, **kwargs):
        calls.append((state.track_id, obs["frame_idx"]))
        return original(state, obs, *args, **kwargs)

    monkeypatch.setattr(beach_states._TrackState, "step", counted)
    analyzer = OnlineBeachStateAnalyzer(WATER)
    a, b = (dict(track_id=tid, observations=[observation(0)]) for tid in (1, 2))
    data = dict(video=VIDEO.copy(), tracks=[a, b])
    analyzer.update_incidents(data)
    assert calls == [(1, 0), (2, 0)]
    calls.clear()
    data["video"]["num_frames"] += 1
    b["observations"].append(observation(1))
    analyzer.update_incidents(data)
    analyzer.update_incidents(data)
    assert calls == [(2, 1)]
    calls.clear()
    b["observations"][0]["score"] = .2
    analyzer.update_incidents(data)
    assert calls == [(2, 0), (2, 1)]
    calls.clear()
    data["video"]["fps"] = 5.
    analyzer.update_incidents(data)
    assert calls == [(1, 0), (2, 0), (2, 1)]


def _thrashing_obs(n=80, *, scale=1.0, drift_x=0.0):
    """Build a continuously visible swimmer thrashing erratically in place with large splash/arm size swings."""
    obs = []
    for i in range(n):
        # Back-and-forth chaotic oscillation around origin (low straightness, low heading consistency)
        dx = ((22 if i % 2 == 0 else -22) + (12 if i % 3 == 0 else -6)) * scale + drift_x * i
        dy = ((18 if i % 3 == 0 else -10) + (8 if i % 2 == 0 else -8)) * scale
        # Alternating stretched-arm / compact-body silhouette -> high area_cv
        w = (96 if i % 2 == 0 else 44) * scale
        h = (60 if i % 2 == 0 else 28) * scale
        obs.append(observation(i, x=400 + dx, y=420 + dy, w=w, h=h, seen=True))
    return obs


@pytest.mark.parametrize("gate", ["immediate", "vlm_confirm"])
def test_deep_surface_thrashing_alerts_without_submersion(gate):
    obs = _thrashing_obs(80, scale=1.0)
    data = dict(video=dict(VIDEO, num_frames=80), tracks=[dict(track_id=42, observations=obs)])
    # In deep water, resolved surface thrashing alerts continuously even with 0 missing frames.
    deep_res = analyze(data, WATER, deep_polygon=WATER, alert_gate=gate)
    assert deep_res["summary"]["alert_tracks"]
    assert deep_res["summary"]["state_frame_counts"]["drowning_suspect"] >= 10
    # OnlineBeachStateAnalyzer matches batch analyze identically.
    online = OnlineBeachStateAnalyzer(WATER, deep_polygon=WATER, alert_gate=gate)
    assert online.update(data) == deep_res
    # Outside deep water (shallow surf zone), the same track must NOT alert without submersion.
    shallow_res = analyze(data, WATER, deep_polygon=None, alert_gate=gate)
    assert shallow_res["summary"]["alert_tracks"] == []


def test_deep_surface_thrashing_ignores_tiny_dot_and_purposeful_swim():
    # 1. Tiny distant offshore dot (<32px) with proportional jitter must not trigger surface thrashing.
    tiny = _thrashing_obs(80, scale=0.22)
    tiny_res = analyze(dict(video=dict(VIDEO, num_frames=80), tracks=[dict(track_id=42, observations=tiny)]),
                       WATER, deep_polygon=WATER)
    assert tiny_res["summary"]["alert_tracks"] == []
    # 2. Purposefully advancing swimmer in deep water (high straightness) stays swimming.
    advancing = [observation(i, x=200 + 18 * i, y=420, w=80 if i % 2 == 0 else 48, h=40) for i in range(80)]
    swim_res = analyze(dict(video=dict(VIDEO, num_frames=80), tracks=[dict(track_id=42, observations=advancing)]),
                       WATER, deep_polygon=WATER)
    assert swim_res["summary"]["alert_tracks"] == []
    assert "swimming" in swim_res["tracks"][0]["states_seen"]
