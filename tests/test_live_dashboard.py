"""Offline C1 dashboard tests with a synthetic video, no CUDA or network services."""
from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import live_dashboard as server
import live_engine as engine
from classifier import beach_states


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(engine.c1, "review", lambda *args: pytest.fail("Unexpected review"))
    monkeypatch.setitem(sys.modules, "c1_gpu", None)


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "swimmer.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (320, 180))
    assert writer.isOpened()
    try:
        for i in range(43):
            frame = np.full((180, 320, 3), (148, 98, 40), np.uint8)
            cv2.rectangle(frame, (100 + i, 105), (112 + i, 117), (30, 80, 215), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def detector():
    def predict(frame):
        assert frame.shape[:2] == (180, 320)
        x = 100 + predict.index % 43
        predict.index += 1
        return [dict(bbox_xyxy=[x, 105, x + 12, 117], score=0.92, class_name="swimmer")]

    predict.index = 0
    return predict


def wait_for(ctrl, done):
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        state = ctrl.get_state_snapshot()
        assert not state["error"], state
        if done(state):
            return state
        time.sleep(0.02)
    pytest.fail(f"Dashboard timeout: {state}")


def test_presets_and_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    presets = engine.list_presets()
    assert presets[0]["id"] == "demo"
    assert engine.DEMO == engine.ROOT / "assets" / "demo.mp4"
    assert engine._source("assets/demo.mp4")[0] == str(engine.DEMO)
    assert all(p["url"].startswith("https://www.youtube.com/") for p in presets[1:])
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    assert not engine.check_capabilities(tmp_path)["checkpoint_available"]
    weight = tmp_path / engine.c1.MODEL
    weight.touch()
    assert engine.checkpoint(weight) == engine.checkpoint(tmp_path)
    assert engine.check_capabilities(weight)["checkpoint_available"]
    ctrl = engine.LiveStreamController(tmp_path / "alerts", weights=weight)
    with pytest.raises(engine.DashboardError, match="CUDA"):
        ctrl._detector(False)


def test_input_types_and_youtube(monkeypatch):
    assert engine._source("0") == (0, "웹캠 0")
    url = "rtsp://user:password@camera.example/live"
    assert engine._source(url) == (url, "camera.example")
    hls = "https://media.example/feed.m3u8?token=private"
    assert engine._source(hls) == (hls, "media.example")
    assert engine._resolve_stream_source(hls) == (hls, None)

    class FakeDL:
        def __init__(self, opts):
            assert opts["noplaylist"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def extract_info(self, link, download):
            assert not download
            return dict(requested_formats=[{"url": hls}], title="Test camera")

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeDL))
    assert engine._resolve_stream_source("https://youtu.be/example") == (hls, "Test camera")
    with pytest.raises(ValueError):
        engine._source("ftp://example.org/test")


def test_file_tracking_and_jpeg(tmp_path, video, monkeypatch):
    monkeypatch.setattr(engine, "DEMO", video)
    ctrl = engine.LiveStreamController(tmp_path / "alerts", predict_fn=detector())
    try:
        ctrl.start({"loop": False})
        state = wait_for(ctrl, lambda s: s["status"] == "stopped")
        assert state["preset_id"] == "demo" and state["mode"] == "live_gpu"
        assert state["frame_idx"] == 43 and state["counts"]["water_total"] == 1
        assert state["water_method"].startswith("automatic")
        jpeg, seq = ctrl.get_latest_jpeg()
        assert seq >= 43 and jpeg.startswith(b"\xff\xd8")
        assert not state["alerts"] and not state["vlm_calls"]
    finally:
        ctrl.stop()


@pytest.mark.parametrize("verdict", [None, "swimming", "drowning_suspect", "incomplete"])
def test_review_gate(tmp_path, video, monkeypatch, verdict):
    # Exercise the real C1 fusion, tracker, incident creation, ROI encoding and display.
    monkeypatch.setattr(beach_states, "risk_signals", lambda *args: True)
    calls = []

    def review(row, path, height):
        calls.append((row["track_id"], height, (path.parent / "clip.mp4").is_file()))
        return dict(status="incomplete" if verdict == "incomplete" else "parsed", label=verdict)

    ctrl = engine.LiveStreamController(tmp_path / "alerts", predict_fn=detector(), review_fn=review)
    try:
        ctrl.start(dict(source=str(video), loop=False, enable_gemini=verdict is not None))
        state = wait_for(ctrl, lambda s: s["status"] == "stopped")
        assert state["vlm_pending"] == 0
        assert state["vlm_calls"] == len(calls) == int(verdict is not None)
        assert all(height == 180 and clip for _, height, clip in calls)
        assert state["active_alert"] == (verdict == "drowning_suspect")
        if verdict == "drowning_suspect":
            alert, = state["alerts"]
            assert alert["track_id"] == calls[0][0]
            assert ctrl.get_alert_image_path(alert["id"]).is_file()
            assert ctrl.ack_alert(alert["id"])
            assert not ctrl.get_state_snapshot()["active_alert"]
        else:
            assert not state["alerts"]
            if verdict == "swimming":
                assert any("정상 해제" in entry["message"] for entry in state["logs"])
                assert state["counts"]["check"] == 0
            else:
                assert state["counts"]["check"] == 1
    finally:
        ctrl.stop()


def test_loop_review_budget(tmp_path, video, monkeypatch):
    monkeypatch.setattr(beach_states, "risk_signals", lambda *args: True)
    predict = detector()
    calls = []

    def review(*args):
        calls.append(1)
        return dict(status="parsed", label="swimming")

    ctrl = engine.LiveStreamController(tmp_path, predict_fn=predict, review_fn=review)
    try:
        ctrl.start(dict(source=str(video), loop=True, enable_gemini=True, max_reviews=1))
        wait_for(ctrl, lambda s: predict.index > 86)
        assert calls == [1]
    finally:
        ctrl.stop()
    assert ctrl.get_state_snapshot()["status"] == "stopped"


def test_webcam_stop_and_restart(tmp_path, monkeypatch):
    class Camera:
        def isOpened(self):
            return True

        def read(self):
            time.sleep(0.01)
            return True, np.zeros((180, 320, 3), np.uint8)

        def release(self):
            self.closed = True

    camera = Camera()
    monkeypatch.setattr(engine, "_open", lambda source: camera if source == 0 else None)
    ctrl = engine.LiveStreamController(tmp_path, predict_fn=detector())
    for _ in range(2):
        camera.closed = False
        try:
            ctrl.start({"source": 0})
            wait_for(ctrl, lambda s: s["frame_idx"] >= 4)
        finally:
            ctrl.stop()
        assert camera.closed and ctrl.get_state_snapshot()["status"] == "stopped"


@contextmanager
def serve(ctrl):
    with server.create_server(port=0, controller=ctrl) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            yield httpd.server_port
        finally:
            httpd.shutdown()
            thread.join()
            ctrl.stop()


def test_http_endpoints(tmp_path, video, monkeypatch):
    ctrl = engine.LiveStreamController(tmp_path, weights=tmp_path, predict_fn=detector())
    monkeypatch.setattr(server, "check_capabilities", lambda weights: {"checkpoint_available": False})
    with serve(ctrl) as port:
        def request(path, config=None, *, expected=200, headers=None, prefix=None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request("GET" if config is None else "POST", path,
                             None if config is None else json.dumps(config),
                             {"Content-Type": "application/json", **(headers or {})})
                res = conn.getresponse()
                assert res.status == expected
                return res.read(prefix)
            finally:
                conn.close()

        assert "COASTAL AI GUARD" in request("/").decode()
        assert json.loads(request("/api/presets"))["presets"][0]["id"] == "demo"
        request("/api/start", {"preset_id": "missing"}, expected=400)
        request("/api/start", {"enable_gemini": True}, expected=400)
        request("/api/start", [], expected=400)
        request("/api/start", {}, headers={"Origin": "https://other.example"}, expected=403)
        request("/api/status", headers={"Host": "other.example"}, expected=403)
        request("/api/start", {"source": str(video), "loop": False})
        wait_for(ctrl, lambda s: s["frame_idx"] >= 8)
        assert json.loads(request("/api/status"))["source_label"] == video.name
        assert request("/events", prefix=6) == b"data: "
        assert b"\xff\xd8" in request("/stream.mjpg", prefix=128)
        ctrl._record_alert("test", 1, 0, "test", np.zeros((60, 60, 3), np.uint8))
        assert request("/api/alerts/test.jpg").startswith(b"\xff\xd8")
        request("/api/alerts/..%2Ftest.jpg", expected=404)
        request("/api/alerts/missing/ack", {}, expected=404)
        assert not json.loads(request("/api/alerts/test/ack", {}))["active_alert"]
        assert json.loads(request("/api/stop", {}))["status"] == "stopped"
