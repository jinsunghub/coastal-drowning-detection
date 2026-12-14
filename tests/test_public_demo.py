"""Regression checks without network, model weights, or private video."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import demo
import run


def test_two_losses_trigger_alert_at_4_8_seconds():
    data = demo.observations()
    result = demo.analyze(data, demo.WATER)
    alerts = result["summary"]["alert_tracks"]
    assert [(row["track_id"], row["first_alert_frame"]) for row in alerts] == [(1, 48)]
    assert result["tracks"][0]["frame_states"][47]["state"] != "drowning_suspect"
    assert result["tracks"][0]["frame_states"][48]["state"] == "drowning_suspect"


def test_offline_by_default(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run.py", "--video", "demo.mp4", "--out", "output"])
    assert not run.cli().gemini


def test_reject_missing_key_before_processing(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["run.py", "--video", "demo.mp4", "--out", "output", "--gemini"])
    with pytest.raises(SystemExit):
        run.cli()


def test_reject_changed_weights(tmp_path):
    (tmp_path/"coco_yolo26x.pt").write_bytes(b"wrong version")
    with pytest.raises(ValueError, match="SHA-256"):
        run.checkpoints(tmp_path)
