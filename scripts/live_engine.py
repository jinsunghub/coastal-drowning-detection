"""Local C1 dashboard: sample a camera or a file and publish annotated frames."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from datetime import datetime
import hashlib
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time
from urllib.parse import urlsplit
from uuid import uuid4

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "scripts", ROOT / "src"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import c1
from c1_media import build_roi_from_memory
from classifier.beach_states import OnlineBeachStateAnalyzer
from tracker.auto_water_roi import estimate

ALERTS_DIR = ROOT / "outputs" / "live_dashboard" / "alerts"
CHECKPOINT_DIR = ROOT / "checkpoints"
DEMO = ROOT / "assets" / "demo.mp4"
STREAM_SCHEMES = {"http", "https", "rtsp", "rtsps"}

STATE_DISPLAY = {
    "on_beach": ("LAND", (148, 163, 184)),
    "wading_standing": ("WADE", (250, 204, 21)),
    "swimming": ("SWIM", (56, 189, 248)),
    "checking": ("CHECK", (251, 146, 60)),
    "drowning_suspect": ("ALERT", (68, 68, 239)),  # BGR red
}

PRESET_DEFS = [
    {
        "id": "demo",
        "name": "저장소 샘플 · demo.mp4",
        "description": "합성 시연 영상 · 탐지 결과가 없을 수 있습니다.",
        "small_swimmers": False,
    },
    {
        "id": "yt_crystal_bay",
        "name": "🔴 코사무이 크리스털 베이 (실시간 24/7)",
        "description": "태국 라마이 해변 실시간 웹캠 · 자동 수역 추정",
        "url": "https://www.youtube.com/watch?v=Fw9hgttWzIg",
        "small_swimmers": True,
    },
    {
        "id": "yt_songjeong",
        "name": "🔴 부산 송정 올라호텔 (실시간 24/7)",
        "description": "부산 송정 해변 실시간 웹캠 · 자동 수역 추정",
        "url": "https://www.youtube.com/watch?v=NBZdNZYF1gI",
        "small_swimmers": True,
    },
]


def list_presets() -> list[dict]:
    return [
        dict(p, ready="url" in p or DEMO.is_file(), is_live="url" in p)
        for p in PRESET_DEFS
    ]


def checkpoint(weights: Path) -> Path:
    """Accept a C1 checkpoint directory or an explicitly named weights file."""
    path = Path(weights)
    return path if path.is_file() or path.suffix == ".pth" else path / c1.MODEL


def check_capabilities(weights: Path = CHECKPOINT_DIR) -> dict:
    cuda_ok = False
    gpu_name = None
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        cuda_ok = False
    return {
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "checkpoint_available": checkpoint(weights).is_file(),
        "repo_available": (ROOT / "scripts" / "c1.py").is_file(),
        "gemini_key_set": bool(os.getenv("GEMINI_API_KEY", "").strip()),
    }


def _resolve_stream_source(source: str) -> tuple[str, str | None]:
    host = (urlsplit(source).hostname or "").lower()
    if not (host in {"youtube.com", "youtu.be"} or host.endswith(".youtube.com")):
        return source, None
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt_dlp가 설치되어 있지 않아 유튜브 URL을 열 수 없습니다.") from exc

    opts = {
        "quiet": True,
        "socket_timeout": 10,
        "cachedir": False,
        "no_warnings": True,
        "noplaylist": True,
        "format": "best[vcodec!=none][height<=720]/bestvideo[height<=720]/best[vcodec!=none]/best",
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(source, download=False)
    if not info:
        raise RuntimeError("유튜브 스트림 정보를 가져오지 못했습니다.")
    stream_url = info.get("url")
    if not stream_url and info.get("requested_formats"):
        stream_url = info["requested_formats"][0].get("url")
    if not stream_url:
        raise RuntimeError("유튜브에서 재생 가능한 스트림 URL을 찾지 못했습니다.")
    return str(stream_url), info.get("title")



def _source(value):
    """Return a capture argument and a display label without credentials or tokens."""
    source = str(value).strip()
    if source.isdecimal():
        return int(source), f"웹캠 {source}"
    if "://" in source:
        url = urlsplit(source)
        if url.scheme not in STREAM_SCHEMES or not url.hostname:
            raise ValueError("YouTube, RTSP, HTTP(S) 스트림 주소를 확인하세요.")
        return source, url.hostname
    path = Path(source).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise ValueError("영상 파일을 찾을 수 없습니다.")
    return str(path), path.name


def _open(source):
    if isinstance(source, str) and "://" in source:
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000,
        ])
    return cv2.VideoCapture(source)


class _Input:
    """Keep only the newest live image. For files, sample in order at about 8 FPS."""

    def __init__(self, source, stop):
        self.source = source
        self.stop = stop
        self.live = isinstance(source, int) or "://" in source
        self.slot = deque(maxlen=1)
        self.dropped = 0
        self.reader = None
        self.cap = None
        self.title = None

    def _connect(self):
        source = self.source
        if isinstance(source, str) and self.live:
            source, self.title = _resolve_stream_source(source)
        return _open(source)

    def _read_live(self):
        start = time.monotonic()
        try:
            while not self.stop.is_set():
                ok, frame = self.cap.read()
                if not ok:
                    self.cap.release()
                    if self.stop.wait(1):
                        return
                    self.cap = self._connect()
                    continue
                if self.slot:
                    self.dropped += 1
                self.slot.append((time.monotonic() - start, frame))
        finally:
            self.cap.release()

    def _latest(self):
        deadline = time.monotonic() + 25
        while not self.stop.is_set():
            if self.slot:
                return self.slot.popleft()
            if not self.reader.is_alive() or time.monotonic() >= deadline:
                raise DashboardError("스트림 연결이 끊어졌습니다. 입력을 확인하고 다시 시작하세요.")
            self.stop.wait(0.015)
        return None

    def prepare(self):
        self.cap = self._connect()
        if not self.cap.isOpened():
            raise DashboardError("입력을 열 수 없습니다. 주소와 카메라 연결을 확인하세요.")
        samples = []
        if self.live:
            self.fps = 3.0
            self.reader = threading.Thread(target=self._read_live, daemon=True)
            self.reader.start()
            for _ in range(6):
                pair = self._latest()
                if pair is None:
                    return
                samples.append(pair[1])
                self.stop.wait(0.08)
        else:
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 1 or fps > 120:
                fps = 8.0
            self.step = max(1, round(fps / 8))
            self.fps = fps / self.step
            for _ in range(12):
                ok, frame = self.cap.read()
                if not ok:
                    break
                samples.append(frame)
            if not samples:
                raise DashboardError("영상에서 프레임을 읽을 수 없습니다.")
            self.rewind()

        h, w = samples[0].shape[:2]
        scale = min(1.0, 480.0 / max(w, h))
        size = max(2, round(w * scale)), max(2, round(h * scale))
        small = [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in samples]
        self.water, ratio, fallback = estimate(small if len(small) > 1 else small * 2, w, h, 12)
        self.method = "automatic(fallback)" if fallback else f"automatic({ratio:.2f})"
        self.meta = dict(width=w, height=h, fps=self.fps, num_frames=-1,
                         filename="input", path="input")

    def rewind(self):
        if not self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
            self.cap.release()
            self.cap = self._connect()

    def frames(self):
        if self.live:
            while (pair := self._latest()) is not None:
                yield *pair, False
            return

        # One sampled frame of lookahead flushes C1 candidates at the actual EOF.
        current = None
        index = 0
        while not self.stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                if current is None:
                    raise DashboardError("영상 프레임을 읽을 수 없습니다.")
                yield *current, True
                return
            if index % self.step == 0:
                if current is not None:
                    yield *current, False
                current = (index / self.step / self.fps, frame)
            index += 1

    def close(self):
        self.stop.set()
        if self.reader:
            self.reader.join()
        elif self.cap is not None:
            self.cap.release()


class DashboardError(Exception):
    """An error safe to display without disclosing the stream URL."""


def _annotate_frame(
    frame: np.ndarray,
    people: list[tuple[int, dict]],
    trails: dict[int, deque],
    water_poly: list | None,
    hud: dict,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    if water_poly and len(water_poly) >= 3:
        pts = np.asarray(water_poly, dtype=np.int32).reshape((-1, 1, 2))
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [pts], (200, 140, 20))
        cv2.addWeighted(overlay, 0.08, canvas, 0.92, 0, canvas)
        cv2.polylines(canvas, [pts], True, (240, 190, 50), 2, cv2.LINE_AA)

    any_alert = False
    for tid, st in people:
        key = st.get("state", "on_beach")
        if (
            not st.get("is_observed", True)
            and key not in ("checking", "drowning_suspect")
            and float(st.get("unobserved_sec", 0.0)) > 0.35
        ):
            continue
        box = st.get("bbox_xyxy")
        if not box or len(box) != 4:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        tag, color = STATE_DISPLAY.get(key, ("UNK", (200, 200, 200)))
        is_alert = key == "drowning_suspect"
        if is_alert:
            any_alert = True

        if tid in trails and len(trails[tid]) >= 2 and key != "on_beach":
            pts_t = np.asarray(list(trails[tid]), dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts_t], False, color, 2, cv2.LINE_AA)

        thickness = 3 if is_alert else (2 if key == "checking" else 1 if key == "on_beach" else 2)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

        if key != "on_beach" or is_alert:
            label = f"#{tid} {tag}"
            font_scale = max(0.42, min(0.62, h / 1600.0))
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            ly = max(th + 6, y1)
            cv2.rectangle(canvas, (x1, ly - th - 6), (x1 + tw + 8, ly), color, -1)
            txt_color = (255, 255, 255) if key in ("drowning_suspect", "checking", "swimming") else (15, 23, 42)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, ly - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                txt_color,
                1 if font_scale < 0.55 else 2,
                cv2.LINE_AA,
            )

    if any_alert:
        cv2.rectangle(canvas, (2, 2), (w - 3, h - 3), (68, 68, 239), 6)

    hud_text = (
        f"LIVE GPU | "
        f"t={hud.get('video_sec', 0.0):.2f}s | "
        f"{hud.get('fps', 0.0):.1f} FPS"
    )
    cv2.rectangle(canvas, (10, 10), (min(w - 10, 390), 38), (15, 23, 42), -1)
    cv2.putText(
        canvas,
        hud_text,
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (226, 232, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _placeholder_jpeg(message: str = "STANDBY - SELECT STREAM & START") -> bytes:
    img = np.zeros((540, 960, 3), dtype=np.uint8)
    img[:, :] = (23, 18, 15)
    cv2.putText(
        img,
        "COASTAL AI GUARD // LIVE GPU",
        (240, 245),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        message,
        (240, 290),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else b""


class LiveStreamController:
    """Thread-safe controller for real-time GPU CCTV monitoring."""

    def __init__(self, alerts_dir: Path = ALERTS_DIR, predict_fn=None, review_fn=None,
                 *, weights: Path = CHECKPOINT_DIR):
        self.alerts_dir = Path(alerts_dir)
        self.weights = Path(weights)
        self._lifecycle = threading.RLock()
        self._custom_predict_fn = predict_fn
        self._custom_review_fn = review_fn
        self._lock = threading.RLock()
        self._frame_cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self._latest_jpeg: bytes = _placeholder_jpeg()
        self._frame_seq: int = 0
        self._gpu_score_thr: float | None = None

        self._reset_telemetry(status="idle")

    def _reset_telemetry(self, status: str = "idle", config: dict | None = None):
        cfg = config or {}
        self._state = {
            "status": status,
            "error": None,
            "mode": "live_gpu",
            "source_label": cfg.get("source_label", ""),
            "preset_id": cfg.get("preset_id"),
            "small_swimmers": bool(cfg.get("small_swimmers", False)),
            "enable_gemini": bool(cfg.get("enable_gemini", False)),
            "max_reviews": int(cfg.get("max_reviews", 24)),
            "vlm_calls": 0,
            "vlm_pending": 0,
            "loop": bool(cfg.get("loop", True)),
            "frame_idx": 0,
            "video_sec": 0.0,
            "fps": 0.0,
            "det_ms": 0.0,
            "dropped_frames": 0,
            "water_method": "-",
            "counts": {"water_total": 0, "wade": 0, "swim": 0, "check": 0, "alert": 0, "land": 0},
            "active_alert": False,
            "alerts": [],
            "logs": [],
            "updated_at": datetime.now().strftime("%H:%M:%S"),
        }
        self._alert_index: dict[str, dict] = {}

    def _push_log(self, level: str, message: str, video_sec: float | None = None):
        ts = datetime.now().strftime("%H:%M:%S")
        entry = {
            "time": ts,
            "video_sec": round(video_sec, 2) if video_sec is not None else None,
            "level": level,
            "message": message,
        }
        logs = self._state["logs"]
        logs.insert(0, entry)
        if len(logs) > 80:
            del logs[80:]

    def _publish_jpeg(self, jpeg: bytes):
        if not jpeg:
            return
        with self._frame_cond:
            self._latest_jpeg = jpeg
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def _publish_frame(self, bgr_img: np.ndarray):
        ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            self._publish_jpeg(buf.tobytes())

    def get_latest_jpeg(self, last_seq: int = -1, timeout: float = 1.0) -> tuple[bytes, int]:
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            return self._latest_jpeg, self._frame_seq

    def get_state_snapshot(self) -> dict:
        with self._lock:
            snap = deepcopy(self._state)
            snap["frame_seq"] = self._frame_seq
            return snap

    def get_alert_image_path(self, alert_id: str) -> Path | None:
        with self._lock:
            if alert_id not in self._alert_index:
                return None
            path = self.alerts_dir / f"{alert_id}.jpg"
            return path if path.is_file() and not path.is_symlink() else None

    def ack_alert(self, alert_id: str) -> bool:
        with self._lock:
            item = self._alert_index.get(alert_id)
            if not item:
                return False
            item["acknowledged"] = True
            item["ack_at"] = datetime.now().strftime("%H:%M:%S")
            self._state["active_alert"] = any(not a["acknowledged"] for a in self._state["alerts"])
            self._push_log("info", f"관제 확인(ACK): {alert_id}", item.get("video_sec"))
            return True

    def stop(self):
        with self._lifecycle:
            self._stop_event.set()
            worker = self._worker_thread
            if worker and worker.is_alive():
                with self._lock:
                    self._state["status"] = "stopping"
                worker.join(timeout=3)
                if worker.is_alive():
                    return
            with self._lock:
                self._state["status"] = "stopped"
                self._frame_cond.notify_all()

    def start(self, config: dict) -> dict:
        custom = config.get("source")
        preset_id = config.get("preset_id") or "demo"
        small = False
        if custom is not None and str(custom).strip():
            preset_id = None
            source, label = _source(custom)
        else:
            preset = next((p for p in PRESET_DEFS if p["id"] == preset_id), None)
            if preset is None:
                raise ValueError("알 수 없는 프리셋입니다.")
            source, _ = _source(preset.get("url", DEMO))
            label = preset["name"]
            small = preset["small_swimmers"]

        limit = config.get("max_reviews", 24)
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("검토 상한은 1~100 사이의 정수여야 합니다.")
        gemini = config.get("enable_gemini") is True
        if gemini and self._custom_review_fn is None and not os.getenv("GEMINI_API_KEY", "").strip():
            raise ValueError("Gemini 검토에는 GEMINI_API_KEY가 필요합니다.")

        cfg = dict(source=source, source_label=label, preset_id=preset_id,
                   small_swimmers=config.get("small_swimmers", small) is True,
                   enable_gemini=gemini, max_reviews=limit, loop=config.get("loop", True) is True)
        with self._lifecycle:
            self.stop()
            if self._worker_thread and self._worker_thread.is_alive():
                raise ValueError("이전 입력을 중지하는 중입니다. 잠시 후 다시 시도하세요.")
            self._stop_event = threading.Event()
            with self._lock:
                self._reset_telemetry(status="starting", config=cfg)
                self._push_log("info", f"실시간 GPU 시작 요청: {label}")
                self._publish_jpeg(_placeholder_jpeg("STARTING LIVE GPU..."))
            self._worker_thread = threading.Thread(target=self._run, args=(cfg,), daemon=True)
            self._worker_thread.start()
        return self.get_state_snapshot()

    def _record_alert(self, alert_id: str, track_id: int, video_sec: float, reason: str, frame_img: np.ndarray):
        self.alerts_dir.mkdir(parents=True, exist_ok=True)
        snap_path = self.alerts_dir / f"{alert_id}.jpg"
        if not cv2.imwrite(str(snap_path), frame_img):
            raise DashboardError("경보 스냅샷을 저장할 수 없습니다.")
        entry = {
            "id": alert_id,
            "track_id": track_id,
            "video_sec": round(video_sec, 2),
            "created_at": datetime.now().strftime("%H:%M:%S"),
            "reason": reason,
            "snapshot_url": f"/api/alerts/{alert_id}.jpg",
            "acknowledged": False,
        }
        with self._lock:
            if alert_id in self._alert_index:
                return
            self._alert_index[alert_id] = entry
            self._state["alerts"].insert(0, entry)
            self._state["active_alert"] = True
            self._push_log("alert", f"익수 의심 경보 발생! Track #{track_id} ({reason})", video_sec)

    def _detector(self, small):
        if self._custom_predict_fn is not None:
            return self._custom_predict_fn
        weight = checkpoint(self.weights)
        if not weight.is_file():
            raise DashboardError(f"{c1.MODEL} 가중치와 --weights 설정을 확인하세요.")
        import torch
        if not torch.cuda.is_available():
            raise DashboardError("CUDA 장치를 찾을 수 없습니다.")
        import c1_gpu
        threshold = 0.09 if small else 0.15
        if self._gpu_score_thr != threshold:
            with weight.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != c1.SHA:
                    raise DashboardError("RF-DETR 가중치의 SHA-256이 일치하지 않습니다.")
            # C1 normally initializes in a subprocess that drops the review key.
            key = os.getenv("GEMINI_API_KEY")
            self._gpu_score_thr = None
            try:
                c1_gpu.init(weight, "cuda:0", score_thr=threshold)
                c1_gpu.predict(np.zeros((720, 1280, 3), dtype=np.uint8))
            finally:
                if key is not None:
                    os.environ["GEMINI_API_KEY"] = key
            self._gpu_score_thr = threshold
        return c1_gpu.predict

    def _run(self, cfg):
        try:
            predict = self._detector(cfg["small_swimmers"])
            if self._stop_event.is_set():
                return
            with closing(_Input(cfg["source"], self._stop_event)) as video:
                video.prepare()
                if self._stop_event.is_set():
                    return
                with self._lock:
                    self._state.update(status="running", water_method=video.method)
                    if video.title:
                        self._state["source_label"] = video.title
                    self._push_log("info", f"관제 시작 · {video.method}")
                with ThreadPoolExecutor(max_workers=3) as pool:
                    while not self._stop_event.is_set():
                        session = _Session(self, video, cfg, pool)
                        session.process(predict)
                        if video.live or not cfg["loop"] or self._stop_event.is_set():
                            break
                        video.rewind()
                        with self._lock:
                            self._push_log("info", "영상 반복 재생 · 추적기 초기화")
        except Exception as exc:
            # Library exceptions can include signed URLs, camera passwords or local paths.
            message = str(exc) if isinstance(exc, DashboardError) else f"입력 또는 추론 오류 ({type(exc).__name__})"
            if isinstance(exc, ImportError):
                message = f"필수 패키지를 확인하세요 ({exc.name})."
            with self._lock:
                self._state.update(status="error", error=message)
                self._push_log("error", message)
                self._publish_jpeg(_placeholder_jpeg("ERROR - CHECK LOG"))
        finally:
            with self._lock:
                self._state["vlm_pending"] = 0
                if self._state["status"] != "error":
                    self._state["status"] = "stopped"
                    self._push_log("info", "모니터링 중지됨")
                self._frame_cond.notify_all()


class _Session:
    """One pass over an input. A loop resets tracks but not the controller's review budget."""

    def __init__(self, controller, video, cfg, pool):
        self.ctrl = controller
        self.video = video
        self.cfg = cfg
        self.pool = pool
        self.monitor = c1.Monitor(dict(video.meta), video.water, None,
                                  small_swimmers=cfg["small_swimmers"])
        self.frames = {}
        self.pending = {}
        self.decisions = defaultdict(list)
        self.analyzer = self._analyzer()
        self.report = None
        self.trails = defaultdict(lambda: deque(maxlen=14))
        self.fps = 0.0

    def _analyzer(self):
        # No automatic promotion on long-running feeds without a completed review.
        return OnlineBeachStateAnalyzer(
            self.video.water, decisions=dict(self.decisions), alert_gate="vlm_confirm",
            confirm_delay_sec=1e12,
        )

    def _submit(self, candidates, i, ts):
        ctrl = self.ctrl
        for _, track, row in candidates:
            if ctrl._stop_event.is_set():
                return
            tid = track["track_id"]
            with ctrl._lock:
                if not self.cfg["enable_gemini"] or ctrl._state["vlm_calls"] >= self.cfg["max_reviews"]:
                    ctrl._push_log("vlm", f"CHECK · Track #{tid} · 검토 꺼짐 또는 상한 도달", ts)
                    continue
            peak = row["peak_window"]
            if peak["start_frame"] not in self.frames:
                with ctrl._lock:
                    ctrl._push_log("warn", f"검토 영상 부족 · Track #{tid}", ts)
                continue
            ctrl.alerts_dir.mkdir(parents=True, exist_ok=True)
            work = TemporaryDirectory(dir=ctrl.alerts_dir)
            try:
                meta = build_roi_from_memory(
                    self.frames, track, row, self.video.meta, Path("input"), Path(work.name)
                )
                future = self.pool.submit(ctrl._custom_review_fn or c1.review, row, meta,
                                          self.video.meta["height"])
            except Exception:
                work.cleanup()
                with ctrl._lock:
                    ctrl._push_log("warn", f"검토 영상 생성 실패 · Track #{tid}", ts)
                continue
            future.add_done_callback(lambda _, folder=work: folder.cleanup())
            self.pending[future] = (tid, row["trigger_frame"], peak["start_frame"], i)
            with ctrl._lock:
                ctrl._state["vlm_calls"] += 1
                ctrl._push_log("vlm", f"검토 요청 · Track #{tid}", ts)

    def _poll(self, ts):
        confirmed = set()
        changed = False
        for future in list(self.pending):
            if not future.done():
                continue
            tid, trigger, start, end = self.pending.pop(future)
            try:
                result = future.result()
                label = result.get("label") if result.get("status") == "parsed" else None
            except Exception:
                label = None
            if label not in STATE_DISPLAY or label == "checking":
                with self.ctrl._lock:
                    self.ctrl._push_log("warn", f"검토 미완료 · Track #{tid}", ts)
                continue
            suspect = label == "drowning_suspect"
            if suspect:
                confirmed.add(tid)
            self.decisions[tid].append(dict(trigger_frame=trigger, start_frame=start,
                                            end_frame=end, action="confirm" if suspect else "clear"))
            changed = True
            with self.ctrl._lock:
                message = "익수 의심 확정" if suspect else "정상 해제"
                self.ctrl._push_log("vlm", f"{message} · Track #{tid}", ts)
        if changed:
            self.analyzer = self._analyzer()
        return confirmed, changed

    def _display(self, i, ts, frame, confirmed, det_ms):
        people = []
        counts = Counter()
        for track in (self.report or {}).get("tracks", []):
            tid = track["track_id"]
            states = track["frame_states"]
            if not states or i - states[-1]["frame_idx"] > max(5, round(self.video.fps) + 1):
                continue
            state = states[-1]
            if tid in confirmed:
                state = dict(state, state="drowning_suspect")
            if state["is_observed"]:
                x, y, r, b = state["bbox_xyxy"]
                self.trails[tid].append(((x + r) / 2, (y + b) / 2))
            people.append((tid, state))
            counts[state["state"]] += 1

        canvas = _annotate_frame(frame, people, self.trails, self.video.water,
                                 {"video_sec": ts, "fps": self.fps})
        ctrl = self.ctrl
        ctrl._publish_frame(canvas)
        for tid in confirmed:
            ctrl._record_alert(uuid4().hex, tid, ts, "Gemini VLM 익수 의심 확정", canvas)
        with ctrl._lock:
            ctrl._state.update(
                frame_idx=i + 1, video_sec=round(ts, 2), fps=round(self.fps, 2),
                det_ms=round(det_ms, 1), dropped_frames=self.video.dropped,
                vlm_pending=len(self.pending), updated_at=datetime.now().strftime("%H:%M:%S"),
                counts=dict(water_total=len(people) - counts["on_beach"], land=counts["on_beach"],
                            wade=counts["wading_standing"], swim=counts["swimming"],
                            check=counts["checking"], alert=counts["drowning_suspect"]),
            )

    def process(self, predict):
        stop = self.ctrl._stop_event
        previous = None
        for i, (ts, frame, last) in enumerate(self.video.frames()):
            if stop.is_set():
                break
            if last:
                self.monitor.meta["num_frames"] = i + 1
            if self.cfg["enable_gemini"]:
                self.frames[i] = frame
                self.frames.pop(i - math.ceil(16 * self.video.fps), None)

            start = time.perf_counter()
            boxes = predict(frame)
            det_ms = 1000 * (time.perf_counter() - start)
            previous_tracks = getattr(self.monitor, "tracks", None)
            _, candidates = self.monitor.step(i, ts, boxes)
            self._submit(candidates, i, ts)
            tracks = getattr(self.monitor, "tracks", None)
            confirmed, changed = self._poll(ts)
            if tracks is not None and (tracks is not previous_tracks or changed):
                self.report = self.analyzer.update(tracks)

            now = time.perf_counter()
            if previous is not None:
                rate = 1.0 / max(now - previous, 1e-4)
                self.fps = 0.7 * self.fps + 0.3 * rate if self.fps else rate
            previous = now
            self._display(i, ts, frame, confirmed, det_ms)
            # Finish the final review before looping or dropping this session.
            while last and self.pending and not stop.wait(0.05):
                confirmed, changed = self._poll(ts)
                if changed:
                    self.report = self.analyzer.update(tracks)
                self._display(i, ts, frame, confirmed, det_ms)
        for future in self.pending:
            future.cancel()
