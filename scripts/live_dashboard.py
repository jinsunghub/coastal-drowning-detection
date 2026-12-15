"""Loopback-only HTTP, MJPEG and SSE server for the C1 dashboard."""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import time
from urllib.parse import unquote

from live_engine import ALERTS_DIR, CHECKPOINT_DIR, LiveStreamController, check_capabilities, list_presets

APP_DIR = Path(__file__).resolve().parent
DASHBOARD_HTML = APP_DIR / "dashboard.html"


class DashboardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, controller: LiveStreamController):
        self.controller = controller
        super().__init__(server_address, DashboardHandler)


class DashboardHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _local_request(self):
        # Restrict access to this local UI, including requests from other sites.
        port = self.server.server_port
        hosts = {f"{name}:{port}" for name in ("localhost", "127.0.0.1")}
        if port == 80:
            hosts.update(("localhost", "127.0.0.1"))
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        if (host not in hosts or origin not in (None, f"http://{host}")
                or self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site")):
            self.send_error(HTTPStatus.FORBIDDEN)
            return False
        return True

    def end_headers(self):
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def log_message(self, format, *args):
        return  # Keep terminal output quiet

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 <= length <= 16384 or self.headers.get("Transfer-Encoding"):
            raise ValueError("Invalid request length")
        if not length:
            return {}
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Expected JSON")
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(body, dict):
            raise ValueError("Expected a JSON object")
        return body

    def do_GET(self):
        if not self._local_request():
            return
        path = self.path.split("?", 1)[0]
        ctrl: LiveStreamController = self.server.controller

        if path == "/":
            body = DASHBOARD_HTML.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/presets":
            self._send_json({"presets": list_presets(), "capabilities": check_capabilities(ctrl.weights)})
            return

        if path == "/api/status":
            self._send_json(ctrl.get_state_snapshot())
            return

        if path.startswith("/api/alerts/") and path.endswith(".jpg"):
            alert_id = unquote(path[len("/api/alerts/") : -len(".jpg")])
            img_path = ctrl.get_alert_image_path(alert_id)
            if img_path is None:
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            data = img_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/stream.mjpg":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.close_connection = True
            self.send_header("Connection", "close")
            self.end_headers()
            seq = -1
            try:
                while True:
                    jpeg, seq = ctrl.get_latest_jpeg(last_seq=seq, timeout=0.8)
                    if not jpeg:
                        continue
                    header = (
                        f"--frame\r\n"
                        f"Content-Type: image/jpeg\r\n"
                        f"Content-Length: {len(jpeg)}\r\n\r\n"
                    ).encode("ascii")
                    self.wfile.write(header)
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return

        if path == "/events":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.close_connection = True
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                while True:
                    snap = ctrl.get_state_snapshot()
                    msg = f"data: {json.dumps(snap, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(msg)
                    self.wfile.flush()
                    time.sleep(0.22)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        ctrl: LiveStreamController = self.server.controller

        if not self._local_request():
            return
        try:
            cfg = self._read_json_body()
            if path == "/api/start":
                self._send_json(ctrl.start(cfg))
                return
        except (ValueError, TypeError, OSError):
            self.close_connection = True
            self._send_json({"error": "입력 경로, 검토 상한, Gemini 키 및 중지 상태를 확인하세요."},
                            status=HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/stop":
            ctrl.stop()
            self._send_json(ctrl.get_state_snapshot())
            return

        if path.startswith("/api/alerts/") and path.endswith("/ack"):
            alert_id = unquote(path[len("/api/alerts/") : -len("/ack")])
            ok = ctrl.ack_alert(alert_id)
            if not ok:
                self._send_json({"error": "Alert not found"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(ctrl.get_state_snapshot())
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)


def create_server(host: str = "127.0.0.1", port: int = 8765,
                  controller: LiveStreamController | None = None) -> DashboardHTTPServer:
    if host not in ("localhost", "127.0.0.1"):
        raise ValueError("Only local connections are supported")
    ctrl = controller or LiveStreamController()
    return DashboardHTTPServer((host, port), ctrl)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Coastal AI Guard Live Dashboard Server")
    parser.add_argument("--host", choices=("127.0.0.1", "localhost"), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--weights", type=Path, default=CHECKPOINT_DIR,
                        help="C1 checkpoint directory or RF-DETR .pth file")
    parser.add_argument("--alerts-dir", type=Path, default=ALERTS_DIR,
                        help="Local folder for alert snapshots")
    parser.add_argument("--autostart", choices=[p["id"] for p in list_presets()],
                        help="Start a preset, e.g. demo")
    args = parser.parse_args(argv)

    ctrl = LiveStreamController(alerts_dir=args.alerts_dir, weights=args.weights)
    srv = create_server(args.host, args.port, controller=ctrl)
    try:
        if args.autostart:
            ctrl.start({"preset_id": args.autostart, "loop": True})
        print(f"Coastal AI Guard listening on http://{args.host}:{srv.server_port}", flush=True)
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
