#!/usr/bin/env python3
"""Real-time third-person camera alignment tool for SO-101.

Overlays a saved reference frame from the original training dataset (e.g.
``ep00_start.jpg``) onto the live ``/dev/cam_top`` video stream so you can
re-align the camera mount, white test-tube rack, and black tube back to the
exact training viewpoint within ~2-5 pixels.

Two display modes:
  1. Web UI (default, zero X11 issues): open ``http://<robot-ip>:8088`` in any
     browser (phone, laptop, or local desktop) for live MJPEG video with
     interactive Alpha / Green-Magenta Ghost / Neon Edge-Guide switching and
     real-time phase-correlation (dx, dy) alignment readout.
  2. Local OpenCV window (``--gui``): keys ``1/2/3`` switch overlay mode,
     ``[`` / ``]`` adjust alpha, ``s`` saves a snapshot, ``q`` quits.

Example:
    python so101_tools/align_top_camera.py \
        --ref outputs/ref_frames/ep00_start.jpg \
        --camera /dev/cam_top --port 8088
"""

from __future__ import annotations

import argparse
import io
import json
import signal
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np


HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SO-101 第三人称相机回正工具</title>
<style>
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: #11161c; color: #e6edf3; display: flex; flex-direction: column; align-items: center; }
  header { width: 100%; max-width: 920px; padding: 14px 18px 8px; box-sizing: border-box;
           display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
  h1 { margin: 0; font-size: 18px; }
  .badge { padding: 4px 10px; border-radius: 999px; font-weight: 700; font-size: 13px;
           background: #3b1d1d; color: #ff8a8a; border: 1px solid #7f2b2b; }
  .badge.ok { background: #163824; color: #6ee7a0; border-color: #287447; }
  .stage { width: 100%; max-width: 920px; padding: 0 18px; box-sizing: border-box; }
  img#stream { width: 100%; border-radius: 10px; border: 2px solid #2b3440; background: #000; display: block; }
  .controls { width: 100%; max-width: 920px; padding: 12px 18px 20px; box-sizing: border-box;
              display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; }
  .btn-group { display: flex; flex-wrap: wrap; gap: 8px; }
  button { background: #1f2937; color: #e6edf3; border: 1px solid #374151; border-radius: 8px;
           padding: 8px 13px; cursor: pointer; font-size: 13px; font-weight: 600; }
  button.active { background: #1d4ed8; border-color: #3b82f6; color: #fff; }
  button:hover { border-color: #60a5fa; }
  .slider-wrap { display: flex; align-items: center; gap: 8px; font-size: 13px; }
  .stats { width: 100%; max-width: 920px; padding: 0 18px 18px; box-sizing: border-box;
           font-size: 13px; color: #9ca3af; line-height: 1.6; }
  code { background: #1f2937; padding: 2px 6px; border-radius: 4px; color: #d1d5db; }
</style>
</head>
<body>
  <header>
    <h1>SO-101 第三人称相机像素级回正 (<code>/dev/cam_top</code>)</h1>
    <span id="statusBadge" class="badge">检测中...</span>
  </header>
  <div class="stage">
    <img id="stream" src="/stream.mjpg" alt="Live camera alignment overlay" />
  </div>
  <div class="controls">
    <div class="btn-group">
      <button id="m_alpha" class="active" onclick="setMode('alpha')">1. 半透明叠图</button>
      <button id="m_ghost" onclick="setMode('ghost')">2. 绿/品红重影</button>
      <button id="m_edge"  onclick="setMode('edge')">3. 绿线轮廓对准</button>
      <button id="m_live"  onclick="setMode('live')">4. 纯实时画面</button>
    </div>
    <div class="slider-wrap">
      <span>参考图透明度</span>
      <input id="alphaSlider" type="range" min="0" max="100" value="50" oninput="setAlpha(this.value)" />
      <span id="alphaVal">50%</span>
      <button onclick="saveSnap()">保存核验图</button>
    </div>
  </div>
  <div class="stats">
    <div id="metricsLine">偏移估计：计算中...</div>
    <div>操作提示：优先切到 <b>「2. 绿/品红重影」</b> 或 <b>「3. 绿线轮廓对准」</b>，拧松第三人称相机支架，让 <b>白架四角 + 绿底座 + 背景墙缝</b> 的绿色参考边与实时画面完全重合（<code>|Δx| &lt;= 5px, |Δy| &lt;= 5px</code>），锁紧支架后再顺手把黑管放进参考黑管轮廓里。</div>
  </div>
<script>
let curMode = 'alpha';
function setMode(m) {
  curMode = m;
  ['alpha','ghost','edge','live'].forEach(k => {
    document.getElementById('m_' + k).classList.toggle('active', k === m);
  });
  fetch('/config?mode=' + encodeURIComponent(m));
}
function setAlpha(v) {
  document.getElementById('alphaVal').textContent = v + '%';
  fetch('/config?alpha=' + (Number(v) / 100.0).toFixed(2));
}
async function saveSnap() {
  const r = await fetch('/snapshot');
  const j = await r.json();
  alert(j.ok ? ('已保存核验图: ' + j.path) : ('保存失败: ' + j.error));
}
async function pollStatus() {
  try {
    const r = await fetch('/status');
    const s = await r.json();
    const badge = document.getElementById('statusBadge');
    const aligned = s.aligned;
    badge.className = 'badge' + (aligned ? ' ok' : '');
    badge.textContent = aligned
      ? `已对齐! Δx=${s.dx.toFixed(1)}px Δy=${s.dy.toFixed(1)}px`
      : `偏差 Δx=${s.dx.toFixed(1)}px Δy=${s.dy.toFixed(1)}px (${s.hint})`;
    document.getElementById('metricsLine').textContent =
      `相位偏移: Δx=${s.dx.toFixed(1)} px, Δy=${s.dy.toFixed(1)} px | 边缘重合度(Edge IoU): ${(s.edge_iou*100).toFixed(1)}% | FPS: ${s.fps.toFixed(1)} | 方向提示: ${s.hint}`;
  } catch (e) {}
}
setInterval(pollStatus, 350);
</script>
</body>
</html>
"""


def compute_alignment_metrics(
    ref_gray_f32: np.ndarray,
    ref_edges_dilated: np.ndarray,
    live_bgr: np.ndarray,
    hann: np.ndarray,
) -> tuple[float, float, float, str]:
    """Estimate (dx, dy) shift of live frame relative to ref frame + edge overlap.

    Positive dx means the live image content appears shifted to the RIGHT of the
    reference frame (so pan/move the camera to the right / shift scene left).
    """
    live_gray = cv2.cvtColor(live_bgr, cv2.COLOR_BGR2GRAY)
    live_f32 = live_gray.astype(np.float32)

    # Phase correlation returns shift needed to align src2 to src1; invert sign
    # so (dx, dy) reports where live scene sits relative to reference.
    (shift_x, shift_y), _response = cv2.phaseCorrelate(ref_gray_f32, live_f32, hann)
    dx = float(shift_x)
    dy = float(shift_y)

    live_edges = cv2.Canny(cv2.GaussianBlur(live_gray, (5, 5), 1.0), 50, 140)
    kernel = np.ones((5, 5), np.uint8)
    live_dil = cv2.dilate(live_edges, kernel, iterations=1) > 0
    inter = int(np.logical_and(ref_edges_dilated, live_dil).sum())
    union = int(np.logical_or(ref_edges_dilated, live_dil).sum())
    edge_iou = float(inter) / float(max(union, 1))

    hints = []
    if abs(dx) > 5.0:
        hints.append("画面偏右(镜头向右转/左移架)" if dx > 0 else "画面偏左(镜头向左转/右移架)")
    if abs(dy) > 5.0:
        hints.append("画面偏下(镜头向下压)" if dy > 0 else "画面偏上(镜头向上抬)")
    hint = "已对齐" if not hints else "，".join(hints)
    return dx, dy, edge_iou, hint


def render_overlay(
    ref_bgr: np.ndarray,
    ref_edges: np.ndarray,
    live_bgr: np.ndarray,
    mode: str,
    alpha: float,
    dx: float,
    dy: float,
    edge_iou: float,
) -> np.ndarray:
    """Render the selected alignment visualization with compact HUD."""
    if mode == "live":
        out = live_bgr.copy()
    elif mode == "ghost":
        # Green channel = Reference, Red+Blue (Magenta) = Live.
        # Aligned structures appear clean neutral gray/white!
        ref_g = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        live_g = cv2.cvtColor(live_bgr, cv2.COLOR_BGR2GRAY)
        out = np.zeros_like(live_bgr)
        out[:, :, 1] = ref_g
        out[:, :, 0] = live_g
        out[:, :, 2] = live_g
    elif mode == "edge":
        out = live_bgr.copy()
        thick = cv2.dilate(ref_edges, np.ones((3, 3), np.uint8), iterations=1) > 0
        out[thick] = (40, 255, 60)  # bright neon green reference contour
    else:
        # Default: alpha blend + subtle green reference edges
        a = float(np.clip(alpha, 0.0, 1.0))
        out = cv2.addWeighted(ref_bgr, a, live_bgr, 1.0 - a, 0.0)
        if a > 0.05:
            out[ref_edges > 0] = (40, 255, 60)

    aligned = abs(dx) <= 5.0 and abs(dy) <= 5.0
    color = (80, 235, 110) if aligned else (80, 110, 255)
    cv2.rectangle(out, (8, 8), (440, 62), (15, 20, 28), -1)
    cv2.rectangle(out, (8, 8), (440, 62), color, 2)
    status = "ALIGNED OK!" if aligned else "SHIFTED"
    cv2.putText(
        out,
        f"{status}  dx={dx:+.1f}px  dy={dy:+.1f}px  IoU={edge_iou*100:.0f}%",
        (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"Mode: {mode} | alpha={alpha:.2f} | Green=TrainRef  Magenta=Live",
        (18, 53),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (210, 220, 230),
        1,
        cv2.LINE_AA,
    )
    return out


class AlignmentState:
    def __init__(self, ref_bgr: np.ndarray, snapshot_dir: Path, initial_mode: str, initial_alpha: float):
        self.ref_bgr = ref_bgr
        self.ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        self.ref_gray_f32 = self.ref_gray.astype(np.float32)
        self.ref_edges = cv2.Canny(cv2.GaussianBlur(self.ref_gray, (5, 5), 1.0), 50, 140)
        self.ref_edges_dilated = cv2.dilate(self.ref_edges, np.ones((5, 5), np.uint8), iterations=1) > 0
        h, w = self.ref_gray.shape
        self.hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
        self.snapshot_dir = snapshot_dir

        self.lock = threading.Lock()
        self.mode = initial_mode
        self.alpha = initial_alpha
        self.latest_jpeg: bytes | None = None
        self.latest_overlay: np.ndarray | None = None
        self.latest_live: np.ndarray | None = None
        self.dx = 0.0
        self.dy = 0.0
        self.edge_iou = 0.0
        self.hint = "初始化中"
        self.fps = 0.0
        self.stop_event = threading.Event()

    def update_frame(self, live_bgr: np.ndarray, fps: float) -> np.ndarray:
        if live_bgr.shape[:2] != self.ref_bgr.shape[:2]:
            live_bgr = cv2.resize(live_bgr, (self.ref_bgr.shape[1], self.ref_bgr.shape[0]))
        dx, dy, edge_iou, hint = compute_alignment_metrics(
            self.ref_gray_f32, self.ref_edges_dilated, live_bgr, self.hann
        )
        with self.lock:
            mode = self.mode
            alpha = self.alpha
        overlay = render_overlay(self.ref_bgr, self.ref_edges, live_bgr, mode, alpha, dx, dy, edge_iou)
        ok, buf = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        with self.lock:
            self.dx = dx
            self.dy = dy
            self.edge_iou = edge_iou
            self.hint = hint
            self.fps = fps
            self.latest_live = live_bgr
            self.latest_overlay = overlay
            if ok:
                self.latest_jpeg = buf.tobytes()
        return overlay

    def save_snapshot(self) -> Path:
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        with self.lock:
            ov = None if self.latest_overlay is None else self.latest_overlay.copy()
            lv = None if self.latest_live is None else self.latest_live.copy()
        if ov is None or lv is None:
            raise RuntimeError("No live frame captured yet.")
        out_ov = self.snapshot_dir / f"aligned_overlay_{ts}.jpg"
        out_lv = self.snapshot_dir / f"aligned_live_{ts}.jpg"
        cv2.imwrite(str(out_ov), ov)
        cv2.imwrite(str(out_lv), lv)
        return out_ov


def make_handler(state: AlignmentState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return  # quiet HTTP logs

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/config":
                qs = parse_qs(parsed.query)
                with state.lock:
                    if "mode" in qs and qs["mode"][0] in ("alpha", "ghost", "edge", "live"):
                        state.mode = qs["mode"][0]
                    if "alpha" in qs:
                        try:
                            state.alpha = float(np.clip(float(qs["alpha"][0]), 0.0, 1.0))
                        except ValueError:
                            pass
                self._send_json({"ok": True})
                return

            if parsed.path == "/status":
                with state.lock:
                    payload = {
                        "dx": state.dx,
                        "dy": state.dy,
                        "edge_iou": state.edge_iou,
                        "aligned": abs(state.dx) <= 5.0 and abs(state.dy) <= 5.0,
                        "hint": state.hint,
                        "fps": state.fps,
                        "mode": state.mode,
                        "alpha": state.alpha,
                    }
                self._send_json(payload)
                return

            if parsed.path == "/snapshot":
                try:
                    p = state.save_snapshot()
                    self._send_json({"ok": True, "path": str(p)})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)})
                return

            if parsed.path == "/stream.mjpg":
                self.send_response(HTTPStatus.OK)
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while not state.stop_event.is_set():
                        with state.lock:
                            jpg = state.latest_jpeg
                        if jpg is None:
                            time.sleep(0.03)
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                        time.sleep(0.04)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def _send_json(self, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def open_camera(device: str, width: int, height: int, fps: int, fourcc: str) -> cv2.VideoCapture:
    source: int | str = int(device) if device.isdigit() else device
    cap = cv2.VideoCapture(source, cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY)
    if not cap.isOpened():
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera: {device}")
    if fourcc and len(fourcc) == 4:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time top-camera alignment overlay against training reference frame.")
    p.add_argument("--ref", type=str, default="outputs/ref_frames/ep00_start.jpg",
                   help="Path to original training-set reference image (default: outputs/ref_frames/ep00_start.jpg)")
    p.add_argument("--camera", type=str, default="/dev/cam_top",
                   help="Camera path or index (default: /dev/cam_top)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--fourcc", type=str, default="MJPG")
    p.add_argument("--mode", type=str, default="alpha", choices=["alpha", "ghost", "edge", "live"])
    p.add_argument("--alpha", type=float, default=0.5, help="Initial reference opacity (0.0-1.0)")
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8088)
    p.add_argument("--gui", action="store_true", help="Also open a local OpenCV preview window")
    p.add_argument("--snapshot_dir", type=str, default="outputs/ref_frames")
    p.add_argument("--mock", action="store_true", help="Synthetic shifted feed for offline smoke test")
    p.add_argument("--mock_seconds", type=float, default=0.0, help="Auto-exit after N seconds in mock mode")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ref_path = Path(args.ref).expanduser()
    if not ref_path.is_file():
        print(f"[ERROR] Reference image not found: {ref_path}", file=sys.stderr)
        return 1
    ref_bgr = cv2.imread(str(ref_path))
    if ref_bgr is None:
        print(f"[ERROR] Could not decode reference image: {ref_path}", file=sys.stderr)
        return 1
    if (ref_bgr.shape[1], ref_bgr.shape[0]) != (args.width, args.height):
        ref_bgr = cv2.resize(ref_bgr, (args.width, args.height))

    state = AlignmentState(ref_bgr, Path(args.snapshot_dir), args.mode, args.alpha)

    def _handle_sig(_signum, _frame):
        state.stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    cap = None if args.mock else open_camera(args.camera, args.width, args.height, args.fps, args.fourcc)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    server.daemon_threads = True
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    print(f"[ALIGN] Reference : {ref_path} ({args.width}x{args.height})", flush=True)
    print(f"[ALIGN] Camera    : {'MOCK' if args.mock else args.camera}", flush=True)
    print(f"[ALIGN] Web UI    : http://192.168.50.3:{args.port}  (also http://127.0.0.1:{args.port})", flush=True)
    print("[ALIGN] Press Ctrl+C to stop and release the camera cleanly.", flush=True)

    t0 = time.time()
    last_t = t0
    fps_ema = 0.0
    try:
        while not state.stop_event.is_set():
            if args.mock:
                # Synthetic +12px horizontal shift to exercise metrics
                M = np.float32([[1, 0, 12], [0, 1, -4]])
                frame = cv2.warpAffine(ref_bgr, M, (args.width, args.height), borderMode=cv2.BORDER_REPLICATE)
                time.sleep(0.05)
                if args.mock_seconds > 0 and (time.time() - t0) >= args.mock_seconds:
                    break
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.02)
                    continue

            now = time.time()
            dt = max(now - last_t, 1e-4)
            last_t = now
            fps_ema = (1.0 / dt) if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * (1.0 / dt))
            overlay = state.update_frame(frame, fps_ema)

            if args.gui:
                cv2.imshow("SO-101 Top Camera Alignment (1:alpha 2:ghost 3:edge s:save q:quit)", overlay)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                elif key == ord("1"):
                    with state.lock:
                        state.mode = "alpha"
                elif key == ord("2"):
                    with state.lock:
                        state.mode = "ghost"
                elif key == ord("3"):
                    with state.lock:
                        state.mode = "edge"
                elif key == ord("4"):
                    with state.lock:
                        state.mode = "live"
                elif key == ord("["):
                    with state.lock:
                        state.alpha = max(0.0, state.alpha - 0.1)
                elif key == ord("]"):
                    with state.lock:
                        state.alpha = min(1.0, state.alpha + 0.1)
                elif key == ord("s"):
                    snap = state.save_snapshot()
                    print(f"[ALIGN] Saved snapshot: {snap}", flush=True)
    finally:
        state.stop_event.set()
        server.shutdown()
        server.server_close()
        if cap is not None:
            cap.release()
        if args.gui:
            cv2.destroyAllWindows()
        print("[ALIGN] Stopped cleanly and released camera.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
