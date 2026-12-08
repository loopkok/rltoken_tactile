#!/usr/bin/env python3
"""Lightweight, zero-pickle TCP client/server protocol for remote π0.5 + Stage-1 inference.

Split architecture:
  - Robot host (e.g. 192.168.50.3, CPU only): keeps 30 Hz SO-101 control, 100 Hz dual
    Paxini tactile acquisition, hard safety shield (peak Fz >= 215), leader HIL takeover,
    replay journal, dataset recording, and lightweight Actor/Critic/Classifier MLPs.
  - GPU host (e.g. 180.163.75.205, RTX 3090): runs frozen π0.5 (flow-matching diffusion +
    VLM prefix extraction) and optional frozen Stage-1 RLTokenEncoder (paper_v1 or
    vt_paper_v1), bound to 127.0.0.1:18090 and accessed over an encrypted SSH tunnel:

        ssh -N -L 18090:127.0.0.1:18090 -p 6024 -o ServerAliveInterval=15 loopkok@180.163.75.205

Wire format (``RLTP`` v1 — JSON header + raw typed binary blobs, no pickle):
    magic      : 4 bytes   b"RLTP"
    header_len : uint32 BE length of UTF-8 JSON header
    header     : JSON dict containing ``"blobs": [{"name": str, "len": int}, ...]``
    blobs      : concatenated raw bytes matching ``header["blobs"]`` order

Images are resized locally with centered black padding matching
``lerobot.policies.common.vla_utils.resize_with_pad_torch`` (640x480 -> 224x224) and
JPEG-encoded (default quality=95, ~29 KB total for 2 cameras) before transmission.
Raw 640x480 frames remain untouched on the robot host for high-res rollout recording.
"""
from __future__ import annotations

import json
import logging
import math
import socket
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - optional fallback for pure-protocol envs
    cv2 = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

PROTOCOL_MAGIC = b"RLTP"
PROTOCOL_VERSION = 1
MAX_HEADER_BYTES = 1 * 1024 * 1024      # 1 MiB
MAX_TOTAL_BLOB_BYTES = 64 * 1024 * 1024  # 64 MiB


class RemotePI05Error(RuntimeError):
    """Base error for remote π0.5 transport / server failures."""


class RemotePI05TimeoutError(RemotePI05Error):
    """Raised when the remote π0.5 server does not reply within ``timeout_s``."""


class RemotePI05ProtocolError(RemotePI05Error):
    """Raised on malformed or corrupted ``RLTP`` frames."""


def parse_remote_url(url: str) -> tuple[str, int]:
    """Parse ``tcp://host:port`` or ``host:port`` into ``(host, port)``."""
    raw = str(url).strip()
    if not raw:
        raise ValueError("Remote π0.5 URL cannot be empty.")
    if "://" in raw:
        scheme, rest = raw.split("://", 1)
        if scheme.lower() != "tcp":
            raise ValueError(f"Unsupported remote π0.5 URL scheme {scheme!r}; expected 'tcp://host:port'.")
    else:
        rest = raw
    rest = rest.rstrip("/")
    if rest.startswith("["):
        # IPv6 literal: [::1]:18090
        end = rest.find("]")
        if end < 0 or end + 1 >= len(rest) or rest[end + 1] != ":":
            raise ValueError(f"Invalid IPv6 remote URL: {url!r}")
        host = rest[1:end]
        port_str = rest[end + 2 :]
    else:
        if ":" not in rest:
            raise ValueError(f"Remote URL must include port (expected host:port): {url!r}")
        host, port_str = rest.rsplit(":", 1)
    host = host.strip()
    if not host:
        raise ValueError(f"Remote URL missing host: {url!r}")
    try:
        port = int(port_str)
    except ValueError as exc:
        raise ValueError(f"Invalid port in remote URL {url!r}") from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"Port out of range [1, 65535] in remote URL {url!r}")
    return host, port


# ─────────────────────────────────────────────────────────────────────────────
# Frame wire encoding / decoding (JSON header + raw blobs, zero pickle)
# ─────────────────────────────────────────────────────────────────────────────

def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    if nbytes == 0:
        return b""
    buf = bytearray(nbytes)
    view = memoryview(buf)
    received = 0
    while received < nbytes:
        try:
            chunk = sock.recv_into(view[received:])
        except socket.timeout as exc:
            raise RemotePI05TimeoutError(
                f"Timed out receiving {nbytes} byte(s) from remote endpoint (got {received})."
            ) from exc
        if chunk == 0:
            raise EOFError(f"Peer closed socket after {received}/{nbytes} byte(s).")
        received += chunk
    return bytes(buf)


def send_frame(sock: socket.socket, header: dict[str, Any], blobs: dict[str, bytes] | None = None) -> int:
    """Serialize and transmit one ``RLTP`` frame. Returns total bytes written."""
    blob_list: list[tuple[str, bytes]] = []
    blob_meta: list[dict[str, Any]] = []
    total_blob_bytes = 0
    if blobs:
        for name, data in blobs.items():
            raw = bytes(data) if not isinstance(data, (bytes, memoryview)) else data
            length = len(raw)
            total_blob_bytes += length
            if total_blob_bytes > MAX_TOTAL_BLOB_BYTES:
                raise RemotePI05ProtocolError(
                    f"Frame payload too large ({total_blob_bytes} > {MAX_TOTAL_BLOB_BYTES} bytes)."
                )
            blob_meta.append({"name": str(name), "len": int(length)})
            blob_list.append((str(name), raw))

    wire_header = dict(header)
    wire_header["v"] = PROTOCOL_VERSION
    wire_header["blobs"] = blob_meta
    header_bytes = json.dumps(wire_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise RemotePI05ProtocolError(
            f"Frame header too large ({len(header_bytes)} > {MAX_HEADER_BYTES} bytes)."
        )

    prefix = PROTOCOL_MAGIC + struct.pack(">I", len(header_bytes)) + header_bytes
    total_sent = len(prefix) + total_blob_bytes
    try:
        sock.sendall(prefix)
        for _, raw in blob_list:
            if raw:
                sock.sendall(raw)
    except socket.timeout as exc:
        raise RemotePI05TimeoutError(f"Timed out sending {total_sent} byte(s) to remote endpoint.") from exc
    return total_sent


def recv_frame(sock: socket.socket) -> tuple[dict[str, Any], dict[str, bytes], int]:
    """Receive and parse one ``RLTP`` frame. Returns ``(header, blobs, total_bytes)``."""
    preamble = _recv_exact(sock, 8)
    magic = preamble[:4]
    if magic != PROTOCOL_MAGIC:
        raise RemotePI05ProtocolError(f"Invalid RLTP frame magic: {magic!r}")
    (header_len,) = struct.unpack(">I", preamble[4:8])
    if header_len == 0 or header_len > MAX_HEADER_BYTES:
        raise RemotePI05ProtocolError(f"Invalid RLTP header length: {header_len}")

    header_bytes = _recv_exact(sock, header_len)
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RemotePI05ProtocolError(f"Corrupt RLTP JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise RemotePI05ProtocolError("RLTP header must be a JSON object.")

    blob_meta = header.get("blobs", [])
    if not isinstance(blob_meta, list):
        raise RemotePI05ProtocolError("RLTP header 'blobs' must be a list.")

    blobs: dict[str, bytes] = {}
    total_blob_bytes = 0
    for entry in blob_meta:
        if not isinstance(entry, dict) or "name" not in entry or "len" not in entry:
            raise RemotePI05ProtocolError(f"Malformed RLTP blob descriptor: {entry!r}")
        name = str(entry["name"])
        length = int(entry["len"])
        if length < 0:
            raise RemotePI05ProtocolError(f"Negative blob length for {name!r}: {length}")
        total_blob_bytes += length
        if total_blob_bytes > MAX_TOTAL_BLOB_BYTES:
            raise RemotePI05ProtocolError(
                f"Incoming RLTP frame too large ({total_blob_bytes} > {MAX_TOTAL_BLOB_BYTES} bytes)."
            )
        blobs[name] = _recv_exact(sock, length)

    return header, blobs, 8 + header_len + total_blob_bytes


def configure_tcp_socket(sock: socket.socket, timeout_s: float | None = None) -> None:
    """Apply low-latency TCP options (``TCP_NODELAY`` + keepalive)."""
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    except OSError:
        pass
    if timeout_s is not None:
        sock.settimeout(float(timeout_s))


# ─────────────────────────────────────────────────────────────────────────────
# Image preprocessing & codecs (aligned with openpi/lerobot resize_with_pad_torch)
# ─────────────────────────────────────────────────────────────────────────────

def to_rgb_uint8_hwc(image: Any) -> np.ndarray:
    """Normalize an observation image (HWC/CHW, uint8 or float [0,1]) to RGB uint8 HWC."""
    if hasattr(image, "detach"):
        arr = image.detach().cpu().numpy()
    else:
        arr = np.asarray(image)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D image (H,W,C) or (C,H,W), got shape {arr.shape}")
    if arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    if arr.shape[2] != 3:
        raise ValueError(f"Expected 3-channel RGB image, got shape {arr.shape}")
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if float(arr.max(initial=0.0)) <= 1.0 + 1e-4 else 1.0
        return np.ascontiguousarray(np.clip(np.rint(arr * scale), 0, 255).astype(np.uint8))
    return np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))


def resize_with_pad_np(img_hwc_u8: np.ndarray, height: int, width: int) -> np.ndarray:
    """Centered aspect-ratio-preserving resize with black zero padding.

    Matches ``lerobot.policies.common.vla_utils.resize_with_pad_torch`` rounding and
    centered pad layout ``(pad_w0, pad_w1, pad_h0, pad_h1)``.
    """
    arr = to_rgb_uint8_hwc(img_hwc_u8)
    cur_h, cur_w, _ = arr.shape
    if cur_h == height and cur_w == width:
        return arr

    ratio = max(cur_w / float(width), cur_h / float(height))
    resized_h = max(1, int(cur_h / ratio))
    resized_w = max(1, int(cur_w / ratio))

    if cv2 is not None:
        resized = cv2.resize(arr, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    else:  # pragma: no cover - fallback when opencv is absent
        ys = np.clip(np.floor(np.linspace(0, cur_h - 1, resized_h)).astype(np.int64), 0, cur_h - 1)
        xs = np.clip(np.floor(np.linspace(0, cur_w - 1, resized_w)).astype(np.int64), 0, cur_w - 1)
        resized = arr[np.ix_(ys, xs)]

    pad_h0, _ = divmod(height - resized_h, 2)
    pad_w0, _ = divmod(width - resized_w, 2)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[pad_h0 : pad_h0 + resized_h, pad_w0 : pad_w0 + resized_w, :] = resized
    return canvas


def encode_rgb_image(
    image: Any,
    *,
    target_hw: tuple[int, int] | None = (224, 224),
    jpeg_quality: int = 95,
) -> tuple[bytes, str, list[int]]:
    """Encode an RGB image as JPEG (``jpeg_quality`` in 1..100) or raw uint8 (``0``)."""
    arr = to_rgb_uint8_hwc(image)
    if target_hw is not None:
        arr = resize_with_pad_np(arr, int(target_hw[0]), int(target_hw[1]))
    shape = [int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])]
    if jpeg_quality > 0:
        if cv2 is None:
            raise RuntimeError("OpenCV (cv2) is required for JPEG encoding; pass jpeg_quality=0 for raw RGB.")
        q = max(1, min(100, int(jpeg_quality)))
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            raise RemotePI05Error("cv2.imencode('.jpg', ...) failed.")
        return buf.tobytes(), "jpeg", shape
    return arr.tobytes(), "raw", shape


def decode_rgb_image(data: bytes, codec: str, shape: list[int] | None = None) -> np.ndarray:
    """Decode JPEG or raw bytes back into contiguous RGB uint8 ``(H, W, 3)``."""
    if codec == "jpeg":
        if cv2 is None:
            raise RuntimeError("OpenCV (cv2) is required to decode JPEG frames.")
        arr_1d = np.frombuffer(data, dtype=np.uint8)
        bgr = cv2.imdecode(arr_1d, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RemotePI05ProtocolError("cv2.imdecode failed on incoming JPEG payload.")
        return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if codec == "raw":
        if not shape or len(shape) != 3:
            raise RemotePI05ProtocolError(f"Raw image decoding requires 3D shape, got {shape!r}")
        expected = int(shape[0]) * int(shape[1]) * int(shape[2])
        if len(data) != expected:
            raise RemotePI05ProtocolError(f"Raw image byte mismatch: got {len(data)}, expected {expected}")
        return np.frombuffer(data, dtype=np.uint8).reshape(tuple(int(x) for x in shape)).copy()
    raise RemotePI05ProtocolError(f"Unsupported image codec: {codec!r}")


# ─────────────────────────────────────────────────────────────────────────────
# Client (robot host: thread-safe, persistent TCP, auto-reconnect, stats)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RemoteLatencySummary:
    count: int
    last_rtt_ms: float
    last_server_ms: float
    last_encode_ms: float
    p50_rtt_ms: float
    p95_rtt_ms: float
    mean_tx_kb: float
    mean_rx_kb: float


class RemotePI05Client:
    """Thread-safe persistent TCP client for remote π0.5 + Stage-1 encoder server."""

    def __init__(
        self,
        url: str,
        *,
        timeout_s: float = 5.0,
        jpeg_quality: int = 95,
        return_z_rl_fp16: bool = True,
        resize_on_client: bool = True,
        log_every_n: int = 25,
    ) -> None:
        if timeout_s <= 0 or not math.isfinite(timeout_s):
            raise ValueError(f"timeout_s must be finite and positive, got {timeout_s}")
        if not 0 <= int(jpeg_quality) <= 100:
            raise ValueError(f"jpeg_quality must be in [0, 100], got {jpeg_quality}")
        self.url = str(url).strip()
        self.host, self.port = parse_remote_url(self.url)
        self.timeout_s = float(timeout_s)
        self.jpeg_quality = int(jpeg_quality)
        self.return_z_rl_fp16 = bool(return_z_rl_fp16)
        self.resize_on_client = bool(resize_on_client)
        self.log_every_n = int(log_every_n)

        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._hello_meta: dict[str, Any] | None = None
        self._target_hw: tuple[int, int] | None = (224, 224)

        self._rtt_hist: deque[float] = deque(maxlen=200)
        self._srv_hist: deque[float] = deque(maxlen=200)
        self._enc_hist: deque[float] = deque(maxlen=200)
        self._tx_hist: deque[int] = deque(maxlen=200)
        self._rx_hist: deque[int] = deque(maxlen=200)
        self._call_count = 0

    def _close_locked(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def close(self) -> None:
        """Close the underlying TCP socket."""
        with self._lock:
            self._close_locked()

    def __enter__(self) -> "RemotePI05Client":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _connect_locked(self) -> socket.socket:
        if self._sock is not None:
            return self._sock
        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        except socket.timeout as exc:
            raise RemotePI05TimeoutError(
                f"Timed out connecting to remote π0.5 server {self.host}:{self.port} "
                f"(timeout={self.timeout_s:.1f}s). Verify SSH tunnel is running."
            ) from exc
        except OSError as exc:
            raise RemotePI05Error(
                f"Cannot connect to remote π0.5 server {self.host}:{self.port}: {exc}. "
                "Verify rlt_remote_server.py and the SSH port-forward tunnel are running."
            ) from exc
        configure_tcp_socket(sock, timeout_s=self.timeout_s)
        self._sock = sock
        return sock

    def _rpc_locked(
        self,
        header: dict[str, Any],
        blobs: dict[str, bytes] | None = None,
        *,
        retry_on_disconnect: bool = True,
    ) -> tuple[dict[str, Any], dict[str, bytes], int, int]:
        attempts = 2 if retry_on_disconnect else 1
        last_exc: Exception | None = None
        for attempt in range(attempts):
            sock = self._connect_locked()
            try:
                tx_bytes = send_frame(sock, header, blobs)
                resp_header, resp_blobs, rx_bytes = recv_frame(sock)
                if not resp_header.get("ok", False):
                    err = resp_header.get("error", "unknown server error")
                    raise RemotePI05Error(f"Remote π0.5 server error: {err}")
                return resp_header, resp_blobs, tx_bytes, rx_bytes
            except RemotePI05TimeoutError:
                self._close_locked()
                raise
            except (EOFError, BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError) as exc:
                self._close_locked()
                last_exc = exc
                if attempt + 1 < attempts:
                    logger.warning(
                        "Remote π0.5 socket dropped (%s); reconnecting to %s:%d...",
                        exc, self.host, self.port,
                    )
                    continue
                raise RemotePI05Error(
                    f"Remote π0.5 connection to {self.host}:{self.port} failed after reconnect: {exc}"
                ) from exc
        raise RemotePI05Error(f"Remote π0.5 RPC failed: {last_exc}")

    def ping(self) -> float:
        """Return round-trip ping latency in milliseconds."""
        with self._lock:
            t0 = time.perf_counter()
            self._rpc_locked({"op": "ping"})
            return (time.perf_counter() - t0) * 1000.0

    def hello(self) -> dict[str, Any]:
        """Fetch server metadata, provenance, image resolution, and normalization stats."""
        with self._lock:
            resp_header, _, _, _ = self._rpc_locked({"op": "hello"})
            meta = dict(resp_header)
            meta.pop("blobs", None)
            meta.pop("ok", None)
            meta.pop("v", None)
            self._hello_meta = meta
            res = meta.get("image_resolution")
            if isinstance(res, (list, tuple)) and len(res) == 2:
                self._target_hw = (int(res[0]), int(res[1]))
            return meta

    def infer_numpy(
        self,
        *,
        images_by_feature: dict[str, Any],
        state: np.ndarray,
        task: str,
        tactile: np.ndarray | None = None,
        prev_chunk_left_over: np.ndarray | None = None,
        inference_delay: int = 0,
        rtc_execution_horizon: int = 0,
        raw_actions_for_embedding: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Run remote π0.5 (+ Stage-1 encoder) inference using NumPy arrays.

        Returns ``(raw_actions_full [1, T, D] float32, z_rl [1, z_dim] float32, info)``.
        """
        t_enc0 = time.perf_counter()
        target_hw = self._target_hw if self.resize_on_client else None
        blobs: dict[str, bytes] = {}
        image_keys: list[str] = []
        image_shapes: dict[str, list[int]] = {}
        codec_used = "jpeg" if self.jpeg_quality > 0 else "raw"

        for feat_key, frame in images_by_feature.items():
            encoded, codec, shape = encode_rgb_image(
                frame, target_hw=target_hw, jpeg_quality=self.jpeg_quality
            )
            codec_used = codec
            image_keys.append(str(feat_key))
            image_shapes[str(feat_key)] = shape
            blobs[f"img:{feat_key}"] = encoded

        state_arr = np.ascontiguousarray(np.asarray(state, dtype=np.float32).reshape(-1))
        blobs["state"] = state_arr.tobytes()

        header: dict[str, Any] = {
            "op": "infer",
            "task": str(task),
            "image_codec": codec_used,
            "image_keys": image_keys,
            "image_shapes": image_shapes,
            "state_dim": int(state_arr.shape[0]),
            "has_tactile": tactile is not None,
            "has_prev_chunk_left_over": prev_chunk_left_over is not None,
            "inference_delay": int(inference_delay),
            "rtc_execution_horizon": int(rtc_execution_horizon),
            "has_raw_actions_for_embedding": raw_actions_for_embedding is not None,
            "return_z_rl_fp16": self.return_z_rl_fp16,
        }

        if tactile is not None:
            tac_arr = np.ascontiguousarray(np.asarray(tactile, dtype=np.float32).reshape(-1))
            header["tactile_dim"] = int(tac_arr.shape[0])
            blobs["tactile"] = tac_arr.tobytes()

        cached_raw_arr: np.ndarray | None = None
        if raw_actions_for_embedding is not None:
            cached_raw_arr = np.ascontiguousarray(np.asarray(raw_actions_for_embedding, dtype=np.float32))
            if cached_raw_arr.ndim == 2:
                cached_raw_arr = cached_raw_arr[None, :, :]
            header["raw_actions_shape"] = [int(x) for x in cached_raw_arr.shape]
            blobs["raw_actions_for_embedding"] = cached_raw_arr.tobytes()

        if prev_chunk_left_over is not None:
            prev_arr = np.ascontiguousarray(np.asarray(prev_chunk_left_over, dtype=np.float32))
            header["prev_chunk_shape"] = [int(x) for x in prev_arr.shape]
            blobs["prev_chunk_left_over"] = prev_arr.tobytes()

        encode_ms = (time.perf_counter() - t_enc0) * 1000.0

        with self._lock:
            t_rpc0 = time.perf_counter()
            resp_header, resp_blobs, tx_bytes, rx_bytes = self._rpc_locked(header, blobs)
            rtt_ms = (time.perf_counter() - t_rpc0) * 1000.0

            srv_ms = float(resp_header.get("server_infer_ms", 0.0))
            self._rtt_hist.append(rtt_ms)
            self._srv_hist.append(srv_ms)
            self._enc_hist.append(encode_ms)
            self._tx_hist.append(tx_bytes)
            self._rx_hist.append(rx_bytes)
            self._call_count += 1
            call_idx = self._call_count

        if cached_raw_arr is not None and "raw_actions" not in resp_blobs:
            raw_actions = cached_raw_arr
        else:
            raw_shape = tuple(int(x) for x in resp_header["raw_actions_shape"])
            raw_actions = np.frombuffer(resp_blobs["raw_actions"], dtype=np.float32).reshape(raw_shape).copy()

        z_shape = tuple(int(x) for x in resp_header["z_rl_shape"])
        z_dtype = np.float16 if resp_header.get("z_rl_dtype") == "float16" else np.float32
        z_rl = np.frombuffer(resp_blobs["z_rl"], dtype=z_dtype).reshape(z_shape).astype(np.float32, copy=True)

        info = {
            "encode_ms": encode_ms,
            "rtt_ms": rtt_ms,
            "server_infer_ms": srv_ms,
            "net_ms": max(0.0, rtt_ms - srv_ms),
            "tx_bytes": tx_bytes,
            "rx_bytes": rx_bytes,
            "diffusion_skipped": bool(resp_header.get("diffusion_skipped", False)),
        }
        if self.log_every_n > 0 and (call_idx == 1 or call_idx % self.log_every_n == 0):
            logger.info(
                "[REMOTE-PI05 #%d] rtt=%.1fms (gpu=%.1fms net=%.1fms enc=%.1fms) tx=%.1fKB rx=%.1fKB skip_diff=%s",
                call_idx, rtt_ms, srv_ms, info["net_ms"], encode_ms,
                tx_bytes / 1024.0, rx_bytes / 1024.0, info["diffusion_skipped"],
            )
        return raw_actions, z_rl, info

    def infer(
        self,
        obs: dict[str, Any],
        state_tensor: Any,
        *,
        camera_feature_map: dict[str, str],
        task: str,
        device: Any = "cpu",
        tactile_tensor: Any | None = None,
        prev_chunk_left_over: Any | None = None,
        inference_delay: int = 0,
        rtc_execution_horizon: int = 0,
        raw_actions_for_embedding: Any | None = None,
    ):
        """Drop-in replacement for local ``run_pi05_inference`` returning PyTorch tensors."""
        import torch

        images_by_feature = {
            feat_key: obs[cam_name]
            for cam_name, feat_key in camera_feature_map.items()
            if cam_name in obs
        }
        if not images_by_feature:
            raise KeyError(
                f"Observation missing all mapped cameras {sorted(camera_feature_map)}; got {sorted(obs)}."
            )
        state_np = state_tensor.detach().cpu().numpy() if hasattr(state_tensor, "detach") else np.asarray(state_tensor)
        tac_np = (
            tactile_tensor.detach().cpu().numpy()
            if (tactile_tensor is not None and hasattr(tactile_tensor, "detach"))
            else (np.asarray(tactile_tensor) if tactile_tensor is not None else None)
        )
        prev_np = (
            prev_chunk_left_over.detach().cpu().numpy()
            if (prev_chunk_left_over is not None and hasattr(prev_chunk_left_over, "detach"))
            else (np.asarray(prev_chunk_left_over) if prev_chunk_left_over is not None else None)
        )
        raw_emb_np = (
            raw_actions_for_embedding.detach().cpu().numpy()
            if (raw_actions_for_embedding is not None and hasattr(raw_actions_for_embedding, "detach"))
            else (np.asarray(raw_actions_for_embedding) if raw_actions_for_embedding is not None else None)
        )
        raw_np, z_np, _ = self.infer_numpy(
            images_by_feature=images_by_feature,
            state=state_np,
            task=task,
            tactile=tac_np,
            prev_chunk_left_over=prev_np,
            inference_delay=inference_delay,
            rtc_execution_horizon=rtc_execution_horizon,
            raw_actions_for_embedding=raw_emb_np,
        )
        return (
            torch.from_numpy(raw_np).to(device=device, dtype=torch.float32),
            torch.from_numpy(z_np).to(device=device, dtype=torch.float32),
        )

    def latency_summary(self) -> RemoteLatencySummary | None:
        with self._lock:
            if not self._rtt_hist:
                return None
            rtts = np.asarray(self._rtt_hist, dtype=np.float64)
            return RemoteLatencySummary(
                count=self._call_count,
                last_rtt_ms=float(self._rtt_hist[-1]),
                last_server_ms=float(self._srv_hist[-1]),
                last_encode_ms=float(self._enc_hist[-1]),
                p50_rtt_ms=float(np.percentile(rtts, 50)),
                p95_rtt_ms=float(np.percentile(rtts, 95)),
                mean_tx_kb=float(np.mean(self._tx_hist) / 1024.0),
                mean_rx_kb=float(np.mean(self._rx_hist) / 1024.0),
            )


# ─────────────────────────────────────────────────────────────────────────────
# Reusable TCP Server (GPU host or unit-test mock backend)
# ─────────────────────────────────────────────────────────────────────────────

InferHandler = Callable[[dict[str, Any]], tuple[np.ndarray, np.ndarray, bool]]


class RemotePI05Server:
    """Multi-connection ``RLTP`` TCP server serializing backend inference calls."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        hello_metadata: dict[str, Any],
        infer_handler: InferHandler,
        client_timeout_s: float = 300.0,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self._hello_metadata = dict(hello_metadata)
        self._infer_handler = infer_handler
        self._client_timeout_s = float(client_timeout_s)

        self._gpu_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._listen_sock: socket.socket | None = None
        self._threads: list[threading.Thread] = []
        self._req_count = 0
        self.bound_port: int = self.port

    def start_listening(self) -> int:
        if self._listen_sock is not None:
            return self.bound_port
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.listen(8)
        sock.settimeout(0.5)
        self._listen_sock = sock
        self.bound_port = int(sock.getsockname()[1])
        logger.info("RemotePI05Server listening on tcp://%s:%d", self.host, self.bound_port)
        return self.bound_port

    def serve_forever(self) -> None:
        self.start_listening()
        assert self._listen_sock is not None
        while not self._stop_event.is_set():
            try:
                conn, addr = self._listen_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                if self._stop_event.is_set():
                    break
                raise
            configure_tcp_socket(conn, timeout_s=self._client_timeout_s)
            t = threading.Thread(
                target=self._serve_client,
                args=(conn, addr),
                name=f"rltp-client-{addr[0]}:{addr[1]}",
                daemon=True,
            )
            t.start()
            self._threads = [th for th in self._threads if th.is_alive()]
            self._threads.append(t)

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._listen_sock is not None:
            try:
                self._listen_sock.close()
            except OSError:
                pass
            self._listen_sock = None
        for t in list(self._threads):
            t.join(timeout=2.0)

    def _serve_client(self, conn: socket.socket, addr: tuple[str, int]) -> None:
        logger.info("Client connected: %s:%d", addr[0], addr[1])
        try:
            while not self._stop_event.is_set():
                try:
                    header, blobs, _ = recv_frame(conn)
                except RemotePI05TimeoutError:
                    continue
                except (EOFError, ConnectionResetError, BrokenPipeError):
                    break

                op = header.get("op")
                try:
                    if op == "ping":
                        send_frame(conn, {"ok": True, "ts": time.time()})
                    elif op == "hello":
                        resp = {"ok": True, "protocol_version": PROTOCOL_VERSION}
                        resp.update(self._hello_metadata)
                        send_frame(conn, resp)
                    elif op == "infer":
                        self._handle_infer(conn, header, blobs)
                    else:
                        send_frame(conn, {"ok": False, "error": f"Unknown op: {op!r}"})
                except Exception as exc:
                    logger.exception("Error handling op=%r from %s:%d: %s", op, addr[0], addr[1], exc)
                    try:
                        send_frame(conn, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                    except OSError:
                        break
        finally:
            try:
                conn.close()
            except OSError:
                pass
            logger.info("Client disconnected: %s:%d", addr[0], addr[1])

    def _handle_infer(self, conn: socket.socket, header: dict[str, Any], blobs: dict[str, bytes]) -> None:
        codec = str(header.get("image_codec", "jpeg"))
        image_keys = list(header.get("image_keys", []))
        image_shapes = header.get("image_shapes", {})
        images: dict[str, np.ndarray] = {}
        for key in image_keys:
            bkey = f"img:{key}"
            if bkey not in blobs:
                raise RemotePI05ProtocolError(f"Missing image blob {bkey!r}")
            images[key] = decode_rgb_image(blobs[bkey], codec, image_shapes.get(key))

        if "state" not in blobs:
            raise RemotePI05ProtocolError("Missing 'state' blob")
        state = np.frombuffer(blobs["state"], dtype=np.float32).copy()

        tactile = None
        if header.get("has_tactile", False):
            if "tactile" not in blobs:
                raise RemotePI05ProtocolError("Header set has_tactile=True but blob 'tactile' is missing")
            tactile = np.frombuffer(blobs["tactile"], dtype=np.float32).copy()

        raw_for_emb = None
        if header.get("has_raw_actions_for_embedding", False):
            shape = tuple(int(x) for x in header["raw_actions_shape"])
            raw_for_emb = np.frombuffer(blobs["raw_actions_for_embedding"], dtype=np.float32).reshape(shape).copy()

        prev_left = None
        if header.get("has_prev_chunk_left_over", False):
            shape = tuple(int(x) for x in header["prev_chunk_shape"])
            prev_left = np.frombuffer(blobs["prev_chunk_left_over"], dtype=np.float32).reshape(shape).copy()

        req = {
            "task": str(header.get("task", "")),
            "images": images,
            "state": state,
            "tactile": tactile,
            "raw_actions_for_embedding": raw_for_emb,
            "prev_chunk_left_over": prev_left,
            "inference_delay": int(header.get("inference_delay", 0)),
            "rtc_execution_horizon": int(header.get("rtc_execution_horizon", 0)),
        }

        with self._gpu_lock:
            t0 = time.perf_counter()
            raw_actions, z_rl, diffusion_skipped = self._infer_handler(req)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            self._req_count += 1
            req_id = self._req_count

        raw_actions = np.ascontiguousarray(np.asarray(raw_actions, dtype=np.float32))
        if raw_actions.ndim == 2:
            raw_actions = raw_actions[None, :, :]
        use_fp16 = bool(header.get("return_z_rl_fp16", True))
        z_arr = np.ascontiguousarray(np.asarray(z_rl, dtype=np.float16 if use_fp16 else np.float32))
        if z_arr.ndim == 1:
            z_arr = z_arr[None, :]

        resp_blobs: dict[str, bytes] = {"z_rl": z_arr.tobytes()}
        if raw_for_emb is None:
            resp_blobs["raw_actions"] = raw_actions.tobytes()

        resp_header = {
            "ok": True,
            "req_id": req_id,
            "raw_actions_shape": [int(x) for x in raw_actions.shape],
            "z_rl_shape": [int(x) for x in z_arr.shape],
            "z_rl_dtype": "float16" if use_fp16 else "float32",
            "server_infer_ms": round(infer_ms, 3),
            "diffusion_skipped": bool(diffusion_skipped),
        }
        send_frame(conn, resp_header, resp_blobs)
