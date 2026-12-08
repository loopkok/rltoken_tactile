"""Paxini MC-M2020-Elite (3x3, 3D force) dual-finger tactile driver for SO-101.

Canonical hardware & physics-feature module shared by ``SO101Follower``,
``lerobot-record``, Stage 1/2 RL-Token scripts, and deployment scripts.

Raw layout per frame:
  - ``tactile``         : ``(54,)`` float32 — flattened ``(2, 3, 3, 3)``
    ordered ``[finger (0=left, 1=right), row (0..2), col (0..2), axis (0=Fx, 1=Fy, 2=Fz)]``
  - ``tactile_physics`` : ``(16,)`` float32 —
    ``[res_L(3), res_R(3), res_sum(3), res_diff(3), cop_L(2), cop_R(2)]``
"""
from __future__ import annotations

import json
import logging
import math
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import serial  # type: ignore
    import serial.tools.list_ports  # type: ignore

    _HAS_PYSERIAL = hasattr(serial, "Serial")
except Exception:
    serial = None  # type: ignore
    _HAS_PYSERIAL = False

logger = logging.getLogger(__name__)

PAXINI_USB_VID = 0x1A86
PAXINI_USB_PID = 0x55D3
TACTILE_NUM_FINGERS = 2
TACTILE_GRID_H = 3
TACTILE_GRID_W = 3
TACTILE_AXES = 3
TACTILE_GRID_SHAPE = (TACTILE_NUM_FINGERS, TACTILE_GRID_H, TACTILE_GRID_W, TACTILE_AXES)
TACTILE_GRID_DIM = TACTILE_NUM_FINGERS * TACTILE_GRID_H * TACTILE_GRID_W * TACTILE_AXES  # 54
TACTILE_PHYSICS_DIM = 16  # res_L(3), res_R(3), sum(3), diff(3), cop_L(2), cop_R(2)

_TAXEL_DTYPE = np.dtype([("fx", "i1"), ("fy", "i1"), ("fz", "u1")])

_XS, _YS = np.meshgrid(
    np.linspace(-1.0, 1.0, TACTILE_GRID_W, dtype=np.float32),
    np.linspace(-1.0, 1.0, TACTILE_GRID_H, dtype=np.float32),
)


def strip_jsonc(text: str) -> str:
    """Strip ``//`` and ``/* ... */`` comments from JSONC text while preserving strings."""
    out: list[str] = []
    i, n = 0, len(text)
    in_str = False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def tactile_grid_feature_names() -> list[str]:
    names: list[str] = []
    for side in ("left", "right"):
        for r in range(TACTILE_GRID_H):
            for c in range(TACTILE_GRID_W):
                for ax in ("fx", "fy", "fz"):
                    names.append(f"tactile.{side}.r{r}_c{c}.{ax}")
    return names


def tactile_physics_feature_names() -> list[str]:
    return [
        "tactile.left.res_fx", "tactile.left.res_fy", "tactile.left.res_fz",
        "tactile.right.res_fx", "tactile.right.res_fy", "tactile.right.res_fz",
        "tactile.sum.fx", "tactile.sum.fy", "tactile.sum.fz",
        "tactile.diff.fx", "tactile.diff.fy", "tactile.diff.fz",
        "tactile.left.cop_x", "tactile.left.cop_y",
        "tactile.right.cop_x", "tactile.right.cop_y",
    ]


def compute_tactile_physics_np(
    tactile_grid: np.ndarray,
    *,
    contact_fz_thresh: float = 2.0,
) -> np.ndarray:
    """Compute 16D physics summary from raw ``(..., 54)`` or ``(..., 2, 3, 3, 3)`` arrays."""
    arr = np.asarray(tactile_grid, dtype=np.float32)
    single = arr.ndim == 1 or (arr.ndim == 4 and arr.shape == TACTILE_GRID_SHAPE)
    if arr.shape[-1] == TACTILE_GRID_DIM:
        grid = arr.reshape(-1, *TACTILE_GRID_SHAPE)
    elif arr.shape[-4:] == TACTILE_GRID_SHAPE:
        grid = arr.reshape(-1, *TACTILE_GRID_SHAPE)
    else:
        raise ValueError(f"Expected tactile shape (..., 54) or (..., 2, 3, 3, 3), got {arr.shape}")

    res = grid.sum(axis=(2, 3), dtype=np.float32)  # (N, 2, 3)
    res_l = res[:, 0, :]
    res_r = res[:, 1, :]
    res_sum = res_l + res_r
    res_diff = res_l - res_r

    fz_pos = np.maximum(grid[..., 2], 0.0)  # (N, 2, 3, 3)
    fz_sum = fz_pos.sum(axis=(2, 3))        # (N, 2)
    safe_sum = np.where(fz_sum > contact_fz_thresh, fz_sum, 1.0)
    active = (fz_sum > contact_fz_thresh).astype(np.float32)
    cop_x = ((fz_pos * _XS[None, None, :, :]).sum(axis=(2, 3)) / safe_sum) * active
    cop_y = ((fz_pos * _YS[None, None, :, :]).sum(axis=(2, 3)) / safe_sum) * active
    cop_l = np.stack([cop_x[:, 0], cop_y[:, 0]], axis=-1)
    cop_r = np.stack([cop_x[:, 1], cop_y[:, 1]], axis=-1)

    out = np.concatenate([res_l, res_r, res_sum, res_diff, cop_l, cop_r], axis=-1).astype(np.float32)
    return out[0] if single else out.reshape(*arr.shape[: (-1 if arr.shape[-1] == TACTILE_GRID_DIM else -4)], TACTILE_PHYSICS_DIM)


def normalize_tactile_grid_np(
    tactile_flat_or_grid: np.ndarray,
    *,
    taxel_fxy_scale: float = 20.0,
    taxel_fz_scale: float = 160.0,
    clip_value: float = 3.0,
) -> np.ndarray:
    """Scale raw dual-finger 3D taxels to roughly ``[-1, 1]`` with outlier clipping."""
    arr = np.asarray(tactile_flat_or_grid, dtype=np.float32)
    is_flat = arr.shape[-1] == TACTILE_GRID_DIM
    grid = arr.reshape(*arr.shape[:-1], *TACTILE_GRID_SHAPE) if is_flat else arr.copy()
    scales = np.array([max(taxel_fxy_scale, 1e-6), max(taxel_fxy_scale, 1e-6), max(taxel_fz_scale, 1e-6)], dtype=np.float32)
    normed = np.clip(grid / scales, -clip_value, clip_value).astype(np.float32)
    return normed.reshape(arr.shape) if is_flat else normed


@dataclass
class PaxiniFingerConfig:
    port: str = ""
    serial_number: str = ""
    rot90: int = 0
    flip_x: bool = False
    flip_y: bool = False
    invert_fx: bool = False
    invert_fy: bool = False
    rotate_shear_with_rot90: bool = False


@dataclass
class DualPaxiniNormalizationConfig:
    taxel_fxy_scale: float = 20.0
    taxel_fz_scale: float = 160.0
    res_fxy_scale: float = 30.0
    res_fz_scale: float = 250.0
    clip_value: float = 3.0


@dataclass
class DualPaxiniSafetyConfig:
    max_peak_fz: float = 215.0
    overload_peak_fz: float = 185.0
    imbalance_baseline: float = 42.0
    imbalance_scale: float = 25.0


@dataclass
class DualPaxiniConfig:
    model: str = "paxini_mc_m2020_elite"
    sensor_id: int = 1
    baudrate: int = 921600
    poll_hz: float = 100.0
    history_len: int = 4
    max_age_s: float = 0.25
    deadzone: float = 0.0
    contact_fz_thresh: float = 2.0
    scale_xy: float = 1.0
    scale_z: float = 1.0
    left: PaxiniFingerConfig = field(default_factory=PaxiniFingerConfig)
    right: PaxiniFingerConfig = field(default_factory=PaxiniFingerConfig)
    normalization: DualPaxiniNormalizationConfig = field(default_factory=DualPaxiniNormalizationConfig)
    safety: DualPaxiniSafetyConfig = field(default_factory=DualPaxiniSafetyConfig)
    mock: bool = False

    @classmethod
    def from_json_file(cls, path: str | Path) -> "DualPaxiniConfig":
        raw_text = Path(path).expanduser().read_text(encoding="utf-8")
        data = json.loads(strip_jsonc(raw_text))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in tactile config: {path}")
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DualPaxiniConfig":
        left_raw = data.get("left") or {}
        right_raw = data.get("right") or {}
        norm_raw = data.get("normalization") or {}
        safe_raw = data.get("safety") or {}
        return cls(
            model=str(data.get("model", "paxini_mc_m2020_elite")),
            sensor_id=int(data.get("sensor_id", 1)),
            baudrate=int(data.get("baudrate", 921600)),
            poll_hz=float(data.get("poll_hz", 100.0)),
            history_len=int(data.get("history_len", 4)),
            max_age_s=float(data.get("max_age_s", 0.25)),
            deadzone=float(data.get("deadzone", 0.0)),
            contact_fz_thresh=float(data.get("contact_fz_thresh", 2.0)),
            scale_xy=float(data.get("scale_xy", 1.0)),
            scale_z=float(data.get("scale_z", 1.0)),
            left=PaxiniFingerConfig(**{k: v for k, v in left_raw.items() if k in PaxiniFingerConfig.__dataclass_fields__}),
            right=PaxiniFingerConfig(**{k: v for k, v in right_raw.items() if k in PaxiniFingerConfig.__dataclass_fields__}),
            normalization=DualPaxiniNormalizationConfig(**{
                k: float(v) for k, v in norm_raw.items() if k in DualPaxiniNormalizationConfig.__dataclass_fields__
            }),
            safety=DualPaxiniSafetyConfig(**{
                k: float(v) for k, v in safe_raw.items() if k in DualPaxiniSafetyConfig.__dataclass_fields__
            }),
            mock=bool(data.get("mock", False)),
        )


def list_paxini_ports() -> list[dict[str, str]]:
    """Enumerate CH343 / USB serial candidate ports."""
    if not _HAS_PYSERIAL:
        return []
    found: list[dict[str, str]] = []
    for p in serial.tools.list_ports.comports():
        dev = p.device or ""
        is_ch343 = p.vid == PAXINI_USB_VID and p.pid == PAXINI_USB_PID
        is_usb = any(tok in dev for tok in ("usbmodem", "usbserial", "ttyACM", "ttyUSB"))
        if is_ch343 or is_usb:
            found.append({
                "device": dev,
                "serial_number": str(p.serial_number or ""),
                "description": str(p.description or ""),
                "location": str(getattr(p, "location", "") or ""),
                "is_ch343": "1" if is_ch343 else "0",
            })
    found.sort(key=lambda x: (x["is_ch343"] != "1", x["serial_number"], x["device"]))
    return found


def resolve_finger_port(finger: PaxiniFingerConfig, *, label: str) -> str:
    """Resolve port by hardware serial_number first, falling back to explicit port path."""
    if finger.serial_number:
        target = finger.serial_number.strip()
        for info in list_paxini_ports():
            if info["serial_number"] == target:
                return info["device"]
        if finger.port and Path(finger.port).exists():
            logger.warning(
                "Paxini %s serial_number=%s not matched via port scan; falling back to port=%s",
                label, target, finger.port,
            )
            return finger.port
        available = [(p["device"], p["serial_number"]) for p in list_paxini_ports()]
        raise RuntimeError(f"Paxini {label} serial_number={target!r} not found. Available: {available}")
    if finger.port:
        return finger.port
    raise ValueError(f"Paxini {label} config must specify serial_number or port.")


@dataclass(frozen=True)
class TactileSample:
    sequence: int
    timestamp: float          # time.monotonic()
    grid: np.ndarray          # (3, 3, 3) float32 [Fx, Fy, Fz] (tared + oriented)
    raw_grid: np.ndarray      # (3, 3, 3) float32 (scaled, raw sensor frame before tare/deadzone)
    resultant: np.ndarray     # (3,) float32 [sum_Fx, sum_Fy, sum_Fz]
    cop: np.ndarray           # (2,) float32 normalized CoP in [-1, 1]
    contact: bool
    healthy: bool = True

    def is_fresh(self, max_age_s: float = 0.25, *, now: float | None = None) -> bool:
        cur = time.monotonic() if now is None else now
        return self.healthy and (cur - self.timestamp) <= max_age_s


class PaxiniTactileSensor:
    """Low-latency (~1 ms turnaround) threaded driver for Paxini MC-M2020-Elite."""

    NUM_POINTS = TACTILE_GRID_H * TACTILE_GRID_W  # 9
    DATA_LEN = NUM_POINTS * TACTILE_AXES          # 27
    REG_DISTRIBUTED = 1038                        # 0x040E
    RESP_HEAD = b"\xaa\x55"
    EXPECTED_FRAME_LEN = 15 + DATA_LEN            # 42
    MAX_BUFFER_BYTES = 4096

    def __init__(
        self,
        port: str,
        *,
        name: str = "tactile",
        serial_number: str = "",
        baudrate: int = 921600,
        sensor_id: int = 1,
        poll_hz: float = 100.0,
        scale_xy: float = 1.0,
        scale_z: float = 1.0,
        deadzone: float = 0.0,
        contact_fz_thresh: float = 2.0,
        rot90: int = 0,
        flip_x: bool = False,
        flip_y: bool = False,
        invert_fx: bool = False,
        invert_fy: bool = False,
        rotate_shear_with_rot90: bool = False,
        mock: bool = False,
        mock_phase: float = 0.0,
    ) -> None:
        if not mock and not _HAS_PYSERIAL:
            raise RuntimeError(
                "pyserial is required for hardware PaxiniTactileSensor. "
                "If a conflicting 'serial' package is installed, run: "
                "pip uninstall -y serial && pip install pyserial"
            )
        self.port = port
        self.name = name
        self.serial_number = serial_number
        self.baudrate = int(baudrate)
        self.sensor_id = int(sensor_id)
        self.poll_dt = 1.0 / max(1.0, float(poll_hz))
        self.scale = np.array([scale_xy, scale_xy, scale_z], dtype=np.float32)
        self.deadzone = float(deadzone)
        self.contact_fz_thresh = float(contact_fz_thresh)
        self.rot90 = int(rot90) % 4
        self.flip_x = bool(flip_x)
        self.flip_y = bool(flip_y)
        self.invert_fx = bool(invert_fx)
        self.invert_fy = bool(invert_fy)
        self.rotate_shear_with_rot90 = bool(rotate_shear_with_rot90)
        self.mock = bool(mock)
        self._mock_phase = float(mock_phase)

        self._log = logging.getLogger(f"PaxiniSensor.{name}")
        self.ser = None
        self.cmd_get_distributed = self._build_read_frame(self.REG_DISTRIBUTED, self.DATA_LEN)

        self._lock = threading.Lock()
        self._offset_raw = np.zeros((TACTILE_GRID_H, TACTILE_GRID_W, TACTILE_AXES), dtype=np.float32)
        self._noise_std = np.zeros((TACTILE_GRID_H, TACTILE_GRID_W, TACTILE_AXES), dtype=np.float32)
        self._is_tared = False
        self._seq = 0
        self._latest: TactileSample | None = None
        self._lrc_errors = 0
        self._status_errors = 0
        self._io_errors = 0
        self._fps_times: deque[float] = deque(maxlen=60)

        self._running = False
        self._thread: threading.Thread | None = None
        self._connect()

    @staticmethod
    def _calc_lrc(data) -> int:
        return (((~(sum(data) & 0xFF)) + 1) & 0xFF)

    def _build_read_frame(self, reg_addr: int, read_len: int) -> bytes:
        body = struct.pack("<HBBBIH", 9, self.sensor_id, 0x00, 0xFB, reg_addr, read_len)
        frame = b"\x55\xaa" + body
        return frame + bytes([self._calc_lrc(frame)])

    def _connect(self) -> None:
        if not self.mock:
            self.ser = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=0.02,
                write_timeout=0.05,
            )
            self.ser.reset_input_buffer()
            self.ser.reset_output_buffer()
        self._running = True
        target = self._mock_loop if self.mock else self._read_loop
        self._thread = threading.Thread(target=target, name=f"paxini-{self.name}", daemon=True)
        self._thread.start()
        self._log.info("Connected %s on %s (sn=%s, mock=%s)", self.name, self.port, self.serial_number or "-", self.mock)

    def _apply_orientation_locked(self, grid: np.ndarray) -> np.ndarray:
        out = grid
        if self.rot90:
            out = np.rot90(out, k=self.rot90, axes=(0, 1))
        if self.flip_x:
            out = out[:, ::-1, :]
        if self.flip_y:
            out = out[::-1, :, :]
        out = np.ascontiguousarray(out, dtype=np.float32)
        if self.rotate_shear_with_rot90 and self.rot90:
            fx = out[..., 0].copy()
            fy = out[..., 1].copy()
            if self.rot90 == 1:      # 90 deg CCW
                out[..., 0], out[..., 1] = -fy, fx
            elif self.rot90 == 2:    # 180 deg
                out[..., 0], out[..., 1] = -fx, -fy
            elif self.rot90 == 3:    # 270 deg CCW
                out[..., 0], out[..., 1] = fy, -fx
        if self.invert_fx:
            out[..., 0] *= -1.0
        if self.invert_fy:
            out[..., 1] *= -1.0
        return out

    def _commit_raw_grid(self, raw_counts: np.ndarray) -> None:
        scaled_raw = (raw_counts * self.scale).astype(np.float32, copy=False)
        now = time.monotonic()
        with self._lock:
            corrected = self._apply_orientation_locked(scaled_raw - self._offset_raw)
            if self.deadzone > 0.0:
                corrected = np.where(np.abs(corrected) < self.deadzone, 0.0, corrected)
            resultant = corrected.sum(axis=(0, 1), dtype=np.float32)

            fz_pos = np.maximum(corrected[..., 2], 0.0)
            fz_sum = float(fz_pos.sum())
            if fz_sum > self.contact_fz_thresh:
                cx = float((fz_pos * _XS).sum() / fz_sum)
                cy = float((fz_pos * _YS).sum() / fz_sum)
                contact = True
            else:
                cx, cy = 0.0, 0.0
                contact = False

            self._seq += 1
            self._fps_times.append(now)
            self._latest = TactileSample(
                sequence=self._seq,
                timestamp=now,
                grid=corrected,
                raw_grid=scaled_raw.copy(),
                resultant=resultant,
                cop=np.array([cx, cy], dtype=np.float32),
                contact=contact,
                healthy=True,
            )

    def _read_loop(self) -> None:
        buf = bytearray()
        next_t = time.monotonic()
        ser = self.ser
        assert ser is not None
        while self._running and ser.is_open:
            try:
                ser.write(self.cmd_get_distributed)
                chunk = ser.read(self.EXPECTED_FRAME_LEN)
                if chunk:
                    buf.extend(chunk)
                extra = ser.in_waiting
                if extra > 0:
                    buf.extend(ser.read(extra))

                if len(buf) > self.MAX_BUFFER_BYTES:
                    del buf[: -self.EXPECTED_FRAME_LEN * 4]

                while True:
                    head_idx = buf.find(self.RESP_HEAD)
                    if head_idx < 0:
                        if buf and buf[-1] == self.RESP_HEAD[0]:
                            del buf[:-1]
                        else:
                            buf.clear()
                        break
                    if head_idx > 0:
                        del buf[:head_idx]
                    if len(buf) < self.EXPECTED_FRAME_LEN:
                        break

                    resp_len = buf[2] | (buf[3] << 8)
                    lrc_pos = 4 + resp_len
                    if not (14 + self.DATA_LEN <= lrc_pos < self.EXPECTED_FRAME_LEN):
                        self._lrc_errors += 1
                        del buf[:2]
                        continue
                    if self._calc_lrc(buf[:lrc_pos]) != buf[lrc_pos]:
                        self._lrc_errors += 1
                        del buf[:2]
                        continue
                    if buf[4] != self.sensor_id or buf[13] != 0x00:
                        self._status_errors += 1
                        del buf[: lrc_pos + 1]
                        continue

                    payload = bytes(buf[14 : 14 + self.DATA_LEN])
                    del buf[: lrc_pos + 1]
                    parsed = np.frombuffer(payload, dtype=_TAXEL_DTYPE)
                    raw = np.empty((self.NUM_POINTS, 3), dtype=np.float32)
                    raw[:, 0] = parsed["fx"]
                    raw[:, 1] = parsed["fy"]
                    raw[:, 2] = parsed["fz"]
                    self._commit_raw_grid(raw.reshape(TACTILE_GRID_H, TACTILE_GRID_W, TACTILE_AXES))
            except (OSError, serial.SerialException) as exc:
                self._io_errors += 1
                if self._io_errors <= 5 or self._io_errors % 20 == 0:
                    self._log.warning("Serial I/O error (%d): %s", self._io_errors, exc)
                time.sleep(0.05)
                next_t = time.monotonic()
            except Exception as exc:
                self._io_errors += 1
                self._log.exception("Unexpected parser error: %s", exc)
                time.sleep(0.05)
                next_t = time.monotonic()

            next_t += self.poll_dt
            sleep_s = next_t - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
            elif sleep_s < -self.poll_dt * 5:
                next_t = time.monotonic()

    def _mock_loop(self) -> None:
        t0 = time.monotonic()
        next_t = t0
        while self._running:
            t = time.monotonic() - t0 + self._mock_phase
            cx = 0.5 * math.sin(t * 1.1)
            cy = 0.5 * math.cos(t * 0.9)
            amp = 25.0 + 30.0 * (0.5 + 0.5 * math.sin(t * 1.5))
            fz = amp * np.exp(-((_XS - cx) ** 2 + (_YS - cy) ** 2) / 0.55)
            fx = fz * 0.35 * math.cos(t * 1.3)
            fy = fz * 0.35 * math.sin(t * 1.3)
            raw = np.stack([fx, fy, np.maximum(fz, 0.0)], axis=-1).astype(np.float32)
            self._commit_raw_grid(raw)
            next_t += self.poll_dt
            s = next_t - time.monotonic()
            if s > 0:
                time.sleep(s)

    def tare(self, duration: float = 0.6, min_samples: int = 10) -> bool:
        """Zero sensor using unique, unclipped raw frames."""
        deadline = time.monotonic() + max(0.05, duration)
        last_seq = -1
        samples: list[np.ndarray] = []
        while time.monotonic() < deadline:
            snap = self.latest_sample
            if snap is not None and snap.sequence > last_seq:
                last_seq = snap.sequence
                samples.append(snap.raw_grid)
            time.sleep(min(self.poll_dt * 0.4, 0.004))

        if len(samples) < min_samples:
            self._log.error("Tare failed for %s: got %d/%d unique frames.", self.name, len(samples), min_samples)
            return False
        arr = np.stack(samples, axis=0)
        mean_grid = arr.mean(axis=0).astype(np.float32)
        std_grid = arr.std(axis=0).astype(np.float32)
        with self._lock:
            self._offset_raw = mean_grid
            self._noise_std = std_grid
            self._is_tared = True
        self._log.info(
            "Tare OK for %s (%d frames, max_offset=%.2f, max_std=%.3f)",
            self.name, len(samples), float(np.abs(mean_grid).max()), float(std_grid.max()),
        )
        return True

    @property
    def latest_sample(self) -> TactileSample | None:
        with self._lock:
            return self._latest

    @property
    def is_connected(self) -> bool:
        return self._running and (self.mock or (self.ser is not None and self.ser.is_open))

    def stats(self) -> dict[str, Any]:
        with self._lock:
            fps = 0.0
            if len(self._fps_times) >= 2:
                dt = self._fps_times[-1] - self._fps_times[0]
                fps = (len(self._fps_times) - 1) / dt if dt > 1e-6 else 0.0
            return {
                "port": self.port,
                "serial_number": self.serial_number,
                "seq": self._seq,
                "fps": round(fps, 1),
                "lrc_errors": self._lrc_errors,
                "status_errors": self._status_errors,
                "io_errors": self._io_errors,
                "tared": self._is_tared,
            }

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.ser is not None and self.ser.is_open:
            self.ser.close()


class DualPaxiniTactile:
    """Synchronized dual-finger sensor interface attached to ``SO101Follower``."""

    def __init__(self, config: DualPaxiniConfig) -> None:
        self.config = config
        if config.mock:
            left_port, right_port = "mock://left", "mock://right"
        else:
            left_port = resolve_finger_port(config.left, label="left")
            right_port = resolve_finger_port(config.right, label="right")
            if left_port == right_port:
                raise ValueError(f"Left and right Paxini sensors resolved to the same port: {left_port}")

        self.left = PaxiniTactileSensor(
            left_port,
            name="left",
            serial_number=config.left.serial_number,
            baudrate=config.baudrate,
            sensor_id=config.sensor_id,
            poll_hz=config.poll_hz,
            scale_xy=config.scale_xy,
            scale_z=config.scale_z,
            deadzone=config.deadzone,
            contact_fz_thresh=config.contact_fz_thresh,
            rot90=config.left.rot90,
            flip_x=config.left.flip_x,
            flip_y=config.left.flip_y,
            invert_fx=config.left.invert_fx,
            invert_fy=config.left.invert_fy,
            rotate_shear_with_rot90=config.left.rotate_shear_with_rot90,
            mock=config.mock,
            mock_phase=0.0,
        )
        self.right = PaxiniTactileSensor(
            right_port,
            name="right",
            serial_number=config.right.serial_number,
            baudrate=config.baudrate,
            sensor_id=config.sensor_id,
            poll_hz=config.poll_hz,
            scale_xy=config.scale_xy,
            scale_z=config.scale_z,
            deadzone=config.deadzone,
            contact_fz_thresh=config.contact_fz_thresh,
            rot90=config.right.rot90,
            flip_x=config.right.flip_x,
            flip_y=config.right.flip_y,
            invert_fx=config.right.invert_fx,
            invert_fy=config.right.invert_fy,
            rotate_shear_with_rot90=config.right.rotate_shear_with_rot90,
            mock=config.mock,
            mock_phase=1.2,
        )
        self.history: deque[np.ndarray] = deque(maxlen=max(1, config.history_len))

    @property
    def is_connected(self) -> bool:
        return self.left.is_connected and self.right.is_connected

    def tare_both(self, duration: float = 0.6, min_samples: int = 10) -> bool:
        results = [False, False]

        def _worker(idx: int, sensor: PaxiniTactileSensor) -> None:
            results[idx] = sensor.tare(duration=duration, min_samples=min_samples)

        t1 = threading.Thread(target=_worker, args=(0, self.left))
        t2 = threading.Thread(target=_worker, args=(1, self.right))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        self.history.clear()
        return all(results)

    def read_features(self, max_age_s: float | None = None) -> dict[str, Any]:
        age = self.config.max_age_s if max_age_s is None else max_age_s
        sl = self.left.latest_sample
        sr = self.right.latest_sample
        fresh = sl is not None and sr is not None and sl.is_fresh(age) and sr.is_fresh(age)
        gl = sl.grid if sl is not None else np.zeros((3, 3, 3), dtype=np.float32)
        gr = sr.grid if sr is not None else np.zeros((3, 3, 3), dtype=np.float32)
        dual_grid = np.stack([gl, gr], axis=0).astype(np.float32, copy=False)  # (2, 3, 3, 3)
        self.history.append(dual_grid)
        physics = compute_tactile_physics_np(dual_grid, contact_fz_thresh=self.config.contact_fz_thresh)
        diff_norm = float(np.linalg.norm(physics[9:12]))
        peak_fz = float(max(gl[..., 2].max(), gr[..., 2].max()))
        return {
            "tactile": dual_grid.reshape(TACTILE_GRID_DIM).copy(),
            "tactile_grid": dual_grid.copy(),
            "tactile_physics": physics,
            "tactile_diff_norm": diff_norm,
            "tactile_peak_fz": peak_fz,
            "tactile_fresh": fresh,
        }

    def stats(self) -> dict[str, Any]:
        return {"left": self.left.stats(), "right": self.right.stats()}

    def close(self) -> None:
        try:
            self.left.close()
        finally:
            self.right.close()


def load_dual_paxini_from_json(path: str | Path, *, mock: bool = False) -> DualPaxiniTactile:
    cfg = DualPaxiniConfig.from_json_file(path)
    if mock:
        cfg.mock = True
    return DualPaxiniTactile(cfg)
