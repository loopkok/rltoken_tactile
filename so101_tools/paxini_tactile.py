#!/usr/bin/env python3
"""Paxini MC-M2020-Elite (3x3, 3D force) driver, dual-finger manager, and live visualizer.

Features:
  - Low-latency synchronous framing (~1 ms turnaround, up to ~990 Hz raw, default 100 Hz)
  - Sliding-window header/LRC resync (skips 2 bytes on bad frame, never drops next header)
  - Vectorized int8/int8/uint8 NumPy parsing (no per-frame Python dict allocations)
  - Unclipped raw_grid preserved so tare() averages UNIQUE fresh frames without deadzone bias
  - Auto-discovery by USB serial number (prevents port swaps with SO-101 arms)
  - DualPaxiniTactile manager with parallel tare, CoP, imbalance |F_L - F_R|, and RL feature dict
  - Visualization backends:
      * web  : Zero-dependency 60 FPS dark-mode HTML5 Canvas dashboard (3D heatmap + shear vectors
               + isometric 3D force relief + CoP trail + scrolling scope + live swap/orient UI)
      * cv2  : Native OpenCV dark-mode dashboard (requires opencv-python)
      * none : Terminal / diagnostic check mode (--check)

Usage:
  python so101_tools/paxini_tactile.py --check
  python so101_tools/paxini_tactile.py --backend web --port 8765
  python so101_tools/paxini_tactile.py --left /dev/cu.usbmodem5AA90258581 --right /dev/cu.usbmodem5AA90261041
  python so101_tools/paxini_tactile.py --left-sn 5AA9025858 --right-sn 5AA9026104
  python so101_tools/paxini_tactile.py --mock --backend web
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np

try:
    import serial  # type: ignore
    import serial.tools.list_ports  # type: ignore

    _HAS_PYSERIAL = hasattr(serial, "Serial")
except Exception:
    serial = None  # type: ignore
    _HAS_PYSERIAL = False

logger = logging.getLogger(__name__)

# Packed 3-byte taxel layout: Fx (signed int8), Fy (signed int8), Fz (unsigned uint8)
_TAXEL_DTYPE = np.dtype([("fx", "i1"), ("fy", "i1"), ("fz", "u1")])
PAXINI_USB_VID = 0x1A86
PAXINI_USB_PID = 0x55D3


def list_paxini_ports() -> List[Dict[str, str]]:
    """Return candidate CH343 / USB serial ports with serial numbers and USB locations."""
    if not _HAS_PYSERIAL:
        return []
    found: List[Dict[str, str]] = []
    for p in serial.tools.list_ports.comports():
        dev = p.device or ""
        is_ch343 = (p.vid == PAXINI_USB_VID and p.pid == PAXINI_USB_PID)
        is_usb = ("usbmodem" in dev) or ("usbserial" in dev) or ("ttyACM" in dev) or ("ttyUSB" in dev)
        if is_ch343 or is_usb:
            found.append({
                "device": dev,
                "serial_number": str(p.serial_number or ""),
                "description": str(p.description or ""),
                "location": str(getattr(p, "location", "") or ""),
                "hwid": str(p.hwid or ""),
                "is_ch343": "1" if is_ch343 else "0",
            })
    found.sort(key=lambda x: (x["is_ch343"] != "1", x["serial_number"], x["device"]))
    return found


def resolve_port_by_serial(serial_number: str) -> str:
    """Resolve a USB serial device path by its unique hardware serial number."""
    target = serial_number.strip()
    for info in list_paxini_ports():
        if info["serial_number"] == target:
            return info["device"]
    available = [(x["device"], x["serial_number"]) for x in list_paxini_ports()]
    raise RuntimeError(f"Serial number {target!r} not found. Available ports: {available}")


@dataclass(frozen=True)
class TactileSample:
    """Immutable snapshot matching RL-Token-Pi05's LeaderSample freshness contract."""

    sequence: int
    timestamp: float          # time.monotonic()
    grid: np.ndarray          # (3, 3, 3) float32 -> [..., 0]=Fx, [..., 1]=Fy, [..., 2]=Fz
    raw_grid: np.ndarray      # (3, 3, 3) float32 before tare/deadzone (scaled, raw sensor frame)
    resultant: np.ndarray     # (3,) float32 [sum_Fx, sum_Fy, sum_Fz]
    cop: np.ndarray           # (2,) float32 normalized Center of Pressure (cx, cy) in [-1, 1]
    contact: bool
    healthy: bool = True

    def is_fresh(self, max_age_s: float = 0.2, *, now: Optional[float] = None) -> bool:
        cur = time.monotonic() if now is None else now
        return self.healthy and (cur - self.timestamp) <= max_age_s


class PaxiniTactileSensor:
    """Thread-safe high-frequency reader for Paxini MC-M2020-Elite (3x3 3D array)."""

    GRID_H = 3
    GRID_W = 3
    NUM_POINTS = 9
    DATA_LEN = NUM_POINTS * 3          # 27 bytes
    REG_DISTRIBUTED = 1038             # 0x040E
    RESP_HEAD = b"\xaa\x55"
    # head(2)+len(2)+addr(1)+res(1)+func(1)+reg(4)+retlen(2)+status(1)+data(27)+lrc(1) = 42
    EXPECTED_FRAME_LEN = 15 + DATA_LEN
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
        scale_xy: float = 1.0,         # Set to e.g. 0.1 if datasheet specifies 0.1 N/LSB
        scale_z: float = 1.0,
        deadzone: float = 0.0,         # Keep 0.0 for RL features; filter in UI only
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
                "pyserial is not available in this Python environment. "
                "If a conflicting 'serial' package is installed, run: "
                "pip uninstall -y serial && pip install pyserial"
            )
        self.port = port
        self.name = name
        self.serial_number = serial_number
        self.baudrate = baudrate
        self.sensor_id = sensor_id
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
        # Offset is stored in raw sensor coordinates so orientation tweaks never invalidate tare.
        self._offset_raw = np.zeros((self.GRID_H, self.GRID_W, 3), dtype=np.float32)
        self._noise_std = np.zeros((self.GRID_H, self.GRID_W, 3), dtype=np.float32)
        self._is_tared = False

        self._seq = 0
        self._latest: Optional[TactileSample] = None
        self._lrc_errors = 0
        self._status_errors = 0
        self._io_errors = 0
        self._fps_times: deque = deque(maxlen=60)

        xs, ys = np.meshgrid(
            np.linspace(-1.0, 1.0, self.GRID_W),
            np.linspace(-1.0, 1.0, self.GRID_H),
        )
        self._coord_x = xs.astype(np.float32)
        self._coord_y = ys.astype(np.float32)

        self._running = False
        self._thread: Optional[threading.Thread] = None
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
        self._log.info("Started %s on %s (sn=%s, mock=%s)", self.name, self.port, self.serial_number or "-", self.mock)

    def set_orientation(
        self,
        *,
        rot90: Optional[int] = None,
        flip_x: Optional[bool] = None,
        flip_y: Optional[bool] = None,
        invert_fx: Optional[bool] = None,
        invert_fy: Optional[bool] = None,
    ) -> Dict[str, object]:
        with self._lock:
            if rot90 is not None:
                self.rot90 = int(rot90) % 4
            if flip_x is not None:
                self.flip_x = bool(flip_x)
            if flip_y is not None:
                self.flip_y = bool(flip_y)
            if invert_fx is not None:
                self.invert_fx = bool(invert_fx)
            if invert_fy is not None:
                self.invert_fy = bool(invert_fy)
            return self._orientation_dict_locked()

    def _orientation_dict_locked(self) -> Dict[str, object]:
        return {
            "rot90": self.rot90,
            "flip_x": self.flip_x,
            "flip_y": self.flip_y,
            "invert_fx": self.invert_fx,
            "invert_fy": self.invert_fy,
            "rotate_shear_with_rot90": self.rotate_shear_with_rot90,
        }

    def get_orientation(self) -> Dict[str, object]:
        with self._lock:
            return self._orientation_dict_locked()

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
            if self.rot90 == 1:
                out[..., 0], out[..., 1] = -fy, fx
            elif self.rot90 == 2:
                out[..., 0], out[..., 1] = -fx, -fy
            elif self.rot90 == 3:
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
            corrected = scaled_raw - self._offset_raw
            corrected = self._apply_orientation_locked(corrected)
            if self.deadzone > 0.0:
                corrected = np.where(np.abs(corrected) < self.deadzone, 0.0, corrected)
            resultant = corrected.sum(axis=(0, 1), dtype=np.float32)

            fz_pos = np.maximum(corrected[..., 2], 0.0)
            fz_sum = float(fz_pos.sum())
            if fz_sum > self.contact_fz_thresh:
                cx = float((fz_pos * self._coord_x).sum() / fz_sum)
                cy = float((fz_pos * self._coord_y).sum() / fz_sum)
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
                # Synchronous read gets the fresh reply in ~1 ms instead of waiting a full cycle.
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

                    addr = buf[4]
                    status = buf[13]
                    if addr != self.sensor_id or status != 0x00:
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
                    self._commit_raw_grid(raw.reshape(self.GRID_H, self.GRID_W, 3))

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
        rng = np.random.default_rng(42 if self._mock_phase == 0.0 else 99)
        xs, ys = np.meshgrid(np.linspace(-1, 1, 3), np.linspace(-1, 1, 3))
        t0 = time.monotonic()
        next_t = t0
        while self._running:
            t = time.monotonic() - t0 + self._mock_phase
            cx = 0.58 * math.sin(t * 1.15)
            cy = 0.58 * math.cos(t * 0.88)
            amp = 7.0 + 11.0 * (0.5 + 0.5 * math.sin(t * 1.65))
            fz = amp * np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / 0.52)
            fx = fz * 0.48 * math.cos(t * 1.35)
            fy = fz * 0.48 * math.sin(t * 1.35)
            raw = np.stack([fx, fy, fz], axis=-1).astype(np.float32)
            raw += rng.normal(0.0, 0.2, size=raw.shape).astype(np.float32)
            raw[..., 2] = np.maximum(raw[..., 2], 0.0)
            self._commit_raw_grid(raw)
            next_t += self.poll_dt
            s = next_t - time.monotonic()
            if s > 0:
                time.sleep(s)

    def tare(self, duration: float = 0.6, min_samples: int = 10) -> bool:
        """Zero sensor using UNIQUE, UNCLIPPED raw frames (never biased by deadzone)."""
        self._log.info("Taring %s for %.2fs (keep unloaded)...", self.name, duration)
        deadline = time.monotonic() + duration
        last_seq = -1
        samples: List[np.ndarray] = []

        while time.monotonic() < deadline:
            snap = self.latest_sample
            if snap is not None and snap.sequence > last_seq:
                last_seq = snap.sequence
                samples.append(snap.raw_grid)
            time.sleep(min(self.poll_dt * 0.4, 0.004))

        if len(samples) < min_samples:
            self._log.error("Tare FAILED for %s: only %d/%d fresh frames.", self.name, len(samples), min_samples)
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
    def latest_sample(self) -> Optional[TactileSample]:
        with self._lock:
            return self._latest

    @property
    def fps(self) -> float:
        with self._lock:
            if len(self._fps_times) < 2:
                return 0.0
            dt = self._fps_times[-1] - self._fps_times[0]
            return (len(self._fps_times) - 1) / dt if dt > 1e-6 else 0.0

    def stats(self) -> Dict[str, object]:
        with self._lock:
            return {
                "port": self.port,
                "serial_number": self.serial_number,
                "seq": self._seq,
                "fps": round(self._fps_locked(), 1),
                "lrc_errors": self._lrc_errors,
                "status_errors": self._status_errors,
                "io_errors": self._io_errors,
                "tared": self._is_tared,
                "max_noise_std": round(float(self._noise_std.max()), 3),
                "orientation": self._orientation_dict_locked(),
            }

    def _fps_locked(self) -> float:
        if len(self._fps_times) < 2:
            return 0.0
        dt = self._fps_times[-1] - self._fps_times[0]
        return (len(self._fps_times) - 1) / dt if dt > 1e-6 else 0.0

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.ser is not None and self.ser.is_open:
            self.ser.close()


class DualPaxiniTactile:
    """Synchronized dual-finger interface ready for SO101Follower & RL-Token integration."""

    def __init__(self, left: PaxiniTactileSensor, right: PaxiniTactileSensor, history_len: int = 4) -> None:
        self._swap_lock = threading.Lock()
        self.left = left
        self.right = right
        self.history: deque = deque(maxlen=max(1, history_len))

    def swap_sides(self) -> Tuple[str, str]:
        """Swap left/right logical assignment at runtime (helpful when identifying USB plugs)."""
        with self._swap_lock:
            self.left, self.right = self.right, self.left
            self.history.clear()
            return self.left.port, self.right.port

    def tare_both(self, duration: float = 0.6, min_samples: int = 10) -> bool:
        """Tare left and right sensors in parallel."""
        results = [False, False]
        with self._swap_lock:
            s_left, s_right = self.left, self.right

        def _run(idx: int, s: PaxiniTactileSensor) -> None:
            results[idx] = s.tare(duration=duration, min_samples=min_samples)

        t1 = threading.Thread(target=_run, args=(0, s_left))
        t2 = threading.Thread(target=_run, args=(1, s_right))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        return all(results)

    def read_rl_features(self, max_age_s: float = 0.2) -> Dict[str, object]:
        """Compact float32 dict directly compatible with LeRobotDataset & RL-Token."""
        with self._swap_lock:
            sl = self.left.latest_sample
            sr = self.right.latest_sample
        fresh = (
            sl is not None and sr is not None
            and sl.is_fresh(max_age_s) and sr.is_fresh(max_age_s)
        )
        grid_l = sl.grid if sl is not None else np.zeros((3, 3, 3), dtype=np.float32)
        grid_r = sr.grid if sr is not None else np.zeros((3, 3, 3), dtype=np.float32)
        res_l = sl.resultant if sl is not None else np.zeros(3, dtype=np.float32)
        res_r = sr.resultant if sr is not None else np.zeros(3, dtype=np.float32)
        cop_l = sl.cop if sl is not None else np.zeros(2, dtype=np.float32)
        cop_r = sr.cop if sr is not None else np.zeros(2, dtype=np.float32)

        dual_grid = np.stack([grid_l, grid_r], axis=0)  # (2, 3, 3, 3) -> 54 dims
        self.history.append(dual_grid)

        # 16D physics summary: res_L(3), res_R(3), sum(3), diff(3), cop_L(2), cop_R(2)
        physics = np.concatenate([
            res_l, res_r, res_l + res_r, res_l - res_r, cop_l, cop_r
        ]).astype(np.float32)

        return {
            "tactile_grid": dual_grid,              # (2, 3, 3, 3) float32
            "tactile_flat": dual_grid.reshape(-1),  # (54,) float32
            "tactile_physics": physics,             # (16,) float32
            "diff_norm": float(np.linalg.norm(res_l - res_r)),
            "peak_fz": float(max(grid_l[..., 2].max(), grid_r[..., 2].max())),
            "fresh": fresh,
        }

    def json_state(self) -> Dict[str, object]:
        with self._swap_lock:
            s_left, s_right = self.left, self.right
        sl = s_left.latest_sample
        sr = s_right.latest_sample

        def _pack(sensor: PaxiniTactileSensor, snap: Optional[TactileSample]) -> Dict[str, object]:
            st = sensor.stats()
            if snap is None:
                return {
                    "fresh": False,
                    "grid": [[[0.0, 0.0, 0.0]] * 3 for _ in range(3)],
                    "resultant": [0.0, 0.0, 0.0],
                    "cop": [0.0, 0.0],
                    "contact": False,
                    "peak_fz": 0.0,
                    **st,
                }
            return {
                "fresh": snap.is_fresh(0.25),
                "grid": np.round(snap.grid, 2).tolist(),
                "resultant": np.round(snap.resultant, 2).tolist(),
                "cop": np.round(snap.cop, 3).tolist(),
                "contact": bool(snap.contact),
                "peak_fz": round(float(snap.grid[..., 2].max()), 2),
                **st,
            }

        pl = _pack(s_left, sl)
        pr = _pack(s_right, sr)
        rl = np.asarray(pl["resultant"], dtype=np.float32)
        rr = np.asarray(pr["resultant"], dtype=np.float32)
        diff = rl - rr
        return {
            "t": time.time(),
            "left": pl,
            "right": pr,
            "sum": np.round(rl + rr, 2).tolist(),
            "diff": np.round(diff, 2).tolist(),
            "diff_norm": round(float(np.linalg.norm(diff)), 2),
        }

    def close(self) -> None:
        self.left.close()
        self.right.close()


# ─────────────────────────────────────────────────────────────────────────────
# Zero-dependency 60 FPS Dark-Mode HTML5 Canvas 3D Dashboard (--backend web)
# ─────────────────────────────────────────────────────────────────────────────

_WEB_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width,initial-scale=1.0" />
<title>Paxini MC-M2020-Elite · Dual 3D Tactile Studio</title>
<style>
  :root {
    --bg: #0c0e14;
    --panel: #141824;
    --panel2: #191f2e;
    --border: rgba(255,255,255,0.08);
    --text: #eef2ff;
    --muted: #8b95b0;
    --cyan: #38bdf8;
    --amber: #fbbf24;
    --coral: #fb7185;
    --green: #34d399;
    --violet: #a78bfa;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: radial-gradient(circle at 20% 0%, #172036 0%, var(--bg) 55%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Segoe UI", sans-serif;
    min-height: 100vh;
    padding: 16px 20px 22px;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 12px 18px; border-radius: 14px;
    background: rgba(20,24,36,0.85); backdrop-filter: blur(12px);
    border: 1px solid var(--border); margin-bottom: 14px;
    flex-wrap: wrap; gap: 10px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo-dot {
    width: 11px; height: 11px; border-radius: 50%;
    background: linear-gradient(135deg, var(--cyan), var(--violet));
    box-shadow: 0 0 14px var(--cyan);
  }
  h1 { font-size: 16px; font-weight: 700; letter-spacing: 0.4px; }
  .subtitle { font-size: 11px; color: var(--muted); }
  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  button, select {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    padding: 6px 12px; border-radius: 8px; font-size: 12px; cursor: pointer;
    transition: all 0.15s ease; font-weight: 500;
  }
  button:hover, select:hover { border-color: rgba(56,189,248,0.55); background: #20283d; }
  button.primary { background: linear-gradient(135deg, #0284c7, #6366f1); border-color: transparent; }
  button.primary:hover { filter: brightness(1.12); }
  button.active { border-color: var(--cyan); color: var(--cyan); }
  .status-group { display: flex; gap: 10px; font-size: 12px; font-variant-numeric: tabular-nums; }
  .badge {
    display: flex; align-items: center; gap: 6px; padding: 5px 10px;
    border-radius: 999px; background: var(--panel2); border: 1px solid var(--border);
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--coral); }
  .dot.ok { background: var(--green); box-shadow: 0 0 8px var(--green); }

  .main-grid {
    display: grid; grid-template-columns: 1fr 290px 1fr; gap: 14px; margin-bottom: 14px;
  }
  @media (max-width: 1080px) { .main-grid { grid-template-columns: 1fr; } }

  .card {
    background: rgba(20,24,36,0.9); border: 1px solid var(--border);
    border-radius: 16px; padding: 14px 16px; position: relative; overflow: hidden;
  }
  .card.left::before, .card.right::before {
    content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px;
  }
  .card.left::before { background: linear-gradient(90deg, var(--cyan), transparent); }
  .card.right::before { background: linear-gradient(90deg, var(--amber), transparent); }
  .card-head {
    display: flex; justify-content: space-between; align-items: flex-start;
    margin-bottom: 10px; gap: 8px;
  }
  .card-title { font-size: 14px; font-weight: 700; display: flex; align-items: center; gap: 7px; }
  .tag-sn { font-size: 11px; color: var(--muted); font-family: ui-monospace, monospace; margin-top: 2px; }
  .orient-bar { display: flex; gap: 4px; flex-wrap: wrap; justify-content: flex-end; }
  .orient-bar button { padding: 3px 7px; font-size: 10px; border-radius: 6px; color: var(--muted); }
  .orient-bar button.on { color: var(--cyan); border-color: var(--cyan); }

  .viz-row { display: grid; grid-template-columns: 1fr 200px; gap: 12px; align-items: center; }
  @media (max-width: 1320px) { .viz-row { grid-template-columns: 1fr; } }
  .canvas-wrap {
    width: 100%; aspect-ratio: 1/1; border-radius: 12px; overflow: hidden;
    border: 1px solid var(--border); background: #090b10; position: relative;
  }
  .canvas-wrap canvas, .iso-wrap canvas { width: 100%; height: 100%; display: block; }
  .iso-wrap {
    width: 100%; aspect-ratio: 1/1; border-radius: 12px;
    border: 1px solid var(--border); background: radial-gradient(circle at 50% 60%, #171d2c, #0a0c12);
    position: relative;
  }
  .iso-label {
    position: absolute; top: 7px; left: 9px; font-size: 10px; color: var(--muted);
    letter-spacing: 0.4px; pointer-events: none;
  }
  .card-foot {
    display: flex; justify-content: space-between; margin-top: 9px;
    font-size: 11.5px; color: var(--muted); font-family: ui-monospace, monospace;
    font-variant-numeric: tabular-nums;
  }
  .card-foot span b { color: var(--text); font-weight: 600; }

  .hud-section { margin-bottom: 12px; padding-bottom: 12px; border-bottom: 1px solid var(--border); }
  .hud-section:last-child { margin-bottom: 0; padding-bottom: 0; border-bottom: none; }
  .hud-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.7px; margin-bottom: 8px; }
  .meter { margin-bottom: 8px; }
  .meter-top {
    display: flex; justify-content: space-between; font-size: 11.5px; margin-bottom: 3px;
    font-variant-numeric: tabular-nums;
  }
  .meter-top .k { color: var(--muted); }
  .meter-top .v { font-family: ui-monospace, monospace; font-weight: 600; }
  .track {
    height: 8px; background: #0d1018; border-radius: 99px; position: relative;
    overflow: hidden; border: 1px solid rgba(255,255,255,0.05);
  }
  .track .mid { position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: rgba(255,255,255,0.2); }
  .fill { position: absolute; top: 0; bottom: 0; border-radius: 99px; transition: width 0.03s linear, left 0.03s linear; }
  .big-imbalance {
    display: flex; align-items: baseline; justify-content: space-between; margin-bottom: 5px;
  }
  .big-num { font-size: 26px; font-weight: 800; font-family: ui-monospace, monospace; font-variant-numeric: tabular-nums; }
  .colorbar { height: 10px; border-radius: 99px; margin-top: 6px; border: 1px solid var(--border); }
  .cb-ticks { display: flex; justify-content: space-between; font-size: 10px; color: var(--muted); margin-top: 3px; font-family: ui-monospace, monospace; }
  .slider-row { display: flex; align-items: center; gap: 8px; font-size: 11px; color: var(--muted); margin-top: 6px; }
  input[type=range] { flex: 1; accent-color: var(--cyan); }

  .scope-card { padding: 12px 16px; }
  .scope-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; flex-wrap: wrap; gap: 8px; }
  .legend { display: flex; gap: 14px; font-size: 11.5px; color: var(--muted); flex-wrap: wrap; }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  .swatch { width: 12px; height: 3px; border-radius: 2px; display: inline-block; }
  #scopeCanvas { width: 100%; height: 158px; display: block; border-radius: 10px; background: #0a0c12; border: 1px solid var(--border); }

  .toast {
    position: fixed; bottom: 22px; right: 24px; padding: 9px 15px; border-radius: 10px;
    background: rgba(16,185,129,0.92); color: #04130d; font-size: 12.5px; font-weight: 700;
    opacity: 0; transform: translateY(8px); transition: all 0.2s ease; pointer-events: none;
  }
  .toast.show { opacity: 1; transform: translateY(0); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo-dot"></div>
    <div>
      <h1>PAXINI MC-M2020-Elite · Dual 3D Tactile Studio</h1>
      <div class="subtitle">3×3 Spatial Array · Normal (Fz) + Shear (Fx, Fy) + CoP + Imbalance · RL-Token Ready</div>
    </div>
  </div>
  <div class="controls">
    <button class="primary" onclick="doTare()">⟲ 双指并行去皮 [T]</button>
    <button onclick="doSwap()">⇄ 对调左右指 [X]</button>
    <button id="btnSmooth" class="active" onclick="toggleSmooth()">平滑热力图 [M]</button>
    <select id="cmapSel">
      <option value="inferno">Inferno</option>
      <option value="turbo">Turbo</option>
      <option value="magma">Magma</option>
      <option value="viridis">Viridis</option>
    </select>
    <button onclick="copyConfig()">复制对齐参数</button>
  </div>
  <div class="status-group">
    <div class="badge"><span id="dotL" class="dot"></span><span id="statL">L: -- Hz</span></div>
    <div class="badge"><span id="dotR" class="dot"></span><span id="statR">R: -- Hz</span></div>
  </div>
</header>

<div class="main-grid">
  <!-- LEFT FINGER -->
  <div class="card left">
    <div class="card-head">
      <div>
        <div class="card-title"><span style="color:var(--cyan)">●</span> LEFT FINGER · 左夹爪</div>
        <div class="tag-sn" id="metaL">--</div>
      </div>
      <div class="orient-bar" id="orientL"></div>
    </div>
    <div class="viz-row">
      <div class="canvas-wrap"><canvas id="heatL" width="390" height="390"></canvas></div>
      <div class="iso-wrap"><div class="iso-label">3D RELIEF + SHEAR</div><canvas id="isoL" width="260" height="260"></canvas></div>
    </div>
    <div class="card-foot" id="footL">Fx: <b>0.0</b> · Fy: <b>0.0</b> · Fz: <b>0.0</b> · Peak: <b>0.0</b></div>
  </div>

  <!-- CENTER HUD -->
  <div class="card">
    <div class="hud-section">
      <div class="hud-label">Left Resultant · 左指合力</div>
      <div class="meter"><div class="meter-top"><span class="k">Fz (Normal)</span><span class="v" id="vLFz">0.0</span></div><div class="track"><div class="fill" id="bLFz" style="background:var(--cyan)"></div></div></div>
      <div class="meter"><div class="meter-top"><span class="k">Fx (Shear)</span><span class="v" id="vLFx">0.0</span></div><div class="track"><div class="mid"></div><div class="fill" id="bLFx" style="background:var(--cyan)"></div></div></div>
      <div class="meter"><div class="meter-top"><span class="k">Fy (Shear)</span><span class="v" id="vLFy">0.0</span></div><div class="track"><div class="mid"></div><div class="fill" id="bLFy" style="background:var(--cyan)"></div></div></div>
    </div>
    <div class="hud-section">
      <div class="hud-label">Right Resultant · 右指合力</div>
      <div class="meter"><div class="meter-top"><span class="k">Fz (Normal)</span><span class="v" id="vRFz">0.0</span></div><div class="track"><div class="fill" id="bRFz" style="background:var(--amber)"></div></div></div>
      <div class="meter"><div class="meter-top"><span class="k">Fx (Shear)</span><span class="v" id="vRFx">0.0</span></div><div class="track"><div class="mid"></div><div class="fill" id="bRFx" style="background:var(--amber)"></div></div></div>
      <div class="meter"><div class="meter-top"><span class="k">Fy (Shear)</span><span class="v" id="vRFy">0.0</span></div><div class="track"><div class="mid"></div><div class="fill" id="bRFy" style="background:var(--amber)"></div></div></div>
    </div>
    <div class="hud-section">
      <div class="hud-label">Dual Imbalance · 偏载 |F_L − F_R|</div>
      <div class="big-imbalance">
        <span class="big-num" id="vDiff" style="color:var(--green)">0.0</span>
        <span style="font-size:11px;color:var(--muted)" id="vBetaTag">β(τ) 正常锚定</span>
      </div>
      <div class="track" style="height:10px"><div class="fill" id="bDiff" style="background:var(--green)"></div></div>
    </div>
    <div class="hud-section">
      <div class="hud-label">Display Scale · 显示量程</div>
      <div class="colorbar" id="colorbar"></div>
      <div class="cb-ticks"><span>0</span><span id="cbMid">80</span><span id="cbMax">160</span></div>
      <div class="slider-row"><span>Fz Max</span><input type="range" id="rangeFz" min="5" max="255" value="160" /><span id="lblFz">160</span></div>
      <div class="slider-row"><span>UI Gate</span><input type="range" id="rangeDz" min="0" max="5" step="0.5" value="0.5" /><span id="lblDz">0.5</span></div>
    </div>
  </div>

  <!-- RIGHT FINGER -->
  <div class="card right">
    <div class="card-head">
      <div>
        <div class="card-title"><span style="color:var(--amber)">●</span> RIGHT FINGER · 右夹爪</div>
        <div class="tag-sn" id="metaR">--</div>
      </div>
      <div class="orient-bar" id="orientR"></div>
    </div>
    <div class="viz-row">
      <div class="canvas-wrap"><canvas id="heatR" width="390" height="390"></canvas></div>
      <div class="iso-wrap"><div class="iso-label">3D RELIEF + SHEAR</div><canvas id="isoR" width="260" height="260"></canvas></div>
    </div>
    <div class="card-foot" id="footR">Fx: <b>0.0</b> · Fy: <b>0.0</b> · Fz: <b>0.0</b> · Peak: <b>0.0</b></div>
  </div>
</div>

<div class="card scope-card">
  <div class="scope-head">
    <div class="hud-label" style="margin:0">Live Multi-Channel Force Oscilloscope · 实时三维力波形</div>
    <div class="legend">
      <span><i class="swatch" style="background:var(--cyan)"></i>Left Fz</span>
      <span><i class="swatch" style="background:var(--amber)"></i>Right Fz</span>
      <span><i class="swatch" style="background:var(--coral)"></i>|F_L − F_R|</span>
      <span><i class="swatch" style="background:#7dd3fc;opacity:.6"></i>Left |Fxy|</span>
      <span><i class="swatch" style="background:#fde68a;opacity:.6"></i>Right |Fxy|</span>
    </div>
  </div>
  <canvas id="scopeCanvas" width="1280" height="190"></canvas>
</div>
<div class="toast" id="toast"></div>

<script>
const STOPS = {
  inferno: [[0,0,4],[40,11,84],[101,21,110],[159,42,99],[212,72,66],[245,125,21],[250,193,39],[252,255,164]],
  magma:   [[0,0,4],[34,17,80],[95,24,127],[152,45,128],[211,67,110],[248,118,92],[254,186,128],[252,253,191]],
  viridis: [[68,1,84],[71,44,122],[59,81,139],[44,113,142],[33,144,141],[39,173,129],[122,209,81],[253,231,37]],
  turbo:   [[48,18,59],[68,85,196],[37,164,227],[40,219,153],[163,245,59],[248,195,43],[239,92,22],[122,4,3]],
};
function sampleLUT(name, t) {
  const arr = STOPS[name] || STOPS.inferno;
  t = Math.max(0, Math.min(1, t));
  const x = t * (arr.length - 1);
  const i = Math.min(arr.length - 2, Math.floor(x));
  const f = x - i;
  const a = arr[i], b = arr[i+1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}
function updateColorbar() {
  const name = document.getElementById('cmapSel').value;
  const cols = STOPS[name].map(c => `rgb(${c[0]},${c[1]},${c[2]})`).join(',');
  document.getElementById('colorbar').style.background = `linear-gradient(90deg, ${cols})`;
}
let smooth = true, lastState = null;
const trails = { left: [], right: [] };
const HIST = 220;
const hist = { fzL: new Array(HIST).fill(0), fzR: new Array(HIST).fill(0), diff: new Array(HIST).fill(0), xyL: new Array(HIST).fill(0), xyR: new Array(HIST).fill(0) };

function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg; el.classList.add('show');
  setTimeout(() => el.classList.remove('show'), 1800);
}
async function post(url, body={}) {
  const r = await fetch(url, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body) });
  return r.json();
}
async function doTare() {
  toast('正在并行去皮，请勿触碰...');
  const r = await post('/api/tare');
  toast(r.ok ? '✓ 双指去皮完成' : '✗ 去皮失败，请检查传感器连接');
}
async function doSwap() {
  await post('/api/swap');
  trails.left = []; trails.right = [];
  toast('⇄ 已对调左右指');
}
function toggleSmooth() {
  smooth = !smooth;
  const b = document.getElementById('btnSmooth');
  b.classList.toggle('active', smooth);
  b.textContent = smooth ? '平滑热力图 [M]' : '原始 3×3 [M]';
}
async function toggleOrient(side, key) {
  if (!lastState) return;
  const cur = lastState[side].orientation;
  const payload = { side };
  payload[key] = key === 'rot90' ? (cur.rot90 + 1) % 4 : !cur[key];
  await post('/api/orient', payload);
}
function copyConfig() {
  if (!lastState) return;
  const cfg = {
    left: { port: lastState.left.port, serial_number: lastState.left.serial_number, ...lastState.left.orientation },
    right: { port: lastState.right.port, serial_number: lastState.right.serial_number, ...lastState.right.orientation },
  };
  const s = JSON.stringify(cfg, null, 2);
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(s).catch(() => window.prompt('复制以下配置 JSON:', s));
  } else {
    window.prompt('复制以下配置 JSON:', s);
  }
  console.log(s);
  toast('✓ 已复制左右指序列号与方向 JSON');
}
document.getElementById('cmapSel').addEventListener('change', updateColorbar);
document.getElementById('rangeFz').addEventListener('input', e => {
  const v = +e.target.value;
  document.getElementById('lblFz').textContent = v;
  document.getElementById('cbMax').textContent = v;
  document.getElementById('cbMid').textContent = Math.round(v/2);
});
document.getElementById('rangeDz').addEventListener('input', e => {
  document.getElementById('lblDz').textContent = e.target.value;
});
window.addEventListener('keydown', e => {
  if (e.key === 't' || e.key === 'T') doTare();
  if (e.key === 'x' || e.key === 'X') doSwap();
  if (e.key === 'm' || e.key === 'M') toggleSmooth();
});
updateColorbar();

// Catmull-Rom / bicubic-like smooth bilinear Gaussian sampling on 3x3 grid
function sampleGridSmooth(fz3, u, v) {
  // u, v in [0, 3], taxel centers at 0.5, 1.5, 2.5
  let num = 0, den = 0;
  const sigma2 = 0.42;
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      const dx = u - (c + 0.5), dy = v - (r + 0.5);
      const w = Math.exp(-(dx*dx + dy*dy) / sigma2);
      num += w * fz3[r][c]; den += w;
    }
  }
  return num / den;
}

function drawHeatmap(canvasId, data, trail, maxFz, dz, cmap) {
  const cv = document.getElementById(canvasId);
  const ctx = cv.getContext('2d');
  const S = cv.width;
  const g = data.grid.map(row => row.map(p => [
    Math.abs(p[0]) < dz ? 0 : p[0],
    Math.abs(p[1]) < dz ? 0 : p[1],
    Math.abs(p[2]) < dz ? 0 : p[2],
  ]));
  const fz3 = g.map(row => row.map(p => Math.max(0, p[2]) / maxFz));

  // Low-res raster (78x78) scaled up smoothly for crisp 60fps
  const R = smooth ? 78 : 3;
  const off = drawHeatmap._off || (drawHeatmap._off = document.createElement('canvas'));
  off.width = R; off.height = R;
  const octx = off.getContext('2d');
  const img = octx.createImageData(R, R);
  for (let y = 0; y < R; y++) {
    for (let x = 0; x < R; x++) {
      const val = smooth ? sampleGridSmooth(fz3, (x + 0.5) / R * 3, (y + 0.5) / R * 3) : fz3[y][x];
      const [r, gr, b] = sampleLUT(cmap, val);
      const idx = (y * R + x) * 4;
      img.data[idx] = r; img.data[idx+1] = gr; img.data[idx+2] = b; img.data[idx+3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = smooth;
  ctx.drawImage(off, 0, 0, S, S);

  // Subtle 3x3 grid
  const cell = S / 3;
  ctx.strokeStyle = 'rgba(255,255,255,0.18)';
  ctx.lineWidth = 1;
  for (let k = 1; k < 3; k++) {
    ctx.beginPath(); ctx.moveTo(k*cell, 0); ctx.lineTo(k*cell, S); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, k*cell); ctx.lineTo(S, k*cell); ctx.stroke();
  }

  // Taxel dots, Fz values, and glowing shear vector arrows
  const maxFxy = Math.max(4, maxFz * 0.5);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      const [fx, fy, fz] = g[r][c];
      const cx = (c + 0.5) * cell, cy = (r + 0.5) * cell;
      const rad = 4 + 11 * Math.min(1, Math.max(0, fz) / maxFz);
      ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI*2);
      ctx.strokeStyle = 'rgba(255,255,255,0.55)'; ctx.lineWidth = 1.4; ctx.stroke();

      const shear = Math.hypot(fx, fy);
      if (shear > 0.25) {
        const sc = (cell * 0.43) / maxFxy;
        const dx = Math.max(-cell*0.46, Math.min(cell*0.46, fx * sc));
        const dy = Math.max(-cell*0.46, Math.min(cell*0.46, -fy * sc));
        const ex = cx + dx, ey = cy + dy;
        const ang = Math.atan2(dy, dx), hl = 10;
        // Dark halo + bright shaft
        for (const [col, w] of [['rgba(0,0,0,0.75)', 5.5], ['#fef08a', 2.6]]) {
          ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = w; ctx.lineCap = 'round';
          ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(ex, ey); ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(ex, ey);
          ctx.lineTo(ex - hl*Math.cos(ang-0.45), ey - hl*Math.sin(ang-0.45));
          ctx.lineTo(ex - hl*Math.cos(ang+0.45), ey - hl*Math.sin(ang+0.45));
          ctx.closePath(); ctx.fill();
        }
      }

      // Taxel value pill
      ctx.font = '600 12px ui-monospace, monospace';
      const label = fz.toFixed(1);
      ctx.fillStyle = 'rgba(0,0,0,0.55)';
      ctx.fillText(label, c*cell + 10, r*cell + 23);
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(label, c*cell + 9, r*cell + 22);
    }
  }

  // CoP trail + crosshair
  if (data.contact) {
    const px = (data.cop[0] * 0.5 + 0.5) * (S - 28) + 14;
    const py = (data.cop[1] * 0.5 + 0.5) * (S - 28) + 14;
    trail.push([px, py]);
    if (trail.length > 22) trail.shift();
    for (let i = 1; i < trail.length; i++) {
      const a = i / trail.length;
      ctx.strokeStyle = `rgba(52,211,153,${a*0.9})`;
      ctx.lineWidth = 1.2 + 2.5 * a;
      ctx.beginPath(); ctx.moveTo(trail[i-1][0], trail[i-1][1]); ctx.lineTo(trail[i][0], trail[i][1]); ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(0,0,0,0.8)'; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.arc(px, py, 10, 0, Math.PI*2); ctx.stroke();
    ctx.strokeStyle = '#34d399'; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.arc(px, py, 10, 0, Math.PI*2); ctx.stroke();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(px-6,py); ctx.lineTo(px+6,py); ctx.moveTo(px,py-6); ctx.lineTo(px,py+6); ctx.stroke();
  } else {
    trail.length = 0;
  }
}

function drawIso(canvasId, data, maxFz, dz, cmap) {
  const cv = document.getElementById(canvasId);
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const proj = (x, y, z) => [W*0.5 + (x - y) * 34, H*0.64 + (x + y) * 18 - z];

  // Base pad plate
  const p0 = proj(-1.6,-1.6,0), p1 = proj(1.6,-1.6,0), p2 = proj(1.6,1.6,0), p3 = proj(-1.6,1.6,0);
  ctx.fillStyle = 'rgba(255,255,255,0.03)';
  ctx.strokeStyle = 'rgba(255,255,255,0.14)'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(...p0); ctx.lineTo(...p1); ctx.lineTo(...p2); ctx.lineTo(...p3); ctx.closePath();
  ctx.fill(); ctx.stroke();

  // Painter's order back-to-front
  const cells = [];
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) cells.push([r, c]);
  cells.sort((a,b) => (a[0]+a[1]) - (b[0]+b[1]));

  for (const [r, c] of cells) {
    const raw = data.grid[r][c];
    const fx = Math.abs(raw[0]) < dz ? 0 : raw[0];
    const fy = Math.abs(raw[1]) < dz ? 0 : raw[1];
    const fz = Math.abs(raw[2]) < dz ? 0 : Math.max(0, raw[2]);
    const t = Math.min(1, fz / maxFz);
    const h = 4 + t * 92;
    const x = c - 1, y = r - 1, s = 0.36;
    const [cr, cg, cb] = sampleLUT(cmap, Math.max(0.08, t));

    const b0 = proj(x-s,y+s,0), b1 = proj(x+s,y+s,0), b2 = proj(x+s,y-s,0);
    const t0 = proj(x-s,y-s,h), t1 = proj(x+s,y-s,h), t2 = proj(x+s,y+s,h), t3 = proj(x-s,y+s,h);

    // Left face
    ctx.fillStyle = `rgba(${cr*0.65|0},${cg*0.65|0},${cb*0.65|0},0.92)`;
    ctx.beginPath(); ctx.moveTo(...b0); ctx.lineTo(...b1); ctx.lineTo(...t2); ctx.lineTo(...t3); ctx.closePath(); ctx.fill();
    // Right face
    ctx.fillStyle = `rgba(${cr*0.48|0},${cg*0.48|0},${cb*0.48|0},0.92)`;
    ctx.beginPath(); ctx.moveTo(...b1); ctx.lineTo(...b2); ctx.lineTo(...t1); ctx.lineTo(...t2); ctx.closePath(); ctx.fill();
    // Top face
    ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
    ctx.strokeStyle = 'rgba(255,255,255,0.22)'; ctx.lineWidth = 0.8;
    ctx.beginPath(); ctx.moveTo(...t0); ctx.lineTo(...t1); ctx.lineTo(...t2); ctx.lineTo(...t3); ctx.closePath(); ctx.fill(); ctx.stroke();

    // 3D shear vector sticking out of pillar top
    if (Math.hypot(fx, fy) > 0.3) {
      const sc = 0.7 / Math.max(4, maxFz * 0.5);
      const tc = proj(x, y, h);
      const te = proj(x + fx*sc, y - fy*sc, h + 10);
      ctx.strokeStyle = '#fef08a'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(...tc); ctx.lineTo(...te); ctx.stroke();
      ctx.fillStyle = '#fef08a'; ctx.beginPath(); ctx.arc(...te, 2.6, 0, Math.PI*2); ctx.fill();
    }
  }
}

function setBar(idFill, idVal, val, maxAbs, signed=false, col=null) {
  const el = document.getElementById(idFill);
  document.getElementById(idVal).textContent = signed ? (val>=0?'+':'') + val.toFixed(1) : val.toFixed(1);
  if (col) el.style.background = col;
  if (signed) {
    const f = Math.max(-1, Math.min(1, val / maxAbs)) * 50;
    if (f >= 0) { el.style.left = '50%'; el.style.width = f + '%'; }
    else { el.style.left = (50 + f) + '%'; el.style.width = (-f) + '%'; }
  } else {
    el.style.left = '0%';
    el.style.width = (Math.max(0, Math.min(1, val / maxAbs)) * 100) + '%';
  }
}

function renderOrientButtons(elId, side, o) {
  const el = document.getElementById(elId);
  const sig = `${o.rot90}|${o.flip_x}|${o.flip_y}|${o.invert_fx}|${o.invert_fy}`;
  if (el.dataset.sig === sig) return;
  el.dataset.sig = sig;
  el.innerHTML = [
    ['rot90', `R${o.rot90*90}°`, o.rot90 !== 0],
    ['flip_x', 'FX↔', o.flip_x],
    ['flip_y', 'FY↕', o.flip_y],
    ['invert_fx', '−fx', o.invert_fx],
    ['invert_fy', '−fy', o.invert_fy],
  ].map(([k, txt, on]) => `<button class="${on?'on':''}" onclick="toggleOrient('${side}','${k}')">${txt}</button>`).join('');
}

function drawScope(maxSumZ) {
  const cv = document.getElementById('scopeCanvas');
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const padL = 44, padR = 14, padT = 12, padB = 14;
  const pw = W - padL - padR, ph = H - padT - padB;

  ctx.font = '11px ui-monospace, monospace';
  for (const frac of [0, 0.25, 0.5, 0.75, 1]) {
    const y = padT + ph * (1 - frac);
    ctx.strokeStyle = 'rgba(255,255,255,0.06)'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL+pw, y); ctx.stroke();
    if (frac === 0 || frac === 0.5 || frac === 1) {
      ctx.fillStyle = '#64748b';
      ctx.fillText((maxSumZ * frac).toFixed(0), 6, y + 4);
    }
  }
  const drawLine = (arr, color, width, alpha=1) => {
    ctx.save(); ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = width;
    ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = padL + (i / (arr.length - 1)) * pw;
      const y = padT + ph * (1 - Math.max(0, Math.min(1, arr[i] / maxSumZ)));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke(); ctx.restore();
  };
  drawLine(hist.xyL, '#7dd3fc', 1.4, 0.55);
  drawLine(hist.xyR, '#fde68a', 1.4, 0.55);
  drawLine(hist.diff, '#fb7185', 2.2, 0.95);
  drawLine(hist.fzL, '#38bdf8', 2.4, 1.0);
  drawLine(hist.fzR, '#fbbf24', 2.4, 1.0);
}

async function tick() {
  try {
    const r = await fetch('/api/state', { cache: 'no-store' });
    const st = await r.json();
    lastState = st;
    const maxFz = +document.getElementById('rangeFz').value;
    const dz = +document.getElementById('rangeDz').value;
    const cmap = document.getElementById('cmapSel').value;

    document.getElementById('dotL').classList.toggle('ok', st.left.fresh);
    document.getElementById('dotR').classList.toggle('ok', st.right.fresh);
    document.getElementById('statL').textContent = `L: ${st.left.fps.toFixed(0)}Hz · err ${st.left.lrc_errors}`;
    document.getElementById('statR').textContent = `R: ${st.right.fps.toFixed(0)}Hz · err ${st.right.lrc_errors}`;
    document.getElementById('metaL').textContent = `${st.left.port}  (SN: ${st.left.serial_number || 'mock'})`;
    document.getElementById('metaR').textContent = `${st.right.port}  (SN: ${st.right.serial_number || 'mock'})`;
    renderOrientButtons('orientL', 'left', st.left.orientation);
    renderOrientButtons('orientR', 'right', st.right.orientation);

    drawHeatmap('heatL', st.left, trails.left, maxFz, dz, cmap);
    drawHeatmap('heatR', st.right, trails.right, maxFz, dz, cmap);
    drawIso('isoL', st.left, maxFz, dz, cmap);
    drawIso('isoR', st.right, maxFz, dz, cmap);

    const rl = st.left.resultant, rr = st.right.resultant;
    document.getElementById('footL').innerHTML = `<span>Fx: <b>${rl[0].toFixed(1)}</b> · Fy: <b>${rl[1].toFixed(1)}</b> · Fz: <b>${rl[2].toFixed(1)}</b></span><span>Peak: <b>${st.left.peak_fz.toFixed(1)}</b></span>`;
    document.getElementById('footR').innerHTML = `<span>Fx: <b>${rr[0].toFixed(1)}</b> · Fy: <b>${rr[1].toFixed(1)}</b> · Fz: <b>${rr[2].toFixed(1)}</b></span><span>Peak: <b>${st.right.peak_fz.toFixed(1)}</b></span>`;

    const maxSumZ = maxFz * 5, maxSumXY = maxFz * 2.5;
    setBar('bLFz', 'vLFz', rl[2], maxSumZ);
    setBar('bLFx', 'vLFx', rl[0], maxSumXY, true);
    setBar('bLFy', 'vLFy', rl[1], maxSumXY, true);
    setBar('bRFz', 'vRFz', rr[2], maxSumZ);
    setBar('bRFx', 'vRFx', rr[0], maxSumXY, true);
    setBar('bRFy', 'vRFy', rr[1], maxSumXY, true);

    const dn = st.diff_norm;
    const dCol = dn < maxSumZ*0.18 ? '#34d399' : (dn < maxSumZ*0.40 ? '#fbbf24' : '#fb7185');
    document.getElementById('vDiff').textContent = dn.toFixed(1);
    document.getElementById('vDiff').style.color = dCol;
    document.getElementById('vBetaTag').textContent = dn < maxSumZ*0.18 ? 'β(τ) 正常锚定' : (dn < maxSumZ*0.40 ? 'β(τ) 轻度偏载放松' : 'β(τ) 卡阻/强偏载');
    const bd = document.getElementById('bDiff');
    bd.style.background = dCol;
    bd.style.width = (Math.min(1, dn / (maxSumZ * 0.65)) * 100) + '%';

    hist.fzL.push(Math.max(0, rl[2])); hist.fzL.shift();
    hist.fzR.push(Math.max(0, rr[2])); hist.fzR.shift();
    hist.diff.push(dn); hist.diff.shift();
    hist.xyL.push(Math.hypot(rl[0], rl[1])); hist.xyL.shift();
    hist.xyR.push(Math.hypot(rr[0], rr[1])); hist.xyR.shift();
    drawScope(maxSumZ);
  } catch (e) {}
  setTimeout(tick, 22);
}
tick();
</script>
</body>
</html>
"""


def run_web_visualizer(dual: DualPaxiniTactile, host: str = "127.0.0.1", port: int = 8765) -> None:
    html_bytes = _WEB_HTML.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return  # keep terminal clean

        def _send_json(self, payload: dict, status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif path == "/api/state":
                self._send_json(dual.json_state())
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if path == "/api/tare":
                ok = dual.tare_both(duration=0.6)
                self._send_json({"ok": ok})
            elif path == "/api/swap":
                lp, rp = dual.swap_sides()
                self._send_json({"ok": True, "left": lp, "right": rp})
            elif path == "/api/orient":
                side = body.get("side")
                sensor = dual.left if side == "left" else dual.right
                orient = sensor.set_orientation(
                    rot90=body.get("rot90"),
                    flip_x=body.get("flip_x"),
                    flip_y=body.get("flip_y"),
                    invert_fx=body.get("invert_fx"),
                    invert_fy=body.get("invert_fy"),
                )
                self._send_json({"ok": True, "side": side, "orientation": orient})
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    print(f"\n[LIVE] Dual Paxini 3D Tactile Studio running at: {url}", flush=True)
    print("       Press Ctrl+C to stop.\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


# ─────────────────────────────────────────────────────────────────────────────
# Native OpenCV Dark-Mode Dashboard (--backend cv2, optional)
# ─────────────────────────────────────────────────────────────────────────────

def render_cv2_finger_heatmap(
    sample: Optional[TactileSample],
    trail: deque,
    cmap: int,
    *,
    heat_size: int = 324,
    max_fz: float = 160.0,
    max_fxy: float = 15.0,
    smooth: bool = True,
    ui_deadzone: float = 0.5,
) -> np.ndarray:
    """Reusable BGR heatmap renderer (also handy for pushing to Rerun during RL!)."""
    import cv2

    cell = heat_size // 3
    if sample is None:
        grid = np.zeros((3, 3, 3), dtype=np.float32)
    else:
        grid = sample.grid.copy()
        grid = np.where(np.abs(grid) < ui_deadzone, 0.0, grid)

    fz = np.clip(grid[..., 2], 0.0, max_fz) / max(max_fz, 1e-3)
    interp = cv2.INTER_CUBIC if smooth else cv2.INTER_NEAREST
    fz_up = np.clip(cv2.resize(fz, (heat_size, heat_size), interpolation=interp), 0.0, 1.0)
    if smooth:
        fz_up = cv2.GaussianBlur(fz_up, (0, 0), sigmaX=7.0)
    img = cv2.applyColorMap((fz_up * 255).astype(np.uint8), cmap)

    overlay = img.copy()
    for k in (1, 2):
        cv2.line(overlay, (k * cell, 0), (k * cell, heat_size), (220, 220, 220), 1, cv2.LINE_AA)
        cv2.line(overlay, (0, k * cell), (heat_size, k * cell), (220, 220, 220), 1, cv2.LINE_AA)
    img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)

    for r in range(3):
        for c in range(3):
            cx = c * cell + cell // 2
            cy = r * cell + cell // 2
            fx, fy, val_z = float(grid[r, c, 0]), float(grid[r, c, 1]), float(grid[r, c, 2])
            rad = int(3 + 8 * np.clip(val_z / max(max_fz, 1e-3), 0.0, 1.0))
            cv2.circle(img, (cx, cy), rad, (255, 255, 255), 1, cv2.LINE_AA)
            if math.hypot(fx, fy) > 0.3:
                sc = (cell * 0.44) / max(max_fxy, 1e-3)
                dx = int(np.clip(fx * sc, -cell * 0.46, cell * 0.46))
                dy = int(np.clip(-fy * sc, -cell * 0.46, cell * 0.46))
                cv2.arrowedLine(img, (cx, cy), (cx + dx, cy + dy), (15, 15, 15), 4, cv2.LINE_AA, tipLength=0.32)
                cv2.arrowedLine(img, (cx, cy), (cx + dx, cy + dy), (255, 250, 190), 2, cv2.LINE_AA, tipLength=0.32)
            txt = f"{val_z:.1f}"
            cv2.putText(img, txt, (c * cell + 7, r * cell + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 2, cv2.LINE_AA)
            cv2.putText(img, txt, (c * cell + 7, r * cell + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)

    if sample is not None and sample.contact:
        px = int((sample.cop[0] * 0.5 + 0.5) * (heat_size - 20) + 10)
        py = int((sample.cop[1] * 0.5 + 0.5) * (heat_size - 20) + 10)
        trail.append((px, py))
        pts = list(trail)
        for i in range(1, len(pts)):
            a = i / len(pts)
            col = (int(90 + 165 * a), int(245 * a), int(90 + 165 * a))
            cv2.line(img, pts[i - 1], pts[i], col, max(1, int(3 * a)), cv2.LINE_AA)
        cv2.circle(img, (px, py), 9, (15, 15, 15), 3, cv2.LINE_AA)
        cv2.circle(img, (px, py), 9, (120, 255, 160), 2, cv2.LINE_AA)
        cv2.drawMarker(img, (px, py), (255, 255, 255), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
    else:
        trail.clear()
    return img


def run_cv2_visualizer(dual: DualPaxiniTactile, max_fz: float = 160.0, max_fxy: float = 20.0) -> None:
    import cv2

    cmaps = [
        ("INFERNO", cv2.COLORMAP_INFERNO),
        ("TURBO", cv2.COLORMAP_TURBO),
        ("MAGMA", cv2.COLORMAP_MAGMA),
        ("VIRIDIS", cv2.COLORMAP_VIRIDIS),
    ]
    cmap_idx, smooth, shot_idx = 0, True, 0
    bg, card, border = (20, 14, 12), (36, 24, 20), (70, 62, 56)
    text, muted = (242, 242, 242), (160, 152, 145)
    cyan, amber, coral, green, red = (248, 189, 56), (36, 191, 251), (133, 113, 251), (153, 211, 52), (90, 90, 245)

    heat, pad = 324, 16
    card_w, hud_w = heat + 28, 264
    w = pad * 4 + card_w * 2 + hud_w
    head_h, row_h, scope_h, foot_h = 50, heat + 68, 165, 26
    h = head_h + pad + row_h + pad + scope_h + foot_h
    trail_l: deque = deque(maxlen=16)
    trail_r: deque = deque(maxlen=16)
    scope = {k: deque([0.0] * 180, maxlen=180) for k in ("fz_l", "fz_r", "fxy_l", "fxy_r", "diff")}

    def draw_bar(canvas, x, y, bw, bh, val, max_abs, col, label, signed=False):
        cv2.putText(canvas, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.40, muted, 1, cv2.LINE_AA)
        v_txt = f"{val:+5.1f}" if signed else f"{val:5.1f}"
        cv2.putText(canvas, v_txt, (x + bw - 46, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.40, text, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), (48, 42, 38), -1)
        if signed:
            mid = x + bw // 2
            cv2.line(canvas, (mid, y), (mid, y + bh), (100, 92, 86), 1)
            fill = int(np.clip(val / max_abs, -1.0, 1.0) * (bw // 2))
            x1, x2 = (mid, mid + fill) if fill >= 0 else (mid + fill, mid)
            cv2.rectangle(canvas, (x1, y + 1), (x2, y + bh - 1), col, -1)
        else:
            fill = int(np.clip(val / max_abs, 0.0, 1.0) * bw)
            cv2.rectangle(canvas, (x, y + 1), (x + fill, y + bh - 1), col, -1)
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), border, 1)

    win = "Paxini MC-M2020-Elite | Dual 3D Tactile Monitor"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    try:
        while True:
            t0 = time.monotonic()
            sl, sr = dual.left.latest_sample, dual.right.latest_sample
            stl, str_ = dual.left.stats(), dual.right.stats()
            cname, cid = cmaps[cmap_idx]
            canvas = np.full((h, w, 3), bg, dtype=np.uint8)

            cv2.rectangle(canvas, (0, 0), (w, head_h), (28, 22, 18), -1)
            cv2.line(canvas, (0, head_h), (w, head_h), border, 1)
            cv2.putText(canvas, "PAXINI 3D TACTILE MONITOR", (pad, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.70, text, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"{'SMOOTH' if smooth else 'RAW 3x3'} | {cname}", (365, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.45, amber, 1, cv2.LINE_AA)
            for bx, tag, s, st in [(w - 320, "L", sl, stl), (w - 165, "R", sr, str_)]:
                ok = s is not None and s.is_fresh(0.25)
                cv2.circle(canvas, (bx, 26), 6, green if ok else red, -1, cv2.LINE_AA)
                cv2.putText(canvas, f"{tag}: {st['fps']:4.0f}Hz  err:{st['lrc_errors']}", (bx + 14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, text if ok else red, 1, cv2.LINE_AA)

            y0 = head_h + pad
            x_left, x_hud, x_right = pad, pad * 2 + card_w, pad * 3 + card_w + hud_w
            for cx0, title, s, st, trail, accent in [
                (x_left, f"LEFT  ({st_sn(stl)})", sl, stl, trail_l, cyan),
                (x_right, f"RIGHT ({st_sn(str_)})", sr, str_, trail_r, amber),
            ]:
                cv2.rectangle(canvas, (cx0, y0), (cx0 + card_w, y0 + row_h), card, -1)
                cv2.rectangle(canvas, (cx0, y0), (cx0 + card_w, y0 + row_h), border, 1)
                cv2.rectangle(canvas, (cx0, y0), (cx0 + card_w, y0 + 4), accent, -1)
                cv2.putText(canvas, title, (cx0 + 14, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, text, 1, cv2.LINE_AA)
                hm = render_cv2_finger_heatmap(s, trail, cid, heat_size=heat, max_fz=max_fz, max_fxy=max_fxy, smooth=smooth)
                canvas[y0 + 38 : y0 + 38 + heat, cx0 + 14 : cx0 + 14 + heat] = hm
                res = s.resultant if s is not None else np.zeros(3)
                peak = float(s.grid[..., 2].max()) if s is not None else 0.0
                cv2.putText(canvas, f"Fx={res[0]:+5.1f}  Fy={res[1]:+5.1f}  Fz={res[2]:5.1f} | Peak={peak:4.1f}", (cx0 + 14, y0 + row_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.37, muted, 1, cv2.LINE_AA)

            cv2.rectangle(canvas, (x_hud, y0), (x_hud + hud_w, y0 + row_h), card, -1)
            cv2.rectangle(canvas, (x_hud, y0), (x_hud + hud_w, y0 + row_h), border, 1)
            cv2.putText(canvas, "3D FORCE & IMBALANCE", (x_hud + 16, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, text, 1, cv2.LINE_AA)
            rl = sl.resultant if sl is not None else np.zeros(3)
            rr = sr.resultant if sr is not None else np.zeros(3)
            diff_mag = float(np.linalg.norm(rl - rr))
            msz, msxy = max_fz * 5.0, max_fxy * 4.0
            bx, bw = x_hud + 16, hud_w - 32
            draw_bar(canvas, bx, y0 + 62, bw, 13, float(rl[2]), msz, cyan, "Left  Fz (normal)")
            draw_bar(canvas, bx, y0 + 96, bw, 13, float(rl[0]), msxy, cyan, "Left  Fx (shear)", True)
            draw_bar(canvas, bx, y0 + 130, bw, 13, float(rl[1]), msxy, cyan, "Left  Fy (shear)", True)
            cv2.line(canvas, (bx, y0 + 156), (bx + bw, y0 + 156), border, 1)
            draw_bar(canvas, bx, y0 + 184, bw, 13, float(rr[2]), msz, amber, "Right Fz (normal)")
            draw_bar(canvas, bx, y0 + 218, bw, 13, float(rr[0]), msxy, amber, "Right Fx (shear)", True)
            draw_bar(canvas, bx, y0 + 252, bw, 13, float(rr[1]), msxy, amber, "Right Fy (shear)", True)
            cv2.line(canvas, (bx, y0 + 278), (bx + bw, y0 + 278), border, 1)
            dcol = green if diff_mag < msz * 0.2 else (amber if diff_mag < msz * 0.45 else coral)
            draw_bar(canvas, bx, y0 + 306, bw, 16, diff_mag, msz * 0.7, dcol, "Imbalance |F_L - F_R|")
            grad = np.linspace(0, 255, bw, dtype=np.uint8)[None, :]
            canvas[y0 + 346 : y0 + 358, bx : bx + bw] = cv2.applyColorMap(np.repeat(grad, 12, axis=0), cid)
            cv2.putText(canvas, f"0        Fz Scale        {max_fz:.0f}", (bx, y0 + 374), cv2.FONT_HERSHEY_SIMPLEX, 0.36, muted, 1, cv2.LINE_AA)

            scope["fz_l"].append(float(rl[2]))
            scope["fz_r"].append(float(rr[2]))
            scope["fxy_l"].append(float(math.hypot(rl[0], rl[1])))
            scope["fxy_r"].append(float(math.hypot(rr[0], rr[1])))
            scope["diff"].append(diff_mag)
            sy0, sw = y0 + row_h + pad, w - pad * 2
            cv2.rectangle(canvas, (pad, sy0), (pad + sw, sy0 + scope_h), card, -1)
            cv2.rectangle(canvas, (pad, sy0), (pad + sw, sy0 + scope_h), border, 1)
            px0, py0, pw, ph = pad + 48, sy0 + 28, sw - 64, scope_h - 42
            for frac in (0.0, 0.5, 1.0):
                gy = int(py0 + ph * (1.0 - frac))
                cv2.line(canvas, (px0, gy), (px0 + pw, gy), (50, 44, 40), 1)
                cv2.putText(canvas, f"{msz * frac:4.0f}", (pad + 8, gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, muted, 1, cv2.LINE_AA)
            for key, col, thick in [("fz_l", cyan, 2), ("fz_r", amber, 2), ("diff", coral, 2), ("fxy_l", (180, 145, 70), 1), ("fxy_r", (65, 130, 175), 1)]:
                vals = np.asarray(scope[key], dtype=np.float32)
                xs_p = np.linspace(px0, px0 + pw, len(vals)).astype(np.int32)
                ys_p = (py0 + ph * (1.0 - np.clip(vals / msz, 0.0, 1.0))).astype(np.int32)
                cv2.polylines(canvas, [np.stack([xs_p, ys_p], axis=1).reshape(-1, 1, 2)], False, col, thick, cv2.LINE_AA)

            cv2.putText(canvas, "Keys: [t] Tare  [x] Swap L/R  [m] Smooth/3x3  [c] Colormap  [s] Shot  [q/Esc] Quit", (pad, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, muted, 1, cv2.LINE_AA)
            cv2.imshow(win, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("t"):
                dual.tare_both(duration=0.6)
            elif key == ord("x"):
                dual.swap_sides()
                trail_l.clear()
                trail_r.clear()
            elif key == ord("m"):
                smooth = not smooth
            elif key == ord("c"):
                cmap_idx = (cmap_idx + 1) % len(cmaps)
            elif key == ord("s"):
                fname = f"tactile_shot_{shot_idx:03d}.png"
                cv2.imwrite(fname, canvas)
                shot_idx += 1
                print(f"Saved {fname}")
            dt = time.monotonic() - t0
            if dt < 0.02:
                time.sleep(0.02 - dt)
    finally:
        cv2.destroyAllWindows()


def st_sn(st: dict) -> str:
    return str(st.get("serial_number") or st.get("port") or "mock")


def _auto_resolve_ports(args) -> Tuple[str, str, str, str]:
    """Return (left_port, left_sn, right_port, right_sn)."""
    if args.mock:
        return "mock://left", "MOCK-L", "mock://right", "MOCK-R"
    ports = list_paxini_ports()
    by_dev = {p["device"]: p["serial_number"] for p in ports}
    left_port = resolve_port_by_serial(args.left_sn) if args.left_sn else args.left
    right_port = resolve_port_by_serial(args.right_sn) if args.right_sn else args.right
    if not left_port or not right_port:
        ch343 = [p for p in ports if p["is_ch343"] == "1"] or ports
        if len(ch343) < 2:
            raise RuntimeError(f"Expected 2 Paxini USB serial ports, found: {ports}")
        left_port = left_port or ch343[0]["device"]
        right_port = right_port or ch343[1]["device"]
    if left_port == right_port:
        raise ValueError(f"Left and right ports cannot be identical: {left_port}")
    return left_port, by_dev.get(left_port, args.left_sn or ""), right_port, by_dev.get(right_port, args.right_sn or "")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Dual Paxini MC-M2020-Elite reader & live 3D visualizer")
    ap.add_argument("--config", default="", help="Optional calibrated JSONC config (e.g. configs/tactile_paxini_so101.json)")
    ap.add_argument("--left", default="", help="Left finger serial port (auto-detected if omitted)")
    ap.add_argument("--right", default="", help="Right finger serial port (auto-detected if omitted)")
    ap.add_argument("--left-sn", default="", help="Left finger USB serial number (e.g. 5AA9025858)")
    ap.add_argument("--right-sn", default="", help="Right finger USB serial number (e.g. 5AA9026104)")
    ap.add_argument("--sensor-id", type=int, default=1)
    ap.add_argument("--baudrate", type=int, default=921600)
    ap.add_argument("--poll-hz", type=float, default=100.0)
    ap.add_argument("--scale-xy", type=float, default=1.0, help="LSB scale for Fx/Fy (check datasheet, e.g. 0.1)")
    ap.add_argument("--scale-z", type=float, default=1.0, help="LSB scale for Fz (check datasheet, e.g. 0.1)")
    ap.add_argument("--max-fz", type=float, default=160.0)
    ap.add_argument("--max-fxy", type=float, default=20.0)
    ap.add_argument("--backend", choices=("auto", "web", "cv2", "none"), default="auto")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--check", action="store_true", help="Verify both sensors, tare, print snapshot, and exit")
    ap.add_argument("--mock", action="store_true", help="Run with synthetic 3D contact waves (no hardware)")
    args = ap.parse_args()

    left_orient: Dict[str, object] = {}
    right_orient: Dict[str, object] = {}
    if args.config:
        from pathlib import Path
        import re

        raw_txt = Path(args.config).expanduser().read_text(encoding="utf-8")
        # Strip // line comments and /* */ block comments outside quotes
        cleaned = re.sub(r'("(?:\\.|[^"\\])*")|//[^\n]*|/\*.*?\*/', lambda m: m.group(1) or "", raw_txt, flags=re.S)
        cfg_data = json.loads(cleaned)
        lc = cfg_data.get("left", {})
        rc = cfg_data.get("right", {})
        args.left_sn = args.left_sn or str(lc.get("serial_number", ""))
        args.right_sn = args.right_sn or str(rc.get("serial_number", ""))
        args.left = args.left or str(lc.get("port", ""))
        args.right = args.right or str(rc.get("port", ""))
        args.sensor_id = int(cfg_data.get("sensor_id", args.sensor_id))
        args.baudrate = int(cfg_data.get("baudrate", args.baudrate))
        args.poll_hz = float(cfg_data.get("poll_hz", args.poll_hz))
        args.scale_xy = float(cfg_data.get("scale_xy", args.scale_xy))
        args.scale_z = float(cfg_data.get("scale_z", args.scale_z))
        for key in ("rot90", "flip_x", "flip_y", "invert_fx", "invert_fy", "rotate_shear_with_rot90"):
            if key in lc:
                left_orient[key] = lc[key]
            if key in rc:
                right_orient[key] = rc[key]

    lp, lsn, rp, rsn = _auto_resolve_ports(args)
    left = PaxiniTactileSensor(
        lp, name="left", serial_number=lsn, baudrate=args.baudrate, sensor_id=args.sensor_id,
        poll_hz=args.poll_hz, scale_xy=args.scale_xy, scale_z=args.scale_z, mock=args.mock, mock_phase=0.0,
        **left_orient,
    )
    right = PaxiniTactileSensor(
        rp, name="right", serial_number=rsn, baudrate=args.baudrate, sensor_id=args.sensor_id,
        poll_hz=args.poll_hz, scale_xy=args.scale_xy, scale_z=args.scale_z, mock=args.mock, mock_phase=1.3,
        **right_orient,
    )
    dual = DualPaxiniTactile(left, right)
    try:
        time.sleep(0.35)
        ok = True if args.mock else dual.tare_both(duration=0.6)
        if args.check:
            time.sleep(0.25)
            feat = dual.read_rl_features()
            print(f"[CHECK] tare_ok={ok}  fresh={feat['fresh']}")
            print(f"  LEFT : {dual.left.stats()}")
            print(f"  RIGHT: {dual.right.stats()}")
            print(f"  shapes: grid={feat['tactile_grid'].shape} flat={feat['tactile_flat'].shape} physics={feat['tactile_physics'].shape}")
            print(f"  diff_norm={feat['diff_norm']:.3f}  peak_fz={feat['peak_fz']:.3f}")
            raise SystemExit(0 if (ok and feat["fresh"]) else 1)

        backend = args.backend
        if backend == "auto":
            backend = "web"  # richest UI + zero GUI library issues across macOS/Linux
        if backend == "web":
            run_web_visualizer(dual, host=args.host, port=args.port)
        elif backend == "cv2":
            run_cv2_visualizer(dual, max_fz=args.max_fz, max_fxy=args.max_fxy)
        else:
            while True:
                feat = dual.read_rl_features()
                p = feat["tactile_physics"]
                print(
                    f"\r[L] Fx={p[0]:+5.1f} Fy={p[1]:+5.1f} Fz={p[2]:5.1f}  ||  "
                    f"[R] Fx={p[3]:+5.1f} Fy={p[4]:+5.1f} Fz={p[5]:5.1f}  ||  "
                    f"|L-R|={feat['diff_norm']:5.1f}",
                    end="", flush=True,
                )
                time.sleep(0.05)
    finally:
        dual.close()


if __name__ == "__main__":
    main()
