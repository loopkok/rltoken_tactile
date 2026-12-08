"""Unit & loopback integration tests for remote π0.5 + Stage-1 TCP client/server."""
from __future__ import annotations

import json
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
LEROBOT_SRC = REPO_ROOT / "lerobot" / "src"
for _p in (str(SCRIPTS_DIR), str(LEROBOT_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rlt_remote_pi05 as rp  # noqa: E402


def _start_mock_server(infer_handler, hello_meta=None):
    meta = {
        "mode": "rlt",
        "pi05_path": "/work/mock/pi05",
        "rlt_checkpoint": "/work/mock/stage1.pt",
        "tokenizer_name": "/work/mock/tokenizer",
        "checkpoint_image_features": ["observation.images.top", "observation.images.wrist"],
        "image_resolution": [224, 224],
        "chunk_size": 50,
        "max_action_dim": 32,
        "max_state_dim": 32,
        "tokenizer_max_length": 200,
        "state_dim": 6,
        "action_dim": 6,
        "rlt_hidden_dim": 64,
        "rlt_architecture": "vt_paper_v1",
        "is_vt_stage1": True,
        "stage1_config": {"rlt_hidden_dim": 64, "vlm_hidden_dim": 64},
        "stage1_provenance": {"checkpoint_path": "/work/mock/stage1.pt", "rlt_architecture": "vt_paper_v1"},
        "runtime_compatibility_digest": None,
        "stats": {
            "observation.state": {"q01": [-90.0] * 6, "q99": [90.0] * 6},
            "action": {"q01": [-90.0] * 6, "q99": [90.0] * 6},
        },
        "stats_source": "/work/mock/stats.json",
        "dtype": "bfloat16",
        "device": "cuda:0",
    }
    if hello_meta:
        meta.update(hello_meta)
    srv = rp.RemotePI05Server("127.0.0.1", 0, hello_metadata=meta, infer_handler=infer_handler)
    port = srv.start_listening()
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, port, th


def test_parse_remote_url_variants():
    assert rp.parse_remote_url("tcp://127.0.0.1:18090") == ("127.0.0.1", 18090)
    assert rp.parse_remote_url("127.0.0.1:18090") == ("127.0.0.1", 18090)
    assert rp.parse_remote_url("tcp://[::1]:18090/") == ("::1", 18090)
    with pytest.raises(ValueError):
        rp.parse_remote_url("http://127.0.0.1:18090")
    with pytest.raises(ValueError):
        rp.parse_remote_url("127.0.0.1")
    with pytest.raises(ValueError):
        rp.parse_remote_url("tcp://127.0.0.1:99999")


def test_frame_roundtrip_and_bad_magic():
    s1, s2 = socket.socketpair()
    try:
        hdr = {"op": "infer", "task": "insert tube", "num": 42}
        blobs = {"a": b"\x00\x01\x02hello", "b": b""}
        n_tx = rp.send_frame(s1, hdr, blobs)
        got_hdr, got_blobs, n_rx = rp.recv_frame(s2)
        assert n_tx == n_rx
        assert got_hdr["op"] == "infer"
        assert got_hdr["task"] == "insert tube"
        assert got_hdr["v"] == rp.PROTOCOL_VERSION
        assert got_blobs == blobs

        # Corrupt magic must raise RemotePI05ProtocolError
        s1.sendall(b"BAD!\x00\x00\x00\x02{}")
        with pytest.raises(rp.RemotePI05ProtocolError):
            rp.recv_frame(s2)
    finally:
        s1.close()
        s2.close()


def test_resize_with_pad_centered_and_codecs():
    # 480x640 -> ratio=640/224, resized=168x224, centered vertical black bars [0:28] and [196:224]
    img = np.full((480, 640, 3), 200, dtype=np.uint8)
    padded = rp.resize_with_pad_np(img, 224, 224)
    assert padded.shape == (224, 224, 3) and padded.dtype == np.uint8
    assert np.all(padded[:28] == 0)
    assert np.all(padded[196:] == 0)
    assert np.all(padded[28:196] == 200)

    # Raw codec is bit-exact
    raw_bytes, codec, shape = rp.encode_rgb_image(img, target_hw=(224, 224), jpeg_quality=0)
    assert codec == "raw" and shape == [224, 224, 3]
    dec_raw = rp.decode_rgb_image(raw_bytes, codec, shape)
    np.testing.assert_array_equal(dec_raw, padded)

    # JPEG codec preserves RGB channel order (red must stay red, not swap to blue!)
    if rp.cv2 is not None:
        red = np.zeros((480, 640, 3), dtype=np.uint8)
        red[:, :, 0] = 240
        jbytes, jcodec, jshape = rp.encode_rgb_image(red, target_hw=(224, 224), jpeg_quality=95)
        assert jcodec == "jpeg" and jshape == [224, 224, 3]
        dec_j = rp.decode_rgb_image(jbytes, jcodec, jshape)
        assert dec_j[112, 112, 0] > 220 and dec_j[112, 112, 2] < 20


def test_resize_with_pad_matches_lerobot_torch():
    torch = pytest.importorskip("torch")
    from lerobot.policies.common.vla_utils import resize_with_pad_torch

    rng = np.random.default_rng(7)
    img = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    np_out = rp.resize_with_pad_np(img, 224, 224)
    t_in = torch.from_numpy(img).unsqueeze(0).float() / 255.0
    t_out = (resize_with_pad_torch(t_in, 224, 224)[0].numpy() * 255.0)
    assert np_out.shape == t_out.shape
    # Black border regions match exactly
    np.testing.assert_array_equal(np_out[:28], 0)
    np.testing.assert_array_equal(t_out[:28], 0)
    np.testing.assert_array_equal(np_out[196:], 0)
    np.testing.assert_array_equal(t_out[196:], 0)
    # Interior bilinear values agree closely (<2 uint8 levels mean diff)
    assert np.mean(np.abs(np_out[28:196].astype(np.float32) - t_out[28:196])) < 2.0


def test_loopback_server_client_full_and_skip_diffusion_and_threads():
    seen_calls = []
    lock = threading.Lock()

    def handler(req):
        with lock:
            seen_calls.append({
                "task": req["task"],
                "img_keys": sorted(req["images"].keys()),
                "shapes": {k: v.shape for k, v in req["images"].items()},
                "has_tac": req["tactile"] is not None,
                "skip": req["raw_actions_for_embedding"] is not None,
                "delay": req["inference_delay"],
            })
        s = req["state"]
        tac_sum = float(req["tactile"].sum()) if req["tactile"] is not None else 0.0
        if req["raw_actions_for_embedding"] is not None:
            raw_a = req["raw_actions_for_embedding"]
            skipped = True
        else:
            raw_a = np.tile(s[None, None, :], (1, 50, 1)).astype(np.float32) + 1.0
            skipped = False
        z = np.full((1, 64), float(s[0]) + 0.01 * tac_sum, dtype=np.float32)
        return raw_a, z, skipped

    srv, port, th = _start_mock_server(handler)
    try:
        url = f"tcp://127.0.0.1:{port}"
        with rp.RemotePI05Client(url, timeout_s=3.0, jpeg_quality=95 if rp.cv2 else 0, log_every_n=0) as cli:
            assert cli.ping() >= 0.0
            meta = cli.hello()
            assert meta["mode"] == "rlt"
            assert meta["image_resolution"] == [224, 224]
            assert meta["is_vt_stage1"] is True

            imgs = {
                "observation.images.top": np.zeros((480, 640, 3), dtype=np.uint8),
                "observation.images.wrist": np.full((480, 640, 3), 128, dtype=np.uint8),
            }
            state = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)
            tac = np.ones((54,), dtype=np.float32) * 2.0

            # 1) Full diffusion call with tactile + RTC metadata
            raw_a, z_rl, info = cli.infer_numpy(
                images_by_feature=imgs,
                state=state,
                task="Pick up tube",
                tactile=tac,
                prev_chunk_left_over=np.zeros((1, 40, 6), dtype=np.float32),
                inference_delay=2,
                rtc_execution_horizon=10,
            )
            assert raw_a.shape == (1, 50, 6) and z_rl.shape == (1, 64)
            assert info["diffusion_skipped"] is False
            np.testing.assert_allclose(raw_a[0, 0], state + 1.0, atol=1e-5)
            np.testing.assert_allclose(z_rl[0, 0], 1.0 + 0.01 * 108.0, atol=1e-2)  # fp16 wire precision

            # 2) Replay materialization / cached-chunk skip-diffusion path
            cached = np.ones((1, 40, 6), dtype=np.float32) * 7.5
            raw_a2, z_rl2, info2 = cli.infer_numpy(
                images_by_feature=imgs,
                state=state,
                task="Pick up tube",
                tactile=tac,
                raw_actions_for_embedding=cached,
            )
            assert info2["diffusion_skipped"] is True
            assert raw_a2.shape == (1, 40, 6)
            np.testing.assert_allclose(raw_a2, cached)
            assert z_rl2.shape == (1, 64)

            # 3) Thread safety under concurrent main + background materializer calls
            def worker(idx: int):
                st = np.full((6,), float(idx), dtype=np.float32)
                ra, zr, _ = cli.infer_numpy(images_by_feature=imgs, state=st, task=f"t{idx}", tactile=tac)
                assert ra[0, 0, 0] == pytest.approx(idx + 1.0)
                return zr.shape

            with ThreadPoolExecutor(max_workers=4) as pool:
                shapes = list(pool.map(worker, range(12)))
            assert all(sh == (1, 64) for sh in shapes)
            summary = cli.latency_summary()
            assert summary is not None and summary.count == 14

            # 4) Simulated drop -> transparent reconnect
            cli._sock.close()
            ra_after, _, _ = cli.infer_numpy(images_by_feature=imgs, state=state, task="reconnect", tactile=tac)
            assert ra_after.shape == (1, 50, 6)
    finally:
        srv.shutdown()
        th.join(timeout=2.0)

    assert len(seen_calls) == 15
    assert seen_calls[0]["shapes"] == {
        "observation.images.top": (224, 224, 3),
        "observation.images.wrist": (224, 224, 3),
    }


def test_client_timeout_watchdog_raises():
    def slow_handler(req):
        time.sleep(0.5)
        return np.zeros((1, 50, 6), dtype=np.float32), np.zeros((1, 64), dtype=np.float32), False

    srv, port, th = _start_mock_server(slow_handler)
    try:
        with rp.RemotePI05Client(f"tcp://127.0.0.1:{port}", timeout_s=0.15, jpeg_quality=0, log_every_n=0) as cli:
            with pytest.raises(rp.RemotePI05TimeoutError):
                cli.infer_numpy(
                    images_by_feature={"observation.images.top": np.zeros((224, 224, 3), dtype=np.uint8)},
                    state=np.zeros((6,), dtype=np.float32),
                    task="slow",
                )
    finally:
        srv.shutdown()
        th.join(timeout=2.0)


def test_remote_jsonc_configs_parse_cleanly():
    import importlib.util

    driver_spec = importlib.util.spec_from_file_location(
        "paxini_strip_mod",
        REPO_ROOT / "lerobot" / "src" / "lerobot" / "robots" / "so_follower" / "paxini_tactile.py",
    )
    paxini = importlib.util.module_from_spec(driver_spec)
    sys.modules[driver_spec.name] = paxini
    try:
        driver_spec.loader.exec_module(paxini)
    finally:
        sys.modules.pop(driver_spec.name, None)

    for rel in ("configs/infer_pi05_tactile_remote.json", "configs/stage2_pi05_tactile_remote.json"):
        raw = (REPO_ROOT / rel).read_text(encoding="utf-8")
        cfg = json.loads(paxini.strip_jsonc(raw))
        assert cfg["remote_pi05_url"] == "tcp://127.0.0.1:18090"
        assert cfg["device"] == "cpu"
        assert cfg["dry_run"] is True
        assert cfg["use_tactile"] is True
        assert cfg["tactile_max_peak_fz"] == pytest.approx(215.0)
        assert cfg["tactile_fxy_scale"] == pytest.approx(20.0)
        assert cfg["tactile_fz_scale"] == pytest.approx(160.0)
        assert cfg["cameras"]["wrist"]["fourcc"] == "YUYV"
        assert cfg["cameras"]["top"]["fourcc"] == "MJPG"


def test_probe_cli_against_mock_server():
    import subprocess

    def handler(req):
        return (
            np.zeros((1, 50, 6), dtype=np.float32),
            np.zeros((1, 64), dtype=np.float32),
            req["raw_actions_for_embedding"] is not None,
        )

    srv, port, th = _start_mock_server(handler)
    try:
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "rlt_remote_server.py"),
                "--probe", f"tcp://127.0.0.1:{port}",
                "--probe_iters", "2",
                "--probe_jpeg_quality", "95" if rp.cv2 else "0",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        combined = proc.stdout + proc.stderr
        assert "Ping RTT (ms)" in combined
        assert "Warm median:" in combined
    finally:
        srv.shutdown()
        th.join(timeout=2.0)


def test_infer_and_stage2_remote_dry_run_preflight(tmp_path):
    """End-to-end --dry_run against mock RemotePI05Server validating all config keys & handshakes."""
    import subprocess

    pytest.importorskip("torch")
    pytest.importorskip("lerobot.policies.pi05_rlt.configuration_pi05_rlt")

    def dummy_handler(req):
        return (
            np.zeros((1, 50, 6), dtype=np.float32),
            np.zeros((1, 2048), dtype=np.float32),
            req["raw_actions_for_embedding"] is not None,
        )

    # 1) infer_rlt_stage2_pi05.py --vla_only against vla_only server (no Stage-1 / Stage-2 ckpt needed)
    srv_vla, port_vla, th_vla = _start_mock_server(
        dummy_handler,
        hello_meta={
            "mode": "vla_only",
            "rlt_checkpoint": "",
            "rlt_architecture": "none",
            "is_vt_stage1": False,
            "rlt_hidden_dim": 2048,
            "stage1_config": {},
            "stage1_provenance": {},
        },
    )
    try:
        out_vla = tmp_path / "infer_vla_only"
        proc_vla = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "infer_rlt_stage2_pi05.py"),
                "--config", str(REPO_ROOT / "configs" / "infer_pi05_tactile_remote.json"),
                "--remote_pi05_url", f"tcp://127.0.0.1:{port_vla}",
                "--output_dir", str(out_vla),
                "--vla_only",
                "--dry_run",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc_vla.returncode == 0, f"stderr:\n{proc_vla.stderr}\nstdout:\n{proc_vla.stdout}"
        assert "Dry-run preflight succeeded" in (proc_vla.stdout + proc_vla.stderr)

        # Stage-2 training must reject a vla_only server unless --vla_only is passed
        out_reject = tmp_path / "stage2_reject"
        proc_rej = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "train_rlt_stage2_pi05.py"),
                "--config", str(REPO_ROOT / "configs" / "stage2_pi05_tactile_remote.json"),
                "--remote_pi05_url", f"tcp://127.0.0.1:{port_vla}",
                "--output_dir", str(out_reject),
                "--dry_run",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc_rej.returncode != 0
        assert "vla_only" in (proc_rej.stdout + proc_rej.stderr)
    finally:
        srv_vla.shutdown()
        th_vla.join(timeout=2.0)

    # 2) train_rlt_stage2_pi05.py against full vt_paper_v1 server
    srv_rlt, port_rlt, th_rlt = _start_mock_server(
        dummy_handler,
        hello_meta={
            "mode": "rlt",
            "rlt_architecture": "vt_paper_v1",
            "is_vt_stage1": True,
            "rlt_hidden_dim": 2048,
            "stage1_config": {"vlm_hidden_dim": 2048, "rlt_hidden_dim": 2048},
        },
    )
    try:
        out_s2 = tmp_path / "stage2_vt"
        proc_s2 = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "train_rlt_stage2_pi05.py"),
                "--config", str(REPO_ROOT / "configs" / "stage2_pi05_tactile_remote.json"),
                "--remote_pi05_url", f"tcp://127.0.0.1:{port_rlt}",
                "--output_dir", str(out_s2),
                "--dry_run",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc_s2.returncode == 0, f"stderr:\n{proc_s2.stderr}\nstdout:\n{proc_s2.stdout}"
        assert "Dry-run preflight succeeded" in (proc_s2.stdout + proc_s2.stderr)
    finally:
        srv_rlt.shutdown()
        th_rlt.join(timeout=2.0)
