"""Unit tests for dual Paxini MC-M2020-Elite tactile integration.

Pure-NumPy / driver / JSONC tests run in any Python environment without torch
or physical USB hardware (uses ``mock=True``). PyTorch model, fusion, Stage-1
VT-RL, critical-phase classifier, and export tests automatically skip if
``torch`` is unavailable in the local environment.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DRIVER_PATH = REPO_ROOT / "lerobot" / "src" / "lerobot" / "robots" / "so_follower" / "paxini_tactile.py"
LEROBOT_SRC = REPO_ROOT / "lerobot" / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"

# Import paxini_tactile directly by file path so pure-NumPy tests work even when
# full `lerobot` package dependencies (torch, draccus, ...) are absent.
_driver_spec = importlib.util.spec_from_file_location("paxini_tactile_mod", DRIVER_PATH)
paxini = importlib.util.module_from_spec(_driver_spec)
sys.modules[_driver_spec.name] = paxini
_driver_spec.loader.exec_module(paxini)


def _import_torch():
    return pytest.importorskip("torch")


def _ensure_repo_paths() -> None:
    for path in (str(LEROBOT_SRC), str(SCRIPTS_DIR)):
        if path not in sys.path:
            sys.path.insert(0, path)


# ─────────────────────────────────────────────────────────────────────────────
# Pure-NumPy driver, physics, orientation & JSONC config tests (no torch needed)
# ─────────────────────────────────────────────────────────────────────────────


def test_calibrated_tactile_config_matches_so101_test_tube():
    cfg_path = REPO_ROOT / "configs" / "tactile_paxini_so101.json"
    cfg = paxini.DualPaxiniConfig.from_json_file(cfg_path)
    assert cfg.left.serial_number == "5AA9025858"
    assert cfg.right.serial_number == "5AA9026104"
    assert cfg.left.rot90 == 1
    assert cfg.right.rot90 == 1
    assert cfg.left.flip_x is False and cfg.left.flip_y is False
    assert cfg.right.flip_x is False and cfg.right.flip_y is False
    assert cfg.left.rotate_shear_with_rot90 is False
    assert cfg.right.rotate_shear_with_rot90 is False
    assert cfg.normalization.taxel_fxy_scale == pytest.approx(20.0)
    assert cfg.normalization.taxel_fz_scale == pytest.approx(160.0)
    assert cfg.normalization.res_fxy_scale == pytest.approx(30.0)
    assert cfg.normalization.res_fz_scale == pytest.approx(250.0)
    assert cfg.safety.max_peak_fz == pytest.approx(215.0)
    assert cfg.safety.overload_peak_fz == pytest.approx(185.0)
    assert cfg.safety.imbalance_baseline == pytest.approx(42.0)
    assert cfg.safety.imbalance_scale == pytest.approx(25.0)


def test_tactile_jsonc_templates_parse_cleanly():
    for rel in ("configs/stage2_pi05_tactile.json", "configs/infer_pi05_tactile.json"):
        raw = (REPO_ROOT / rel).read_text(encoding="utf-8")
        parsed = json.loads(paxini.strip_jsonc(raw))
        assert parsed["use_tactile"] is True
        assert parsed["tactile_config"] == "configs/tactile_paxini_so101.json"
        assert parsed["tactile_dim"] == 54
        assert parsed["tactile_embed_dim"] == 64
        assert parsed["tactile_fusion"] == "gated"
        assert parsed["tactile_max_peak_fz"] == pytest.approx(215.0)
        assert parsed["dry_run"] is True


def test_feature_names_lengths_and_uniqueness():
    grid_names = paxini.tactile_grid_feature_names()
    phys_names = paxini.tactile_physics_feature_names()
    assert len(grid_names) == paxini.TACTILE_GRID_DIM == 54
    assert len(set(grid_names)) == 54
    assert len(phys_names) == paxini.TACTILE_PHYSICS_DIM == 16
    assert len(set(phys_names)) == 16


def test_compute_tactile_physics_and_normalization_np():
    grid = np.zeros((2, 3, 3, 3), dtype=np.float32)
    # Left center taxel: Fx=10, Fy=-20, Fz=62; Right center taxel: Fx=2, Fy=4, Fz=48
    grid[0, 1, 1] = [10.0, -20.0, 62.0]
    grid[1, 1, 1] = [2.0, 4.0, 48.0]

    phys = paxini.compute_tactile_physics_np(grid, contact_fz_thresh=2.0)
    assert phys.shape == (16,)
    assert phys.dtype == np.float32
    np.testing.assert_allclose(phys[0:3], [10.0, -20.0, 62.0], atol=1e-5)
    np.testing.assert_allclose(phys[3:6], [2.0, 4.0, 48.0], atol=1e-5)
    np.testing.assert_allclose(phys[6:9], [12.0, -16.0, 110.0], atol=1e-5)
    np.testing.assert_allclose(phys[9:12], [8.0, -24.0, 14.0], atol=1e-5)
    # Center taxel -> CoP = (0, 0) for both fingers
    np.testing.assert_allclose(phys[12:16], [0.0, 0.0, 0.0, 0.0], atol=1e-5)

    # Normalization + clipping
    extreme = np.zeros((2, 3, 3, 3), dtype=np.float32)
    extreme[0, 0, 0] = [400.0, -400.0, 800.0]
    normed = paxini.normalize_tactile_grid_np(
        extreme, taxel_fxy_scale=20.0, taxel_fz_scale=160.0, clip_value=3.0,
    )
    assert normed.shape == (2, 3, 3, 3)
    np.testing.assert_allclose(normed[0, 0, 0], [3.0, -3.0, 3.0], atol=1e-6)


def test_orientation_rot90_and_shear_rotation():
    raw = np.zeros((3, 3, 3), dtype=np.float32)
    # Place force (Fx=10, Fy=2, Fz=50) at top-right (row=0, col=2)
    raw[0, 2] = [10.0, 2.0, 50.0]

    s_no_rot = paxini.PaxiniTactileSensor("mock", name="l", rot90=1, rotate_shear_with_rot90=False, mock=True)
    s_rot = paxini.PaxiniTactileSensor("mock", name="r", rot90=1, rotate_shear_with_rot90=True, mock=True)
    try:
        out_no = s_no_rot._apply_orientation_locked(raw)
        out_yes = s_rot._apply_orientation_locked(raw)
        # np.rot90 k=1 moves (0, 2) -> (0, 0)
        np.testing.assert_allclose(out_no[0, 0], [10.0, 2.0, 50.0], atol=1e-5)
        # With shear rotated 90 deg CCW: (fx', fy') = (-fy, fx)
        np.testing.assert_allclose(out_yes[0, 0], [-2.0, 10.0, 50.0], atol=1e-5)
    finally:
        s_no_rot.close()
        s_rot.close()


def test_mock_dual_paxini_tare_and_read_features():
    dual = paxini.load_dual_paxini_from_json(REPO_ROOT / "configs" / "tactile_paxini_so101.json", mock=True)
    try:
        time.sleep(0.12)
        assert dual.is_connected is True
        ok = dual.tare_both(duration=0.12, min_samples=3)
        assert ok is True
        time.sleep(0.05)
        feat = dual.read_features()
        assert feat["tactile"].shape == (54,)
        assert feat["tactile"].dtype == np.float32
        assert feat["tactile_grid"].shape == (2, 3, 3, 3)
        assert feat["tactile_physics"].shape == (16,)
        assert feat["tactile_fresh"] is True
        assert np.isfinite(feat["tactile"]).all()
        assert np.isfinite(feat["tactile_physics"]).all()
    finally:
        dual.close()


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch policy, Stage-1 VT-RL, classifier & exporter tests (skipped if no torch)
# ─────────────────────────────────────────────────────────────────────────────


def test_actor_critic_legacy_state_dict_parity_and_tactile_film():
    torch = _import_torch()
    _ensure_repo_paths()
    from lerobot.policies.pi05_rlt.configuration_pi05_rlt import PI05RLTConfig
    from lerobot.policies.pi05_rlt.modeling_pi05_rlt import RLTChunkActor, RLTTwinCritic

    # 1. Pure-vision default MUST preserve exact legacy parameter keys.
    legacy_cfg = PI05RLTConfig(mode="online_rl", vlm_hidden_dim=64, rlt_hidden_dim=64)
    legacy_actor = RLTChunkActor(legacy_cfg, hidden_dim=32, num_layers=2)
    legacy_critic = RLTTwinCritic(legacy_cfg, hidden_dim=32, num_layers=2)
    assert list(legacy_actor.state_dict().keys()) == [
        "net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias",
    ]
    assert list(legacy_critic.state_dict().keys()) == [
        "q1.0.weight", "q1.0.bias", "q1.2.weight", "q1.2.bias",
        "q2.0.weight", "q2.0.bias", "q2.2.weight", "q2.2.bias",
    ]

    # 2. Gated FiLM tactile fusion: zero-init FiLM weights, finite output & grad flow.
    for fusion in ("gated", "proj_concat"):
        vt_cfg = PI05RLTConfig(
            mode="online_rl",
            vlm_hidden_dim=64,
            rlt_hidden_dim=64,
            use_tactile=True,
            tactile_dim=54,
            tactile_embed_dim=32,
            tactile_fusion=fusion,
        )
        actor = RLTChunkActor(vt_cfg, hidden_dim=48, num_layers=2)
        critic = RLTTwinCritic(vt_cfg, hidden_dim=48, num_layers=2)
        if fusion == "gated":
            assert torch.all(actor.tac_film.weight == 0)
            assert torch.all(actor.tac_film.bias == 0)
        z = torch.randn(4, 64)
        s = torch.randn(4, 6)
        ref = torch.randn(4, 10, 6)
        tac = torch.randn(4, 54, requires_grad=True)
        mean, std = actor(z, s, ref, tactile=tac)
        assert mean.shape == (4, 10, 6)
        assert std.shape == (4, 10, 6)
        q1, q2 = critic(z, s, mean, tactile=tac)
        assert q1.shape == (4, 1) and q2.shape == (4, 1)
        (q1.sum() + q2.sum() + mean.pow(2).sum()).backward()
        assert tac.grad is not None and torch.isfinite(tac.grad).all()
        # Missing tactile falls back cleanly to zeros (no crash)
        mean_none, _ = actor(z, s, ref, tactile=None)
        assert mean_none.shape == (4, 10, 6)


def test_contact_adaptive_bc_weight_test_tube_calibration():
    torch = _import_torch()
    _ensure_repo_paths()
    from lerobot.policies.pi05_rlt.modeling_pi05_rlt import (
        compute_contact_adaptive_bc_weight,
        compute_contact_imbalance_norm,
    )

    tac = torch.zeros(4, 54)
    # Sample 0: free space (imbalance = 0)
    # Sample 1: steady SO-101 teleop test-tube carry (|F_L - F_R| = 36 <= baseline 42)
    tac[1, 2] = 150.0
    tac[1, 27 + 2] = 114.0
    # Sample 2: rim-contact insertion (|F_L - F_R| = 66)
    tac[2, 2] = 147.0
    tac[2, 27 + 2] = 81.0
    # Sample 3: strong insertion jam (|F_L - F_R| = 84)
    tac[3, 2] = 143.0
    tac[3, 27 + 2] = 59.0

    imb = compute_contact_imbalance_norm(tac)
    assert imb[0].item() == pytest.approx(0.0, abs=1e-5)
    assert imb[1].item() == pytest.approx(36.0, abs=1e-4)
    assert imb[2].item() == pytest.approx(66.0, abs=1e-4)
    assert imb[3].item() == pytest.approx(84.0, abs=1e-4)

    beta = compute_contact_adaptive_bc_weight(
        imb, bc_max=10.0, bc_min=3.0, imbalance_baseline=42.0, imbalance_scale=25.0, gamma=1.0,
    )
    assert beta[0].item() == pytest.approx(10.0, abs=1e-5)
    assert beta[1].item() == pytest.approx(10.0, abs=1e-5)
    assert 5.0 < beta[2].item() < 6.2
    assert 3.8 < beta[3].item() < 4.8


def test_stage1_vt_encoder_decoder_and_recon():
    torch = _import_torch()
    _ensure_repo_paths()
    from lerobot.policies.pi05_rlt.configuration_pi05_rlt import PI05RLTConfig
    from lerobot.policies.pi05_rlt.modeling_pi05_rlt import RLTokenDecoder, RLTokenEncoder

    cfg = PI05RLTConfig(
        mode="rlt_training",
        rlt_architecture="vt_paper_v1",
        vlm_hidden_dim=64,
        rlt_hidden_dim=64,
        rlt_encoder_layers=1,
        rlt_decoder_layers=1,
        rlt_num_heads=4,
        use_tactile=True,
        tactile_stage1_fusion=True,
        tactile_dim=54,
    )
    enc = RLTokenEncoder(cfg)
    dec = RLTokenDecoder(cfg)
    prefix = torch.randn(3, 8, 64)
    mask = torch.ones(3, 8, dtype=torch.bool)
    tac = torch.randn(3, 54)

    z_rl = enc(prefix, mask=mask, tactile=tac)
    assert z_rl.shape == (3, 64)
    vlm_recon = dec(z_rl, prefix, mask=mask)
    assert vlm_recon.shape == (3, 8, 64)
    tac_recon = dec.reconstruct_tactile(z_rl)
    assert tac_recon.shape == (3, 54)
    (vlm_recon.pow(2).mean() + tac_recon.pow(2).mean()).backward()


def test_visuo_tactile_critical_phase_classifier_and_detector(tmp_path):
    torch = _import_torch()
    _ensure_repo_paths()
    from lerobot.policies.pi05_rlt.critical import CriticalPhaseClassifier, CriticalPhaseDetector

    # Pure-vision compatibility (2-class cross-entropy logits: (B, 2))
    vis_clf = CriticalPhaseClassifier(z_dim=16, proprio_dim=6, hidden_dim=32)
    assert vis_clf(torch.randn(2, 16), torch.randn(2, 6)).shape == (2, 2)

    # Visuo-tactile classifier + detector
    vt_clf = CriticalPhaseClassifier(z_dim=16, proprio_dim=6, hidden_dim=32, tactile_dim=54)
    logits = vt_clf(torch.randn(2, 16), torch.randn(2, 6), torch.randn(2, 54))
    assert logits.shape == (2, 2)

    ckpt_path = tmp_path / "vt_crit.pt"
    torch.save({
        "schema_version": 2,
        "z_dim": 16,
        "proprio_dim": 6,
        "tactile_dim": 54,
        "hidden_dim": 32,
        "num_layers": 2,
        "classifier_state_dict": vt_clf.state_dict(),
        "proprio_mean": np.zeros(6, dtype=np.float32),
        "proprio_std": np.ones(6, dtype=np.float32),
        "tactile_mean": np.zeros(54, dtype=np.float32),
        "tactile_std": np.ones(54, dtype=np.float32),
    }, ckpt_path)
    det = CriticalPhaseDetector(ckpt_path, device="cpu")
    assert det.tactile_dim == 54
    det.update(np.zeros(16, dtype=np.float32), np.zeros(6, dtype=np.float32), tactile=np.ones(54, dtype=np.float32))
    assert 0.0 <= det.last_probability <= 1.0


def test_transition_schema_and_export_helpers_tactile():
    torch = _import_torch()
    _ensure_repo_paths()
    import export_rlt_pretrained as export
    from rlt_core import Transition

    base_kwargs = dict(
        z_rl=np.zeros(16, dtype=np.float32),
        proprio=np.zeros(6, dtype=np.float32),
        ref_chunk=np.zeros((10, 6), dtype=np.float32),
        action_chunk=np.zeros((10, 6), dtype=np.float32),
        rewards=np.zeros(10, dtype=np.float32),
        valid_mask=np.ones(10, dtype=bool),
        executed_steps=10,
        next_z_rl=np.zeros(16, dtype=np.float32),
        next_proprio=np.zeros(6, dtype=np.float32),
        next_ref_chunk=np.zeros((10, 6), dtype=np.float32),
        done=False,
        source=0,
        source_chunk=np.zeros(10, dtype=np.uint8),
        collection_phase="online",
    )
    t_vis = Transition(**base_kwargs).to_numpy()
    assert len(t_vis) == 18
    assert "tactile" not in t_vis

    t_vt = Transition(
        **base_kwargs,
        tactile=np.ones(54, dtype=np.float32),
        next_tactile=np.ones(54, dtype=np.float32) * 2.0,
    ).to_numpy()
    assert len(t_vt) == 20
    assert t_vt["tactile"].shape == (54,) and t_vt["tactile"].dtype == np.float16

    # Tactile exporter shape validation
    stage1 = {"rlt_architecture": "vt_paper_v1", "config": {"vlm_hidden_dim": 2048, "rlt_hidden_dim": 2048}}
    fused_in = 256 + 32 + 64 + 64
    stage2 = {
        "schema_version": 3,
        "actor_contract": "vt_full_output_v1",
        "rl_chunk_length": 10,
        "actor_state_dict": {
            "vis_proj.1.weight": torch.zeros(256, 2048),
            "net.0.weight": torch.zeros(256, fused_in),
            "net.2.weight": torch.zeros(60, 256),
        },
        "critic_state_dict": {
            "q1.0.weight": torch.zeros(256, fused_in),
            "q1.2.weight": torch.zeros(1, 256),
        },
        "runtime_provenance": {
            "action_stride": 2,
            "use_tactile": True,
            "tactile_dim": 54,
            "tactile_embed_dim": 64,
            "tactile_fusion": "gated",
            "tactile_stage1_fusion": True,
        },
    }
    kw = export.build_export_config_kwargs(stage1, stage2, device="cpu")
    assert kw["use_tactile"] is True
    assert kw["rlt_hidden_dim"] == 2048
    assert kw["rlt_architecture"] == "vt_paper_v1"
    export.validate_export_shapes(kw, stage2)
