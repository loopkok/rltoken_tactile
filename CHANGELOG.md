# Changelog

All notable changes to **rltoken_tactile** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [0.2.0] - 2026-12-23

End-to-end cloud-edge deployment (`RLTP v1` zero-pickle TCP), full offline Stage-1 + critical-phase pipeline, real-robot Stage-2 control hardening (4-layer premature-OFF guard + dual-finger tactile physical OFF gate), and live third-person camera alignment tooling.

### Added

- **Zero-Pickle Remote Client-Server Inference & Online RL (`RLTP v1`)**:
  - `scripts/rlt_remote_pi05.py` & `scripts/rlt_remote_server.py`: Binary framed TCP protocol hosting frozen π0.5 + Stage-1 `RLTokenEncoder` on remote RTX 3090 (`vla_only` and `rlt` modes, `--probe` latency benchmark, auto-reconnect, local HOLD watchdog).
  - `so101_tools/run_remote_tunnel.sh`, `configs/stage2_pi05_tactile_remote.json`, `configs/infer_pi05_tactile_remote.json`, and `tests/test_remote_pi05.py` (9 end-to-end tests including `dry_run` preflight).
- **4-Layer Premature-OFF Guard & Tactile Physical OFF Gate**:
  - `lerobot/src/lerobot/policies/pi05_rlt/critical.py`: Added `off_confirm_chunks=2` smoothed OFF, fixed `_on_since_update` to count from ON segment start (zero exit lag on normal insertions), added `block_off` physical guard (`last_off_blocked`) and full `reset()`.
  - `scripts/train_rlt_stage2_pi05.py` & `scripts/infer_rlt_stage2_pi05.py`: Added `--auto_critical_off_confirm_chunks`, `--auto_critical_tactile_hold_fz` (`30.0`), and `--auto_critical_tactile_max_hold_steps` (`160`), plus per-episode `critical_detector.reset()`.
  - `tests/test_critical_classifier.py`: Added 4 unit tests verifying single-frame dip immunity, lag-free `min_on_chunks`, tactile OFF holding/release, and `reset()`.
- **Real-Robot Stage-2 Robustness & Tooling**:
  - Single-finger tactile stall guard (`check_tactile_health()` locking adaptive BC to `bc_max`), `--replay_stride` (`1` default in remote config), incremental background HIL materialization, and live `[RL]` / `[CRITICAL]` terminal cues.
  - `so101_tools/align_top_camera.py`: Live Web MJPEG (`:8088`) + optional `--gui` third-person camera alignment overlay against training reference frames (`ep00_start.jpg`) with Alpha / Green-Magenta Ghost / Edge-Guide modes and real-time phase-correlation `(Δx, Δy)` readout.
  - `AGENTS.md` & `HANDOFF.md`: Concise long-term agent rules and current dynamic handoff state for continuing development.

### Changed & Fixed

- **Stage-2 Smooth Control & Reset / HIL Fixes**:
  - `scripts/train_rlt_stage2_pi05.py` & `scripts/infer_rlt_stage2_pi05.py`: Removed stale pre-inference `(z_rl[t-10], proprio[t])` double-call detection in favor of a single time-aligned `update()` per 10-step window; switched startup reset target to Follower's own initial pose (fixing `Reset failed 13°` and restoring inter-episode `tare_tactile()`); anchored HIL gripper offset to `last_valid_target["gripper.pos"]` to preserve clamping preload; passed full 50-step `action_cache.raw_actions` on skip-diffusion RPCs (matching `lerobot/src/lerobot/policies/pi05_rlt/vla_compat.py` noise length) and enabled pre-critical zero-RPC reuse.
  - `scripts/infer_rlt_stage2_pi05.py`: Auto-enables `ACTOR_ENABLED=True` on startup in deployment mode (when not `--vla_only`).
  - `configs/{stage2,infer}_pi05_tactile{,_remote}.json`: Tuned smooth real-robot execution (`replan_every_window=false`, `actor_execute_mean=true`, `actor_max_relative_target` `{4,5,5,5,3,3}`, `delta_weight=0.02`, `contact_bc_min=5.5`, `online_q_weight=0.5`, `min_on_chunks=6`, `off_confirm_chunks=2`, `tactile_hold_fz=30.0`).
- **Critical Classifier & Recording Pipeline**:
  - `scripts/precompute_critical_zrl.py` & `scripts/train_critical_classifier.py`: Aligned quantile proprio normalization, fast mmap `z_rl` extraction, and local dataset `root=` loading.
  - `lerobot/src/lerobot/scripts/lerobot_record.py`: Auto-set `dataset.root` on `RESUME=true` and guarded 0-frame episodes.
- **Documentation**: Updated `docs/TACTILE_RLTOKEN_DEV_GUIDE.zh-CN.md` to `v1.4` with SFT 30k eval (`13/16 = 81.25%`), Stage-1 `vt_paper_v1` vs `paper_v1`, 3-way critical classifier ablation (`Val IoU = 0.900`), 3-phase real-robot roadmap, Stage-2 Run 1 / Run 2 / Run 2b postmortems, and third-person camera shift audit.

### Verification

- GPU host full 7-suite regression (`CUDA_VISIBLE_DEVICES="" pytest ...`): **`57 passed, 0 failed, 0 skipped`** (`24.38 s`).
- Robot host `192.168.50.3`: `unittest` (`test_critical_classifier.py` 12/12 + `test_train_rlt_stage2_pi05.py`) passed; live `--dry_run` preflights for `train_rlt_stage2_pi05.py` and `infer_rlt_stage2_pi05.py` against remote GPU server passed; `align_top_camera.py` verified at `30.0 FPS` on `/dev/cam_top`.

---

## [0.1.2] - 2026-12-08

### Changed

- **Recalibrated tactile normalization & safety thresholds from real SO-101 teleop test-tube pick-and-insert recordings** (3 episodes: 15 s static grasp + 60 s & 30 s full pick-and-insert, 526+ dual-firm contact frames; steady peak `Fz` p50=148 / p95=152 / max=163, `|Fxy|` p50=13 / max=15, steady carry `|F_L − F_R|` = 30–40 [tight static 40.4–42.4], smooth insertion = 45.4, rim-contact/jam = 53.8–84.4):
  - `taxel_fxy_scale`: `40.0 → 20.0` (2× shear signal resolution; `clip=3.0` covers ±60)
  - `taxel_fz_scale`: `80.0 → 160.0` (normal peak `p50=148 → 0.93`; `uint8` max `255 → 1.59`, zero clip loss)
  - `res_fxy_scale`: `150.0 → 30.0`, `res_fz_scale`: `300.0 → 250.0` (reserved reference scales)
  - `imbalance_baseline`: `28.0 → 42.0`, `imbalance_scale`: `30.0 → 25.0` (keeps steady carry at full `β=10.0`, relaxes to `~5.7` at `65.8` rim contact and `~4.3` at `84.4` jam)
  - `overload_peak_fz`: `110.0 → 185.0`, `max_peak_fz`: `140.0 → 215.0` (`+52` above normal max `163`, `40` below `uint8` hardware ceiling `255`)
  - Updated consistently across `configs/{tactile_paxini_so101,stage2_pi05_tactile,infer_pi05_tactile}.json`, driver/policy/script defaults, and `tests/test_paxini_tactile.py`.
- `so101_tools/paxini_tactile.py`: Raised default visualizer `Fz Max` to `160` (slider max `255`) and `Fxy` to `20`.
- `so101_tools/run_so101_record_tactile.sh`: Set `SMOKE=1` default `EPISODE_TIME_S=30` (removed duplicate timestamp suffix since `lerobot-record` appends one automatically) and normal default `EPISODE_TIME_S=25` / `RESET_TIME_S=8` to avoid long idle tails after the ~10–14 s task finishes.

---

## [0.1.1] - 2026-12-08

### Added

- `so101_tools/run_so101_teleop_headless.sh`: Headless SO-101 teleoperation launcher with optional `TACTILE_CFG` (enabled by default using `configs/tactile_paxini_so101.json`; pass `TACTILE_CFG=""` or `none` to disable), stable `/dev/serial/by-id` and `/dev/cam_*` auto-detection with fallback, orphan Rerun cleanup, and 3-retry camera preflight.
- `so101_tools/run_so101_record_tactile.sh`: One-click headless LeRobot tactile dataset recording launcher with `SMOKE=1` shortcut (timestamped 1-episode 15 s smoke test) and full env-var overrides.

### Fixed

- `tests/test_paxini_tactile.py`: Fixed 2 unit-test assertions verified against real PyTorch (`2.11.0+cpu`): `CriticalPhaseClassifier` 2-class logit shape `(2, 2)` and required `Transition` fields (`source`, `source_chunk`, `collection_phase`).
- `configs/infer_pi05_tactile.json` & `configs/stage2_pi05_tactile.json`: Switched wrist camera `fourcc` to `"YUYV"` at `30 fps` (the `icspring camera` wrist device only supports `60 fps` under `MJPG 640x480` and fails with `RuntimeError` if `MJPG` + `30 fps` is requested) and defaulted camera paths to `/dev/cam_top` and `/dev/cam_wrist` with `by-id` serial tips.

---

## [0.1.0] - 2026-12-08

Initial public import based on upstream `Zhengsw03/RL-Token-Pi05-open` (commit `e3c1f45`, implementing *RL Token: Bootstrapping Online RL with Vision-Language-Action Models*, arXiv:2604.23073v2) with end-to-end, strictly backward-compatible (`use_tactile=False` by default) **dual-finger Paxini MC-M2020-Elite (3×3×3D) tactile integration** for SO-101 contact-rich insertion tasks (calibrated on test-tube grasping & rack insertion).

### Added

- **Hardware Driver & Visualization**
  - `lerobot/src/lerobot/robots/so_follower/paxini_tactile.py`: Shared dual-finger Paxini MC-M2020-Elite driver (`921600` bps, `100 Hz`, CH343 VID/PID `0x1A86:0x55D3`), serial-number-first port resolution, thread-safe raw-frame parallel `tare_both()`, 1-byte sliding-window resync on LRC errors, NumPy `i1/i1/u1` decoding, `rotate_shear_with_rot90` toggle, `strip_jsonc()`, 54D grid (`observation.tactile`) & 16D physics summary (`observation.tactile_physics`: left/right resultants, sum, diff, CoP).
  - `so101_tools/paxini_tactile.py`: Standalone hardware health check (`--check`), `--config` JSONC loader, mock wave generator (`--mock`), and 60 FPS dark-mode Web 3D / OpenCV real-time visualizer (default `Fz Max = 80`, slider up to `200`, dirty-checked orientation toolbar, clipboard fallback).
- **Calibrated Configuration & JSONC Templates**
  - `configs/tactile_paxini_so101.json`: Calibrated dual-finger configuration (left SN `5AA9025858`, right SN `5AA9026104`, `rot90=1`, `taxel_fxy_scale=40.0`, `taxel_fz_scale=80.0`, `clip_value=3.0`, safety thresholds `max_peak_fz=140.0`, `overload_peak_fz=110.0`, `imbalance_baseline=28.0`, `imbalance_scale=30.0`).
  - `configs/stage2_pi05_tactile.json`: Stage 2 online RL template with FiLM contact gating, tactile dropout, contact-adaptive BC regularization, and hard peak-Fz shield (`dry_run: true` by default).
  - `configs/infer_pi05_tactile.json`: Real-robot deployment & rollout recording template (`dry_run: true` by default).
- **Tests & Documentation**
  - `tests/test_paxini_tactile.py`: 6 pure-NumPy/driver/JSONC unit tests (no `torch` or hardware required) + 5 PyTorch tests covering legacy key parity, FiLM fusion, contact-adaptive BC weights, Stage 1 `vt_paper_v1`, visuo-tactile critical-phase classifier/detector, replay schema, and pretrained export helpers.
  - `docs/TACTILE_RLTOKEN_DEV_GUIDE.zh-CN.md`: Comprehensive Chinese technical & experimental guide covering tactile fusion design rationale, mathematical formulation, original driver audit, calibration derivations, Mermaid architecture diagrams, verified CLI workflows, 6-week roadmap, 7-way ablation matrix, and troubleshooting.
  - `CHANGELOG.md`: Release and iteration changelog.

### Changed

- **SO-101 Robot & LeRobot Dataset Isolation**
  - `lerobot/src/lerobot/robots/so_follower/config_so_follower.py` & `so_follower.py`: Optional `tactile_config_path`, auto-tare on connect, `tare_tactile()`, `tactile_dataset_features`, `get_observation()` attachment (`tactile`, `tactile_physics`, `tactile_fresh`), and clean disconnect.
  - `lerobot/src/lerobot/utils/feature_utils.py` & `lerobot/src/lerobot/scripts/lerobot_record.py`: Support 1D `ndarray` frame assembly; merge `robot.tactile_dataset_features` during recording; exclude `observation.tactile` and `observation.tactile_physics` inside `dataset_to_policy_features()` so frozen π0.5's 6D `observation.state` and normalizer remain untouched.
- **`pi05_rlt` Policy & Critical-Phase Classifier**
  - `lerobot/src/lerobot/policies/pi05_rlt/configuration_pi05_rlt.py`: Added tactile hyperparameters with validation and support for `rlt_architecture="vt_paper_v1"`.
  - `lerobot/src/lerobot/policies/pi05_rlt/modeling_pi05_rlt.py`:
    - `PaxiniTactileEncoder`: Shared 2-layer 3×3 `Conv2d` spatial backbone + left/right difference `h_L - h_R` + 16D normalized physics prior.
    - `RLTChunkActor` & `RLTTwinCritic`: Balanced `LayerNorm` + linear modality projections with zero-initialized bounded-`tanh` FiLM contact gating (`gated`) or `proj_concat` ablation; independent `q1_enc`/`q2_enc` branches for TD3 decorrelation; exact legacy `net.*`/`q1.*`/`q2.*` keys preserved when `use_tactile=False`.
    - `compute_contact_imbalance_norm` & `compute_contact_adaptive_bc_weight`: Smoothly relaxes BC anchor β(τ) above `imbalance_baseline` while preserving full `bc_max` on HIL human intervention steps.
    - `RLTokenEncoder` & `RLTokenDecoder`: Stage 1 cross-modal `vt_paper_v1` fusion (2 per-finger tokens + 3 modality embeddings + auxiliary `reconstruct_tactile` head).
    - `PI05RLTPolicy`: Tactile passthrough across `forward_critic_loss`, `forward_actor_loss`, inference windowing, and auto-critical updates.
  - `lerobot/src/lerobot/policies/pi05_rlt/critical.py`: Extended `CriticalPhaseClassifier` and `CriticalPhaseDetector` with optional balanced tactile projection (`schema_version=2`, `tactile_mean`/`tactile_std`).
- **Offline Cache, Training, Deployment & Export Pipelines**
  - `scripts/precompute_pi05_embeddings.py`: Auto-writes fp16 `tactile.mmap` and `meta.json` flags when `observation.tactile` is present.
  - `scripts/train_rlt_stage1_pi05.py`: Added `--use_tactile`, lazy `tactile.mmap` loading, random wrist-token occlusion (`--tactile_wrist_mask_prob`), and auxiliary tactile reconstruction MSE (`--tactile_recon_weight`).
  - `scripts/precompute_critical_zrl.py` & `scripts/train_critical_classifier.py`: Added `vt_paper_v1` encoder support, `.npz` tactile persistence, and `--use_tactile` schema v2 classifier training.
  - `scripts/rlt_core.py`: Added optional `tactile` / `next_tactile` fields to `Transition` (strictly keeping the 18-field journal schema when omitted, 20 fields when populated), `BoundaryContext`, and 4-tuple warmup writer support.
  - `scripts/train_rlt_stage2_pi05.py`: Integrated tactile Actor/Critic updates, tactile dropout, contact-adaptive β(τ) (full β preserved on HIL steps), parallel per-episode auto-tare after reset, hard `ACTOR` peak-Fz safety shield, optional soft overload step penalty, and `vt_full_output_v1` checkpoint resume support.
  - `scripts/infer_rlt_stage2_pi05.py`: Auto-detects `vt_paper_v1` / `vt_full_output_v1` checkpoints and provenance, strips `tactile*` before π0.5, extends `EpisodeDatasetRecorder` to log `observation.tactile` and `observation.tactile_physics`, enables safety shield & per-episode tare.
  - `scripts/export_rlt_pretrained.py`: Supports exporting `vt_paper_v1` / `vt_full_output_v1` checkpoints and validates fused tactile input widths (`hidden_dim + 32 + 64 + tactile_embed_dim`).

### Hardware Calibration (SO-101 Test-Tube Reference, `scale=1.0`)

- **Protocol benchmark**: Synchronous RTT ~1.0 ms (~991 Hz max); dual-finger live polling verified at `99.9 Hz` (left) / `100.0 Hz` (right) with `0` LRC/status/IO errors.
- **Measured grasp baseline**: Left peak `Fz ≈ 62`, right peak `Fz ≈ 48`, dual imbalance `|F_L − F_R| ≈ 22` (reflecting SO-101's 1-fixed + 1-moving jaw asymmetry).

### Verification

- `python -m py_compile` on all 18 added/modified `.py` files: **passed**.
- AST verification of all JSONC keys against `argparse` destinations (`stage2_pi05_tactile.json`: 70 keys, `infer_pi05_tactile.json`: 79 keys): **passed** (`unknown=[]`).
- Python 3.8.20 (`touchsim`) driver & visualizer `--mock --check` with `configs/tactile_paxini_so101.json`: **passed**.
- `pytest tests/test_paxini_tactile.py -v` on macOS (without `torch`): **6 passed, 5 skipped** (run full PyTorch regression suite on GPU host after sync).

### Known Scope Notes

- Five secondary offline helper scripts are not yet extended for `vt_*` / `tactile` inputs: `scripts/verify_rlt_checkpoints.py`, `scripts/evaluate_critical_classifier.py`, `scripts/visualize_critical_classifier.py`, `scripts/extract_annotated_warmup.py`, and `scripts/extract_warmup_from_cache.py`.
- Upstream `LICENSE` and `NOTICE` files are preserved.
