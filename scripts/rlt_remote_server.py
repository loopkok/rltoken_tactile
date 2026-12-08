#!/usr/bin/env python3
"""GPU-side inference server for remote π0.5 (+ optional Stage-1 RL-Token encoder).

Run this on the GPU server (e.g. RTX 3090 host), bound to localhost by default,
and forward port 18090 from the robot control host (e.g. 192.168.50.3) via SSH:

  # On GPU server (180.163.75.205):
  #   A) Pure VLA evaluation mode (right after SFT, no Stage-1 checkpoint needed):
  CUDA_VISIBLE_DEVICES=1 python scripts/rlt_remote_server.py \
    --pi05_path /work/loopkok/outputs/pi05_merged_030000/pretrained_model \
    --port 18090 --warmup

  #   B) Full RL-Token mode (for Stage-2 online RL or deployment inference):
  CUDA_VISIBLE_DEVICES=1 python scripts/rlt_remote_server.py \
    --pi05_path /work/loopkok/outputs/pi05_merged_030000/pretrained_model \
    --rlt_checkpoint /work/loopkok/outputs/rlt_stage1_vt/best_checkpoint.pt \
    --port 18090 --warmup

  # On robot host (192.168.50.3):
  bash so101_tools/run_remote_tunnel.sh
  python scripts/rlt_remote_server.py --probe tcp://127.0.0.1:18090
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
LEROBOT_SRC = REPO_ROOT / "lerobot" / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(LEROBOT_SRC), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rlt_remote_pi05 import RemotePI05Client, RemotePI05Server

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rlt_remote_server")


def _resolve_tokenizer_path(pi05_path: Path, explicit: str | None) -> str:
    if explicit:
        return str(Path(explicit).expanduser().resolve()) if Path(explicit).expanduser().exists() else explicit
    local_tok = pi05_path / "tokenizer"
    if local_tok.is_dir():
        return str(local_tok.resolve())
    proc_path = pi05_path / "policy_preprocessor.json"
    if proc_path.is_file():
        data = json.loads(proc_path.read_text(encoding="utf-8"))
        for step in data.get("steps", []):
            cfg = step.get("config", {})
            tname = cfg.get("tokenizer_name")
            if tname:
                cand = (pi05_path / tname)
                if cand.is_dir():
                    return str(cand.resolve())
                if Path(tname).expanduser().is_dir():
                    return str(Path(tname).expanduser().resolve())
                return str(tname)
    return "google/paligemma-3b-pt-224"


def _file_sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _reconstruct_stage1_provenance(checkpoint: dict[str, Any], checkpoint_path: Path) -> dict[str, Any]:
    prov = checkpoint.get("provenance")
    if isinstance(prov, dict) and prov:
        return prov
    return {
        "checkpoint_path": str(checkpoint_path.resolve()),
        "rlt_architecture": checkpoint.get("rlt_architecture"),
        "image_only": bool(checkpoint.get("image_only", False)),
        "sha256": _file_sha256_short(checkpoint_path),
    }


def _stats_to_jsonable(stats: dict[str, Any]) -> dict[str, dict[str, list[float]]]:
    out: dict[str, dict[str, list[float]]] = {}
    for feat, vals in stats.items():
        if isinstance(vals, dict):
            out[feat] = {
                k: (v.detach().cpu().tolist() if hasattr(v, "detach") else np.asarray(v, dtype=np.float32).tolist())
                for k, v in vals.items()
            }
    return out


def run_probe(url: str, *, num_iters: int = 5, jpeg_quality: int = 95, timeout_s: float = 10.0) -> None:
    logger.info("Probing remote π0.5 server at %s ...", url)
    with RemotePI05Client(url, timeout_s=timeout_s, jpeg_quality=jpeg_quality, log_every_n=0) as cli:
        ping_ms = [cli.ping() for _ in range(5)]
        meta = cli.hello()
        logger.info("Ping RTT (ms): min=%.1f  median=%.1f  max=%.1f",
                    min(ping_ms), float(np.median(ping_ms)), max(ping_ms))
        logger.info("Server hello metadata:")
        for k in (
            "protocol_version", "mode", "pi05_path", "rlt_checkpoint",
            "rlt_architecture", "is_vt_stage1", "checkpoint_image_features",
            "image_resolution", "chunk_size", "action_dim", "state_dim",
            "rlt_hidden_dim", "dtype", "device", "stats_source",
        ):
            if k in meta:
                logger.info("  %-26s = %s", k, meta[k])

        if num_iters <= 0:
            return
        img_keys = list(meta.get("checkpoint_image_features", []))
        if not img_keys:
            logger.warning("Server reported no image features; skipping dummy infer probe.")
            return
        state_dim = int(meta.get("state_dim", 6))
        dummy_imgs = {k: np.zeros((480, 640, 3), dtype=np.uint8) for k in img_keys}
        dummy_state = np.zeros((state_dim,), dtype=np.float32)
        dummy_tac = np.zeros((54,), dtype=np.float32) if meta.get("is_vt_stage1", False) else None

        rtts, srvs = [], []
        for i in range(num_iters):
            raw_a, z_rl, info = cli.infer_numpy(
                images_by_feature=dummy_imgs,
                state=dummy_state,
                task="Pick up the black test tube and insert it into the hole in the white rack",
                tactile=dummy_tac,
            )
            rtts.append(info["rtt_ms"])
            srvs.append(info["server_infer_ms"])
            logger.info(
                "  [probe %d/%d] raw_actions=%s z_rl=%s rtt=%.1fms (gpu=%.1fms net=%.1fms enc=%.1fms) tx=%.1fKB rx=%.1fKB",
                i + 1, num_iters, tuple(raw_a.shape), tuple(z_rl.shape),
                info["rtt_ms"], info["server_infer_ms"], info["net_ms"], info["encode_ms"],
                info["tx_bytes"] / 1024.0, info["rx_bytes"] / 1024.0,
            )
        if len(rtts) > 1:
            logger.info(
                "Warm median: rtt=%.1fms  gpu=%.1fms  net=%.1fms",
                float(np.median(rtts[1:])), float(np.median(srvs[1:])),
                float(np.median(np.asarray(rtts[1:]) - np.asarray(srvs[1:]))),
            )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Remote π0.5 (+ Stage-1 RL-Token) GPU inference server.")
    p.add_argument("--probe", type=str, default="",
                   help="Client mode: probe tcp://host:port (ping + hello + dummy infer) and exit.")
    p.add_argument("--probe_iters", type=int, default=3,
                   help="Number of dummy infer calls when running --probe (0 = ping+hello only).")
    p.add_argument("--probe_jpeg_quality", type=int, default=95)
    p.add_argument("--probe_timeout_s", type=float, default=15.0)

    p.add_argument("--host", type=str, default="127.0.0.1",
                   help="Bind address (keep 127.0.0.1 and use SSH -L tunnel for public servers).")
    p.add_argument("--port", type=int, default=18090, help="TCP listen port.")
    p.add_argument("--pi05_path", type=str, default="",
                   help="Path to merged standalone π0.5 pretrained_model directory.")
    p.add_argument("--rlt_checkpoint", type=str, default="",
                   help="Optional Stage-1 RL-Token checkpoint (.pt). Omit for vla_only server mode.")
    p.add_argument("--tokenizer_path", type=str, default="",
                   help="Optional explicit PaliGemma tokenizer path.")
    p.add_argument("--stats_path", type=str, default="",
                   help="Optional explicit dataset meta/stats.json path.")
    p.add_argument("--device", type=str, default="cuda", help="Torch device ('cuda' or 'cpu').")
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16",
                   help="Inference dtype for frozen π0.5.")
    p.add_argument("--num_inference_steps", type=int, default=0,
                   help="Override π0.5 flow-matching denoising steps (0 = keep checkpoint config default, usually 10).")
    p.add_argument("--rtc_enabled", action="store_true")
    p.add_argument("--rtc_execution_horizon", type=int, default=10)
    p.add_argument("--rtc_prefix_attention_schedule", type=str, default="EXP")
    p.add_argument("--rtc_max_guidance_weight", type=float, default=5.0)
    p.add_argument("--tactile_dim", type=int, default=54)
    p.add_argument("--tactile_fxy_scale", type=float, default=20.0)
    p.add_argument("--tactile_fz_scale", type=float, default=160.0)
    p.add_argument("--tactile_clip", type=float, default=3.0)
    p.add_argument("--default_z_dim", type=int, default=2048,
                   help="Dummy z_rl width returned when serving without --rlt_checkpoint (vla_only mode).")
    p.add_argument("--warmup", action="store_true",
                   help="Run 1 dummy forward pass after loading models to warm up CUDA kernels.")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.probe:
        run_probe(
            args.probe,
            num_iters=args.probe_iters,
            jpeg_quality=args.probe_jpeg_quality,
            timeout_s=args.probe_timeout_s,
        )
        return

    if not args.pi05_path:
        raise ValueError("--pi05_path is required when starting the server.")

    import torch
    from lerobot.configs.types import RTCAttentionSchedule
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.pi05_rlt.vla_compat import extract_embeddings as extract_pi05_embeddings
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from lerobot.policies.utils import prepare_observation_for_inference
    from rlt_core import load_normalization_stats

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"--device={args.device} requested, but torch.cuda.is_available() is False.")

    pi05_path = Path(args.pi05_path).expanduser()
    if not (pi05_path / "config.json").is_file() or not (pi05_path / "model.safetensors").is_file():
        raise FileNotFoundError(f"Incomplete standalone PI0.5 checkpoint: {pi05_path} (did you merge LoRA first?)")

    tokenizer_name = _resolve_tokenizer_path(pi05_path, args.tokenizer_path or None)
    logger.info("Loading frozen π0.5 from %s (device=%s, dtype=%s)...", pi05_path, device, args.dtype)
    pi05_policy = PI05Policy.from_pretrained(pretrained_name_or_path=str(pi05_path), local_files_only=True)
    pi05_config = pi05_policy.config
    pi05_config.dtype = args.dtype
    if args.num_inference_steps > 0:
        pi05_config.num_inference_steps = int(args.num_inference_steps)
    pi05_config.rtc_config = RTCConfig(
        enabled=bool(args.rtc_enabled and args.rtc_execution_horizon > 0),
        prefix_attention_schedule=RTCAttentionSchedule(args.rtc_prefix_attention_schedule),
        execution_horizon=max(int(args.rtc_execution_horizon), 1),
        max_guidance_weight=float(args.rtc_max_guidance_weight),
    )
    pi05_policy.config = pi05_config
    pi05_policy.init_rtc_processor()
    if args.dtype == "bfloat16" and hasattr(pi05_policy.model, "paligemma_with_expert"):
        pi05_policy.model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    pi05_policy.to(device)
    pi05_policy.eval()
    for p in pi05_policy.parameters():
        p.requires_grad = False

    preprocessor_overrides: dict[str, Any] = {
        "device_processor": {"device": str(device)},
    }
    if args.tokenizer_path:
        preprocessor_overrides["tokenizer_processor"] = {"tokenizer_name": tokenizer_name}
    preprocessor, _ = make_pre_post_processors(
        pi05_config,
        pretrained_path=str(pi05_path),
        preprocessor_overrides=preprocessor_overrides,
    )

    stats, stats_source = load_normalization_stats(pi05_path, args.stats_path or None)
    stats_json = _stats_to_jsonable(stats)

    checkpoint_image_features = [
        k for k in pi05_config.input_features if k.startswith("observation.images.")
    ]
    image_resolution = [int(pi05_config.image_resolution[0]), int(pi05_config.image_resolution[1])]
    state_dim = len(stats_json["observation.state"]["q01"])
    action_dim = len(stats_json["action"]["q01"])

    # Optional Stage-1 RL-Token encoder
    encoder = None
    is_vt_stage1 = False
    rlt_arch = "none"
    saved_stage1_cfg: dict[str, Any] = {}
    stage1_provenance: dict[str, Any] = {}
    runtime_compat_digest: str | None = None
    rlt_checkpoint_resolved = ""
    rlt_hidden_dim = int(args.default_z_dim)

    if args.rlt_checkpoint:
        from lerobot.policies.pi05_rlt.configuration_pi05_rlt import PI05RLTConfig
        from lerobot.policies.pi05_rlt.modeling_pi05_rlt import RLTokenEncoder

        rlt_path = Path(args.rlt_checkpoint).expanduser()
        if not rlt_path.is_file():
            raise FileNotFoundError(f"Stage-1 RLT checkpoint does not exist: {rlt_path}")
        logger.info("Loading frozen Stage-1 RLTokenEncoder from %s...", rlt_path)
        ckpt = torch.load(rlt_path, map_location=device, weights_only=False)
        ckpt_arch = ckpt.get("rlt_architecture")
        if ckpt_arch not in ("paper_v1", "vt_paper_v1") or not ckpt.get("image_only", False):
            raise ValueError(
                f"Expected paper_v1 or vt_paper_v1 image-only Stage-1 checkpoint, got arch={ckpt_arch!r}, "
                f"image_only={ckpt.get('image_only')!r}."
            )
        saved_stage1_cfg = dict(ckpt.get("config", {}))
        is_vt_stage1 = ckpt_arch == "vt_paper_v1" or bool(saved_stage1_cfg.get("tactile_stage1_fusion", False))
        rlt_arch = "vt_paper_v1" if is_vt_stage1 else "paper_v1"
        rlt_hidden_dim = int(saved_stage1_cfg.get("rlt_hidden_dim", 2048))

        rlt_cfg = PI05RLTConfig(
            mode="online_rl",
            rlt_architecture=rlt_arch,
            vlm_hidden_dim=int(saved_stage1_cfg.get("vlm_hidden_dim", 2048)),
            rlt_hidden_dim=rlt_hidden_dim,
            rlt_encoder_layers=int(saved_stage1_cfg.get("rlt_encoder_layers", 4)),
            rlt_num_heads=int(saved_stage1_cfg.get("rlt_num_heads", 8)),
            state_dim=state_dim,
            action_dim=action_dim,
            use_tactile=is_vt_stage1,
            tactile_stage1_fusion=is_vt_stage1,
            tactile_dim=int(saved_stage1_cfg.get("tactile_dim", args.tactile_dim)),
            tactile_embed_dim=int(saved_stage1_cfg.get("tactile_embed_dim", 64)),
            tactile_fusion=str(saved_stage1_cfg.get("tactile_fusion", "gated")),
            tactile_fxy_scale=float(saved_stage1_cfg.get("tactile_fxy_scale", args.tactile_fxy_scale)),
            tactile_fz_scale=float(saved_stage1_cfg.get("tactile_fz_scale", args.tactile_fz_scale)),
            tactile_clip=float(saved_stage1_cfg.get("tactile_clip", args.tactile_clip)),
        )
        encoder = RLTokenEncoder(rlt_cfg).to(device)
        encoder.load_state_dict(ckpt["encoder_state_dict"])
        encoder.eval()
        for p in encoder.parameters():
            p.requires_grad = False
        stage1_provenance = _reconstruct_stage1_provenance(ckpt, rlt_path)
        runtime_compat_digest = ckpt.get("runtime_compatibility_digest")
        rlt_checkpoint_resolved = str(rlt_path.resolve())
        logger.info("Loaded Stage-1 encoder: arch=%s, is_vt_stage1=%s, z_dim=%d", rlt_arch, is_vt_stage1, rlt_hidden_dim)
    else:
        logger.info("No --rlt_checkpoint provided -> serving in vla_only mode (skipping VLM embedding extraction).")

    mode = "rlt" if encoder is not None else "vla_only"

    def infer_handler(req: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, bool]:
        raw_obs: dict[str, Any] = dict(req["images"])
        raw_obs["observation.state"] = np.asarray(req["state"], dtype=np.float32)
        prepared = prepare_observation_for_inference(raw_obs, device, task=req["task"])
        processed = preprocessor(prepared)

        raw_for_emb = req["raw_actions_for_embedding"]
        diffusion_skipped = raw_for_emb is not None

        with torch.no_grad():
            if raw_for_emb is not None:
                raw_actions_full = torch.from_numpy(raw_for_emb).to(device=device, dtype=torch.float32)
                if raw_actions_full.ndim == 2:
                    raw_actions_full = raw_actions_full.unsqueeze(0)
            else:
                pi05_kwargs: dict[str, Any] = {}
                exec_h = int(req.get("rtc_execution_horizon", 0))
                if exec_h > 0 and pi05_config.rtc_config.enabled:
                    prev_left = req["prev_chunk_left_over"]
                    prev_t = (
                        torch.from_numpy(prev_left).to(device=device, dtype=torch.float32)
                        if prev_left is not None
                        else None
                    )
                    pi05_kwargs = {
                        "prev_chunk_left_over": prev_t,
                        "inference_delay": int(req.get("inference_delay", 0)),
                        "execution_horizon": exec_h,
                    }
                raw_actions_full = pi05_policy.predict_action_chunk(processed, **pi05_kwargs).float()

            if encoder is not None:
                B, T, D = raw_actions_full.shape
                padded_actions = torch.zeros(
                    B, T, pi05_config.max_action_dim, device=device, dtype=raw_actions_full.dtype
                )
                padded_actions[:, :, :D] = raw_actions_full
                images, img_masks = pi05_policy._preprocess_images(processed)
                tokens = processed["observation.language.tokens"]
                token_masks = processed["observation.language.attention_mask"]
                prefix_out, _, prefix_mask = extract_pi05_embeddings(
                    pi05_policy,
                    images,
                    img_masks,
                    tokens,
                    token_masks,
                    padded_actions,
                    chunk_size=pi05_config.chunk_size,
                    max_action_dim=pi05_config.max_action_dim,
                    image_only=True,
                )
                tac_for_enc = None
                if is_vt_stage1:
                    tac_np = req["tactile"]
                    if tac_np is None:
                        tac_for_enc = torch.zeros(B, int(saved_stage1_cfg.get("tactile_dim", args.tactile_dim)),
                                                  device=device, dtype=torch.float32)
                    else:
                        tac_for_enc = torch.from_numpy(tac_np).to(device=device, dtype=torch.float32).view(B, -1)
                z_rl = encoder(prefix_out.float(), mask=prefix_mask, tactile=tac_for_enc)
                z_np = z_rl.detach().cpu().numpy()
            else:
                z_np = np.zeros((raw_actions_full.shape[0], rlt_hidden_dim), dtype=np.float32)

        return raw_actions_full.detach().cpu().numpy(), z_np, diffusion_skipped

    if args.warmup:
        logger.info("Running 1 warmup forward pass on %s...", device)
        t0 = time.perf_counter()
        dummy_req = {
            "task": "Pick up the black test tube and insert it into the hole in the white rack",
            "images": {k: np.zeros((image_resolution[0], image_resolution[1], 3), dtype=np.uint8)
                       for k in checkpoint_image_features},
            "state": np.zeros((state_dim,), dtype=np.float32),
            "tactile": np.zeros((int(saved_stage1_cfg.get("tactile_dim", args.tactile_dim)),), dtype=np.float32)
            if is_vt_stage1 else None,
            "raw_actions_for_embedding": None,
            "prev_chunk_left_over": None,
            "inference_delay": 0,
            "rtc_execution_horizon": 0,
        }
        w_act, w_z, _ = infer_handler(dummy_req)
        if device.type == "cuda":
            torch.cuda.synchronize()
        logger.info(
            "Warmup done in %.1f ms (raw_actions=%s, z_rl=%s).",
            (time.perf_counter() - t0) * 1000.0, tuple(w_act.shape), tuple(w_z.shape),
        )

    hello_meta = {
        "mode": mode,
        "pi05_path": str(pi05_path.resolve()),
        "rlt_checkpoint": rlt_checkpoint_resolved,
        "tokenizer_name": tokenizer_name,
        "checkpoint_image_features": checkpoint_image_features,
        "image_resolution": image_resolution,
        "chunk_size": int(pi05_config.chunk_size),
        "max_action_dim": int(pi05_config.max_action_dim),
        "max_state_dim": int(pi05_config.max_state_dim),
        "tokenizer_max_length": int(pi05_config.tokenizer_max_length),
        "num_inference_steps": int(pi05_config.num_inference_steps),
        "state_dim": state_dim,
        "action_dim": action_dim,
        "rlt_hidden_dim": rlt_hidden_dim,
        "rlt_architecture": rlt_arch,
        "is_vt_stage1": is_vt_stage1,
        "stage1_config": {
            k: v for k, v in saved_stage1_cfg.items()
            if isinstance(v, (int, float, str, bool, list, type(None)))
        },
        "stage1_provenance": stage1_provenance,
        "runtime_compatibility_digest": runtime_compat_digest,
        "stats": stats_json,
        "stats_source": stats_source,
        "dtype": args.dtype,
        "device": str(device),
        "rtc_enabled": bool(pi05_config.rtc_config.enabled),
        "rtc_execution_horizon": int(args.rtc_execution_horizon),
    }

    server = RemotePI05Server(
        args.host,
        args.port,
        hello_metadata=hello_meta,
        infer_handler=infer_handler,
    )

    def _on_signal(signum, _frame):
        logger.info("Received signal %s; shutting down server...", signum)
        server.shutdown()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    if device.type == "cuda":
        alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        logger.info("Server ready (mode=%s, GPU VRAM allocated=%.2f GiB). Ctrl+C to stop.", mode, alloc_gb)
    else:
        logger.info("Server ready (mode=%s, CPU). Ctrl+C to stop.", mode)

    try:
        server.serve_forever()
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
