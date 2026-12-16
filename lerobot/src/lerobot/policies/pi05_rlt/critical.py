"""Critical-phase classifier and runtime detector for RL-Token Stage 2.

Migrated from the RL-Token-Pi05 project (``scripts/critical_networks.py``,
v1.14) so that the auto-critical deployment behavior lives with the
``pi05_rlt`` policy in the lerobot package. Pure torch/numpy — no lerobot
imports needed to run inference.

- ``CriticalPhaseClassifier``: (z_rl, proprio) -> P(critical) MLP
- ``CriticalPhaseDetector``: runtime wrapper — one ``update`` per autonomous
  chunk, moving-averaged probability with hysteresis thresholds decides the
  desired critical-phase state (``None`` = no change).
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn as nn


class CriticalPhaseClassifier(nn.Module):
    """MLP classifier on the RL token + proprioception (+ optional tactile): class 1 = critical.

    When ``tactile_dim == 0`` (default), keeps the exact flat ``net.*`` MLP layout for
    full compatibility with legacy pure-vision checkpoints.
    When ``tactile_dim > 0``, uses independent LayerNorm + linear projections so a 2048D
    visual ``z_rl`` never drowns out a compact 16D/54D dual-finger tactile vector.
    """

    def __init__(
        self,
        z_dim: int = 256,
        proprio_dim: int = 6,
        hidden_dim: int = 256,
        num_layers: int = 2,
        tactile_dim: int = 0,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.proprio_dim = proprio_dim
        self.tactile_dim = int(tactile_dim)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        if self.tactile_dim <= 0:
            layers: list[nn.Module] = []
            in_dim = z_dim + proprio_dim
            for _ in range(num_layers - 1):
                layers.append(nn.Linear(in_dim, hidden_dim))
                layers.append(nn.ReLU())
                in_dim = hidden_dim
            layers.append(nn.Linear(in_dim, 2))
            self.net = nn.Sequential(*layers)
        else:
            tac_proj_dim = min(64, max(32, hidden_dim // 4))
            self.vis_proj = nn.Sequential(nn.LayerNorm(z_dim), nn.Linear(z_dim, hidden_dim), nn.ReLU())
            self.proprio_proj = nn.Sequential(nn.LayerNorm(proprio_dim), nn.Linear(proprio_dim, 32), nn.ReLU())
            self.tactile_proj = nn.Sequential(
                nn.LayerNorm(self.tactile_dim),
                nn.Linear(self.tactile_dim, tac_proj_dim),
                nn.ReLU(),
            )
            layers = []
            in_dim = hidden_dim + 32 + tac_proj_dim
            for _ in range(max(1, num_layers - 1)):
                layers.append(nn.Linear(in_dim, hidden_dim))
                layers.append(nn.ReLU())
                in_dim = hidden_dim
            layers.append(nn.Linear(in_dim, 2))
            self.net = nn.Sequential(*layers)

    def forward(
        self,
        z_rl: torch.Tensor,
        proprio: torch.Tensor,
        tactile: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.tactile_dim <= 0:
            return self.net(torch.cat([z_rl, proprio], dim=-1))
        if tactile is None:
            tactile = torch.zeros(z_rl.shape[0], self.tactile_dim, device=z_rl.device, dtype=z_rl.dtype)
        fused = torch.cat([self.vis_proj(z_rl), self.proprio_proj(proprio), self.tactile_proj(tactile)], dim=-1)
        return self.net(fused)


class CriticalPhaseDetector:
    """Runtime wrapper around :class:`CriticalPhaseClassifier`.

    One ``update`` per autonomous chunk; smoothed probability with hysteresis
    thresholds decides the desired critical-phase state (``None`` = no change).
    Manual-override cooldown is enforced by the caller (training script) via
    the ``CRITICAL_MANUAL_OVERRIDE_AT`` wall-clock stamp.
    """

    def __init__(
        self,
        checkpoint_path,
        device,
        *,
        threshold_on: float = 0.6,
        threshold_off: float = 0.4,
        smooth_steps: int = 10,
        min_on_chunks: int = 3,
        off_confirm_chunks: int = 2,
    ) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.z_dim = int(checkpoint.get("z_dim", 256))
        self.proprio_dim = int(checkpoint.get("proprio_dim", 6))
        self.tactile_dim = int(checkpoint.get("tactile_dim", 0))
        self.classifier = CriticalPhaseClassifier(
            z_dim=self.z_dim,
            proprio_dim=self.proprio_dim,
            hidden_dim=int(checkpoint.get("hidden_dim", 256)),
            num_layers=int(checkpoint.get("num_layers", 2)),
            tactile_dim=self.tactile_dim,
        ).to(device)
        self.classifier.load_state_dict(checkpoint["classifier_state_dict"])
        self.classifier.eval()
        self.device = device
        self.proprio_mean = torch.as_tensor(
            checkpoint["proprio_mean"], dtype=torch.float32, device=device,
        )
        self.proprio_std = torch.as_tensor(
            checkpoint["proprio_std"], dtype=torch.float32, device=device,
        ).clamp_min(1e-6)
        if self.proprio_mean.numel() != self.proprio_dim:
            raise ValueError(
                f"Classifier proprio_mean has {self.proprio_mean.numel()} dims, "
                f"expected {self.proprio_dim}"
            )
        self.tactile_mean: torch.Tensor | None = None
        self.tactile_std: torch.Tensor | None = None
        if self.tactile_dim > 0:
            self.tactile_mean = torch.as_tensor(
                checkpoint["tactile_mean"], dtype=torch.float32, device=device,
            )
            self.tactile_std = torch.as_tensor(
                checkpoint["tactile_std"], dtype=torch.float32, device=device,
            ).clamp_min(1e-6)
            if self.tactile_mean.numel() != self.tactile_dim:
                raise ValueError(
                    f"Classifier tactile_mean has {self.tactile_mean.numel()} dims, "
                    f"expected {self.tactile_dim}"
                )
        self.threshold_on = threshold_on
        self.threshold_off = threshold_off
        self.smooth_steps = max(1, smooth_steps)
        self.min_on_chunks = max(0, min_on_chunks)
        self.off_confirm_chunks = max(1, int(off_confirm_chunks))
        self._probabilities: deque[float] = deque(maxlen=self.smooth_steps)
        self._update_count = 0
        self._on_since_update: int | None = None  # update count when the current ON segment started
        self._consecutive_off = 0
        self._last_off_blocked_by_guard = False

    def reset(self) -> None:
        self._probabilities.clear()
        self._update_count = 0
        self._on_since_update = None
        self._consecutive_off = 0
        self._last_off_blocked_by_guard = False

    def update(self, z_rl, proprio, tactile=None, *, block_off: bool = False) -> bool | None:
        """Return True/False when the smoothed probability crosses a threshold, else None.

        ON uses the 2-sample fast mean so boundary latency stays low. OFF requires
        either ``off_confirm_chunks`` consecutive samples ``<= threshold_off`` OR
        the moving average ``<= threshold_off`` (with at least ``off_confirm_chunks``
        samples), preventing single-frame OOD probability dips (e.g. tube brushing
        the rack rim) from prematurely terminating the critical phase.

        Once ON, ``min_on_chunks`` holds the critical phase for at least that many
        updates counted from the start of the ON segment, and ``block_off=True``
        (e.g. tactile physical guard while the gripper still holds the object)
        defers OFF without clearing the ON start timestamp so exit happens
        immediately once released.
        """
        self._last_off_blocked_by_guard = False
        z_t = torch.as_tensor(
            np.asarray(z_rl, dtype=np.float32), device=self.device,
        ).reshape(1, -1)
        if z_t.shape[1] != self.z_dim:
            raise ValueError(
                f"Classifier expects z_rl dim {self.z_dim}, got {z_t.shape[1]}"
            )
        p_t = (
            torch.as_tensor(np.asarray(proprio, dtype=np.float32), device=self.device)
            - self.proprio_mean
        ) / self.proprio_std
        p_t = p_t.reshape(1, -1)
        tac_t = None
        if self.tactile_dim > 0:
            if tactile is None:
                raise ValueError(
                    f"Visuo-tactile critical classifier expects tactile dim {self.tactile_dim}, got None"
                )
            raw_tac = torch.as_tensor(np.asarray(tactile, dtype=np.float32), device=self.device).reshape(-1)
            if raw_tac.numel() != self.tactile_dim:
                raise ValueError(
                    f"Classifier expects tactile dim {self.tactile_dim}, got {raw_tac.numel()}"
                )
            tac_t = ((raw_tac - self.tactile_mean) / self.tactile_std).reshape(1, -1)
        with torch.no_grad():
            logits = self.classifier(z_t, p_t, tactile=tac_t)
            probability = torch.softmax(logits, dim=-1)[0, 1].item()
        self._probabilities.append(probability)
        self._update_count += 1
        if probability <= self.threshold_off:
            self._consecutive_off += 1
        else:
            self._consecutive_off = 0
        # Fast ON: the mean of the LAST TWO samples (the full moving average
        # would lag ~smooth_steps chunks at the boundary because stale
        # low-probability samples keep the average below threshold_on).
        if len(self._probabilities) >= 2:
            recent2 = (self._probabilities[-1] + self._probabilities[-2]) / 2
        else:
            recent2 = probability
        if recent2 >= self.threshold_on:
            # Record the START of the ON segment (do not keep resetting it on
            # every high-probability chunk, or min_on_chunks would add extra
            # exit lag after a normal long insertion finishes).
            if self._on_since_update is None:
                self._on_since_update = self._update_count
            return True
        # Debounced OFF: require off_confirm_chunks consecutive low samples (or
        # the moving average dropping below threshold_off once enough samples
        # exist), so a single-frame dip never kills the critical phase.
        mean_prob = sum(self._probabilities) / len(self._probabilities)
        off_confirmed = (
            self._consecutive_off >= self.off_confirm_chunks
            or (len(self._probabilities) >= self.off_confirm_chunks and mean_prob <= self.threshold_off)
        )
        if off_confirmed:
            # Minimum dwell from ON start: block premature OFF during initial
            # contact / rim alignment.
            if (
                self._on_since_update is not None
                and self._update_count - self._on_since_update < self.min_on_chunks
            ):
                return None
            # External physical guard (e.g. dual-finger tactile still grasping).
            if block_off:
                self._last_off_blocked_by_guard = True
                return None
            self._on_since_update = None
            return False
        return None

    @property
    def last_probability(self) -> float | None:
        return self._probabilities[-1] if self._probabilities else None

    @property
    def last_off_blocked(self) -> bool:
        return self._last_off_blocked_by_guard
