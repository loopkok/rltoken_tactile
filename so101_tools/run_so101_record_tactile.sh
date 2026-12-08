#!/usr/bin/env bash
#
# One-click headless SO-101 + dual Paxini tactile dataset recording script.
#
# Quick 1-episode 15 s smoke test (timestamped repo_id to avoid overwrite):
#   SMOKE=1 bash so101_tools/run_so101_record_tactile.sh
#
# Full dataset recording (default 60 episodes):
#   REPO_ID=local/so101_test_tube_tactile NUM_EPISODES=60 \
#     bash so101_tools/run_so101_record_tactile.sh
#
# Resume appending to an existing local dataset:
#   RESUME=true REPO_ID=local/so101_test_tube_tactile NUM_EPISODES=20 \
#     bash so101_tools/run_so101_record_tactile.sh
#
# Disable tactile (pure vision baseline):
#   TACTILE_CFG=none SMOKE=1 bash so101_tools/run_so101_record_tactile.sh
#
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

DEFAULT_FOLLOWER_BY_ID="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AB0180255-if00"
DEFAULT_LEADER_BY_ID="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AB0180084-if00"
if [ -z "${FOLLOWER_PORT:-}" ]; then
    [ -e "$DEFAULT_FOLLOWER_BY_ID" ] && FOLLOWER_PORT="$DEFAULT_FOLLOWER_BY_ID" || FOLLOWER_PORT="/dev/ttyACM0"
fi
if [ -z "${LEADER_PORT:-}" ]; then
    [ -e "$DEFAULT_LEADER_BY_ID" ] && LEADER_PORT="$DEFAULT_LEADER_BY_ID" || LEADER_PORT="/dev/ttyACM1"
fi
if [ -z "${TOP_CAM:-}" ]; then
    [ -e "/dev/cam_top" ] && TOP_CAM="/dev/cam_top" || TOP_CAM="/dev/video0"
fi
if [ -z "${WRIST_CAM:-}" ]; then
    [ -e "/dev/cam_wrist" ] && WRIST_CAM="/dev/cam_wrist" || WRIST_CAM="/dev/video2"
fi

FOLLOWER_ID="${FOLLOWER_ID:-so101_follower}"
LEADER_ID="${LEADER_ID:-so101_leader}"
FPS="${FPS:-30}"
TOP_FOURCC="${TOP_FOURCC:-MJPG}"
# Keep empty or YUYV at 30 fps for icspring wrist camera (MJPG 640x480 is 60 fps only).
WRIST_FOURCC="${WRIST_FOURCC:-}"
DISPLAY_DATA="${DISPLAY_DATA:-false}"
PUSH_TO_HUB="${PUSH_TO_HUB:-false}"
RESUME="${RESUME:-false}"
TASK="${TASK:-Pick up the black test tube and insert it into the hole in the white rack}"
DATASET_ROOT="${DATASET_ROOT:-}"

if [ "${SMOKE:-0}" = "1" ]; then
    # Note: lerobot-record already appends a timestamp suffix automatically when creating dirs.
    REPO_ID="${REPO_ID:-local/so101_tactile_smoke}"
    NUM_EPISODES="${NUM_EPISODES:-1}"
    EPISODE_TIME_S="${EPISODE_TIME_S:-30}"
    RESET_TIME_S="${RESET_TIME_S:-5}"
else
    # Real teleop test-tube pick+insert takes ~10-14 s; keep episodes concise (25 s default)
    # to avoid long idle tails at the end of every demo.
    REPO_ID="${REPO_ID:-local/so101_test_tube_tactile}"
    NUM_EPISODES="${NUM_EPISODES:-60}"
    EPISODE_TIME_S="${EPISODE_TIME_S:-25}"
    RESET_TIME_S="${RESET_TIME_S:-8}"
fi

if [ "${TACTILE_CFG+set}" != "set" ]; then
    TACTILE_CFG="configs/tactile_paxini_so101.json"
fi
[ "$TACTILE_CFG" = "none" ] && TACTILE_CFG=""

PY_BIN="${PY_BIN:-$HOME/anaconda3/envs/rlt/bin/python}"
[ -x "$PY_BIN" ] || PY_BIN="$(command -v python3 || command -v python)"
RECORD_BIN="${RECORD_BIN:-$HOME/anaconda3/envs/rlt/bin/lerobot-record}"
[ -x "$RECORD_BIN" ] || RECORD_BIN="$(command -v lerobot-record)"

# ---------- 1. Clean up orphan Rerun viewers ----------
if pgrep -f 'rerun_cli/rerun' >/dev/null 2>&1; then
    echo "==> Cleaning up leftover Rerun viewer"
    pkill -f 'rerun_cli/rerun' 2>/dev/null || true
    sleep 1
    pkill -9 -f 'rerun_cli/rerun' 2>/dev/null || true
fi

# ---------- 2. Serial-port & tactile-config preflight ----------
echo "==> Checking serial ports & tactile config"
fail=0
for p in "$FOLLOWER_PORT" "$LEADER_PORT"; do
    if [ ! -e "$p" ] || [ ! -r "$p" ] || [ ! -w "$p" ]; then
        echo "    [FAIL] $p missing or not readable/writable" >&2
        fail=1
    else
        echo "    [OK] $p"
    fi
done

TACTILE_ARGS=()
if [ -n "$TACTILE_CFG" ]; then
    if [ ! -f "$TACTILE_CFG" ]; then
        echo "    [FAIL] TACTILE_CFG not found: $TACTILE_CFG" >&2
        fail=1
    else
        echo "    [OK] tactile config: $TACTILE_CFG"
        TACTILE_ARGS+=("--robot.tactile_config_path=$TACTILE_CFG")
    fi
else
    echo "    [INFO] tactile disabled (pure-vision recording)"
fi

if [ "$fail" -ne 0 ]; then
    echo "Fix permissions with:  sudo bash $SCRIPT_DIR/fix_so101_permission.sh" >&2
    exit 1
fi

# ---------- 3. Camera preflight (3 retries) ----------
echo "==> Camera preflight"
TOP_CAM="$TOP_CAM" WRIST_CAM="$WRIST_CAM" "$PY_BIN" - <<'PYEOF' || exit 1
import cv2, os, sys, time
ok = True
for key in ("TOP_CAM", "WRIST_CAM"):
    p = os.environ[key]
    good = False
    for _ in range(3):
        cap = cv2.VideoCapture(p, cv2.CAP_V4L2)
        if cap.isOpened():
            r, _ = cap.read()
            cap.release()
            if r:
                good = True
                break
        else:
            cap.release()
        time.sleep(1.0)
    print(("    [OK] " if good else "    [FAIL] ") + key + " -> " + p)
    ok = ok and good
sys.exit(0 if ok else 1)
PYEOF

TOP_SPEC="type: opencv, index_or_path: $TOP_CAM, width: 640, height: 480, fps: $FPS"
[ -n "$TOP_FOURCC" ] && TOP_SPEC="$TOP_SPEC, fourcc: $TOP_FOURCC"
WRIST_SPEC="type: opencv, index_or_path: $WRIST_CAM, width: 640, height: 480, fps: $FPS"
[ -n "$WRIST_FOURCC" ] && WRIST_SPEC="$WRIST_SPEC, fourcc: $WRIST_FOURCC"
CAMERAS_ARG="{top: {$TOP_SPEC}, wrist: {$WRIST_SPEC}}"

EXTRA_DATASET_ARGS=()
if [ "$RESUME" = "true" ] && [ -z "$DATASET_ROOT" ]; then
    # LeRobotDataset.resume() requires an explicit --dataset.root directory.
    DATASET_ROOT="${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot}/${REPO_ID}"
fi
[ -n "$DATASET_ROOT" ] && EXTRA_DATASET_ARGS+=("--dataset.root=$DATASET_ROOT")
[ "$RESUME" = "true" ] && EXTRA_DATASET_ARGS+=("--resume=true")

# ---------- 4. Launch ----------
echo "==> Recording summary"
echo "    repo_id       : $REPO_ID"
[ -n "$DATASET_ROOT" ] && echo "    dataset_root  : $DATASET_ROOT"
echo "    task          : $TASK"
echo "    episodes      : $NUM_EPISODES  (${EPISODE_TIME_S}s ep / ${RESET_TIME_S}s reset @ ${FPS} fps)"
echo "    tactile       : ${TACTILE_CFG:-OFF}"
echo "    push_to_hub   : $PUSH_TO_HUB  |  resume: $RESUME  |  display: $DISPLAY_DATA"
echo "    cameras       : $CAMERAS_ARG"
echo "    controls      : keep gripper unloaded at startup for initial auto-tare; Ctrl+C to abort."
echo

exec "$RECORD_BIN" \
    --robot.type=so101_follower \
    --robot.port="$FOLLOWER_PORT" \
    --robot.id="$FOLLOWER_ID" \
    "${TACTILE_ARGS[@]}" \
    --robot.cameras="$CAMERAS_ARG" \
    --teleop.type=so101_leader \
    --teleop.port="$LEADER_PORT" \
    --teleop.id="$LEADER_ID" \
    --dataset.repo_id="$REPO_ID" \
    --dataset.single_task="$TASK" \
    --dataset.fps="$FPS" \
    --dataset.num_episodes="$NUM_EPISODES" \
    --dataset.episode_time_s="$EPISODE_TIME_S" \
    --dataset.reset_time_s="$RESET_TIME_S" \
    --dataset.push_to_hub="$PUSH_TO_HUB" \
    "${EXTRA_DATASET_ARGS[@]}" \
    --display_data="$DISPLAY_DATA" \
    "$@"
