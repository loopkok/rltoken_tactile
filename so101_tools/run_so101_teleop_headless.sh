#!/usr/bin/env bash
#
# Headless SO-101 teleoperation launcher (with optional dual Paxini tactile).
#
# Features:
#   1. Cleans up orphan Rerun viewers holding port 9876 from aborted runs.
#   2. Auto-prefers stable /dev/serial/by-id paths (all 4 devices share CH343
#      1a86:55d3) and /dev/cam_{top,wrist} udev symlinks, with /dev/ttyACM* and
#      /dev/video* fallbacks.
#   3. Avoids the icspring wrist-camera trap: MJPG 640x480 only supports 60 fps,
#      so wrist defaults to YUYV (empty WRIST_FOURCC) at 30 fps.
#   4. Optional dual-finger Paxini tactile via TACTILE_CFG (default enabled).
#      Pass TACTILE_CFG="" or TACTILE_CFG=none to run without tactile.
#
# Usage:
#   bash so101_tools/run_so101_teleop_headless.sh
#   TACTILE_CFG=none bash so101_tools/run_so101_teleop_headless.sh
#   DISPLAY_DATA=true FPS=30 bash so101_tools/run_so101_teleop_headless.sh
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
# Unset -> use calibrated dual Paxini config; set TACTILE_CFG="" or "none" to disable.
if [ "${TACTILE_CFG+set}" != "set" ]; then
    TACTILE_CFG="configs/tactile_paxini_so101.json"
fi
[ "$TACTILE_CFG" = "none" ] && TACTILE_CFG=""

PY_BIN="${PY_BIN:-$HOME/anaconda3/envs/rlt/bin/python}"
[ -x "$PY_BIN" ] || PY_BIN="$(command -v python3 || command -v python)"
TELEOP_BIN="${TELEOP_BIN:-$HOME/anaconda3/envs/rlt/bin/lerobot-teleoperate}"
[ -x "$TELEOP_BIN" ] || TELEOP_BIN="$(command -v lerobot-teleoperate)"

# ---------- 1. Clean up orphan Rerun viewers ----------
if pgrep -f 'rerun_cli/rerun' >/dev/null 2>&1; then
    echo "==> Found a leftover Rerun viewer, cleaning up"
    pkill -f 'rerun_cli/rerun' 2>/dev/null || true
    sleep 1
    if pgrep -f 'rerun_cli/rerun' >/dev/null 2>&1; then
        echo "    Still running, forcing termination"
        pkill -9 -f 'rerun_cli/rerun' 2>/dev/null || true
        sleep 1
    fi
    echo "    Cleaned up (port 9876 released)"
else
    echo "==> No leftover Rerun viewer"
fi

# ---------- 2. Serial-port & tactile-config preflight ----------
echo "==> Checking serial ports"
fail=0
for p in "$FOLLOWER_PORT" "$LEADER_PORT"; do
    if [ ! -e "$p" ]; then
        echo "    [FAIL] $p does not exist (arm not plugged in?)" >&2
        fail=1
        continue
    fi
    if [ ! -r "$p" ] || [ ! -w "$p" ]; then
        echo "    [FAIL] $p is not readable/writable" >&2
        ls -lL "$p" >&2
        fail=1
        continue
    fi
    echo "    [OK] $p"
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
    echo "    [INFO] tactile disabled (TACTILE_CFG empty)"
fi

if [ "$fail" -ne 0 ]; then
    echo >&2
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

# ---------- 4. Launch ----------
echo "==> Starting lerobot-teleoperate (fps=$FPS, display=$DISPLAY_DATA, tactile=${TACTILE_CFG:-off})"
echo "    cameras: $CAMERAS_ARG"
echo

exec "$TELEOP_BIN" \
    --robot.type=so101_follower \
    --robot.port="$FOLLOWER_PORT" \
    --robot.id="$FOLLOWER_ID" \
    "${TACTILE_ARGS[@]}" \
    --robot.cameras="$CAMERAS_ARG" \
    --teleop.type=so101_leader \
    --teleop.port="$LEADER_PORT" \
    --teleop.id="$LEADER_ID" \
    --fps="$FPS" \
    --display_data="$DISPLAY_DATA" \
    "$@"
