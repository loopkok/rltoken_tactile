#!/usr/bin/env bash
# Open an encrypted SSH local port-forward tunnel from the SO-101 robot host
# (192.168.50.3) to the remote GPU inference server (rlt_remote_server.py).
#
# Usage:
#   bash so101_tools/run_remote_tunnel.sh
#   GPU_HOST=180.163.75.205 GPU_PORT=6024 GPU_USER=loopkok LOCAL_PORT=18090 bash so101_tools/run_remote_tunnel.sh
#
# Keep this running in a dedicated terminal or tmux session (`tmux new -As rlt_tunnel`).
set -euo pipefail

GPU_USER="${GPU_USER:-loopkok}"
GPU_HOST="${GPU_HOST:-180.163.75.205}"
GPU_PORT="${GPU_PORT:-6024}"
LOCAL_PORT="${LOCAL_PORT:-18090}"
REMOTE_PORT="${REMOTE_PORT:-18090}"

echo "==> Opening SSH tunnel: 127.0.0.1:${LOCAL_PORT} -> ${GPU_USER}@${GPU_HOST}:${GPU_PORT} (remote 127.0.0.1:${REMOTE_PORT})"
echo "    Press Ctrl+C to close. Test with:"
echo "    python scripts/rlt_remote_server.py --probe tcp://127.0.0.1:${LOCAL_PORT}"

exec ssh -N \
  -p "${GPU_PORT}" \
  -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" \
  -o ServerAliveInterval=15 \
  -o ServerAliveCountMax=3 \
  -o ExitOnForwardFailure=yes \
  -o TCPKeepAlive=yes \
  -o Compression=no \
  "${GPU_USER}@${GPU_HOST}"
