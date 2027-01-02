#!/bin/bash
# One-Click Multi-Node Native Build, Verification & Deployment for Maxwell Apple Silicon Cluster.
# Auto-detects each node's local MLX_ROOT so cross-machine dyld/rpath mismatches NEVER happen!
#
# Usage:
#   ./scripts/deploy_cluster.sh                      # deploys to shiqis-jarvis + 192.168.1.132
#   ./scripts/deploy_cluster.sh --with-macbook       # also builds worker on Shiqis-MacBook-Pro.local (M5 Pro)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PRIMARY="shiqis-jarvis"
PEER_LAN="shiqi@192.168.1.132"
WITH_MBP=0
for arg in "$@"; do
  [ "$arg" = "--with-macbook" ] && WITH_MBP=1
done

echo "=== [1/4] Syncing C++20 source + Makefile to $PRIMARY ==="
ssh "$PRIMARY" "mkdir -p /tmp/maxwell/src"
scp -q "$ROOT_DIR/Makefile" "$PRIMARY:/tmp/maxwell/Makefile"
scp -q "$ROOT_DIR"/src/*.hpp "$ROOT_DIR"/src/*.cpp "$PRIMARY:/tmp/maxwell/src/"

echo "=== [2/4] Parallel Native Build on $PRIMARY & $PEER_LAN (auto-detected MLX_ROOT) ==="
ssh "$PRIMARY" 'bash -s' <<'REMOTE_EOF'
set -euo pipefail
detect_mlx() {
  local d
  d=$(find /tmp/mlx_exp65 /Users/shiqi /opt -maxdepth 6 -name "libmlx.dylib" 2>/dev/null | head -n 1 || true)
  if [ -n "$d" ]; then dirname "$(dirname "$d")"; fi
}

# Sync source to LAN Peer Mac Mini
ssh -o ConnectTimeout=5 shiqi@192.168.1.132 "mkdir -p /tmp/maxwell/src"
scp -q /tmp/maxwell/Makefile shiqi@192.168.1.132:/tmp/maxwell/Makefile
scp -q /tmp/maxwell/src/*.hpp /tmp/maxwell/src/*.cpp shiqi@192.168.1.132:/tmp/maxwell/src/

# Build Mac Mini natively in background with its own MLX_ROOT
(
  ssh shiqi@192.168.1.132 'bash -s' <<'MINI_EOF'
  set -euo pipefail
  MLX_LIB=$(find /Users/shiqi /tmp /opt -maxdepth 6 -name "libmlx.dylib" 2>/dev/null | head -n 1)
  MLX_ROOT=$(dirname "$(dirname "$MLX_LIB")")
  echo "  [mini] Native build with MLX_ROOT=$MLX_ROOT"
  cd /tmp/maxwell
  make -j8 MLX_ROOT="$MLX_ROOT" build/maxwell-worker
  mkdir -p /tmp/metal_rl_cluster/build
  [ build/maxwell-worker -ef /tmp/metal_rl_cluster/build/maxwell-worker ] || cp -f build/maxwell-worker /tmp/metal_rl_cluster/build/maxwell-worker
MINI_EOF
) &
PID_MINI=$!

# Build Primary Jarvis natively
MLX_ROOT_J=$(detect_mlx)
echo "  [jarvis] Native build with MLX_ROOT=$MLX_ROOT_J"
cd /tmp/maxwell
make -j8 MLX_ROOT="$MLX_ROOT_J" build/maxwell build/maxwell-worker

wait "$PID_MINI"
echo "  [OK] Both nodes compiled natively!"
REMOTE_EOF

if [ "$WITH_MBP" = "1" ]; then
  echo "=== [2b] Elastic M5 Pro (Shiqis-MacBook-Pro.local) native worker build ==="
  ssh -o ConnectTimeout=5 Shiqis-MacBook-Pro.local "mkdir -p /tmp/maxwell/src" && \
  scp -q "$ROOT_DIR/Makefile" Shiqis-MacBook-Pro.local:/tmp/maxwell/Makefile && \
  scp -q "$ROOT_DIR"/src/*.hpp "$ROOT_DIR"/src/*.cpp Shiqis-MacBook-Pro.local:/tmp/maxwell/src/ && \
  ssh Shiqis-MacBook-Pro.local 'MLX_LIB=$(find /Users /tmp /opt -maxdepth 6 -name "libmlx.dylib" 2>/dev/null | head -n 1); MLX_ROOT=$(dirname "$(dirname "$MLX_LIB")"); cd /tmp/maxwell && make -j8 MLX_ROOT="$MLX_ROOT" build/maxwell-worker' || \
  echo "  [WARN] MacBook Pro unreachable; continuing with Jarvis + Mini."
fi

echo "=== [3/4] Running Self-Tests on $PRIMARY ==="
ssh "$PRIMARY" 'cd /tmp/maxwell && ./build/maxwell --test-web'

echo "=== [4/4] Restarting Live Dual-Node Maxwell Cluster & Health Check ==="
ssh "$PRIMARY" 'pkill -f "build/maxwell --port 9100" 2>/dev/null || true
sleep 1
cd /tmp/maxwell
nohup ./build/maxwell --port 9100 --http-port 5173 --tick 16 --jarvis-slots 32 --mini-slots 8 --checkpoint-dir /tmp/maxwell/runs/frontier_e2e --resume > /tmp/maxwell/live_cluster.log 2>&1 < /dev/null &
for i in $(seq 1 15); do
  if curl -sf http://127.0.0.1:5173/api/jobs >/dev/null 2>&1; then
    echo "  [OK] Maxwell API :5173 healthy after ${i}s!"
    curl -s http://127.0.0.1:5173/api/jobs | head -c 260; echo ""
    exit 0
  fi
  sleep 1
done
echo "  [ERR] Maxwell API :5173 did not come up in 15s!"
tail -n 20 /tmp/maxwell/live_cluster.log
exit 1'
