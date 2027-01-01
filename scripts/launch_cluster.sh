#!/usr/bin/env bash
# Launch 2-node C++20 + Metal cluster across shiqis-jarvis (Rank 0, M4 Pro 20-core)
# and shiqis-mac-mini (Rank 1, M4 10-core) over LAN ring (0.76ms RTT) — ZERO Python!
set -euo pipefail

JARVIS_IP="192.168.1.159"
MINI_IP="192.168.1.132"
PORT="32323"
WORK_DIR="${WORK_DIR:-/tmp/metal_rl_cluster}"
MODEL_PATH="/Users/shiqi/models/MiniCPM5-2B/model-00000-of-00001.safetensors"

# Generate MLX ring hostfile (`["ip:port", ...]`)
cat <<EOF > "${WORK_DIR}/ring_hosts.json"
["${JARVIS_IP}:${PORT}", "${MINI_IP}:${PORT}"]
EOF

# Sync ring hostfile to Mac Mini
scp -q "${WORK_DIR}/ring_hosts.json" "shiqi@${MINI_IP}:${WORK_DIR}/ring_hosts.json"

echo "=== Launching 2-Node C++20 Metal Cluster (Jarvis M4 Pro + Mac Mini M4) ==="
# Launch Rank 1 on Mac Mini in background
ssh -o BatchMode=yes "shiqi@${MINI_IP}" \
  "MLX_RANK=1 MLX_HOSTFILE=${WORK_DIR}/ring_hosts.json ${WORK_DIR}/metal_rl_engine --backend ring --model ${WORK_DIR}/model-00000-of-00001.safetensors $*" &
PID_R1=$!

# Launch Rank 0 on Jarvis in foreground
MLX_RANK=0 MLX_HOSTFILE="${WORK_DIR}/ring_hosts.json" \
  "${WORK_DIR}/metal_rl_engine" --backend ring --model "${MODEL_PATH}" "$@"

wait "${PID_R1}"
echo "=== 2-Node Cluster Run Finished Cleanly ==="
