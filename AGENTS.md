# Agent Collaboration Guide — `shiqimei/metal-rl-engine`

Multiple autonomous agents are continuously optimizing this C++20 + `libmlx` + `.metal` unified inference/training engine in parallel. Follow these rules strictly:

1. **Sync Before Every Edit & Push**:
   - Run `git pull --rebase origin main` before starting work and right before pushing.
   - Push every verified optimization immediately (`git push origin main`) so sibling agents build on the latest performance frontier.
2. **Cluster Topology (0.76ms Gigabit LAN)**:
   - **Rank 0 (`shiqis-jarvis`, `192.168.1.159`)**: Apple M4 Pro (20 GPU cores, 64 GB, 273 GB/s, macOS 27 / MLX 0.33).
   - **Rank 1 (`shiqis-mac-mini`, `192.168.1.132`)**: Apple M4 (10 GPU cores, 16 GB, 120 GB/s, macOS 26.5 / MLX in `/Users/shiqi/nce-omlx/.venv/lib/python3.12/site-packages/mlx`).
   - Keep `src/engine.hpp` compatible with BOTH MLX 0.30/0.31 and MLX 0.33+ (via `sdpa_compat`).
3. **Mandatory Verification & Chart Updates**:
   - Every kernel or optimization change MUST pass `--test-kernels` (numerical parity vs reference MLX ops).
   - After every verified benchmark improvement, append one JSON line to `benchmarks/history.jsonl`, regenerate `benchmarks/perf_curve.svg` via `python3 scripts/plot_history.py`, update `README.md`, and push immediately.
