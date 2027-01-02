CXX := clang++
MLX_ROOT ?= /tmp/mlx_exp65/lib/python3.12/site-packages/mlx
CXXFLAGS := -std=c++20 -O3 -mcpu=apple-m4 -ffast-math -Isrc -I$(MLX_ROOT)/include
LDFLAGS := -L$(MLX_ROOT)/lib -Wl,-rpath,$(MLX_ROOT)/lib -Wl,-rpath,@executable_path/lib -lmlx

TARGET := build/maxwell-bench

all: build/maxwell build/maxwell-worker build/maxwell-bench

build/maxwell-bench: src/main.cpp src/decode_batches.hpp src/engine.hpp src/orpo_pairs.hpp src/work.hpp src/kernels.hpp src/distributed.hpp src/lookup.hpp src/lookup_policy.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/main.cpp $(LDFLAGS) -o $@

build/maxwell-worker: src/rl_worker.cpp src/engine.hpp src/orpo_pairs.hpp src/work.hpp src/kernels.hpp src/distributed.hpp src/lookup.hpp src/lookup_policy.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/rl_worker.cpp $(LDFLAGS) -o $@

build/maxwell: src/raas_server.cpp src/raas_mcs.hpp src/raas_queue.hpp src/raas_sandbox.hpp src/raas_service.hpp src/raas_sessions.hpp src/raas_audit.hpp src/raas_http.hpp src/raas_store.hpp src/raas_web.hpp src/tokenizer.hpp
	@mkdir -p build
	$(CXX) -std=c++20 -O3 -mcpu=apple-m4 -pthread -Isrc src/raas_server.cpp -lsqlite3 -o $@

# Legacy binary aliases for backward compatibility
build/metal_rl_engine: build/maxwell-bench
	ln -sf maxwell-bench $@

build/metal_rl_worker: build/maxwell-worker
	ln -sf maxwell-worker $@

build/metal_raas_server: build/maxwell
	ln -sf maxwell $@

.PHONY: test-worker
test-worker: build/maxwell-worker
	@test -n "$(MODEL)" || { echo 'Set MODEL to the MiniCPM5 checkpoint'; exit 1; }
	bash tests/worker_rpc.sh ./$< "$(MODEL)" benchmarks/lookup.ids
	bash tests/worker_sampling.sh ./$< "$(MODEL)" benchmarks/lookup.ids

build/test_cache_gate_up: tests/cache_gate_up.cpp src/engine.hpp src/orpo_pairs.hpp src/work.hpp src/kernels.hpp src/distributed.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

.PHONY: test-cache
test-cache: build/test_cache_gate_up
	@test -n "$(MODEL)" || { echo 'Set MODEL to the MiniCPM5 checkpoint'; exit 1; }
	./$< "$(MODEL)" 64 4
	./$< "$(MODEL)" 128 4
	./$< "$(MODEL)" 128 3

.PHONY: test-head-cache
test-head-cache: build/test_cache_gate_up
	@test -n "$(MODEL)" || { echo 'Set MODEL to the MiniCPM5 checkpoint'; exit 1; }
	./$< "$(MODEL)" 64 4 --head
	./$< "$(MODEL)" 128 4 --head
	./$< "$(MODEL)" 128 3 --head

build/test_cache_train: tests/cache_train.cpp src/engine.hpp src/orpo_pairs.hpp src/work.hpp src/kernels.hpp src/distributed.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

.PHONY: test-train-cache
test-train-cache: build/test_cache_train
	@test -n "$(MODEL)" || { echo 'Set MODEL to the MiniCPM5 checkpoint'; exit 1; }
	./$< "$(MODEL)" 64 4
	./$< "$(MODEL)" 128 4
	./$< "$(MODEL)" 128 3

.PHONY: test-work
test-work:
	$(CXX) -std=c++20 -Isrc -fsyntax-only tests/work.cpp

.PHONY: test-decode-batches
test-decode-batches:
	@mkdir -p build
	$(CXX) -std=c++20 -Wall -Wextra -Isrc tests/decode_batches.cpp -o build/test_decode_batches
	./build/test_decode_batches

build/test_decode_width: tests/decode_width.cpp src/decode_batches.hpp src/engine.hpp src/orpo_pairs.hpp src/work.hpp src/kernels.hpp src/distributed.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

clean:
	rm -rf build

build/test_orpo_pairs: tests/orpo_pairs.cpp src/engine.hpp src/orpo_pairs.hpp src/work.hpp src/kernels.hpp src/distributed.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

.PHONY: test-orpo-pairs
test-orpo-pairs: build/test_orpo_pairs
	@test -n "$(MODEL)" || { echo 'Set MODEL to the MiniCPM5 checkpoint'; exit 1; }
	./$< --model "$(MODEL)"

.PHONY: test-orpo-mixed
test-orpo-mixed: build/test_orpo_pairs
	@test -n "$(MODEL)" || { echo 'Set MODEL to the MiniCPM5 checkpoint'; exit 1; }
	./$< --model "$(MODEL)" --bf16-blocks

.PHONY: test-orpo-cache
test-orpo-cache: build/test_orpo_pairs
	@test -n "$(MODEL)" || { echo 'Set MODEL to the MiniCPM5 checkpoint'; exit 1; }
	./$< --model "$(MODEL)" --cache-train-all

.PHONY: test-lookup
test-lookup:
	@mkdir -p build
	$(CXX) -std=c++20 -Wall -Wextra -Isrc tests/lookup.cpp -o build/test_lookup
	./build/test_lookup

build/test_lookup_gpu: tests/lookup_gpu.cpp src/lookup.hpp src/lookup_policy.hpp src/engine.hpp src/orpo_pairs.hpp src/work.hpp src/kernels.hpp src/distributed.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

.PHONY: test-lookup-gpu
test-lookup-gpu: build/test_lookup_gpu
	@test -n "$(MODEL)" || { echo 'Set MODEL to the MiniCPM5 checkpoint'; exit 1; }
	./$< --model "$(MODEL)"

.PHONY: test-orpo-attention
test-orpo-attention: build/test_orpo_pairs
	@test -n "$(MODEL)" || { echo 'Set MODEL to the MiniCPM5 checkpoint'; exit 1; }
	./$< --model "$(MODEL)" --share-attention

build/test_gqa_mma: tests/gqa_mma.cpp src/engine.hpp src/work.hpp src/kernels.hpp src/distributed.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

.PHONY: test-gqa-mma
test-gqa-mma: build/test_gqa_mma
	@test -n "$(MODEL)" || { echo 'Set MODEL to the MiniCPM5 checkpoint'; exit 1; }
	./$< "$(MODEL)"

build/test_orpo_overlap: tests/orpo_overlap.cpp src/engine.hpp src/orpo_pairs.hpp src/work.hpp src/kernels.hpp src/distributed.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

# Web UI (standalone Vite server w/ HMR on :5174, proxies /api + /metrics to MAXWELL_API)
.PHONY: web-dev web-build web-preview web-check web-launchd-install
web/node_modules: web/package.json
	cd web && npm install --no-audit --no-fund
web-dev: web/node_modules
	cd web && npm run dev
web-build: web/node_modules
	cd web && npm run build
web-preview: web-build
	cd web && npm run preview
# CI gate: clean install from the lockfile, strict typecheck, production build.
web-check:
	cd web && npm ci --no-audit --no-fund && npx tsc -b && npx vite build
# macOS: keep the Web UI running under launchd (restarts on crash / login).
web-launchd-install: web/node_modules
	cp deploy/launchd/com.maxwell.web.plist ~/Library/LaunchAgents/
	-launchctl bootout gui/$$(id -u)/com.maxwell.web 2>/dev/null
	launchctl bootstrap gui/$$(id -u) ~/Library/LaunchAgents/com.maxwell.web.plist
