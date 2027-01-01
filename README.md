# metal-rl-engine

Pure **C++20 + `libmlx` + custom `.metal` fused kernel** unified inference & RL (`STaR + ORPO`) engine for Apple Silicon clusters (`Jarvis M4 Pro` + `Mac Mini M4`).

## Performance Progression (`v0` Baseline → `v23`)

![Performance Progression](benchmarks/perf_curve.svg)

| Version | Milestone | `B=1` Decode (M4 Pro) | `B=1` Spec estimate | Cluster Decode | Synchronized ORPO Train |
|---|---|---:|---:|---:|---:|
| **`v0`** | Baseline Python `mlx_lm.generate()` | `46.6 tok/s` | `46.6 tok/s` | `46.6 tok/s` | `74.7 tok/s` |
| **`v1`** | Python `FastMLXEngine` (`B=64`, Prefix Fork) | `78.5 tok/s` | `78.5 tok/s` | `963.3 tok/s` | `513.0 tok/s` |
| **`v2`** | C++20 + `.metal` Fused Kernels (1-Node) | `150.5 tok/s` | `150.5 tok/s` | `1,129.2 tok/s` | `489.6 tok/s` |
| **`v3`** | 2-Node LAN `ring` (Jarvis + Mac Mini, 1:1) | `152.4 tok/s` | `152.4 tok/s` | `1,685.7 tok/s` | `408.9 tok/s` |
| **`v4`** | GPU `spec_verify_metal` + 2:1 ORPO + Q4 Repack | `152.0 tok/s` | `559.2 tok/s` | `1,685.8 tok/s` | `613.4 tok/s` |
| **`v5`** | Q4 `g128` + `B=128/64` + Batched `B=4/2` ORPO | `157.8 tok/s` | `554.8 tok/s` (8L: `300.6`) | `1,772.4 tok/s` (38.0x) | `619.5 tok/s` (8.3x) |
| **`v6`** | Coalesced 1-Shot `all_sum` + Assistant-Masked `lm_head` | `158.6 tok/s` | `565.9 tok/s` | `1,771.7 tok/s` | `706.7 tok/s` (9.5x) |
| **`v7`** | 4th `.metal` Kernel `fused_qkv_rope_metal` (`-462` ops/tok) | `156.3 tok/s` | `550.9 tok/s` | **`1,778.1 tok/s` (38.2x!)** | `697.9 tok/s` |
| **`v8`** | `K=7` GEMV SpecDecode + `L16..41` Selective ORPO + `--test-kernels` | `156.3 tok/s` (`95.0` M4 Q3) | **`824.2 tok/s`** | **`1,778.1 tok/s` (38.2x!)** | **`891.7 tok/s` Q3 / `783.6` Q4** |
| **`v9`** | **Pre-Tape Frozen `L00..15` + 3:1 `B=6/2` ORPO + Q3 `g128`** | **`177.1 tok/s`** | **`824.2 tok/s` Q3 / `789.3` Q4 (8L: `387.7`!)** | **`1,778.1 tok/s` (`B=128/64` sweet spot)** | **`891.7 tok/s` Q3 / `862.6` Q4 (11.9x!)** |
| **`v10`** | Q4 `g128` + cached gate/up | `155.9 tok/s` | `816.8 tok/s` | **`1,807.4 tok/s`** | **`923.7 tok/s` Q4** |
| **`v11`** | Q4 `g128` + rank 0 training cache | `156.3 tok/s` | `710.1 tok/s` | `1,807.9 tok/s` | **`972.9 tok/s` Q4** |
| **`v12`** | Q4 `g128` + fused SwiGLU backward | `156.2 tok/s` | `719.1 tok/s` | `1,807.7 tok/s` | **`1,038.0 tok/s` Q4** |
| **`v13`** | Q4 `g128` + cached vocabulary projection | `156.0 tok/s` | `826.0 tok/s` | `1,800.6 tok/s` | `1,031.6 tok/s` Q4 |
| **`v13-12`** | Same configuration, 12 timed ORPO steps | `156.6 tok/s` | `709.8 tok/s` | `1,823.3 tok/s` | `1,030.7 tok/s` Q4 |
| **`v14`** | Same-pair ORPO comparison, 4 steps | — | — | — | **`1,339.1 tok/s` Q4** |
| **`v15`** | Shared prompts, BF16 blocks, 12 steps | `156.0 tok/s` | `832.0 tok/s` | `1,822.9 tok/s` | **`1,491.1 tok/s` Q4** |
| **`v16`** | 2:1 ORPO, full cache on both ranks | `156.2 tok/s` | `825.0 tok/s` | `1,801.7 tok/s` | `1,571.9 tok/s` Q4 |
| **`v17`** | **`--bf16-head` + `--cache-decode-all` + `L=1` zero-copy reshape** | `156.3 tok/s` | `714.9 tok/s` | **`1,818.8 tok/s`** (`620.6` Mini!) | **`1,642.5 tok/s` Q4 (`9.07` TFLOPS, `-1 GiB` RAM!)** |
| **`v17-L`** | Measured prompt lookup, eight prompts | [See paired results](#measured-prompt-lookup) | — | — | — |
| **`v18`** | **6th `.metal` kernel `train_res_rmsnorm_bf16` (`custom_vjp`, `-312` dispatches/step)** | `154.6 tok/s` (`77.0` Mini) | **`833.2 tok/s`** (`7.68 ms`) | **`1,825.9 tok/s` (`8.40` TFLOPS, Mini `625.8`!)** | **`1,653.1 tok/s` Q4 (`9.12` TFLOPS, `<10 GiB` RAM!)** |
| **`v19`** | Shared causal attention for preference pairs | `156.2 tok/s` | `715.1 tok/s` | `1,822.2 tok/s` | **`1,701.7 tok/s` Q4** |
| **`v20`** | GQA query fold onto MMA attention | `156.0 tok/s` | `714.9 tok/s` | **`1,949.3 tok/s`** (`657.8` Mini) | `1,695.9 tok/s` Q4 |
| **`v21`** | Overlap gradient reduction | — | — | — | **`1,732.4 tok/s` Q4** |
| **`v22-M`** | [Mac Mini batch tuning](#decode-batch-size-and-rounding), 658.3 → 677.1 tok/s | — | — | — | — |
| **`v22-G`** | [Mini greedy generation](#greedy-rollouts-with-prefill), 219.9 → 227.3 tok/s | — | — | — | — |
| **`v22-T`** | [Mini compact ORPO tail](#compact-tail-on-the-mac-mini), 584.4 → 593.0 input tok/s | — | — | — | — |
| **`v22`** | [Compact ORPO tail](#compact-orpo-tail) | `156.1 tok/s` | `711.9 tok/s` | `1,948.4 tok/s` | **`1,775.7 tok/s` Q4** |
| **`v23`** | [256/128 decode with projection tiles](#two-node-decode-with-projection-tiles) | — | — | **`2,039.2 tok/s`** | — |

## End-to-End Multi-Turn RL Task Latency (`e2e-v0` → `e2e-v5`)

Measured on real 6-turn procedural black-box agentic rollouts (`48` parallel episodes × `6` turns × `max_new=240` + live bash sandbox execution + in-memory C++20 `ORPO`/`RLOO` LoRA updates + `BB-Val` 8-task held-out eval + `CT25` 25-probe OOD audit), tracked in [`benchmarks/e2e_history.jsonl`](benchmarks/e2e_history.jsonl):

| Version | Milestone | `BB-Val` (8 tasks) | **48-Rollout (6 turns)** | Full RL Round (`R1 ORPO`) | Speedup vs `e2e-v0` |
|---|---|---:|---:|---:|---:|
| **`e2e-v0`** | Initial C++20 `rl_worker` (`B=48` lockstep, no compaction) | `132.8s` | `467.0s` | `488.0s` | `1.00x` |
| **`e2e-v1`** | Active-Slot EOS Compaction + Length-Bucketed Batching | `41.0s` | `201.9s` | `202.0s` | `2.31x` |
| **`e2e-v2`** | Persistent Multi-Turn Delta-KV (`SESS_INIT/STEP/END`) + BF16 | `36.7s` | `94.9s` | `100.7s` | `4.92x` |
| **`e2e-v3`** | LCP Shared-Prefix KV Fork + 2-Bucket Prefill + Fused QKV-RoPE + GQA-MMA | `37.7s` | `82.9s` | `88.6s` | `5.63x` |
| **`e2e-v4`** | True Lossless Hybrid (`BF16 B>=12` + `Q4` tail) + `STOP_FENCE` + 2-Node `36+12` | `9.1s` | `46.3s` | `52.0s` | `10.09x` |
| **`e2e-v5`** | Left-Dense KV Column Compaction + `dense_min=20` + `SYNC_EVERY=12` + 2-Node `36+12` | `5.5s` (`24.1x`) | `35.4s` (`R2: 28.2s`) | `38.8s` (`12.6x`) | `13.19x` (`R2: 16.56x`) |
| **`e2e-v6`** | Zero-Concat Prefill + `async_eval` Pipeline + Threshold Compaction + `32+16` (`dm=24`) | `5.6s` (`23.8x`, `dec=2.74s`) | `27.4s` (`17.04x`) | `30.9s` (`RLOO: 44.1s`) | `17.04x` (Round `15.8x`) |
| **`e2e-v7`** | Group-Aware Tree-Prefix KV Fork + Exact Repetition-Loop Early Stop | `5.1s` (`26.0x`) | `26.3s` (`17.77x`) | `29.8s` (`<30s!`) | `17.77x` (Round `16.4x`) |
| **`e2e-v9`** | `U=4` Active Tree-Prefix Fork + Zero-Concat T2–T6 + Prose Cutoff + `30+18` (`dm=32`) | `4.7s` (`28.3x`, `dec=2.20s`) | `21.9s` (`21.30x`) | `25.4s` (`19.2x`) | `21.30x` (Val `28.3x`) |
| **`e2e-v10`** | Full-Pipeline 2-Node Parallel (Audits + 2-Node RLOO `AVG_LORA` + `30+18`) | `4.6s` (`29.2x` combined!) | `20.8s` (`22.45x`) | `31.4s` (RLOO `9.6s`!) | `22.45x` (Audit `29.2x`) |
| **`e2e-v11`** | Streaming `SLOT_DONE` Bash Overlap + `L24..41` Batched-Prefix RLOO + `B=2` OOD | `4.55s` (`29.7x`!) | `20.2s` (`23.12x`, `bash=0.3s`!) | `28.4s` (RLOO `<30s`!) | `23.12x` (RLOO `17.2x`) |
| **`e2e-v12`** | `L28..41` Hub LoRA + 1-Slot Tail Compaction + `SYNC=16` + `32+16 (dm=33)` | `4.83s` (`28.0x`) | `18.8s` (`24.84x`, `<20s`!) | `27.1s` (ALL 3 rounds `<30s`!) | `24.84x` (RLOO `18.0x`) |
| **`e2e-v13`** | `L30..41` Top-12 Hub + Adaptive Budget (`128/160`) + Streaming `SLOT_DONE` | `4.70s` (`28.8x`) | `18.1s` (`25.80x`!) | `27.0s` (3R+4A=`105.5s`!) | `25.80x` (Full `<2m`!) |
| **`e2e-v14`** | Cross-Slot + Self N-Gram `K=4` Speculative Decode (`cur_B<=6`, 0ms draft) | `4.71s` (OOD `3.60s`!) | `16.3s` (`28.65x`!) | `24.1s` (Full `<100s`!) | `28.65x` (RLOO `20.3x`) |
| **`e2e-v17`** | Hit-Gated `K=4` SpecDecode + `WARM_NGRAMS` + `8+4` RLOO (`4.8s`) + Fused `GEN` | `4.70s` (`28.8x`) | `16.9s` (`27.6x`) | `21.9s` (`22.3x`, 3R+4A=`86.9s`!) | `27.6x` (RLOO `22.3x`) |
| **`e2e-v18`** | Hit-Gated `K=4` SpecDecode + `L34..41` RLOO (`4.3s`!) + Bool-Mask Fused `GEN` | `4.62s` (`29.3x`) | `16.9s` (`27.6x`) | `21.2s` (`23.0x`, RLOO `10.5x`!) | `27.6x` (RLOO `23.0x`) |
| **`e2e-v19`** | **Trained 6.3MB Medusa-3 Heads (`cur_B<=2`) + N-Gram `K=4` + `L34..41` RLOO** | **`4.59s` (`29.5x`, OOD `4.55s`!)** | **`16.9s` (`27.6x`)** | **`21.2s` (`23.0x`, `176ms` sync)** | **`27.6x` (OOD `11.2x`)** |
| **`e2e-v20`** | **`GEN_CACHED` L00..33 CT25 (`2.0s`) + 2-Bucket Prefill + Majority-Hit `K=4` (`cur_B<=8`) + Tile-32 Evict + `64`-tok No-Fence + `36+12`** | **`4.02s` (`33.7x`, CT25 `2.00s`!)** | **`15.4s` (`30.3x`!!)** | **`19.7s` (`24.8x`, `<20s`!)** | **`30.3x` (`3R+4A = 78.6s` `<80s`!!)** |
| **`e2e-v21`** | **100% Pure C++20 Rollout-as-a-Service (`metal_raas_server`): Continuous Slot-Pool (`POOL_*`) + POSIX Sandbox + TCP `:9100` TaskQueue + Async KL-RLOO** | **`4.02s` (`33.7x`)** | **`74.35s` / 144 eps (`1.94/s`, `30k` gtok!)** | **R3 overlap `7.78s` + `4.68s` RLOO** | **99.1% Auto-Balance (`Jarvis 109` vs `Mini 35`, `41.76s` vs `42.14s`!)** |
| **`e2e-v22`** | **Pure C++20 `BpeTokenizer` (`0.09s` bit-exact) + Staleness Gate (`<=1`) + `AuditService` Auto-Rollback (`0.71s`) + TCP `PUSH_TEXT`** | **`0.71s` (`GEN_CACHED` Gate)** | **`76.13s` / 144 eps + 3×RLOO + 3×Audit** | **`4.39s` RLOO (`12` stale dropped)** | **99.92% Auto-Balance (`39.51s` vs `39.54s`, Mini `90.8%` util!)** |
| **`e2e-v23`** | **Pure C++20 OpenAI Responses RFC (`/v1/responses`) + Real `pi` Agent Tool Calling + `560`-tok Prefix-KV Warm (`416ms`!) + Zero-`scp` Binary LoRA (`10.8ms`, 17×!)** | **`0.70s` (`GEN_CACHED` Gate)** | **Real `pi` E2E: `416ms` T1 `TOOL(bash)` + `620ms` T2 (`1.03s`!)** | **`4.09s` RLOO (`10.85ms` bin sync!)** | **`compact_pool_left()` 7×24 恒定显存 + `setrlimit` + `ADD_WORKER` 热插拔** |

- **Zero quality loss**: `CT25` stays lossless at **`15/25 (60.0%)`** across all 3 rounds (`2.35s`), with `SAVE_LORA` → `scp` → `LOAD_LORA` + hot merge syncing `L16..41` LoRA across Jarvis + Mac Mini in **`227–238 ms`**.
- **Breakdown (`e2e-v5`, R1 / R2)**: `prefill = 9.4s / 9.3s` (~86% of sustained M4 Pro BF16 ceiling), `decode = 22.6s / 15.8s`, `bash = 2.8s / 2.9s`, `train = 3.5s (ORPO) / 16.4s (16 RLOO)`.

### Two-node decode with projection tiles

The two Macs delivered **2,039.2 tok/s** (9.38 effective TFLOPS) with 256 requests on the Pro and 128 on the Mini. The Mini executes its attention output and MLP down projections in groups of 64 rows. The rest of the model sees the full batch. The default stays at 128/64 for lower latency.

| Batch Pro / Mini | Sum of independent rates | tok/s Pro / Mini | ms/step Pro / Mini | Peak active MiB Pro / Mini |
|---|---:|---:|---:|---:|
| 128 / 64 (v22) | 1,948.4 | 1,290.8 / 657.6 | 99.2 / 97.3 | 7,826 / 6,894 |
| 256 / 128 | 2,039.2 | 1,369.7 / 669.5 | 186.9 / 191.2 | 9,567 / 7,771 |

The chart uses the lower of 2,039.78 and 2,039.22 tok/s from the ascending passes of two sweeps. These are 64-step decode measurements with four warmup steps and 256 zero-filled KV positions. A training job shared the Pro on the reverse passes, which reached 1,528.05 and 1,622.73 tok/s. The history retains every point. The comparison with v22 is across runs. Throughput at 512/256 still needs an isolated repeat.

Both ranks passed kernel checks. All 6,144 teacher-forced next-token IDs and all newly written KV rows across 42 layers matched the smaller batches at 256/128. The same check passed at 512/256 for 12,288 IDs with projection tiles. The faster untiled 512/256 measurements are excluded because the Mini changed predictions.

```sh
bash scripts/launch_cluster.sh --q4 --g128 --cache-decode-all --cache-head --test-kernels --projection-batch 256/64 --decode-sweep 128,256,512,512,256,128
```

For one configuration replace the sweep with `--batch 256/128`. To check outputs build `make build/test_decode_width` on each Mac and run `build/test_decode_width --model CHECKPOINT --backend ring 128 256 256/64` with the rank and hostfile variables.

### Compact ORPO tail

The 12-step cluster run sustained **1,775.7 input tok/s** (1.734 pairs/s, 9.69 effective TFLOPS). Counting each prompt once gives 1,331.8 tok/s. Peak active memory was 9,445 MiB on the Pro and 7,816 MiB on the Mini.

```sh
bash scripts/launch_cluster.sh --q4 --g128 --test-kernels --batch 128 --lora-start 16 --cache-decode-all --cache-train-all --cache-head --orpo-steps 12 --share-prompts --bf16-blocks --bf16-head --rank0-pairs 2 --share-attention --overlap-reduce --compact-tail
```

The [same change tested on the Mini](#compact-tail-on-the-mac-mini) reduced peak active memory by 269 MiB on the Pro and 78 MiB on the Mini compared with v21. The default decode batches remain 128/64. The speculative column assumes an 80% yield.

Two paired four-step runs reversed the order and used different seeds. Throughput went from 1,747.4 to 1,761.5 tok/s (+0.8%) and from 1,746.5 to 1,761.4 tok/s (+0.9%). The packed attention outputs and input gradients, per-step losses, synchronized gradients and updated adapters matched exactly on both ranks. Build `make build/test_orpo_overlap` on each Mac and run `build/test_orpo_overlap --model CHECKPOINT --backend ring --compact-tail` with rank and hostfile variables. The test includes a one-step comparison.

### Compact tail on the Mac Mini

The standalone M4 Mini went from **584.4 to 593.0 input tok/s** (+1.5%) over 12 timed ORPO updates of one pair each. Peak active memory fell from 7,895 to 7,817 MiB. Counting the prompt once gives 444.8 tok/s. The run reached 3.24 effective TFLOPS.

`--compact-tail` enables shared attention. Splitting Q, K and V lets the backward pass concatenate disjoint gradients and add only the contributions to prompt keys and values. The last attention and adapter retain all 766 rows per pair. Only the 510 scored rows enter the final MLP. The work estimate subtracts the skipped forward and backward products, giving 5.457 GFLOPs per logical input token.

Two four-step comparisons with reversed order measured 583.7 → 593.6 and 585.1 → 592.4 input tok/s. Both gave identical local losses, gradients and updated parameters. The test also checks attention outputs, their input gradients and a single update. The chart keeps standalone training separate from synchronized training.

```sh
make build/test_orpo_overlap
./build/test_orpo_overlap --model "$MODEL" --backend any --compact-tail
./build/metal_rl_engine --model "$MODEL" --q4 --g128 --test-kernels --batch 64 --lora-start 16 --cache-decode-all --cache-train-all --cache-head --orpo-steps 12 --share-prompts --bf16-blocks --bf16-head --rank0-pairs 2 --share-attention --overlap-reduce --compact-tail
```

### Greedy rollouts with prefill

The native worker on the M4 Mini delivered **227.3 generated tok/s** (+3.3%) including padded prompt processing and collection of the output IDs. The reference runs delivered 219.3 and 220.6 tok/s. The two optimized runs between them delivered 227.2 and 227.3 tok/s. The orange point measures the complete generation call with a resident model. The violet decode series starts from a zero-filled KV prefix.

Each call cycled through the `explain`, `planning` and `count` prompts in [lookup.ids](benchmarks/lookup.ids) for 64 requests and returned 16 tokens per slot. The comparison reset the MLX seed to 2027 for each call. When every slot is greedy, the worker still constructs the lazy random draw to advance the key. Returning only the argmax lets MLX skip the vocabulary-wide sampling computation on the GPU.

All output IDs and the next 64 random integers matched the old path for greedy, sampled and mixed-temperature batches. The two non-greedy controls changed by less than 0.1%. Run `make test-worker MODEL="$MODEL"` to check greedy slots and subsequent random outputs on your device.

### Decode batch size and rounding

The M4 Mini processed **677.1 tok/s** at B=256 with 64-row projection tiles, up **2.8%** from B=64. Each row below averages two runs in opposite order, with four warmup steps and 64 timed steps after 256 zero-filled KV slots. Larger batches trade higher throughput for longer waits between tokens. The default cluster batches remain 128/64.

| Mini batch | tok/s, first and second run | Mean ms/step | Peak active MiB |
|---:|---:|---:|---:|
| 64 | 657.77 / 658.85 | 97.22 | 6,894 |
| 128 | 669.69 / 669.63 | 191.14 | 7,771 |
| 256 | 677.37 / 676.74 | 378.11 | 9,542 |

On the Mini, simply widening the batch to 256 reached 714.0 tok/s but changed 2,146 of 4,096 teacher-forced predictions on random inputs. The first differences arose in the BF16 attention output and MLP down projections as MLX changed matrix reduction order. Splitting these two products into groups of 64 rows preserved every prediction and every newly written key and value across 42 layers in the same test. The other projections and attention still process the full batch. This comparison checks the tested widths, MLX build and inputs. It does not measure answer quality.

```sh
make test-decode-batches
make build/test_decode_width
./build/test_decode_width --model "$MODEL" --backend any 64 256 64
./build/metal_rl_engine --model "$MODEL" --q4 --g128 --cache-decode-all --cache-head --test-kernels --projection-batch 64 --decode-sweep 64,128,256,256,128,64
```

`--decode-sweep` runs only the listed decode batches and clears unused allocations between points while retaining model weights. `--batch`, `--projection-batch` and each sweep entry accept either one number (rank 1 takes half, minimum 1) or an explicit pair such as `256/64`. Projection tiling is opt-in. When a batch exceeds the tile size it must split evenly into tiles of at least 64 rows. Both machines passed kernel checks. The violet point shows the Mini alone while the Pro was occupied.

### Overlap gradient reduction with the frozen prefix

The two Macs sustained **1,732.4 input tok/s** (1.692 pairs/s, 9.52 effective TFLOPS) over 12 timed updates. Counting the shared prompt once gives 1,299.3 tok/s. Peak active memory was 9,714 MiB on the Pro and 7,894 MiB on the Mini.

```sh
bash scripts/launch_cluster.sh --q4 --g128 --test-kernels --batch 128 --lora-start 16 --cache-decode-all --cache-train-all --cache-head --orpo-steps 12 --share-prompts --bf16-blocks --bf16-head --rank0-pairs 2 --share-attention --overlap-reduce
```

The chart records training on v19 with this change. The v20 merge changed only the inference path. A second 12-step run after the merge shared the Pro with another MLX training job and reached 1,518.9 tok/s. The history records it separately.

With `--overlap-reduce`, both ranks start the packed gradient sum while the GPU can run the next step's frozen layers. The next trainable layer depends on the updated adapters. Each step recomputes its prefix, uses the same global batch and synchronizes the same FP32 gradients as v19. The timed region includes the last reduction and parameter update. The serial schedule still applies with one rank, one step or no frozen prefix.

Two four-step comparisons with reversed order measured 1,698.4 → 1,743.3 tok/s (+2.6%) and 1,661.9 → 1,735.6 tok/s (+4.4%). On both machines the local losses, synchronized gradients and updated adapter tensors matched exactly at every step. Build `make build/test_orpo_overlap` locally on each Mac, then run `build/test_orpo_overlap --model CHECKPOINT --backend ring` with the benchmark's rank and hostfile settings. The test also covers a one-step run.

### Batched decode attention on the matrix kernel

At `B=128` the decode step spent 17.6 ms in scaled dot-product attention. It streamed 1.6 GB of keys and values at about 90 GB/s. MLX picks its one-pass vector kernel for a single query row, and that kernel is latency-bound at this shape.

MiniCPM5 has 16 query heads and 2 KV heads, so heads `8g..8g+7` all attend to KV head `g`. Batched `decode_step` now reshapes `q (B,16,1,128)` to `(B,2,8,128)` and appends one zero row. With 9 query rows MLX dispatches its simdgroup-MMA attention kernel. Each KV block is read once for all 8 heads. The zero row is sliced away, and the remaining `(B,2,8,128)` output is already in `(B,1,2048)` head order. All 8 rows share one decode position, so no mask is needed. Isolated attention drops from 17.6 to 9.0 ms per step.

Without the padding row the fold gives no speedup, because 8 rows still use the vector kernel. The path applies for `B>=2` once the cache holds more than 8 positions. `B=1` decode, lookup, draft and verify are unchanged. `--no-gqa-fold` restores the previous path.

The result is not bit-exact. `make test-gqa-mma MODEL=...` feeds both paths the same tokens at `B=128` for 48 steps. The next token matches for 99.32% of positions, and the attention output differs by 5.85e-5 relative L2. In paired cluster runs on this base the median went from 1,799.2 to 1,949.4 tok/s. Earlier paired runs on `v17` gave 1,820.9 to 1,949.9 tok/s. Rank 0 gains about 7.5% and the Mac Mini about 5.8%.

### Shared prompt attention

The 12-step run processed **1,701.7 input tok/s** (1.662 pairs/s, 1,276.3 tok/s counting each prompt once). Estimated work is 5.495 GFLOPs per logical token, or **9.35 effective TFLOPS**. Peak active memory was 9,714 MiB on the Pro and 7,894 MiB on the Mini.

```sh
bash scripts/launch_cluster.sh --q4 --g128 --test-kernels --batch 128 --lora-start 16 --cache-decode-all --cache-train-all --cache-head --orpo-steps 12 --share-prompts --bf16-blocks --bf16-head --rank0-pairs 2 --share-attention
```

`--share-attention` enables shared prompt projections and computes attention for the 256 common queries once per pair in each layer. The chosen branch issues 511 queries and the rejected branch issues 255. Both retain their full causal keys and values. The shorter query uses the original positional offset. The gradient includes both branches. The engine validates the common token IDs before sharing.

Two four-step comparisons used identical synthetic pairs, alternating which mode ran first. Throughput changed from 1,661.9 to 1,704.7 tok/s (+2.6%) and from 1,659.0 to 1,702.4 tok/s (+2.6%). The packed attention outputs, per-step local losses and synchronized LoRA gradients matched exactly on both machines. Run `make test-orpo-attention MODEL=/path/to/model.safetensors` locally, or run `build/test_orpo_pairs --model CHECKPOINT --backend ring --share-attention` on each rank. The older `--share-prompts` mode remains available for the full-attention comparison.

### Measured prompt lookup

With one request at a time, the M4 Pro delivered **108.9 → 130.0 tok/s (+19.4%)** and the M4 delivered **73.0 → 84.6 tok/s (+15.9%)**. Each Mac ran the same suite independently. Every output token and stopping condition matched ordinary greedy decoding on that device. The chart shows the measured M4 Pro rate in amber, separate from the green estimates that assume 80% yield.

| Prompt | Output tokens | Accepted / proposed | Pro greedy → lookup (tok/s) | Mini greedy → lookup (tok/s) |
|---|---:|---:|---:|---:|
| edit | 66 | 45/48 | 41.1 → 65.6 | 73.0 → 139.0 |
| code | 7 | 0/0 | 109.7 → 115.0 | 64.9 → 65.0 |
| json | 119 | 35/51 | 147.8 → 173.6 | 72.7 → 87.5 |
| explain | 128 | 6/22 | 134.4 → 134.4 | 74.2 → 74.2 |
| notice | 61 | 41/45 | 133.0 → 221.7 | 72.8 → 135.5 |
| weather | 45 | 0/3 | 128.5 → 127.8 | 71.7 → 70.4 |
| planning | 128 | 7/28 | 136.3 → 133.1 | 73.2 → 73.8 |
| count | 54 | 6/9 | 132.1 → 140.4 | 73.0 → 77.8 |

The Pro ran slowly during the first edit case in both modes. The table includes all timings. The first four prompts guided tuning. On the four additional prompts alone the Pro reached 133.5 → 145.9 tok/s and the Mini reached 72.9 → 81.9 tok/s. Copy-heavy edits benefit most. A failed proposal costs time and open-ended answers can slow down. The seven-token code response was a refusal. This small suite measures decoding speed and parity, with no scoring of answer quality.

```sh
make test-lookup
make test-lookup-gpu MODEL="$MODEL"
make
./build/metal_rl_engine --model "$MODEL" --q4 --g128 --test-kernels --lookup-bench benchmarks/lookup.ids
```

Run the command on each Mac with its local MiniCPM5-2B checkpoint. The [fixture](benchmarks/lookup.ids) contains a label and pretokenized chat input per line. The C++ loop matches the longest repeated suffix of 3–8 tokens in the last 4,096 committed tokens and proposes at most three following tokens. A Metal Q4 projection keeps the single-token reduction order. Each query attends only to its own prefix. Rejected KV entries are overwritten on the next call. `--test-kernels` compares predictions and all 42 layers of KV data against sequential decoding for chunks of two, three and four positions.

Each prompt gets one untimed warmup per mode and four timed pairs in alternating order. Both paths prefill all but the final prompt token before timing. Timing includes proposal lookup, verification, host synchronization and the EOS check. Rates divide total delivered tokens by total decode time per mode (2,432 tokens per device per mode, up to 128 per request). The default synthetic benchmark uses a different context and synchronization schedule.

### Two training pairs on M4 Pro and one on M4

Use the following flags on both nodes to reproduce the 12-step benchmark.

```sh
bash scripts/launch_cluster.sh --q4 --g128 --test-kernels --batch 128 --lora-start 16 --cache-gate-up --cache-train-all --cache-head --orpo-steps 12 --share-prompts --bf16-blocks --rank0-pairs 2
```

`--rank0-pairs 2` changes the two-node batch from four preference pairs to three per update. Other ranks contribute one pair each. The default remains three pairs on rank 0 in distributed runs. `--cache-train-all` caches every frozen projection on both nodes, expanding the vocabulary weights directly from Q4 into FP32 to match the packed projection's scale and bias arithmetic.

The cluster processed **1.535 pairs/s**, or 1,178.9 input tok/s counting each prompt once. Compared with v15, peak active memory went from 13,254 to 11,032 MiB on the Pro and from 6,141 to 8,891 MiB on the Mini. Keep the v15 split if four pairs per update are required.

In a separate four-step 2:1 comparison, the full cache increased throughput from 1,396.7 to 1,577.8 tok/s (+13.0%). The reference used packed vocabulary weights on both nodes and cached only gate/up on the Mini. Both ranks had identical local losses and synchronized gradients across the two runs at every step. Use `make test-orpo-cache MODEL=/path/to/model.safetensors` or launch `build/test_orpo_pairs --model CHECKPOINT --backend ring --cache-train-all` on both ranks.

### Optional mixed precision for ORPO

Add `--share-prompts --bf16-blocks` to the v13-12 command below. This keeps attention and feed-forward activations in BF16 while using FP32 for the adapters, residual accumulation in the trainable tail, vocabulary projection and loss. Without the new flag, the previous precision settings apply.

On 12 timed steps, shared-prompt training reached **1,491.1 input tok/s** (1.456 pairs/s, or 1,118.4 tok/s counting each prompt once), up from 1,292.2 for v14 over 12 steps. Peak active memory fell from 21,533 to 13,254 MiB on M4 Pro and from 9,918 to 6,141 MiB on M4.

Run `make test-orpo-mixed MODEL=/path/to/model.safetensors` or add `--bf16-blocks` to the distributed test below. Across three seeds with four timed steps each, throughput rose by 9.7%, 12.6% and 14.8%. Maximum gradient relative L2 error was 0.004862, minimum cosine similarity was 0.999988 and maximum absolute loss difference was 0.00284. This measures short-term numerical differences on synthetic pairs. Convergence on real data remains untested.

### Shared prompts for ORPO

With `--paired-prompts`, each synthetic pair has a common 256-token prompt and two independent continuations. Use `--share-prompts` on both ranks to run the same pairs with shared projections. The default still benchmarks independent sequences. The layout checks prompt IDs before sharing. Every training step recomputes all layers, and causal attention sees both complete sequences with their original positions. Linear projections process 766 rows per pair instead of 1,022. The backward pass combines both contributions to the prompt.

On the same four timed updates, throughput increased from **1,078.2 to 1,339.1 input tok/s (+24.2%)**. Peak active memory in the comparison fell from 22,239 to 21,577 MiB on the Pro and 10,212 to 9,912 MiB on the Mini. The maximum absolute loss difference across both ranks was 3.82e-6, and the largest relative L2 difference in synchronized LoRA gradients was 7.67e-7. Run `make test-orpo-pairs MODEL=/path/to/model.safetensors` to compare every step. For the distributed check, build `build/test_orpo_pairs` locally on each Mac and run it with `--model CHECKPOINT --backend ring` under the same MLX rank settings as the benchmark.

The chart counts both 512-token input sequences in each pair. The CLI also reports completed pairs and a token rate counting the prompt once. Shared work costs about 5.519 GFLOPs per logical input token. For a longer run, add `--share-prompts` to the 12-step command below.

### Reading the throughput numbers

The benchmark reports **effective TFLOPS** by multiplying measured tokens per second by estimated arithmetic per token and dividing by 10¹². [The calculation](src/work.hpp) counts two operations per multiply-add in linear layers, attention and LoRA. It excludes elementwise operations, unpacking and communication from the operation count. The timing includes their costs. Hardware peak TFLOPS and memory-controller utilization require separate measurements.

| Workload | v3 tok/s | v3 effective TFLOPS | v13-12 tok/s | v13-12 effective TFLOPS |
|---|---:|---:|---:|---:|
| M4 Pro single request | 152.4 | 0.70 | 156.6 | 0.72 |
| M4 single request | 73.7 | 0.34 | 77.2 | 0.35 |
| Two independent decode batches | 1,685.7 | 7.75 | 1,823.3 | 8.39 |
| Synchronized ORPO, input tokens | 408.9 | 3.78 | 1,030.7 | 7.34 |

- Decode starts with 256 zero-filled KV slots. After four warmup tokens, the 64 timed steps attend to 292.5 positions on average. The 2.249 billion linear weights plus attention cost about 4.599 GFLOPs per generated token. The cluster rate sums independently timed batches, 64/32 for v3 and 128/64 for v13.
- ORPO uses synthetic sequences of 512 tokens. The v3 run used adapters on all 42 output projections and scored 511 positions (9.236 GFLOPs/input token). The v13 run used the last 26 projections and scored 255 positions (7.121 GFLOPs/input token). Both include the frozen forward pass and synchronized adapter updates. The token rates reflect different amounts of work.
- Estimated weight reads count one pass over the selected projections and norms plus one input embedding row per sequence. The previous bandwidth figures included unused weights or a fixed model size. Actual traffic depends on KV data, activations, reuse and cache behavior.

Run `make test-work` to check the arithmetic. Reproduce the longer run on both ranks with `--q4 --g128 --test-kernels --batch 128 --lora-start 16 --cache-gate-up --cache-train --cache-head --orpo-steps 12`. The default is four timed ORPO steps.

### Batched vocabulary projection

Add `--cache-head` to the v11 flags. At local batch sizes of at least 64 the engine expands the quantized vocabulary projection once, adding 510 MiB per node. Small calls still use packed weights. The smaller worker releases the extra cache before training, and rank 0 reuses it with `--cache-train`.

In four alternating comparisons (off/on, on/off, on/off, off/on) with the gate/up cache enabled, the change added 15.2, 47.9, 15.4 and 12.4 aggregate tok/s. The median gain was **15.3 tok/s (+0.86%)**. The chart shows the separate full benchmark, which ran slightly below v12. On both Macs, `make test-head-cache MODEL=/path/to/model.safetensors` checked logits for 1, 63, 64, 128 and 512 rows. All sampled logits and 9,264 greedy tokens matched across Q4 g64, Q4 g128 and Q3 g128.

### Fused SwiGLU for the ORPO tail

Use the same flags as v11. The trainable layers now recompute the sigmoid inside a Metal backward kernel and write both input gradients together. `--test-kernels` checks the training output and gradients against MLX for BF16, FP16 and FP32 on every rank. The benchmark prints peak active MLX memory for the training phase, including resident weights.

The chart records a single four-step benchmark. In a paired four-step run with the same seeds, the reference and fused paths reached 978.2 and 992.3 input tok/s. Peak active memory fell from 24,633 to 22,227 MiB on M4 Pro and 11,069 to 10,201 MiB on M4. The final synchronized LoRA gradients matched exactly in that comparison.

A longer v12 run sustained 962.0 input tok/s over 12 timed steps after warmup.

### Rank 0 training cache

Add `--cache-train` to the v10 command below. Before the ORPO warmup, the 64 GB rank expands the remaining packed matrices for an extra 2,274 MiB (4,290 MiB total), while the 16 GB rank retains only the 2,016 MiB gate/up cache. Without `--cache-gate-up`, decode stays fully packed. LoRA parameters and the 3:1 pair split are unchanged. Rebuild caches if replacing frozen base tensors.

In a three-step comparison on the same machines, gate/up alone reached 930.8 train tok/s, adding the remaining matrices on rank 0 reached 989.8 and expanding them on both ranks dropped to 690.3. The chart uses the separate four-step run. On the larger machine, `make test-train-cache MODEL=/path/to/model.safetensors` checks forward and input-gradient agreement on sampled layers and the vocabulary projection.

### Reproduce the gate/up cache run

Use `--q4 --g128 --test-kernels --batch 128 --cache-gate-up --lora-start 16` on both ranks. The optional cache expands the frozen gate/up weights once from the quantized tensors. It costs 2,016 MiB per rank and takes 30–50 ms to prepare in this run. Matrix products with at least 64 rows reuse it. Single-token and short verification calls retain packed weights.

The v10 run used the same Q4 groups, batch sizes and trainable layers as v9. Aggregate short-context decode rose from 1,778.1 to 1,807.4 tok/s (1,197.4 + 610.0), and four synchronized ORPO steps rose from the published Q4 862.6 to 923.7 input tok/s. The v9 chart point of 891.7 used Q3. These are synthetic throughput tests. Speculative rates assume an acceptance rate and do not measure delivered tokens.

Run `make test-cache MODEL=/path/to/model.safetensors` on each rank to compare all 42 gate/up projections and eight successive greedy steps for 1, 64 and 128 distinct starting IDs. Across two devices and Q4 g64, Q4 g128 and Q3 g128, all 9,264 tokens matched.

*(Update chart after any new benchmark run: append to `benchmarks/history.jsonl` and run `python3 scripts/plot_history.py`.)*

## Architecture
- **Zero Python on the hot path**: Direct `mlx::core::load_safetensors`, C++20 forward/backward pass, and C++20 `mlx::core::value_and_grad` ORPO LoRA training on the exact same in-memory weights (zero reload between rollout & update).
- **Load-time weight fusion**: Fuses `[W_q; W_k; W_v]` and `[W_gate; W_up]` across all 42 layers (`-126` matmul launches/token).
- **Custom hand-written `.metal` kernels** (`src/kernels.hpp`):
  - `fused_swiglu_metal`: Single-pass `SiLU(gate) * up` directly on fused `gate_up`.
  - `fused_res_rmsnorm_metal`: Hardware SIMDgroup `simd_sum` threadgroup reduction fusing residual add + RMSNorm in one pass (`-84` global memory round-trips/token).
- **Native multi-node Apple Silicon cluster** (`src/distributed.hpp`):
  - Uses `mlx::core::distributed::{init("ring"), all_sum}` over sub-millisecond LAN (and automatically supports Thunderbolt RDMA `"jaccl"`).
  - Heterogeneous Data-Parallel rollouts (`Jarvis M4 Pro` `B=64` + `Mac Mini M4` `B=32`) + synchronized `all_sum` LoRA gradient AllReduce.

## Measured Benchmarks (`MiniCPM5-2B`, 42L, 16Q/2KV, d=128)

### Single-Node (Apple M4 Pro, `shiqis-jarvis`)
- **BF16 `B=1`** reached `19.40 ms/step` (estimated weight reads of `231.9 GB/s`).
- **Q4 `B=1`** reached `152.4 tok/s` (estimated weight reads of `192.9 GB/s`).
- **Q4 `B=64`**: **`1,129.4 tok/s` (24.2x vs baseline)**
- **C++20 Autograd ORPO (2×512 tok)**: **`2.09 s/pair` (`489.6 train tok/s`)**

### Live 2-Node Cluster (`shiqis-jarvis` M4 Pro 20-core + `shiqis-mac-mini` M4 10-core, `ring` LAN 0.76ms RTT)
| Node | Hardware | Q4 `B=1` (est. weight reads) | Batched Decode | Role |
|---|---|---:|---:|---|
| **Rank 0 (`shiqis-jarvis`)** | Apple M4 Pro (20 GPU, 64 GB, 273 GB/s) | **`152.4 tok/s`** (`192.9 GB/s`) | **`1,129.4 tok/s`** (`B=64`) | Coordinator + DP Rollout |
| **Rank 1 (`shiqis-mac-mini`)** | Apple M4 (10 GPU, 16 GB, 120 GB/s) | **`73.7 tok/s`** (`93.3 GB/s`) | **`556.3 tok/s`** (`B=32`) | Worker + DP Rollout |
| **2-Node Aggregate** | **30 GPU cores / separate 64 and 16 GB pools** | — | **`1,685.8 tok/s` (36.2x vs baseline!)** | **2:1 Heterogeneous `all_sum` ORPO: `613.4 train tok/s` (+50% vs 1:1!)** |

### Speculative decoding estimates and measured Q4 repack time
The verification time was measured. Token rates below assume the indicated yield per cycle.

- **Parallel 5-Token Verify (`verify_chunk` + `spec_verify_metal`, zero CPU loop)**:
  - **Jarvis (M4 Pro)**: `7.15 ms` for **5 tokens** (only `+0.57 ms` vs `6.58 ms` for 1 token!) → **`559.2 tok/s`** (`PromptLookup`, `E=4`) / **`222.6–292.8 tok/s`** (`8L Self-Speculative`, `E=3.8..5`) at **`B=1`**!
  - **Mac Mini (M4)**: `23.04 ms` for 5 tokens → **`173.6 tok/s`** (`PromptLookup`) / **`94.2–124.0 tok/s`** (`8L Self-Speculative`) at **`B=1`**!
- **Hot Q4 LoRA Merge & Re-Quantize (42L `W_o`)**: **`11.2 ms`** on Jarvis / **`29.6 ms`** on Mac Mini — folds updated BF16 LoRA deltas back into pure Q4 weights after each ORPO step with zero rollout overhead!

## Build & Run
```bash
make
./build/metal_rl_engine --q4 --batch 64
# 2-node cluster (Jarvis + Mac Mini):
bash scripts/launch_cluster.sh --q4 --batch 64
```

### Persistent worker

Build with the local MLX headers and libraries on each Mac. The worker uses the same attention compatibility wrapper for masked prefill and decode on MLX 0.32 and 0.33.

```sh
make test-worker MODEL="$MODEL" MLX_ROOT="$MLX_ROOT"
./build/metal_rl_worker "$MODEL"
```

The [line protocol](src/rl_worker.cpp) accepts token IDs on stdin after `READY`. The test compares a short greedy response on its own and in two left-padded slots beside a longer prompt. It then runs ORPO and RLOO updates, merges the adapters and generates again without reloading the model. It checks finite losses on each device. The two MLX builds may round differently.
