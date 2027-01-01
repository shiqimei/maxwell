#!/usr/bin/env python3
"""Train 3 lightweight residual Medusa speculative draft heads (6.3 MB BF16 total) for MiniCPM5-2B.
Zero extra transformer layers! Shares frozen lm_head:
  h_k = h_final + silu(h_final @ U_k) @ V_k   (U_k: 2048x256, V_k: 256x2048)
  logits_{t+k+1} = h_k @ lm_head.T
Trains in ~45s on Apple M4 Pro using on-policy MiniCPM5-2B rollouts (disjoint seeds 500..529)!
"""
from __future__ import annotations
import pathlib
import sys
import time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm import load, generate
from transformers import AutoTokenizer

sys.path.insert(0, "/tmp/exp71_metal_rl")
from blackbox_env import make_blackbox_task

MODEL_DIR = "/Users/shiqi/models/MiniCPM5-2B"
OUT_PATH = f"{MODEL_DIR}/medusa3_heads.safetensors"
D, R = 2048, 256


def main():
    mx.set_default_device(mx.Device(mx.gpu))
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model, _ = load(MODEL_DIR)
    lm_head_w = model.lm_head.weight  # (V, 2048) BF16

    # 1. Collect on-policy MiniCPM5-2B trajectories on disjoint seeds 500..523 (never touches val 900..907 or train 1000..3011!)
    sys_p = (
        "You are a scientific discovery agent.\n"
        "ACTION FORMAT: On EVERY turn, emit ONE ```bash ... ``` block to run in the working directory.\n"
        "RULE: Never guess blindly! First probe `./mystery` with diverse test inputs, write `solve.py`, test it, and reply `DONE`."
    )
    corpus: list[list[int]] = []
    for sd in range(500, 524):
        task = make_blackbox_task(sd)
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": task["prompt"](pathlib.Path("."))}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        gen_txt = generate(model, tok, prompt=prompt, max_tokens=160, verbose=False)
        corpus.append(tok.encode(prompt + gen_txt))

    # Add synthetic bash/python probe+solve templates for broad syntax coverage
    for snippet in (
        "```bash\n./mystery 0\n./mystery 1\n./mystery 2\n./mystery 5\n./mystery 10\n```\n```bash\ncat << 'EOF' > solve.py\nimport sys\nx = int(sys.argv[1])\nprint(2 * x + 3)\nEOF\npython3 solve.py 5\n```\nDONE",
        "```bash\nfor i in -3 0 1 2 4 5 8 10; do echo \"$i: $(./mystery $i)\"; done\n```\n```bash\ncat << 'EOF' > solve.py\nimport sys\nx = int(sys.argv[1])\nif x % 2 == 0:\n    print(x * 3 + 1)\nelse:\n    print(x * 2 - 1)\nEOF\npython3 solve.py 4\n```\nDONE",
        "```bash\nfor w in alpha beta zebra code xyz; do ./mystery $w; done\n```\n```bash\ncat << 'EOF' > solve.py\nimport sys\ns = sys.argv[1]\nprint(s[::-1].upper())\nEOF\npython3 solve.py alpha\n```\nDONE",
    ):
        corpus.append(tok.encode(snippet, add_special_tokens=False))

    # 2. Extract frozen final hidden states h_final (h[i] predicts seq[i+1]; Medusa heads predict seq[i+2], seq[i+3], seq[i+4])
    hs_list, y1_list, y2_list, y3_list = [], [], [], []
    for seq in corpus:
        if len(seq) < 12:
            continue
        L = len(seq) - 4
        inp = mx.array(seq[:L], dtype=mx.int32)[None, :]
        h = model.model(inp)[0]  # (L, 2048) BF16
        mx.eval(h)
        hs_list.append(h)
        y1_list.append(mx.array(seq[2 : L + 2], dtype=mx.int32))
        y2_list.append(mx.array(seq[3 : L + 3], dtype=mx.int32))
        y3_list.append(mx.array(seq[4 : L + 4], dtype=mx.int32))

    H_all = mx.concatenate(hs_list, axis=0)
    Y1 = mx.concatenate(y1_list, axis=0)
    Y2 = mx.concatenate(y2_list, axis=0)
    Y3 = mx.concatenate(y3_list, axis=0)
    mx.eval(H_all, Y1, Y2, Y3)
    N = H_all.shape[0]
    n_val = min(512, N // 8)
    H_tr, Y1_tr, Y2_tr, Y3_tr = H_all[n_val:], Y1[n_val:], Y2[n_val:], Y3[n_val:]
    H_va, Y1_va, Y2_va, Y3_va = H_all[:n_val], Y1[:n_val], Y2[:n_val], Y3[:n_val]
    print(f"Collected {N} on-policy hidden states (train={N-n_val}, val={n_val}) in {time.perf_counter()-t0:.1f}s", flush=True)

    # 3. Train 3 lightweight residual Medusa heads
    params = {}
    for k in range(3):
        params[f"u{k}"] = (mx.random.normal((D, R)) * 0.02).astype(mx.float32)
        params[f"v{k}"] = mx.zeros((R, D), dtype=mx.float32)
    mx.eval(params)

    def loss_fn(p, hb, y1, y2, y3):
        hf = hb.astype(mx.float32)
        tot = mx.array(0.0, dtype=mx.float32)
        for k, y in enumerate((y1, y2, y3)):
            hk = (hf + (nn.silu(hf @ p[f"u{k}"]) @ p[f"v{k}"])).astype(mx.bfloat16)
            lg = hk @ lm_head_w.T
            tot = tot + mx.mean(nn.losses.cross_entropy(lg, y))
        return tot / 3.0

    opt = optim.AdamW(learning_rate=4e-3, weight_decay=0.01)
    vg = mx.value_and_grad(loss_fn)
    BS = 256
    N_tr = H_tr.shape[0]
    for step in range(1, 201):
        idx = mx.random.randint(0, N_tr, (BS,))
        loss, grads = vg(params, H_tr[idx], Y1_tr[idx], Y2_tr[idx], Y3_tr[idx])
        params = opt.apply_gradients(grads, params)
        mx.eval(params, loss)
        if step in (1, 50, 100, 150, 200):
            hf = H_va.astype(mx.float32)
            accs = []
            for k, y in enumerate((Y1_va, Y2_va, Y3_va)):
                hk = (hf + (nn.silu(hf @ params[f"u{k}"]) @ params[f"v{k}"])).astype(mx.bfloat16)
                pred = mx.argmax(hk @ lm_head_w.T, axis=-1)
                accs.append(float(mx.mean(pred == y).item()))
            exp_len = 1.0 + accs[0] + accs[0] * accs[1] + accs[0] * accs[1] * accs[2]
            print(f"  step {step:3d} | loss={float(loss.item()):.3f} | val top1 h1/h2/h3={accs[0]:.2f}/{accs[1]:.2f}/{accs[2]:.2f} | E[accept]={exp_len:.2f} tok/step", flush=True)

    mx.save_safetensors(OUT_PATH, {k: v.astype(mx.bfloat16) for k, v in params.items()})
    print(f"Saved {OUT_PATH} (6.3 MB) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
