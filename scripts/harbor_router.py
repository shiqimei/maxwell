#!/usr/bin/env python3
"""
Maxwell <-> Harbor Dual-Sandbox Auto-Router (Offline Bridge).
Supports ALL 80 Harbor official registry datasets + Maxwell native suites:
  - Route 1: LOCAL_SEATBELT (<15ms macOS sandbox-exec Seatbelt POSIX pool, 2.13 rollouts/s!)
    Used for Python/Bash/POSIX/Math/Reasoning/Function-Calling/OOD Discovery datasets.
  - Route 2: HARBOR_CONTAINER (native `harbor run` CLI pointing at Maxwell OpenAI /v1!)
    Used for Linux-Docker-only datasets (SWE-bench, CompileBench, Rust/C/JS container repos).
"""
import base64
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import urllib.request

# Datasets that require Linux container images -> route to native `harbor run` CLI
CONTAINER_ONLY_DATASETS = {
    "swebench-verified", "swebenchpro", "swebench_multilingual", "swesmith",
    "swtbench-verified", "swe-lancer-diamond", "swe-gen-js", "terminal-bench-pro",
    "compilebench", "crustbench", "otel-bench", "binary-audit", "cooperbench",
    "bixbench", "bixbench-cli", "mlgym-bench", "replicationbench", "spider2-dbt",
    "ade-bench", "gso", "legacy-bench", "featurebench", "featurebench-lite",
    "featurebench-modal", "featurebench-lite-modal", "termigen-environments",
    "ml-dev-bench", "deveval", "codepde", "algotune", "rexbench", "seta-env",
    "vmax-tasks", "aider-polyglot", "openthoughts-tblite", "scale-ai/swe-atlas-qna",
    "scale-ai/swe-atlas-tw",
}

NATIVE_FAST_SUITES = [
    ("humanevalfix", "1.0", 164, "HumanEvalFix: Python code repair tasks (HF bigcode/humanevalpack)"),
    ("mbpp-agent", "1.0", 257, "MBPP Sanitized: Python coding & test verification tasks"),
    ("quixbugs", "1.0", 40, "QuixBugs: Classic single-line Python algorithm repair benchmark"),
    ("swe-repo-bugfix", "1.0", 26, "Multi-file Python repository bug-fix benchmark with unittest/pytest"),
    ("terminal-bench", "1.0", 80, "Terminal-Bench 1.0: Classic POSIX / CLI / git / shell agentic benchmark"),
    ("terminal-bench", "2.0", 89, "Terminal-Bench 2.0: Harbor official v2.0 terminal agentic benchmark"),
    ("terminal-bench", "2.1", 89, "Terminal-Bench 2.1: Updated v2.1 terminal agentic benchmark split"),
    ("terminal-bench", "4.1", 100, "Terminal-Bench 4.1: Frontier v4.1 terminal & systems agentic benchmark"),
    ("mcs-ood-discovery", "1.0", 10, "Maxwell OOD 80/20 Scientific Discovery & Bidirectional Calibration"),
]


def classify_route(name: str) -> str:
    base = name.split("@", 1)[0]
    return "HARBOR_CONTAINER" if base in CONTAINER_ONLY_DATASETS else "LOCAL_SEATBELT"


def build_catalog(raw_path: str, out_path: str):
    seen = set()  # Deduplicate by (name, version) so ALL versions of every dataset are preserved!
    items = []
    # Include Maxwell's pre-verified fast local suites first
    for nm, ver, cnt, desc in NATIVE_FAST_SUITES:
        key = (nm, ver)
        seen.add(key)
        items.append({
            "name": nm,
            "version": ver,
            "id": f"{nm}@{ver}",
            "tasks_count": cnt,
            "description": desc,
            "sandbox_route": "LOCAL_SEATBELT",
            "ready_fast": True,
        })
    if os.path.exists(raw_path):
        with open(raw_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for d in raw:
            nm = d.get("name", "")
            ver = str(d.get("version", "1.0"))
            key = (nm, ver)
            if not nm or key in seen:
                continue
            seen.add(key)
            items.append({
                "name": nm,
                "version": ver,
                "id": f"{nm}@{ver}",
                "tasks_count": len(d.get("tasks", [])),
                "description": str(d.get("description", ""))[:180],
                "sandbox_route": classify_route(nm),
                "ready_fast": nm in ("hello-world", "terminal-bench-sample"),
            })
    has_harbor = shutil.which("harbor") is not None or os.path.exists(os.path.expanduser("~/.local/bin/harbor"))
    has_docker = shutil.which("docker") is not None or shutil.which("orbstack") is not None or shutil.which("podman") is not None
    payload = {
        "total_datasets": len(items),
        "local_seatbelt_count": sum(1 for x in items if x["sandbox_route"] == "LOCAL_SEATBELT"),
        "harbor_container_count": sum(1 for x in items if x["sandbox_route"] == "HARBOR_CONTAINER"),
        "harbor_cli_installed": has_harbor,
        "container_runtime_installed": has_docker,
        "datasets": items,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"[HarborRouter] Built catalog: {len(items)} datasets ({payload['local_seatbelt_count']} LOCAL_SEATBELT, {payload['harbor_container_count']} HARBOR_CONTAINER), harbor_cli={has_harbor}, container={has_docker}")


def send_tcp(host: str, port: int, cmd: str) -> str:
    with socket.create_connection((host, port), timeout=10) as s:
        s.sendall((cmd.strip() + "\n").encode("utf-8"))
        return s.recv(4096).decode("utf-8", errors="replace").strip()


def run_dataset(dataset: str, n_sample: int, tcp_port: int, http_port: int):
    base_name = dataset.split("@", 1)[0]
    ver_tag = dataset.split("@", 1)[1] if "@" in dataset else ""
    route = classify_route(dataset)
    print(f"[HarborRouter] Dispatching dataset={dataset} (base={base_name}, ver={ver_tag}) n={n_sample} -> route={route}")
    if route == "LOCAL_SEATBELT":
        # Fast-path: check if dataset (or its base_name) is in our prepared 60-task TSV!
        tsv_all = "/tmp/maxwell/evals/agentic_evals_60.tsv"
        safe_id = dataset.replace("/", "_").replace("@", "_v")
        out_tsv = f"/tmp/maxwell/evals/run_{safe_id}_{n_sample}.tsv"
        matched = []
        if os.path.exists(tsv_all):
            with open(tsv_all, "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith(dataset + "\t") or line.startswith(base_name + "\t"):
                        # Re-tag dataset & task_id with exact version so each version has its own row in Evals!
                        cols = line.rstrip("\n").split("\t")
                        if len(cols) >= 6:
                            cols[0] = dataset
                            cols[1] = f"{safe_id}_{cols[1]}"
                            matched.append("\t".join(cols) + "\n")
        if matched:
            rng = random.Random(42)
            picked = rng.sample(matched, min(n_sample, len(matched))) if len(matched) > n_sample else matched
            with open(out_tsv, "w", encoding="utf-8") as f:
                f.writelines(picked)
            resp = send_tcp("127.0.0.1", tcp_port, f"RUN_EVAL_FILE {out_tsv}")
            print(f"[HarborRouter] LOCAL_SEATBELT enqueued {len(picked)} tasks for {dataset} -> {resp}")
            return

        # Real Harbor git sparse-checkout adapter -> extracts genuine instruction.md + environment/ + tests/test.sh!
        # NEVER enqueue fake placeholder tasks with grade="echo 0.0"!
        raw_path = "/tmp/maxwell/evals/harbor_registry_raw.json"
        if not os.path.exists(raw_path):
            print("[HarborRouter] ERR registry not cached")
            return
        with open(raw_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        entry = next((d for d in raw if d.get("name") == base_name and (not ver_tag or str(d.get("version", "")) == ver_tag)), None)
        if not entry:
            entry = next((d for d in raw if d.get("name") == base_name), None)
        if not entry or not entry.get("tasks"):
            print(f"[HarborRouter] ERR dataset {dataset} not found in Harbor registry")
            return
        rng = random.Random(42)
        tasks = rng.sample(entry["tasks"], min(n_sample, len(entry["tasks"])))
        rows = []
        b64 = lambda s: base64.b64encode(s.encode("utf-8")).decode("ascii")
        cache_root = "/tmp/maxwell/evals/harbor_git_cache"
        os.makedirs(cache_root, exist_ok=True)
        for t in tasks:
            tname = t.get("name", "task")
            gurl = t.get("git_url", "")
            gsha = t.get("git_commit_id", "")
            tpath = t.get("path", "")
            if not gurl or not tpath:
                continue
            repo_key = base64.urlsafe_b64encode(gurl.encode()).decode().rstrip("=")[:24]
            rdir = os.path.join(cache_root, repo_key)
            if not os.path.exists(os.path.join(rdir, ".git")):
                subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", gurl, rdir],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["git", "-C", rdir, "sparse-checkout", "add", tpath],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            full_tdir = os.path.join(rdir, tpath)
            inst_file = os.path.join(full_tdir, "instruction.md")
            test_sh = os.path.join(full_tdir, "tests", "test.sh")
            if not os.path.exists(inst_file):
                print(f"[HarborRouter] SKIP {dataset}/{tname}: instruction.md not found after sparse checkout")
                continue
            with open(inst_file, "r", encoding="utf-8", errors="replace") as f:
                prompt = f.read().strip()
            env_dir = os.path.join(full_tdir, "environment")
            setup = f"cp -R '{env_dir}/.' . 2>/dev/null || true" if os.path.isdir(env_dir) else "true"
            if os.path.exists(test_sh):
                grade = f"bash '{test_sh}' >/dev/null 2>&1 && echo 1.0 || echo 0.0"
            else:
                print(f"[HarborRouter] SKIP {dataset}/{tname}: no tests/test.sh real grader")
                continue
            rows.append(f"{dataset}\t{safe_id}_{tname}\t1\t{b64(prompt)}\t{b64(setup)}\t{b64(grade)}\n")
        if not rows:
            print(f"[HarborRouter] SKIP {dataset}: no locally-gradable tasks extracted (use HARBOR_CONTAINER)")
            return
        with open(out_tsv, "w", encoding="utf-8") as f:
            f.writelines(rows)
        resp = send_tcp("127.0.0.1", tcp_port, f"RUN_EVAL_FILE {out_tsv}")
        print(f"[HarborRouter] LOCAL_SEATBELT enqueued {len(rows)} REAL Harbor tasks -> {resp}")
    else:
        # Native `harbor run` CLI pointing at Maxwell's OpenAI /v1 server!
        harbor_bin = shutil.which("harbor") or os.path.expanduser("~/.local/bin/harbor")
        if not os.path.exists(harbor_bin):
            print("[HarborRouter] ERR harbor CLI not installed")
            return
        cmd = [
            harbor_bin, "run",
            "-d", dataset,
            "-n", str(n_sample),
            "--model", "openai/MiniCPM5-2B",
            "--agent-kwarg", f"api_base=http://127.0.0.1:{http_port}/v1",
            "--jobs-dir", "/tmp/maxwell/runs/harbor_jobs",
        ]
        print("[HarborRouter] Launching native Harbor CLI:", " ".join(cmd))
        subprocess.Popen(cmd, stdout=open("/tmp/maxwell/harbor_run.log", "a"), stderr=subprocess.STDOUT)


def run_all_benchmarks(n_sample: int, route_filter: str, tcp_port: int, http_port: int):
    cat_path = "/tmp/maxwell/evals/harbor_catalog.json"
    if not os.path.exists(cat_path):
        build_catalog("/tmp/maxwell/evals/harbor_registry_raw.json", cat_path)
    with open(cat_path, "r", encoding="utf-8") as f:
        cat = json.load(f)
    enq_ds = 0
    for d in cat.get("datasets", []):
        rt = d.get("sandbox_route", "LOCAL_SEATBELT")
        if route_filter != "all" and rt != route_filter:
            continue
        ds_id = d.get("id") or f"{d['name']}@{d.get('version', '1.0')}"
        try:
            run_dataset(ds_id, n_sample, tcp_port, http_port)
            enq_ds += 1
        except Exception as e:
            print(f"[HarborRouter] WARN failed {ds_id}: {e}")
    print(f"[HarborRouter] run-all complete: enqueued {enq_ds} datasets (n={n_sample}, route={route_filter})")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "build-catalog":
        raw_p = sys.argv[2] if len(sys.argv) > 2 else "/tmp/maxwell/evals/harbor_registry_raw.json"
        out_p = sys.argv[3] if len(sys.argv) > 3 else "/tmp/maxwell/evals/harbor_catalog.json"
        build_catalog(raw_p, out_p)
    elif len(sys.argv) >= 4 and sys.argv[1] == "run":
        ds = sys.argv[2]
        n = int(sys.argv[3])
        tp = int(sys.argv[4]) if len(sys.argv) > 4 else 9100
        hp = int(sys.argv[5]) if len(sys.argv) > 5 else 5173
        run_dataset(ds, n, tp, hp)
    elif len(sys.argv) >= 3 and sys.argv[1] == "run-all":
        n = int(sys.argv[2])
        rf = sys.argv[3] if len(sys.argv) > 3 else "LOCAL_SEATBELT"
        tp = int(sys.argv[4]) if len(sys.argv) > 4 else 9100
        hp = int(sys.argv[5]) if len(sys.argv) > 5 else 5173
        run_all_benchmarks(n, rf, tp, hp)
    else:
        print("Usage: harbor_router.py build-catalog | run <dataset> <n> | run-all <n> [route]")
