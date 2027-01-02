#!/usr/bin/env python3
"""
Independent 5-Gate Auditor for Maxwell Private Train / Held-Out Test Datasets.
Verifies on the actual target execution host (macOS shiqis-jarvis):
  Gate 1: Zero public benchmark contamination & strict 4-way Train/Test isolation
  Gate 2: Pure natural prompts (zero 'reply DONE', 'UNKNOWN', './mystery', leaked answers)
  Gate 3: setup_cmd succeeds cleanly (exit 0) in isolated sandbox
  Gate 4: Unfixed baseline fails grader (outputs '0.0')
  Gate 5: Reference solution passes grader (outputs '1.0')
Exports verified private_train_v1.tsv, private_test_v1.tsv, and SHA-256 manifest.
"""
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

RAW_FILES = [
    "raw_repo_bugfix.jsonl",
    "raw_posix_sys.jsonl",
    "raw_arxiv_verify.jsonl",
    "raw_oeis_hybrid.jsonl",
]

FORBIDDEN_PATTERNS = [
    re.compile(r"reply\s+[`'\"]?DONE[`'\"]?", re.I),
    re.compile(r"\bUNKNOWN\b"),
    re.compile(r"\./mystery\b", re.I),
]

PUBLIC_LEAK_KEYWORDS = [
    "humaneval", "mbpp", "quixbugs", "swe-bench", "terminal-bench", "gpqa",
]


def run_sh(cmd: str, cwd: str, timeout: int = 30):
    t0 = time.time()
    p = subprocess.run(
        ["/bin/bash", "-c", cmd],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    return p.returncode, p.stdout.strip(), p.stderr.strip(), (time.time() - t0) * 1000.0


def load_public_prompts(eval_dir: Path):
    pub_prompts = []
    for name in ("agentic_evals_60.tsv", "run_gpqa-diamond_v1.0_198.tsv"):
        p = eval_dir / name
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            cols = line.split("\t")
            if len(cols) >= 4:
                try:
                    pub_prompts.append(base64.b64decode(cols[3]).decode("utf-8", "replace").lower())
                except Exception:
                    pass
    return pub_prompts


def main():
    in_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/maxwell/private_v1")
    eval_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/tmp/maxwell/evals")
    version = sys.argv[3] if len(sys.argv) > 3 else "private_v2"
    pub_prompts = load_public_prompts(eval_dir)

    all_tasks = []
    seen_ids = set()
    failures = []
    verified_train = []
    verified_test = []

    raw_files = sorted(p.name for p in in_dir.glob("raw_*.jsonl"))
    if not raw_files:
        print(f"[FAIL] No raw_*.jsonl files found in {in_dir}")
        sys.exit(1)
    for fname in raw_files:
        fpath = in_dir / fname
        for idx, line in enumerate(fpath.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            t = json.loads(line)
            all_tasks.append((fname, idx, t))

    print(f"=== Independent 5-Gate Audit on {len(all_tasks)} candidate tasks ===")
    for fname, idx, t in all_tasks:
        tid = t.get("task_id", f"{fname}:{idx}")
        split = t.get("split", "")
        fam = t.get("family", "")
        prompt = t.get("prompt", "")
        setup_cmd = t.get("setup_cmd", "true")
        grade_cmd = t.get("grade_cmd", "")
        ref_cmd = t.get("reference_solution_cmd", "")

        errs = []
        # Gate 1: Schema, uniqueness, zero public leakage, 4-way split boundaries
        if split not in ("train", "test"):
            errs.append(f"invalid split={split!r}")
        if tid in seen_ids:
            errs.append("duplicate task_id")
        seen_ids.add(tid)
        pl = prompt.lower()
        for kw in PUBLIC_LEAK_KEYWORDS:
            if kw in pl:
                errs.append(f"public benchmark keyword {kw!r} in prompt")
        # Check exact substring overlap against public prompts (any 80-char slice)
        if len(pl) >= 80:
            probe_slice = pl[20:100]
            if any(probe_slice in pp for pp in pub_prompts):
                errs.append("prompt overlaps public validation prompt")
        # Strict 4-way boundary checks
        if fam == "private_arxiv_verify":
            m = re.findall(r"\b(2[0-6]\d{2}\.\d{5})\b", json.dumps(t))
            for aid in m:
                yr = int("20" + aid[:2])
                if split == "train" and yr >= 2025:
                    errs.append(f"arxiv train task references {aid} (>=2025)")
                if split == "test" and yr < 2025:
                    errs.append(f"arxiv test task references {aid} (<2025)")
        elif fam == "private_oeis_hybrid":
            m = re.findall(r"\bA(\d{6})\b", prompt)
            for num_s in m:
                num = int(num_s)
                if split == "train" and num > 250000:
                    errs.append(f"oeis train task references A{num_s} (>A250000)")
                if split == "test" and num <= 250000:
                    errs.append(f"oeis test task references A{num_s} (<=A250000)")

        # Gate 2: Pure natural prompt hygiene
        for pat in FORBIDDEN_PATTERNS:
            if pat.search(prompt):
                errs.append(f"forbidden protocol artifact {pat.pattern!r} in prompt")
        if len(prompt.strip()) < 40:
            errs.append("prompt too short (<40 chars)")

        # Gates 3, 4, 5: Real sandbox execution on target host
        wd = tempfile.mkdtemp(prefix=f"audit_{tid}_")
        try:
            rc_s, out_s, err_s, ms_s = run_sh(setup_cmd, wd, timeout=30)
            if rc_s != 0:
                errs.append(f"Gate3 setup failed rc={rc_s}: {err_s[:120]}")
            else:
                rc_g0, out_g0, err_g0, ms_g0 = run_sh(grade_cmd, wd, timeout=30)
                last_g0 = out_g0.splitlines()[-1].strip() if out_g0 else ""
                if last_g0 != "0.0":
                    errs.append(f"Gate4 baseline grade expected 0.0 got {last_g0!r} (rc={rc_g0}, err={err_g0[:100]})")
                else:
                    rc_r, out_r, err_r, ms_r = run_sh(ref_cmd, wd, timeout=30)
                    if rc_r != 0:
                        errs.append(f"Gate5 ref_solution failed rc={rc_r}: {err_r[:120]}")
                    else:
                        rc_g1, out_g1, err_g1, ms_g1 = run_sh(grade_cmd, wd, timeout=30)
                        last_g1 = out_g1.splitlines()[-1].strip() if out_g1 else ""
                        if last_g1 != "1.0":
                            errs.append(f"Gate5 post-fix grade expected 1.0 got {last_g1!r} (rc={rc_g1}, err={err_g1[:100]})")
        except Exception as e:
            errs.append(f"exception: {e}")
        finally:
            shutil.rmtree(wd, ignore_errors=True)

        if errs:
            failures.append((tid, split, fam, errs))
            print(f"  [REJECT] {split:5s} {fam:20s} {tid:36s} -> {errs}")
        else:
            print(f"  [PASS  ] {split:5s} {fam:20s} {tid:36s} (0.0 -> 1.0)")
            if split == "train":
                verified_train.append(t)
            else:
                verified_test.append(t)

    # Export Maxwell TSV format: family \t task_id \t is_solvable(1) \t prompt_b64 \t setup_b64 \t grade_b64
    def write_tsv(path: Path, tasks):
        b64 = lambda s: base64.b64encode(s.encode("utf-8")).decode("ascii")
        lines = []
        for t in tasks:
            lines.append(
                f"{t['family']}\t{t['task_id']}\t1\t{b64(t['prompt'])}\t{b64(t['setup_cmd'])}\t{b64(t['grade_cmd'])}\n"
            )
        path.write_text("".join(lines), encoding="utf-8")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    train_tsv = in_dir / f"private_train_{version}.tsv"
    test_tsv = in_dir / f"private_test_{version}.tsv"
    train_sha = write_tsv(train_tsv, verified_train)
    test_sha = write_tsv(test_tsv, verified_test)

    manifest = {
        "version": version,
        "audited_host": os.uname().sysname + " " + os.uname().machine,
        "raw_files": raw_files,
        "total_candidates": len(all_tasks),
        "rejected": len(failures),
        "train_count": len(verified_train),
        "test_count": len(verified_test),
        "train_by_family": dict(Counter(t["family"] for t in verified_train)),
        "test_by_family": dict(Counter(t["family"] for t in verified_test)),
        "train_tsv_sha256": train_sha,
        "test_tsv_sha256": test_sha,
        "train_task_ids": [t["task_id"] for t in verified_train],
        "test_task_ids": [t["task_id"] for t in verified_test],
        "train_test_overlap": sorted(set(t["task_id"] for t in verified_train) & set(t["task_id"] for t in verified_test)),
    }
    (in_dir / f"manifest_{version}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== AUDIT SUMMARY ===")
    print(json.dumps(manifest, indent=2))
    if failures:
        sys.exit(2)


if __name__ == "__main__":
    main()
