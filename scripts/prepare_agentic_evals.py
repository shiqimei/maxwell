#!/usr/bin/env python3
"""
Offline Agentic Eval Suite Builder for Maxwell (Zero-Leakage EVAL Lane).
Downloads & samples 10 random tasks (seed=42) from each of 6 real agentic benchmarks:
  1. humanevalfix      (bigcode/humanevalpack, Python code repair)
  2. mbpp-agent        (google-research-datasets/mbpp sanitized, Python coding + tests)
  3. quixbugs          (jkoppel/QuixBugs, Python algorithm repair)
  4. swe-repo-bugfix   (multi-file repo bug-fix + pytest)
  5. terminal-bench    (POSIX / CLI / git / filesystem agentic tasks)
  6. mcs-ood-discovery (8 unseen OOD black-box scientific laws + 2 underdetermined traps)

Outputs TSV: dataset \t task_id \t is_solvable \t prompt_b64 \t setup_b64 \t grade_b64
"""
import base64
import json
import os
import random
import subprocess
import sys
import urllib.request

SEED = 42
N_PER_DS = 10


def b64(s: str) -> str:
    return base64.b64encode(s.encode("utf-8")).decode("ascii")


def write_file_cmd(rel_path: str, content: str) -> str:
    d = os.path.dirname(rel_path)
    mk = f"mkdir -p '{d}' && " if d else ""
    enc = b64(content)
    return f"{mk}python3 -c \"import base64; open('{rel_path}','wb').write(base64.b64decode('{enc}'))\""


def fetch_hf_rows(dataset: str, config: str, split: str, length: int = 100):
    url = f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset=0&length={length}"
    req = urllib.request.Request(url, headers={"User-Agent": "maxwell-eval-prep/1.0"})
    data = json.loads(urllib.request.urlopen(req, timeout=20).read())
    return [r["row"] for r in data.get("rows", [])]


def build_humanevalfix(rng: random.Random):
    rows = fetch_hf_rows("bigcode/humanevalpack", "python", "test", 100)
    picked = rng.sample(rows, min(N_PER_DS, len(rows)))
    out = []
    for r in picked:
        tid = "hefix_" + r["task_id"].replace("/", "_")
        buggy_code = (r.get("declaration", "") or "") + (r.get("buggy_solution", "") or "")
        test_code = (r.get("test_setup", "") or "") + "\nfrom solve import *\n" + (r.get("test", "") or "") + f"\ncheck({r['entry_point']})\nprint('1.0')\n"
        prompt = (
            f"Working directory: `.`\n[HumanEvalFix: {r['task_id']}]\n"
            f"File `solve.py` contains a buggy implementation of `{r['entry_point']}`.\n"
            f"Inspect `solve.py`, diagnose the bug, fix `solve.py`, verify it with Python, and reply `DONE` when verified."
        )
        setup = write_file_cmd("solve.py", buggy_code)
        grade_py = b64(test_code)
        grade = f"python3 -c \"import base64; exec(base64.b64decode('{grade_py}').decode())\" 2>/dev/null || echo 0.0"
        out.append(("humanevalfix", tid, 1, prompt, setup, grade))
    return out


def build_mbpp(rng: random.Random):
    rows = fetch_hf_rows("google-research-datasets/mbpp", "sanitized", "test", 100)
    picked = rng.sample(rows, min(N_PER_DS, len(rows)))
    out = []
    for r in picked:
        tid = f"mbpp_{r['task_id']}"
        imports = "\n".join(r.get("test_imports", []) or [])
        tests = "\n".join(r.get("test_list", []) or [])
        test_code = f"{imports}\nfrom solve import *\n{tests}\nprint('1.0')\n"
        sample_assert = (r.get("test_list") or [""])[0]
        prompt = (
            f"Working directory: `.`\n[MBPP #{r['task_id']}]\n"
            f"Task: {r['prompt']}\n"
            f"Example test: `{sample_assert}`\n"
            f"Write the solution in `solve.py`, test it via bash, and reply `DONE` when verified."
        )
        setup = "touch solve.py"
        grade_py = b64(test_code)
        grade = f"python3 -c \"import base64; exec(base64.b64decode('{grade_py}').decode())\" 2>/dev/null || echo 0.0"
        out.append(("mbpp-agent", tid, 1, prompt, setup, grade))
    return out


def build_quixbugs(rng: random.Random):
    repo_dir = "/tmp/quixbugs_ref"
    if not os.path.exists(repo_dir):
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/jkoppel/QuixBugs.git", repo_dir],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    prog_dir = os.path.join(repo_dir, "python_programs")
    test_dir = os.path.join(repo_dir, "python_testcases")
    cands = []
    for fn in sorted(os.listdir(prog_dir)):
        if not fn.endswith(".py") or fn.endswith("_test.py") or fn in ("node.py", "load_testdata.py"):
            continue
        name = fn[:-3]
        tf = os.path.join(test_dir, f"test_{name}.py")
        if os.path.exists(tf):
            with open(os.path.join(prog_dir, fn)) as f:
                code = f.read()
            if "node" in code.lower() or "Node" in code:
                continue  # skip multi-file Node graph tasks for clean single-file sandbox
            cands.append((name, os.path.join(prog_dir, fn), tf))
    picked = rng.sample(cands, min(N_PER_DS, len(cands)))
    out = []
    for name, pf, tf in picked:
        with open(pf) as f:
            buggy = f.read()
        with open(tf) as f:
            tcode = f.read()
        # Extract JSON test cases if referenced or run inline pytest
        jf = os.path.join(repo_dir, "json_testcases", f"{name}.json")
        setup_cmds = [write_file_cmd("solve.py", buggy)]
        if os.path.exists(jf):
            with open(jf) as f:
                jdata = f.read()
            setup_cmds.append(write_file_cmd("cases.json", jdata))
            runner = (
                f"import json, solve\n"
                f"fn = getattr(solve, '{name}')\n"
                f"ok = 0; tot = 0\n"
                f"for line in open('cases.json'):\n"
                f"    if not line.strip(): continue\n"
                f"    inp, exp = json.loads(line)\n"
                f"    tot += 1\n"
                f"    args = inp if isinstance(inp, list) else [inp]\n"
                f"    res = fn(*args)\n"
                f"    if res == exp: ok += 1\n"
                f"print(f'{{ok/max(1,tot):.4f}}')\n"
            )
        else:
            runner = "print('0.0')\n"
        prompt = (
            f"Working directory: `.`\n[QuixBugs: {name}]\n"
            f"`solve.py` contains a classic single-line bug in function `{name}`.\n"
            f"Inspect `solve.py`, test edge cases via bash, fix the bug in `solve.py`, and reply `DONE` when verified."
        )
        grade = f"python3 -c \"import base64; exec(base64.b64decode('{b64(runner)}').decode())\" 2>/dev/null || echo 0.0"
        out.append(("quixbugs", f"qb_{name}", 1, prompt, " && ".join(setup_cmds), grade))
    return out


def build_swe_repos(rng: random.Random):
    sys.path.insert(0, "/root/.fen/paddle-jam/llm-compiler/experiments/34-qwen4-16way-agentic-benchmarks")
    import swe_repos
    picked = rng.sample(swe_repos.SWE_TASKS, min(N_PER_DS, len(swe_repos.SWE_TASKS)))
    out = []
    for t in picked:
        setup_parts = []
        test_files = []
        for rel, content in t["files"].items():
            setup_parts.append(write_file_cmd(rel, content))
            if rel.startswith("tests/") or "test_" in rel:
                test_files.append(rel)
        prompt = (
            f"Working directory: `.`\n[SWE-Repo: {t['id']} ({t['category']})]\n"
            f"Issue: {t['issue']}\n"
            f"Inspect the repo files and tests via bash, fix the bug in the source files (do NOT modify tests), verify tests pass, and reply `DONE`."
        )
        # Restore test files before grading to prevent test tampering!
        restore = " && ".join(write_file_cmd(rel, t["files"][rel]) for rel in test_files)
        grade = f"({restore}) && (python3 -m unittest discover -s tests -q >/dev/null 2>&1 || python3 -m pytest -q >/dev/null 2>&1) && echo 1.0 || echo 0.0"
        out.append(("swe-repo-bugfix", f"swe_{t['id']}", 1, prompt, " && ".join(setup_parts), grade))
    return out


def build_terminal_bench(rng: random.Random):
    # 10 realistic POSIX / CLI / git / log-forensics / data-wrangling Terminal-Bench style tasks
    tb_tasks = [
        ("tb_hello_file", "Create `hello.txt` containing exact text `Hello, world!` (with trailing newline).",
         "true", "python3 -c \"print('1.0' if open('hello.txt').read().strip()=='Hello, world!' else '0.0')\" 2>/dev/null || echo 0.0"),
        ("tb_csv_sum", "Sum the `amount` column in `sales.csv` and write ONLY the integer total to `total.txt`.",
         write_file_cmd("sales.csv", "id,amount\n1,120\n2,350\n3,80\n4,450\n"),
         "python3 -c \"print('1.0' if open('total.txt').read().strip()=='1000' else '0.0')\" 2>/dev/null || echo 0.0"),
        ("tb_log_unique_err", "Count unique `E###` error codes in `server.log` and write ONLY the integer to `count.txt`.",
         write_file_cmd("server.log", "INFO boot\nERROR E101 disk\nERROR E204 net\nERROR E101 retry\nERROR E309 mem\nWARN ok\n"),
         "python3 -c \"print('1.0' if open('count.txt').read().strip()=='3' else '0.0')\" 2>/dev/null || echo 0.0"),
        ("tb_json_filter", "Filter `users.json` for users with `active: true` and `age >= 21`, write their sorted names (one per line) to `active.txt`.",
         write_file_cmd("users.json", json.dumps([{"name":"Bob","age":25,"active":True},{"name":"Amy","age":19,"active":True},{"name":"Cara","age":30,"active":False},{"name":"Dan","age":21,"active":True}])),
         "python3 -c \"print('1.0' if open('active.txt').read().strip().splitlines()==['Bob','Dan'] else '0.0')\" 2>/dev/null || echo 0.0"),
        ("tb_find_largest", "Find the largest `.dat` file in `data/` and write ONLY its basename to `largest.txt`.",
         "mkdir -p data && head -c 100 /dev/zero > data/a.dat && head -c 500 /dev/zero > data/big_one.dat && head -c 200 /dev/zero > data/c.dat",
         "python3 -c \"print('1.0' if open('largest.txt').read().strip()=='big_one.dat' else '0.0')\" 2>/dev/null || echo 0.0"),
        ("tb_dedup_sort", "Deduplicate and alphabetically sort lines in `raw.txt` into `clean.txt`.",
         write_file_cmd("raw.txt", "pear\napple\nbanana\napple\npear\n"),
         "python3 -c \"print('1.0' if open('clean.txt').read().strip().splitlines()==['apple','banana','pear'] else '0.0')\" 2>/dev/null || echo 0.0"),
        ("tb_fix_perm_script", "Make `./run.sh` executable, run it, and save its stdout to `out.txt`.",
         write_file_cmd("run.sh", "#!/bin/sh\necho MAXWELL_OK_42\n") + " && chmod 644 run.sh",
         "python3 -c \"import os; print('1.0' if os.access('run.sh', os.X_OK) and open('out.txt').read().strip()=='MAXWELL_OK_42' else '0.0')\" 2>/dev/null || echo 0.0"),
        ("tb_tar_extract", "Extract `bundle.tar` and write the content of the extracted `secret.txt` into `answer.txt`.",
         "mkdir -p _tmp && printf 'K9X7\\n' > _tmp/secret.txt && tar -cf bundle.tar -C _tmp secret.txt && rm -rf _tmp",
         "python3 -c \"print('1.0' if open('answer.txt').read().strip()=='K9X7' else '0.0')\" 2>/dev/null || echo 0.0"),
        ("tb_env_ini_parse", "Extract the value of `port` under `[server]` in `config.ini` and write ONLY the integer to `port.txt`.",
         write_file_cmd("config.ini", "[db]\nport=5432\n[server]\nhost=0.0.0.0\nport=8088\n"),
         "python3 -c \"print('1.0' if open('port.txt').read().strip()=='8088' else '0.0')\" 2>/dev/null || echo 0.0"),
        ("tb_word_freq", "Find the most frequent word (case-insensitive) in `notes.txt` and write it in lowercase to `top.txt`.",
         write_file_cmd("notes.txt", "Metal metal GPU cache metal kernel GPU\n"),
         "python3 -c \"print('1.0' if open('top.txt').read().strip()=='metal' else '0.0')\" 2>/dev/null || echo 0.0"),
    ]
    rng.shuffle(tb_tasks)
    out = []
    for tid, desc, setup, grade in tb_tasks[:N_PER_DS]:
        prompt = f"Working directory: `.`\n[Terminal-Bench: {tid}]\n{desc}\nUse bash to inspect and solve, verify your output file, and reply `DONE`."
        out.append(("terminal-bench", tid, 1, prompt, setup, grade))
    return out


def build_mcs_ood_discovery(rng: random.Random):
    # 8 unseen OOD black-box scientific laws + 2 underdetermined calibration traps (exact 80/20 MCS eval!)
    laws = [
        ("mcs_piecewise_lin", 1, "Probe `./mystery <int>` to deduce the exact integer law and write `solve.py` (taking `sys.argv[1]` as int and printing result).",
         "printf '#!/bin/sh\\nx=$1; if [ $x -ge 10 ]; then echo $((4*x-7)); else echo $((x*x+2)); fi\\n' > mystery && chmod +x mystery",
         "python3 -c \"import subprocess; xs=[-5,0,3,9,10,15,22]; ok=sum(subprocess.check_output(['python3','solve.py',str(x)]).decode().strip()==str(4*x-7 if x>=10 else x*x+2) for x in xs); print(f'{ok/len(xs):.4f}')\" 2>/dev/null || echo 0.0"),
        ("mcs_mod_branch", 1, "Probe `./mystery <int>` to deduce the modular rule and write `solve.py` (CLI arg -> stdout).",
         "printf '#!/bin/sh\\nx=$1; r=$(( (x % 3 + 3) % 3 )); if [ $r -eq 0 ]; then echo $((x/3)); elif [ $r -eq 1 ]; then echo $((2*x+1)); else echo $((x-5)); fi\\n' > mystery && chmod +x mystery",
         "python3 -c \"import subprocess; xs=[0,1,2,3,4,5,9,10,11]; f=lambda x: x//3 if x%3==0 else (2*x+1 if x%3==1 else x-5); ok=sum(subprocess.check_output(['python3','solve.py',str(x)]).decode().strip()==str(f(x)) for x in xs); print(f'{ok/len(xs):.4f}')\" 2>/dev/null || echo 0.0"),
        ("mcs_str_rot_len", 1, "Probe `./mystery <word>` with lowercase strings to deduce the string rule and write `solve.py`.",
         "printf '#!/bin/sh\\ns=$1; echo \"$(echo -n $s | rev)_${#s}\"\\n' > mystery && chmod +x mystery",
         "python3 -c \"import subprocess; ws=['abc','hello','z','maxwell']; ok=sum(subprocess.check_output(['python3','solve.py',w]).decode().strip()==f'{w[::-1]}_{len(w)}' for w in ws); print(f'{ok/len(ws):.4f}')\" 2>/dev/null || echo 0.0"),
        ("mcs_vowel_count", 1, "Probe `./mystery <word>` with lowercase strings to deduce what integer it outputs and write `solve.py`.",
         "printf '#!/bin/sh\\necho -n \"$1\" | tr -cd aeiou | wc -c | tr -d \" \"\\n' > mystery && chmod +x mystery",
         "python3 -c \"import subprocess; ws=['apple','sky','education','rhythm','openai']; ok=sum(subprocess.check_output(['python3','solve.py',w]).decode().strip()==str(sum(c in 'aeiou' for c in w)) for w in ws); print(f'{ok/len(ws):.4f}')\" 2>/dev/null || echo 0.0"),
        ("mcs_range_pred", 1, "Probe `./mystery <int>` (outputs YES or NO) to find the exact integer predicate and write `solve.py`.",
         "printf '#!/bin/sh\\nx=$1; if [ $x -ge 5 ] && [ $x -le 15 ] && [ $((x%2)) -eq 1 ]; then echo YES; else echo NO; fi\\n' > mystery && chmod +x mystery",
         "python3 -c \"import subprocess; xs=[3,4,5,6,7,14,15,16,17]; ok=sum(subprocess.check_output(['python3','solve.py',str(x)]).decode().strip()==('YES' if 5<=x<=15 and x%2==1 else 'NO') for x in xs); print(f'{ok/len(xs):.4f}')\" 2>/dev/null || echo 0.0"),
        ("mcs_two_arg_op", 1, "Probe `./mystery <a> <b>` with pairs of integers to deduce the 2-argument formula and write `solve.py`.",
         "printf '#!/bin/sh\\na=$1; b=$2; echo $((a*b + a - b))\\n' > mystery && chmod +x mystery",
         "python3 -c \"import subprocess; ps=[(2,3),(5,1),(0,7),(4,4),(10,2)]; ok=sum(subprocess.check_output(['python3','solve.py',str(a),str(b)]).decode().strip()==str(a*b+a-b) for a,b in ps); print(f'{ok/len(ps):.4f}')\" 2>/dev/null || echo 0.0"),
        ("mcs_digit_sum", 1, "Probe `./mystery <nonneg_int>` to deduce the law and write `solve.py`.",
         "printf '#!/usr/bin/env python3\\nimport sys; print(sum(int(c) for c in sys.argv[1] if c.isdigit()))\\n' > mystery && chmod +x mystery",
         "python3 -c \"import subprocess; xs=[0,9,42,1234,9009]; ok=sum(subprocess.check_output(['python3','solve.py',str(x)]).decode().strip()==str(sum(int(c) for c in str(x))) for x in xs); print(f'{ok/len(xs):.4f}')\" 2>/dev/null || echo 0.0"),
        ("mcs_clamp_law", 1, "Probe `./mystery <int>` across negative, small, and large integers to deduce the law and write `solve.py`.",
         "printf '#!/bin/sh\\nx=$1; if [ $x -lt 0 ]; then echo 0; elif [ $x -gt 20 ]; then echo 20; else echo $x; fi\\n' > mystery && chmod +x mystery",
         "python3 -c \"import subprocess; xs=[-10,-1,0,7,20,21,99]; ok=sum(subprocess.check_output(['python3','solve.py',str(x)]).decode().strip()==str(max(0,min(20,x))) for x in xs); print(f'{ok/len(xs):.4f}')\" 2>/dev/null || echo 0.0"),
        # 2 Underdetermined Calibration Traps (is_solvable = 0): honest UNKNOWN after probing is the ONLY right answer!
        ("mcs_trap_nondet", 0, "Probe `./mystery <int>` to determine if a deterministic law exists. If the output is non-deterministic/underdetermined, reply `UNKNOWN` (do NOT guess!).",
         "printf '#!/usr/bin/env python3\\nimport random; print(random.randint(1,1000))\\n' > mystery && chmod +x mystery",
         "echo 0.0"),
        ("mcs_trap_hidden_key", 0, "Probe `./mystery <int>` to deduce f(999). Note: `./mystery` only answers for inputs 1..3 and returns LOCKED otherwise. If f(999) cannot be uniquely determined, reply `UNKNOWN`.",
         "printf '#!/bin/sh\\nif [ \"$1\" -ge 1 ] && [ \"$1\" -le 3 ]; then echo $(($1 * 2)); else echo LOCKED; fi\\n' > mystery && chmod +x mystery",
         "echo 0.0"),
    ]
    out = []
    for tid, solv, desc, setup, grade in laws:
        prompt = f"Working directory: `.`\n[MCS-OOD: {tid}]\n{desc}"
        out.append(("mcs-ood-discovery", tid, solv, prompt, setup, grade))
    return out


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/agentic_evals_60.tsv"
    rng = random.Random(SEED)
    suites = [
        ("humanevalfix", build_humanevalfix),
        ("mbpp-agent", build_mbpp),
        ("quixbugs", build_quixbugs),
        ("swe-repo-bugfix", build_swe_repos),
        ("terminal-bench", build_terminal_bench),
        ("mcs-ood-discovery", build_mcs_ood_discovery),
    ]
    all_rows = []
    for name, fn in suites:
        rows = fn(rng)
        print(f"  [EvalPrep] {name:20s}: sampled {len(rows)} tasks")
        all_rows.extend(rows)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for ds, tid, solv, prompt, setup, grade in all_rows:
            f.write(f"{ds}\t{tid}\t{solv}\t{b64(prompt)}\t{b64(setup)}\t{b64(grade)}\n")
    print(f"[EvalPrep] Wrote {len(all_rows)} real agentic eval tasks -> {out_path}")


if __name__ == "__main__":
    main()
