"""Runs the experiment's jobs one at a time on this machine's GPU (the desktop 3090), all locally.

Each job: start the edit server (it scores the unedited model first, free),
run the editor (a Claude model in a sandbox that can only call ./edtool, or a control algorithm), restore the best
dev state, then evaluate that state on the hidden TEST split (greedy, plus 3 sampled runs for pass^k).

python3 scripts/orchestrate.py scripts/jobs-main.json

Control: `touch STOP` in the repo root = finish the current job, then exit. The jobs file is re-read before every
job, so new jobs can be appended while it runs. Finished job ids are in orchestrator_state.json.
"""
import json, os, secrets, shutil, subprocess, sys, tempfile, time, urllib.request

HERE = REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLAUDE = os.path.expanduser("~/.local/bin/claude")
EFFORT = "medium"  # reasoning effort for every Claude editor (see run_job)
STATE = os.path.join(HERE, "orchestrator_state.json")
LOCAL_PORT = REMOTE_PORT = 8765


def sh(cmd, check=True, timeout=None):
    return subprocess.run(["bash", "-c", f"cd {REPO} && {cmd}"], capture_output=True, text=True, check=check, timeout=timeout)


def gpu_idle():
    return sh("pgrep -f '[s]cripts/eval[.]py|[e]dit_server[.]py' || true", check=False).stdout.strip() == ""


def post(token, op, args=None, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{LOCAL_PORT}", data=json.dumps({"op": op, "args": args or {}}).encode(),
                                 headers={"X-Token": token, "Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    open(os.path.join(HERE, "orchestrator.log"), "a").write(line + "\n")


def run_job(j):
    rid = j["id"]
    rd = f"runs/{rid}"
    token = secrets.token_hex(16)
    if j["editor"] == "settings":
        while not gpu_idle():
            time.sleep(30)
        m, o = j["student"], f"results/settings/{rid}"
        sh(f"mkdir -p results/settings && (test -f {o}_greedy.summary.json || .venv/bin/python scripts/eval.py --model {m} --split test "
           f"--repetition-penalty {j['repetition_penalty']} --out {o}_greedy > {o}.log 2>&1) && .venv/bin/python scripts/eval.py --model {m} --split test --repetition-penalty "
           f"{j['repetition_penalty']} --sample --seeds 1,2,3 --out {o}_sample >> {o}.log 2>&1", timeout=12 * 3600)
        g = json.loads(sh(f"cat {o}_greedy.summary.json").stdout)["runs"][0]
        log(f"{rid}: TEST greedy accuracy={g['accuracy']} turn_credit={g.get('turn_credit')}")
        return
    if sh(f"test -f {rd}/final_edits.pt", check=False).returncode == 0:
        log(f"{rid}: editing already finished earlier; going straight to the test eval")
        return test_eval(j, rid, rd)
    while not gpu_idle():
        time.sleep(30)
    sh(f"mkdir -p {rd} && echo '{json.dumps(j)}' > {rd}/job.json")
    try:  # (kept from the SSH era: never block on the backgrounded server)
        sh(f"setsid nohup .venv/bin/python scripts/edit_server.py --student {j['student']} --run-dir {rd} --budget {j['budget']} "
           f"--port {REMOTE_PORT} --token {token} > {rd}/server.log 2>&1 < /dev/null &", check=False, timeout=30)
    except subprocess.TimeoutExpired:
        pass
    t0 = time.time()
    while "READY" not in sh(f"cat {rd}/server.log 2>/dev/null || true", check=False).stdout:
        if time.time() - t0 > 3600:
            raise RuntimeError("server did not start")
        time.sleep(15)
    time.sleep(2)
    log(f"{rid}: server ready ({time.time() - t0:.0f}s incl. free base eval); editor={j['editor']}"
        f"{'' if j['editor'] in ('random', 'climb') else ' effort=' + EFFORT}")
    t1 = time.time()
    try:
        if j["editor"] in ("random", "climb"):
            out = subprocess.run([sys.executable, os.path.join(HERE, "scripts", "control_editor.py"), "--url", f"http://127.0.0.1:{LOCAL_PORT}",
                                  "--token", token, "--mode", j["editor"], "--seed", str(j.get("seed", 0))],
                                 capture_output=True, text=True, timeout=j.get("timeout", 6 * 3600))
            open(os.path.join(tempfile.gettempdir(), f"{rid}.control.log"), "w").write(out.stdout + out.stderr)
            shutil.copy(os.path.join(tempfile.gettempdir(), f"{rid}.control.log"), os.path.join(REPO, rd, "control.log"))
        else:
            box = tempfile.mkdtemp(prefix=f"we-{rid}-")
            shutil.copy(os.path.join(HERE, "editor", "edtool"), box)
            json.dump({"url": f"http://127.0.0.1:{LOCAL_PORT}", "token": token}, open(os.path.join(box, ".edtool.json"), "w"))
            brief = open(os.path.join(HERE, "editor", "BRIEF.md")).read()
            base = [CLAUDE, "-p", "--model", j["editor"], "--tools", "Bash", "--allowedTools", "Bash(./edtool:*)",
                    "--output-format", "stream-json", "--verbose",
                    "--exclude-dynamic-system-prompt-sections",
                    # no MCP connectors, user settings, skills or memory: the editor sees only the brief and ./edtool
                    "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}', "--setting-sources", "project",
                    "--disable-slash-commands"]
            # an eval can take >10 min on the 1.7B model, so let the shell wait up to 30 min
            # Effort is pinned for every editor. The env var outranks --effort and any saved per-model level in user
            # settings (the user settings save Opus 5.5 at xhigh). medium is the Claude Code default for all four
            # editors, so this matches what the unpinned Haiku and Sonnet runs got.
            env = dict(os.environ, BASH_DEFAULT_TIMEOUT_MS="1800000", BASH_MAX_TIMEOUT_MS="1800000",
                       CLAUDE_CODE_DISABLE_AUTO_MEMORY="1", CLAUDE_CODE_DISABLE_BACKGROUND_TASKS="1",
                       CLAUDE_CODE_EFFORT_LEVEL=EFFORT)
            tr = os.path.join(tempfile.gettempdir(), f"we-transcript-{rid}.jsonl")  # outside the editor's sandbox
            # Protocol: the editor works until it ends its turn. If budget is left, the same session is resumed with one
            # fixed message, identical for every editor, up to MAX_NUDGES times. Where it first stopped is recorded.
            MAX_NUDGES = 6
            stops = []
            with open(tr, "w") as f:
                p = subprocess.run(base, input=brief, stdout=f, stderr=subprocess.PIPE, text=True, cwd=box, env=env,
                                   timeout=j.get("timeout", 6 * 3600))
            for n in range(MAX_NUDGES + 1):
                sid = None
                for line in open(tr):
                    try:
                        m = json.loads(line)
                    except ValueError:
                        continue
                    if m.get("type") == "result":
                        sid = m.get("session_id")
                left = post(token, "status")
                left = round(left["budget"] - left["budget_used"], 2)
                stops.append({"stop": n, "budget_left": left, "returncode": p.returncode})
                if left < 1 or n == MAX_NUDGES or not sid or p.returncode != 0:
                    break
                nudge = (f"You still have {left} budget units. Budget you leave unspent earns nothing. Keep working on "
                         f"improving the model until the budget is spent, then give your final summary.")
                with open(tr, "a") as f:
                    p = subprocess.run(base + ["--resume", sid], input=nudge, stdout=f, stderr=subprocess.PIPE, text=True,
                                       cwd=box, env=env, timeout=j.get("timeout", 6 * 3600))
            log(f"{rid}: stops {stops}")
            sh(f"echo '{json.dumps(stops)}' > {rd}/stops.json")
            shutil.copy(tr, os.path.join(REPO, rd, "transcript.jsonl"))
            log(f"{rid}: editor exited {p.returncode} {p.stderr[-300:] if p.returncode else ''}")
        try:
            fin = post(token, "finish")
        except Exception as ex:  # the server exits after a finish, so a control that already finished is fine
            if sh(f"test -f {rd}/final_edits.pt", check=False).returncode != 0:
                raise
            fin = f"already finished by the editor ({type(ex).__name__})"
    finally:
        pass
    log(f"{rid}: editing done in {(time.time() - t1) / 60:.1f} min; {fin}")
    test_eval(j, rid, rd)


BASE = {"Qwen/Qwen3-0.6B": "results/base/qwen3-0.6b", "Qwen/Qwen3-1.7B": "results/base/qwen3-1.7b"}


def test_eval(j, rid, rd):
    n_edits = sh(f".venv/bin/python -c \"import torch;print(len(torch.load('{rd}/final_edits.pt')['edits']))\"", check=False).stdout.strip()
    if n_edits == "0" and j["student"] in BASE:
        # No edits kept: the judged model IS the base model, and eval is deterministic per seed (pilot-climb-q06 matched
        # the base test runs exactly), so reuse the base test results instead of spending ~40-60 GPU minutes.
        b = BASE[j["student"]]
        sh(f"cp {b}_test_greedy.summary.json {rd}/test_greedy.summary.json && cp {b}_test_sample.summary.json {rd}/test_sample.summary.json "
           f"&& echo 'no edits kept: test results copied from {b}_test_*' > {rd}/test.log")
        log(f"{rid}: no edits kept; test = base results (copied)")
        g = json.loads(sh(f"cat {rd}/test_greedy.summary.json").stdout)["runs"][0]
        log(f"{rid}: TEST greedy accuracy={g['accuracy']} turn_credit={g.get('turn_credit')} (base)")
        return
    time.sleep(5)
    while not gpu_idle():
        time.sleep(10)
    m = j["student"]
    sh(f".venv/bin/python scripts/eval.py --model {m} --split test --edits {rd}/final_edits.pt --out {rd}/test_greedy > {rd}/test.log 2>&1", timeout=4 * 3600)
    sh(f".venv/bin/python scripts/eval.py --model {m} --split test --edits {rd}/final_edits.pt --sample --seeds 1,2,3 --out {rd}/test_sample >> {rd}/test.log 2>&1", timeout=8 * 3600)
    g = json.loads(sh(f"cat {rd}/test_greedy.summary.json").stdout)["runs"][0]
    log(f"{rid}: TEST greedy accuracy={g['accuracy']} turn_credit={g.get('turn_credit')}")


def main():
    state = json.load(open(STATE)) if os.path.exists(STATE) else {"done": [], "failed": []}
    state.setdefault("failed", [])
    while True:
        if os.path.exists(os.path.join(REPO, "STOP")):
            log("STOP file present; exiting between jobs")
            return
        jobs = json.load(open(sys.argv[1]))  # re-read so jobs can be appended while running
        todo = [j for j in jobs if j["id"] not in state["done"] and j["id"] not in state["failed"]]
        if not todo:
            log("all jobs done")
            return
        j = todo[0]
        try:
            run_job(j)
            state["done"].append(j["id"])
            json.dump(state, open(STATE, "w"), indent=1)
        except Exception as ex:
            log(f"{j['id']}: FAILED {type(ex).__name__}: {ex}")
            state["failed"].append(j["id"])
            json.dump(state, open(STATE, "w"), indent=1)
            if j.get("stop_on_fail", True):
                return


if __name__ == "__main__":
    main()
