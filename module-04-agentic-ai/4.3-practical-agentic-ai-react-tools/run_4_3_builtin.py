import os, sys, subprocess, time, inspect, traceback
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

COURSE = Path(r"C:\Users\Костя\artificial-systems-course")
LESSON = next((COURSE / "modules/04-agentic-ai").glob("4.3-*"))
ASSETS = LESSON / "assets"
SOL = Path(__file__).resolve().parent
LOGS = SOL / "logs"
LOGS.mkdir(exist_ok=True)

env = os.environ.copy()
env["PYTHONUTF8"] = "1"

def run_script(name, script_rel, timeout=600):
    script = LESSON / script_rel
    out_file = LOGS / f"{name}.txt"
    print(f"\n=== RUN {name}: {script_rel} ===")
    if not script.exists():
        msg = f"NOT FOUND: {script}"
        print(msg)
        out_file.write_text(msg, encoding="utf-8")
        return
    t0 = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(LESSON),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        dt = time.time() - t0
        content = (
            f"CMD: {sys.executable} {script_rel}\n"
            f"CWD: {LESSON}\n"
            f"RETURNCODE: {proc.returncode}\n"
            f"TIME: {dt:.1f}s\n"
            f"--- STDOUT ---\n{proc.stdout}\n"
            f"--- STDERR ---\n{proc.stderr}\n"
        )
        out_file.write_text(content, encoding="utf-8")
        print(f"done in {dt:.1f}s, rc={proc.returncode}, log: {out_file.name}")
        tail = (proc.stdout or proc.stderr).strip().splitlines()[-8:]
        for line in tail:
            print("  ", line)
    except subprocess.TimeoutExpired:
        out_file.write_text(f"TIMEOUT after {timeout}s", encoding="utf-8")
        print("TIMEOUT")

def inspect_assets():
    lines = []
    lines.append("=== LESSON DIR ===")
    lines.append(str(LESSON))
    lines.append("\n=== FILES IN assets/ ===")
    for p in sorted(ASSETS.glob("*")):
        lines.append(f"{p.name}  ({p.stat().st_size} bytes)")

    lines.append("\n=== MODULE SIGNATURES / KEY LINES ===")
    for fname in ["react_agent.py", "compare_baseline.py", "tool_calling_agent.py",
                  "capstone_tools.py", "capstone_agent_native.py", "capstone_agent.py"]:
        p = ASSETS / fname
        lines.append(f"\n--- {fname} ---")
        if not p.exists():
            lines.append("MISSING")
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        # first 40 lines
        head = "\n".join(text.splitlines()[:40])
        lines.append(head)
        # function/class defs
        defs = [ln for ln in text.splitlines() if ln.startswith("def ") or ln.startswith("class ")]
        lines.append("DEFS: " + " | ".join(defs[:30]))
    (LOGS / "inspect_4_3.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\nSaved inspect_4_3.txt")

def run_baseline_and_tools():
    log = []
    # 1) No-tool baseline
    from llama_cpp import Llama
    print("\n=== BASELINE (no tools) ===")
    llm = Llama.from_pretrained(
        repo_id="bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        filename="*Q4_K_M.gguf",
        n_ctx=4096,
        verbose=False,
    )
    q1 = (
        "How many words are in lesson 3.1's README, and if each word takes 0.4 "
        "seconds to read aloud, how many minutes would the whole thing take to "
        "read? Also, according to the glossary, what does 'ReAct' mean?"
    )
    t0 = time.time()
    out = llm.create_chat_completion(
        messages=[{"role": "user", "content": q1}],
        max_tokens=300,
        temperature=0.0,
    )
    ans = out["choices"][0]["message"]["content"].strip()
    log.append(f"=== BASELINE QUESTION ===\n{q1}\n\n=== BASELINE ANSWER (t={time.time()-t0:.1f}s) ===\n{ans}\n")
    print(ans[:500])

    # 2) Broken/missing tool question via react_agent.run_agent if exists
    try:
        sys.path.insert(0, str(ASSETS))
        import react_agent
        run_agent = getattr(react_agent, "run_agent", None)
        if run_agent:
            print("\n=== BROKEN TOOL QUESTION (react_agent) ===")
            q2 = "What is the current weather in Kyiv?"
            t0 = time.time()
            try:
                ans2 = run_agent(q2)
            except TypeError:
                ans2 = run_agent(question=q2)
            log.append(f"=== BROKEN TOOL QUESTION ===\n{q2}\n\n=== RESPONSE (t={time.time()-t0:.1f}s) ===\n{ans2}\n")
            print(str(ans2)[:500])
        else:
            log.append("react_agent: run_agent not found\n")
    except Exception as e:
        log.append(f"react_agent import/run failed: {e}\n{traceback.format_exc()}\n")

    # 3) Capstone tools unit test
    try:
        import importlib
        cap = importlib.import_module("capstone_tools")
        print("\n=== CAPSTONE TOOLS TEST ===")
        log.append("=== CAPSTONE TOOLS TEST ===\n")
        if hasattr(cap, "classify_theme_category"):
            r = cap.classify_theme_category(
                "a detector that flags whether factory workers are wearing safety helmets in video"
            )
            log.append(f"classify_theme_category -> {r}\n")
            print("classify:", r)
        if hasattr(cap, "retrieve_course_info"):
            r2 = cap.retrieve_course_info("Computer Vision")
            s = str(r2)
            log.append(f"retrieve_course_info('Computer Vision') -> {s[:1000]}\n")
            print("retrieve:", s[:300])
        if hasattr(cap, "calculator"):
            r3 = cap.calculator("6 * 5")
            log.append(f"calculator('6 * 5') -> {r3}\n")
            print("calc:", r3)
        if hasattr(cap, "QUESTION"):
            log.append(f"QUESTION in capstone_tools: {getattr(cap, 'QUESTION')}\n")
    except Exception as e:
        log.append(f"capstone_tools test failed: {e}\n{traceback.format_exc()}\n")

    (LOGS / "baseline_and_tools.txt").write_text("\n".join(log), encoding="utf-8")
    print("\nSaved baseline_and_tools.txt")

if __name__ == "__main__":
    inspect_assets()
    # 1) built-in scripts (order matters)
    run_script("react_agent", "assets/react_agent.py", timeout=300)
    run_script("compare_baseline", "assets/compare_baseline.py", timeout=300)
    run_script("build_capstone_index", "assets/build_capstone_index.py", timeout=300)
    run_script("capstone_agent_native", "assets/capstone_agent_native.py", timeout=300)
    run_script("capstone_agent", "assets/capstone_agent.py", timeout=300)
    # 2) baseline + broken tool + unit tests
    run_baseline_and_tools()
    print("\nALL DONE. Check logs/ folder.")