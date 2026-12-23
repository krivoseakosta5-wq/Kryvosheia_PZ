import sys, os, time, json, re, html
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

COURSE = Path(r"C:\Users\Костя\artificial-systems-course")
LESSON = next((COURSE / "modules/04-agentic-ai").glob("4.3-*"))
ASSETS = LESSON / "assets"
SOL = Path(__file__).resolve().parent
LOGS = SOL / "logs"
LOGS.mkdir(exist_ok=True)
sys.path.insert(0, str(ASSETS))

OUT = SOL / "logs_finish_4_3.txt"
out_lines = []

def w(*args):
    s = " ".join(str(a) for a in args)
    print(s)
    out_lines.append(s)
    OUT.write_text("\n".join(out_lines), encoding="utf-8")

from llama_cpp import Llama

def make_plain_llm():
    # NO chat_format="chatml-function-calling" for free-text ReAct
    return Llama.from_pretrained(
        repo_id="bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        filename="*Q4_K_M.gguf",
        n_ctx=4096,
        verbose=False,
    )

def make_tc_llm():
    return Llama.from_pretrained(
        repo_id="bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        filename="*Q4_K_M.gguf",
        n_ctx=4096,
        verbose=False,
        chat_format="chatml-function-calling",
    )

w("=== START run_4_3_finish ===")

# ---------- TASK 2 STEP 3: 5 custom questions ----------
w("\n\n=== TASK 2 STEP 3: CUSTOM 5 QUESTIONS ===")
import compare_baseline
import tool_calling_agent

llm_tc = make_tc_llm()
custom_qs = [
    ("What is 45 plus 67?", 112),
    ("How many hours are in 4 days?", 96),
    ("What is 3600 seconds in minutes?", 60),
    ("What is 7 cubed, i.e. 7 * 7 * 7?", 343),
    ("What is 144 divided by 12?", 12),
]

for q, gold in custom_qs:
    w(f"\nQ: {q}  (gold={gold})")
    # baseline: plain call without tools
    out_b = llm_tc.create_chat_completion(
        messages=[{"role": "user", "content": q + " Answer with just the final number."}],
        max_tokens=20, temperature=0.0,
    )
    base = out_b["choices"][0]["message"]["content"].strip()
    w(f"  baseline: {base!r}")
    for label, tools in [
        ("1-tool", [tool_calling_agent.CALCULATOR_SCHEMA]),
        ("2-tool", [tool_calling_agent.CALCULATOR_SCHEMA, tool_calling_agent.CONVERT_TIME_SCHEMA]),
    ]:
        try:
            st, info = compare_baseline.run_tool_trial(llm_tc, tools, q)
        except Exception as e:
            st, info = "EXCEPTION", str(e)
        w(f"  {label}: {st} -> {str(info)[:200]}")

# ---------- TASK 2 STEP 4: real-info question ----------
w("\n\n=== TASK 2 STEP 4: REAL-INFO QUESTION ===")
q_real = ("How many words are in lesson 3.1's README? Also, if each word takes "
          "0.4 seconds to read, how many minutes is that?")

llm_plain = make_plain_llm()
out_r = llm_plain.create_chat_completion(
    messages=[{"role": "user", "content": q_real + " Answer with just the final number."}],
    max_tokens=30, temperature=0.0,
)
base_real = out_r["choices"][0]["message"]["content"].strip()
w(f"Q: {q_real}")
w(f"  baseline: {base_real!r}")

import react_agent
t0 = time.time()
res_react = react_agent.run_agent(q_real, max_steps=6)
w(f"  react_agent (t={time.time()-t0:.1f}s):\n{str(res_react)[:2000]}")

# ---------- TASK 3 STEP 4: own project topic ----------
w("\n\n=== TASK 3 STEP 4: OWN PROJECT TOPIC ===")
MY_PROJECT = ("a voice assistant that transcribes university lectures and answers "
              "students' questions using RAG over lecture materials")
w("Topic:", MY_PROJECT)

from capstone_tools import (
    TOOLS_IMPL, TOOLS_SCHEMA, QUESTION,
    classify_theme_category, retrieve_course_info, calculator
)

w("classify:", classify_theme_category(MY_PROJECT))
w("retrieve:", str(retrieve_course_info(MY_PROJECT))[:1500])

# ---------- TASK 3 STEP 3: FIXED CAPSTONE AGENT ----------
w("\n\n=== TASK 3 STEP 3: FIXED CAPSTONE AGENT ===")
from capstone_agent import parse_action

FIXED_SYSTEM = """You are an assistant that answers by reasoning step by step and using tools.
You have access to these tools:
- classify_theme_category(project_description): classifies a course-project idea into one of 6 categories (Classical Machine Learning, Computer Vision, NLP and Large Language Models, Generative AI, Voice Technologies, Agentic AI)
- retrieve_course_info(query): retrieves relevant passages from this course's own Module 1-4 lesson materials
- calculator(expression): evaluates a Python math expression with numbers only (e.g. "6 * 5"), no words

Use exactly this format, one step at a time. Put the REAL argument VALUE
inside the parentheses -- never the parameter's name.

Example of a correctly filled-in classify step:
Thought: I need to classify this idea.
Action: classify_theme_category("a chatbot that answers questions about a legal document")
Observation: NLP and Large Language Models (confidence 0.31)

Example of a correctly filled-in calculator step (numbers only!):
Thought: I need total hours.
Action: calculator("6 * 5")
Observation: 30

Now solve the real question the same way, repeating Thought/Action/Observation
as needed, up to 8 times, using each relevant tool only ONCE, then:
Thought: I now know the final answer
Final Answer: <the answer, addressing every part of the question>

Stop generating after you output an Observation line -- wait for the real observation.
"""

def safe_tool(name, arg):
    fn = TOOLS_IMPL.get(name)
    if not fn:
        return f"ERROR: unknown tool '{name}'"
    try:
        return str(fn(arg))
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"

def run_fixed(question, max_steps=8):
    llm_r = make_plain_llm()
    messages = [
        {"role": "system", "content": FIXED_SYSTEM},
        {"role": "user", "content": question},
    ]
    t0 = time.time()
    for step in range(max_steps):
        out = llm_r.create_chat_completion(
            messages=messages, max_tokens=300, temperature=0.0,
            stop=["Observation:"],
        )
        text = out["choices"][0]["message"]["content"]
        w(f"--- step {step} ---")
        w(text.strip())
        if "Final Answer:" in text:
            w(f"\nTotal time: {time.time()-t0:.1f}s")
            return text
        name, arg = parse_action(text)
        if name is None:
            w("(no parse_action -> stop)")
            return text
        arg = html.unescape(str(arg)).strip().strip('"\'')
        obs = safe_tool(name, arg)
        w(f"[tool executed] {name}({arg!r}) -> {obs[:500]}")
        messages.append({
            "role": "assistant",
            "content": text.strip() + f"\nObservation: {obs}\n"
        })
    w(f"\n(hit max_steps={max_steps} with no Final Answer; t={time.time()-t0:.1f}s)")
    return None

w("\n--- helmet question (fixed agent) ---")
w("QUESTION:", QUESTION)
run_fixed(QUESTION, max_steps=8)

w("\n--- my project question (fixed agent) ---")
my_q = (
    f"My course-project idea: {MY_PROJECT}. Which course-project theme category "
    "does this fit best? What course material should I review before starting? "
    "And if I have 6 weeks with 5 hours per week, how many total hours will I have?"
)
w("MY QUESTION:", my_q)
run_fixed(my_q, max_steps=8)

w("\n=== DONE ===")
print("\nSaved:", OUT)