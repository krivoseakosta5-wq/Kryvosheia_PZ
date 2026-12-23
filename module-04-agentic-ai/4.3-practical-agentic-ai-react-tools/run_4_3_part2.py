import sys, os, time, json, re
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

COURSE = Path(r"C:\Users\Костя\artificial-systems-course")
LESSON = next((COURSE / "modules/04-agentic-ai").glob("4.3-*"))
ASSETS = LESSON / "assets"
SOL = Path(__file__).resolve().parent
LOGS = SOL / "logs"
LOGS.mkdir(exist_ok=True)
sys.path.insert(0, str(ASSETS))

out_lines = []
def w(*args):
    s = " ".join(str(a) for a in args)
    print(s)
    out_lines.append(s)

# 0) Show existing logs if present
w("=== EXISTING LOGS ===")
for name in ["react_agent.txt", "build_capstone_index.txt", "capstone_agent_native.txt"]:
    p = LOGS / name
    w(f"\n----- {name} -----")
    if p.exists():
        w(p.read_text(encoding="utf-8", errors="replace")[:4000])
    else:
        w("(missing)")

from llama_cpp import Llama

def make_llm():
    return Llama.from_pretrained(
        repo_id="bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        filename="*Q4_K_M.gguf",
        n_ctx=4096,
        verbose=False,
        chat_format="chatml-function-calling",
    )

# 1) Task 2 step 3: 5 custom self-contained questions across baseline, 1-tool, 2-tool
w("\n\n=== TASK 2 STEP 3: CUSTOM 5 QUESTIONS ===")
import compare_baseline
import tool_calling_agent

llm = make_llm()
custom_qs = [
    ("What is 45 plus 67?", 112),
    ("How many hours are in 4 days?", 96),
    ("What is 3600 seconds in minutes?", 60),
    ("What is 7 cubed, i.e. 7 * 7 * 7?", 343),
    ("What is 144 divided by 12?", 12),
]

for q, gold in custom_qs:
    w(f"\nQ: {q}  (gold={gold})")
    base = compare_baseline.run_baseline(llm, q)
    w(f"  baseline: {base!r}")
    statuses = {}
    for label, tools in [("1-tool", [tool_calling_agent.CALCULATOR_SCHEMA]),
                         ("2-tool", [tool_calling_agent.CALCULATOR_SCHEMA, tool_calling_agent.CONVERT_TIME_SCHEMA])]:
        st, info = compare_baseline.run_tool_trial(llm, tools, q)
        statuses[label] = (st, info)
        w(f"  {label}: {st} -> {str(info)[:200]}")

# 2) Task 2 step 4: real-info question where no-tool fails, ReAct with word_count succeeds
w("\n\n=== TASK 2 STEP 4: REAL-INFO QUESTION (word_count + calculator) ===")
q_real = ("How many words are in lesson 3.1's README? Also, if each word takes "
          "0.4 seconds to read, how many minutes is that?")
# baseline
base_real = compare_baseline.run_baseline(llm, q_real)
w(f"Q: {q_real}")
w(f"  baseline: {base_real!r}")

import react_agent
t0 = time.time()
res_react = react_agent.run_agent(q_real, max_steps=6)
w(f"  react_agent result (t={time.time()-t0:.1f}s): {str(res_react)[:1500]}")

# 3) Task 3 step 4: own course-project topic via fixed capstone agent
# Change MY_PROJECT if you already have your own topic:
MY_PROJECT = ("a voice assistant that transcribes university lectures and answers "
              "students' questions using RAG over lecture materials")

w("\n\n=== TASK 3 STEP 4: OWN PROJECT TOPIC ===")
w("Topic:", MY_PROJECT)
from capstone_tools import TOOLS_IMPL, TOOLS_SCHEMA, classify_theme_category, retrieve_course_info, calculator
w("classify:", classify_theme_category(MY_PROJECT))
w("retrieve:", str(retrieve_course_info(MY_PROJECT))[:1200])

# 4) Fixed capstone agent (extra worked example for calculator + max_steps=8)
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

def run_fixed(question, max_steps=8):
    llm2 = make_llm()
    messages = [{"role": "system", "content": FIXED_SYSTEM},
                {"role": "user", "content": question}]
    t0 = time.time()
    for step in range(max_steps):
        out = llm2.create_chat_completion(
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
        fn = TOOLS_IMPL.get(name)
        obs = fn(arg) if fn else f"ERROR: unknown tool '{name}'"
        w(f"[tool executed] {name}({arg!r}) -> {str(obs)[:500]}")
        messages.append({"role": "assistant", "content": text.strip() + f"\nObservation: {obs}\n"})
    w(f"\n(hit max_steps={max_steps} with no Final Answer; t={time.time()-t0:.1f}s)")
    return None

from capstone_tools import QUESTION
w("\n--- helmet question (fixed agent) ---")
w("QUESTION:", QUESTION)
run_fixed(QUESTION, max_steps=8)

w("\n--- my project question (fixed agent) ---")
my_q = (f"My course-project idea: {MY_PROJECT}. Which course-project theme category "
        "does this fit best? What course material should I review before starting? "
        "And if I have 6 weeks with 5 hours per week, how many total hours will I have?")
run_fixed(my_q, max_steps=8)

(SOL / "logs_extra_4_3.txt").write_text("\n".join(out_lines), encoding="utf-8")
print("\nSaved logs_extra_4_3.txt")