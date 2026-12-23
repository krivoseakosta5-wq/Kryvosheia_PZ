"""A from-scratch ReAct agent: no agent framework, just a text loop.

Run from this lesson's folder (after `pip install -r ../requirements.txt`):
    python assets/react_agent.py
"""
import re
import time
from pathlib import Path

from llama_cpp import Llama

REPO_ROOT = Path(__file__).resolve().parents[4]

LESSON_PATHS = {
    "3.1": "modules/03-generative-ai-llm/3.1-lecture-genai-llm-intro/README.md",
    "3.2": "modules/03-generative-ai-llm/3.2-group_work-prompt-engineering/README.md",
    "3.3": "modules/03-generative-ai-llm/3.3-group_work-rag-assistants/README.md",
}

GLOSSARY = {
    "react": "Reasoning + Acting -- an agent pattern that interleaves reasoning "
             "steps with tool-use actions and their real observations.",
    "rag": "Retrieval-Augmented Generation -- retrieving relevant documents and "
           "feeding them into an LLM's context before it generates an answer.",
    "llm": "Large Language Model -- a decoder-only transformer trained to "
           "predict the next token, given every token so far.",
    "agent": "A system that uses an LLM to decide which actions to take, "
             "observes the real results, and iterates toward a goal.",
}


def calculator(expression):
    try:
        return str(eval(expression, {"__builtins__": {}}))
    except Exception as e:
        return f"ERROR: {e}"


def word_count(lesson_id):
    path = LESSON_PATHS.get(lesson_id.strip())
    if path is None:
        return f"ERROR: unknown lesson id '{lesson_id}', known ids: {list(LESSON_PATHS)}"
    text = (REPO_ROOT / path).read_text(encoding="utf-8")
    return str(len(text.split()))


def define(term):
    return GLOSSARY.get(term.strip().lower(), f"ERROR: '{term}' not in glossary")


TOOLS = {"calculator": calculator, "word_count": word_count, "define": define}

SYSTEM_PROMPT = """You are an assistant that answers by reasoning step by step and using tools.
You have access to these tools:
- calculator(expression): evaluates a math expression, returns a number
- word_count(lesson_id): returns the word count of a course lesson's README (lesson_id like "3.1")
- define(term): looks up a term in a small course glossary

Use exactly this format, one step at a time:
Thought: <your reasoning about what to do next>
Action: <tool_name>(<argument>)
Observation: <will be filled in for you after the tool runs>
... (repeat Thought/Action/Observation as needed, up to 6 times)
Thought: I now know the final answer
Final Answer: <the answer, addressing every part of the question>

Stop generating after you output an Observation line -- wait for the real observation.
"""


def parse_action(text):
    matches = re.findall(r"Action:\s*(\w+)\((.*)\)", text)
    if not matches:
        return None, None
    name, arg = matches[-1]
    return name, arg.strip().strip('"\'')


def run_agent(question, max_steps=6, verbose=True):
    llm = Llama.from_pretrained(
        repo_id="bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        filename="*Q4_K_M.gguf",
        n_ctx=4096,
        verbose=False,
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    trace = []
    t0 = time.time()
    for step in range(max_steps):
        out = llm.create_chat_completion(
            messages=messages, max_tokens=250, temperature=0.0,
            stop=["Observation:"],
        )
        text = out["choices"][0]["message"]["content"]
        trace.append({"role": "model", "text": text})
        if verbose:
            print(f"--- step {step} (model) ---\n{text}\n")

        if "Final Answer:" in text:
            break

        tool_name, arg = parse_action(text)
        if tool_name is None:
            if verbose:
                print("(no Action found -- stopping)")
            break
        if tool_name not in TOOLS:
            observation = f"ERROR: unknown tool '{tool_name}'"
        else:
            observation = TOOLS[tool_name](arg)
        trace.append({"role": "tool", "tool": tool_name, "arg": arg, "result": observation})
        if verbose:
            print(f"[tool executed] {tool_name}({arg!r}) -> Observation: {observation}\n")

        messages.append({"role": "assistant", "content": text.strip() + f"\nObservation: {observation}\n"})
    else:
        if verbose:
            print(f"(stopped after reaching max_steps={max_steps})")

    elapsed = time.time() - t0
    if verbose:
        print(f"Total steps: {len(trace)}, total time: {elapsed:.1f}s")
    return trace, elapsed


if __name__ == "__main__":
    question = (
        "How many words are in lesson 3.1's README, and if each word takes "
        "0.4 seconds to read aloud, how many minutes would the whole thing "
        "take to read? Also, according to the glossary, what does 'ReAct' mean?"
    )
    run_agent(question)
