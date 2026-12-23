"""Mandatory baseline comparison for lesson 4.5: a plain no-tool LLM call
vs. the 1-tool and 2-tool native-function-calling agent, on the same 6
questions. Run from this lesson's folder:
    python assets/compare_baseline.py
"""
import json

from llama_cpp import Llama

from tool_calling_agent import CALCULATOR_SCHEMA, CONVERT_TIME_SCHEMA, TOOLS_IMPL

QUESTIONS = [
    ("What is 84 times 17?", 1428),
    ("How many minutes are in 3 hours?", 180),
    ("What is 250 divided by 5?", 50),
    ("Convert 90 minutes into hours.", 1.5),
    ("What is 12 squared, i.e. 12 * 12?", 144),
    ("How many seconds are in 5 minutes?", 300),
]


def run_baseline(llm, question):
    out = llm.create_chat_completion(
        messages=[{"role": "user", "content": question + " Answer with just the final number."}],
        max_tokens=20, temperature=0.0,
    )
    return out["choices"][0]["message"]["content"].strip()


def run_tool_trial(llm, tools, question):
    out = llm.create_chat_completion(
        messages=[{"role": "user", "content": question}],
        tools=tools, tool_choice="auto", max_tokens=150, temperature=0.0,
    )
    msg = out["choices"][0]["message"]
    tool_calls = msg.get("tool_calls") or []
    if not tool_calls:
        content = msg.get("content") or ""
        return ("NO_TOOL_CALL", content) if content else ("NO_TOOL_CALL_SILENT", "")
    tc = tool_calls[0]
    name = tc["function"]["name"]
    try:
        args = json.loads(tc["function"]["arguments"])
    except Exception as e:
        return "MALFORMED_JSON", str(e)
    try:
        result = TOOLS_IMPL[name](**args)
    except Exception as e:
        return "CALL_EXECUTION_ERROR", f"{name}({args}) -> {e}"
    return "EXECUTED", f"{name}({args}) = {result}"


if __name__ == "__main__":
    # A separate plain-chat-format instance for the baseline: the
    # "chatml-function-calling" template used for the tool trials below
    # renders prompts differently even when no tools are attached, so the
    # no-tool baseline uses the model's ordinary default chat format,
    # exactly as lessons 3.2/3.6 did.
    llm_plain = Llama.from_pretrained(
        repo_id="bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        filename="*Q4_K_M.gguf", n_ctx=4096, verbose=False,
    )
    print("=== No-tool baseline ===")
    for q, true in QUESTIONS:
        ans = run_baseline(llm_plain, q)
        print(f"  {q}\n    true={true}  model said: {ans!r}")
    del llm_plain

    llm_tools = Llama.from_pretrained(
        repo_id="bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        filename="*Q4_K_M.gguf", n_ctx=4096, verbose=False,
        chat_format="chatml-function-calling",
    )
    for label, tools in [("1-tool (calculator only)", [CALCULATOR_SCHEMA]),
                          ("2-tool (calculator + convert_time)", [CALCULATOR_SCHEMA, CONVERT_TIME_SCHEMA])]:
        print(f"\n=== {label} ===")
        for q, true in QUESTIONS:
            status, detail = run_tool_trial(llm_tools, tools, q)
            print(f"  [{status}] {q}\n    -> {detail}")
