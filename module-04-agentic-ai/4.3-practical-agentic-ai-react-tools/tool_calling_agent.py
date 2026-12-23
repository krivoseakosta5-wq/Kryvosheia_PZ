"""Lesson 4.4's agent, extended with native (schema-based) tool calling
instead of free-text Action: parsing. Run from this lesson's folder
(after `pip install -r ../requirements.txt`):
    python assets/tool_calling_agent.py
"""
import json
import time

from llama_cpp import Llama

CALCULATOR_SCHEMA = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate a Python math expression (numbers and "
                        "+ - * / ** operators only, no words) and return "
                        "the numeric result",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "e.g. '12 * 12'"}},
            "required": ["expression"],
        },
    },
}

CONVERT_TIME_SCHEMA = {
    "type": "function",
    "function": {
        "name": "convert_time",
        "description": "Convert a time value between seconds, minutes, and hours",
        "parameters": {
            "type": "object",
            "properties": {
                "value": {"type": "number"},
                "from_unit": {"type": "string", "enum": ["seconds", "minutes", "hours"]},
                "to_unit": {"type": "string", "enum": ["seconds", "minutes", "hours"]},
            },
            "required": ["value", "from_unit", "to_unit"],
        },
    },
}


def calculator(expression):
    return eval(expression, {"__builtins__": {}})


def convert_time(value, from_unit, to_unit):
    to_seconds = {"seconds": 1, "minutes": 60, "hours": 3600}
    return value * to_seconds[from_unit] / to_seconds[to_unit]


TOOLS_IMPL = {"calculator": calculator, "convert_time": convert_time}


def run_agent(question, tools_schema, max_steps=6, verbose=True):
    llm = Llama.from_pretrained(
        repo_id="bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        filename="*Q4_K_M.gguf",
        n_ctx=4096,
        verbose=False,
        chat_format="chatml-function-calling",
    )
    messages = [{"role": "user", "content": question}]
    t0 = time.time()
    for step in range(max_steps):
        out = llm.create_chat_completion(
            messages=messages, tools=tools_schema, tool_choice="auto",
            max_tokens=250, temperature=0.0,
        )
        msg = out["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []
        if verbose:
            print(f"--- step {step} ---")
            print(json.dumps(msg, indent=2))

        if not tool_calls:
            if verbose:
                print(f"\nTotal time: {time.time() - t0:.1f}s")
            return msg.get("content")

        messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": tool_calls})
        for tc in tool_calls:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"])
                result = TOOLS_IMPL[name](**args)
            except Exception as e:
                result = f"ERROR: {e}"
            if verbose:
                print(f"[tool executed] {name}({tc['function']['arguments']}) -> {result}")
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": str(result)})
    return None  # exceeded max_steps


if __name__ == "__main__":
    question = "What is 84 times 17?"
    run_agent(question, [CALCULATOR_SCHEMA, CONVERT_TIME_SCHEMA])
