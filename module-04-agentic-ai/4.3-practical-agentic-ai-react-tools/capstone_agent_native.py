"""First attempt at the capstone agent: lesson 4.5's native tool-calling
loop, given all three tools at once. Kept deliberately as-is -- this is
the version that gets stuck in a repetition loop and never reaches a
Final Answer (see this lesson's README for the full transcript and
diagnosis). Compare against capstone_agent.py, the working version.

Run from this lesson's folder:
    python assets/capstone_agent_native.py
"""
import json
import time

from llama_cpp import Llama

from capstone_tools import QUESTION, TOOLS_IMPL, TOOLS_SCHEMA


def run_agent(question, max_steps=6, verbose=True):
    llm = Llama.from_pretrained(
        repo_id="bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        filename="*Q4_K_M.gguf", n_ctx=4096, verbose=False,
        chat_format="chatml-function-calling",
    )
    messages = [{"role": "user", "content": question}]
    t0 = time.time()
    for step in range(max_steps):
        out = llm.create_chat_completion(
            messages=messages, tools=TOOLS_SCHEMA, tool_choice="auto",
            max_tokens=350, temperature=0.0,
        )
        msg = out["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []
        if verbose:
            print(f"--- step {step} ---")
            for tc in tool_calls:
                print(f"tool_call: {tc['function']['name']}({tc['function']['arguments']})")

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
                print(f"[executed] {name} -> {str(result)[:200]}")
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": str(result)})
    print(f"(hit max_steps={max_steps} with no Final Answer)")
    return None


if __name__ == "__main__":
    answer = run_agent(QUESTION)
    print("\n=== FINAL ANSWER ===")
    print(answer)
