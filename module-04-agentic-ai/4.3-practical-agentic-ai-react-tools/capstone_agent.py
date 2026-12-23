"""The capstone agent: lesson 4.4's from-scratch, free-text ReAct loop,
extended with one worked example in the system prompt (this lesson's fix
for the argument-substitution bug -- see the README) and three tools
spanning Modules 1, 3, and 4: classify_theme_category, retrieve_course_info,
and calculator.

Run from this lesson's folder, after building the index with
build_capstone_index.py:
    python assets/capstone_agent.py
"""
import re
import time

from llama_cpp import Llama

from capstone_tools import QUESTION, TOOLS_IMPL

SYSTEM_PROMPT = """You are an assistant that answers by reasoning step by step and using tools.
You have access to these tools:
- classify_theme_category(project_description): classifies a course-project idea into one of 6 categories (Classical Machine Learning, Computer Vision, NLP and Large Language Models, Generative AI, Voice Technologies, Agentic AI)
- retrieve_course_info(query): retrieves relevant passages from this course's own Module 1-4 lesson materials
- calculator(expression): evaluates a math expression

Use exactly this format, one step at a time. Put the REAL argument VALUE
inside the parentheses -- never the parameter's name.

Example of a correctly filled-in step:
Thought: I need to classify this idea.
Action: classify_theme_category("a chatbot that answers questions about a legal document")
Observation: NLP and Large Language Models (confidence 0.31)

Now solve the real question the same way, repeating Thought/Action/Observation
as needed, up to 6 times, using each relevant tool only ONCE, then:
Thought: I now know the final answer
Final Answer: <the answer, addressing every part of the question>

Stop generating after you output an Observation line -- wait for the real observation.
"""


def parse_action(text):
    matches = re.findall(r'Action:\s*(\w+)\((.*)\)', text)
    if not matches:
        return None, None
    name, arg = matches[-1]
    return name, arg.strip().strip('"\'')


def run_agent(question, max_steps=6, verbose=True):
    llm = Llama.from_pretrained(
        repo_id="bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        filename="*Q4_K_M.gguf", n_ctx=4096, verbose=False,
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    t0 = time.time()
    for step in range(max_steps):
        out = llm.create_chat_completion(
            messages=messages, max_tokens=250, temperature=0.0,
            stop=["Observation:"],
        )
        text = out["choices"][0]["message"]["content"]
        if verbose:
            print(f"--- step {step} ---\n{text}\n")
        if "Final Answer:" in text:
            if verbose:
                print(f"Total time: {time.time() - t0:.1f}s")
            return text

        tool_name, arg = parse_action(text)
        if tool_name is None:
            if verbose:
                print("(no action found, stopping)")
            return text
        try:
            observation = TOOLS_IMPL[tool_name](arg)
        except Exception as e:
            observation = f"ERROR: {e}"
        if verbose:
            print(f"[tool executed] {tool_name}({arg!r}) -> {str(observation)[:300]}\n")
        messages.append({"role": "assistant",
                          "content": text.strip() + f"\nObservation: {observation}\n"})
    if verbose:
        print(f"(hit max_steps={max_steps} with no Final Answer)")
    return None


if __name__ == "__main__":
    run_agent(QUESTION)
