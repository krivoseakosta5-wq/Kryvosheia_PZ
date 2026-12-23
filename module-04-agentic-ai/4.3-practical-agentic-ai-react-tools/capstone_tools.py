"""The capstone agent's three tools, one per prior module:
- classify_theme_category: Module 1's classical ML (TF-IDF + LogisticRegression)
- retrieve_course_info: Module 3's RAG retrieval (sentence-transformers + Chroma)
- calculator: the same tool used throughout Module 4

Shared by capstone_agent.py (the working free-text ReAct version) and
capstone_agent_native.py (the native tool-calling attempt that gets stuck
in a repetition loop -- see this lesson's README for the full story).
"""
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(__file__).resolve().parents[4]
DB_PATH = Path(__file__).parent / "chroma_db"

# --- Tool 1: classify_theme_category (Module 1: classical ML) ----------

def _load_theme_classifier():
    themes_text = (REPO_ROOT / "course-project/themes.md").read_text(encoding="utf-8")
    sections = re.split(r"^## ", themes_text, flags=re.MULTILINE)
    train = []
    for sec in sections[1:]:
        lines = sec.splitlines()
        category = lines[0].strip()
        for line in lines[1:]:
            m = re.match(r"^\d+\.\s+(.*)", line.strip())
            if m:
                train.append((m.group(1), category))
    vec = TfidfVectorizer()
    X = vec.fit_transform([t for t, c in train])
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, [c for t, c in train])
    return vec, clf


_VEC, _CLF = _load_theme_classifier()


def classify_theme_category(project_description):
    pred = _CLF.predict(_VEC.transform([project_description]))[0]
    conf = _CLF.predict_proba(_VEC.transform([project_description])).max()
    return f"{pred} (confidence {conf:.2f})"


# --- Tool 2: retrieve_course_info (Module 3: RAG) -----------------------

_EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
_CLIENT = chromadb.PersistentClient(path=str(DB_PATH))
_COLLECTION = _CLIENT.get_collection("course_modules_1_4")


def retrieve_course_info(query):
    q_emb = _EMBEDDER.encode([query], normalize_embeddings=True).tolist()
    results = _COLLECTION.query(query_embeddings=q_emb, n_results=2)
    hits = list(zip(results["documents"][0], results["metadatas"][0]))
    return "\n---\n".join(f"[{meta['source']}] {doc[:400]}" for doc, meta in hits)


# --- Tool 3: calculator (Module 4) --------------------------------------

def calculator(expression):
    return eval(expression, {"__builtins__": {}})


TOOLS_IMPL = {
    "classify_theme_category": classify_theme_category,
    "retrieve_course_info": retrieve_course_info,
    "calculator": calculator,
}

# Native (schema-based) tool declarations -- lesson 4.5's style. Unused by
# the free-text agent, but shared here so capstone_agent_native.py doesn't
# duplicate it.
TOOLS_SCHEMA = [
    {"type": "function", "function": {
        "name": "classify_theme_category",
        "description": "Classify a course-project idea into one of the 6 "
                        "course theme categories (Classical Machine Learning, "
                        "Computer Vision, NLP and Large Language Models, "
                        "Generative AI, Voice Technologies, Agentic AI)",
        "parameters": {"type": "object",
                        "properties": {"project_description": {"type": "string"}},
                        "required": ["project_description"]},
    }},
    {"type": "function", "function": {
        "name": "retrieve_course_info",
        "description": "Retrieve relevant passages from this course's own "
                        "Module 1-4 lesson materials for a given query",
        "parameters": {"type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"]},
    }},
    {"type": "function", "function": {
        "name": "calculator",
        "description": "Evaluate a Python math expression and return the result",
        "parameters": {"type": "object",
                        "properties": {"expression": {"type": "string"}},
                        "required": ["expression"]},
    }},
]

QUESTION = (
    "My course-project idea: a detector that flags whether factory "
    "workers are wearing safety helmets in video. Which course-project "
    "theme category does this fit best? What course material should I "
    "review before starting? And if I have 6 weeks with 5 hours per "
    "week to work on it, how many total hours will I have?"
)
