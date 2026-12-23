"""Build a Chroma vector index over this repository's Module 1-4 lesson
READMEs, for the capstone agent's retrieve_course_info tool. Identical
chunking strategy to lesson 3.6, extended to include this module.

Run once, from this lesson's folder:
    python assets/build_capstone_index.py
"""

import glob
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parents[4]
LESSON_GLOBS = [
    "modules/01-classical-ml/*/README.md",
    "modules/02-neural-networks-cv/*/README.md",
    "modules/03-generative-ai-llm/*/README.md",
    "modules/04-agentic-ai/*/README.md",
]
DB_PATH = Path(__file__).parent / "chroma_db"


def chunk_markdown(text, source):
    title_match = re.search(r"^# (.+)$", text, flags=re.MULTILINE)
    lesson_title = title_match.group(1) if title_match else source

    sections = re.split(r"^## ", text, flags=re.MULTILINE)
    chunks = []
    for section in sections[1:]:
        lines = section.splitlines()
        section_title = lines[0].strip()
        body = "\n".join(lines[1:])

        subsections = re.split(r"^### ", body, flags=re.MULTILINE)
        for i, sub in enumerate(subsections):
            sub_lines = sub.splitlines()
            sub_title = section_title if i == 0 else sub_lines[0].strip()
            sub_body = "\n".join(sub_lines if i == 0 else sub_lines[1:]).strip()
            if len(sub_body) < 30:
                continue
            chunk_text = f"Lesson: {lesson_title}\nSection: {section_title} > {sub_title}\n\n{sub_body}"
            chunks.append({
                "text": chunk_text[:2000],
                "source": source,
                "lesson_title": lesson_title,
                "section_title": sub_title,
            })
    return chunks


def main():
    all_chunks = []
    n_files = 0
    for pattern in LESSON_GLOBS:
        for path in sorted(glob.glob(str(REPO_ROOT / pattern))):
            n_files += 1
            rel = Path(path).relative_to(REPO_ROOT)
            text = Path(path).read_text(encoding="utf-8")
            all_chunks.extend(chunk_markdown(text, str(rel)))

    print(f"Lesson files indexed: {n_files}")
    print(f"Total chunks: {len(all_chunks)}")

    model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    embeddings = model.encode(
        [c["text"] for c in all_chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    client = chromadb.PersistentClient(path=str(DB_PATH))
    try:
        client.delete_collection("course_modules_1_4")
    except Exception:
        pass
    collection = client.create_collection("course_modules_1_4")

    collection.add(
        ids=[f"chunk_{i}" for i in range(len(all_chunks))],
        embeddings=embeddings.tolist(),
        documents=[c["text"] for c in all_chunks],
        metadatas=[
            {"source": c["source"], "lesson_title": c["lesson_title"], "section_title": c["section_title"]}
            for c in all_chunks
        ],
    )
    print(f"Index built at {DB_PATH}/")


if __name__ == "__main__":
    main()
