import sys, os, time, json, shutil, subprocess, wave, re, difflib
from pathlib import Path
from collections import Counter

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SOL = Path(__file__).resolve().parent
ASSETS = SOL / "assets"
ASSETS.mkdir(exist_ok=True)

# Перенести асети в assets/, якщо лежать у корені
for name in ["demo_speech.wav", "reference.txt", "generate_demo_audio.py", "build_rag_index.py"]:
    p = SOL / name
    if p.exists() and not (ASSETS / name).exists():
        shutil.move(str(p), str(ASSETS / name))

COURSE_ROOT = Path(r"C:\Users\Костя\artificial-systems-course")
COURSE_33 = COURSE_ROOT / "modules/03-generative-ai-llm/3.3-practical-speech-tts-rag-assistant"
COURSE_ASSETS = COURSE_33 / "assets"

REF = (ASSETS / "reference.txt").read_text(encoding="utf-8").strip()
DEMO = ASSETS / "demo_speech.wav"

def log(msg):
    print(msg)
    with open(SOL / "raw_results_3_3.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")

def section(title):
    log("\n" + "=" * 70)
    log(title)
    log("=" * 70)

def wer_info(ref, hyp):
    import jiwer
    w = jiwer.wer(ref, hyp)
    a, b = ref.split(), hyp.split()
    sm = difflib.SequenceMatcher(None, a, b)
    diffs = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            diffs.append((tag, " ".join(a[i1:i2]), " ".join(b[j1:j2])))
    return float(w), diffs

# ---------- SPEECH ----------
def run_speech():
    section("TASK 1-2: faster-whisper tiny/base/small")
    from faster_whisper import WhisperModel

    def asr(model_name, wav_path):
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        t0 = time.perf_counter()
        segments, info = model.transcribe(str(wav_path), beam_size=5)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text, time.perf_counter() - t0

    results = {"asr": [], "task3": None, "tts": [], "task7": [], "task8": None,
               "selfstudy1": None, "selfstudy2": None}

    for model_name in ["tiny.en", "base.en", "small.en"]:
        text, dt = asr(model_name, DEMO)
        w, diffs = wer_info(REF, text)
        log(f"\n--- {model_name} ---")
        log(f"time: {dt:.2f}s | WER: {w:.4f}")
        log(f"transcript: {text}")
        log(f"diffs: {diffs}")
        results["asr"].append({"model": model_name, "time_s": dt, "wer": w,
                               "transcript": text, "diffs": diffs})

    section("TASK 3: corrupted audio + base.en")
    with wave.open(str(DEMO), "rb") as w:
        nch, sw, fr, nf = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(nf)
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    data = data * 0.5
    rng = np.random.default_rng(42)
    data = data + rng.normal(0, 0.05, size=data.shape).astype(np.float32)
    data = np.clip(data, -1, 1)
    out_raw = (data * 32767).astype(np.int16).tobytes()
    corrupted = ASSETS / "demo_speech_corrupted.wav"
    with wave.open(str(corrupted), "wb") as w:
        w.setnchannels(nch); w.setsampwidth(sw); w.setframerate(fr); w.writeframes(out_raw)

    text_c, dt_c = asr("base.en", corrupted)
    w_c, diffs_c = wer_info(REF, text_c)
    log(f"corrupted WER: {w_c:.4f}, time {dt_c:.2f}s")
    log(f"transcript: {text_c}")
    log(f"diffs: {diffs_c}")
    results["task3"] = {"wer": w_c, "transcript": text_c, "diffs": diffs_c}

    section("TASK 4: model choice")
    task4 = {
        "a_live_subtitles": "speed -> tiny.en or base.en",
        "b_archive_lecture": "accuracy -> small.en",
        "c_on_device_voice": "speed/energy -> tiny.en"
    }
    log(json.dumps(task4, ensure_ascii=False, indent=2))
    results["task4"] = task4

    section("TASK 5-6: Piper low/medium/high")
    from huggingface_hub import hf_hub_download

    def get_piper_voice(voice_id):
        lang, name, quality = voice_id.split("-")
        lang_short = lang.split("_")[0]
        base = f"{lang_short}/{lang}/{name}/{quality}/{voice_id}"
        onnx = hf_hub_download("rhasspy/piper-voices", f"{base}.onnx")
        cfg = hf_hub_download("rhasspy/piper-voices", f"{base}.onnx.json")
        return onnx, cfg

    def piper_tts(voice_id, text, out_wav):
        onnx, cfg = get_piper_voice(voice_id)
        inp = ASSETS / f"input_{voice_id}.txt"
        inp.write_text(text, encoding="utf-8")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-m", "piper", "-m", onnx, "-c", cfg,
             "-i", str(inp), "-f", str(out_wav)],
            capture_output=True, text=True
        )
        if proc.returncode != 0:
            raise RuntimeError(f"piper failed: {proc.stderr}")
        dt = time.perf_counter() - t0
        with wave.open(str(out_wav), "rb") as w:
            sr = w.getframerate()
            dur = w.getnframes() / sr
        size = out_wav.stat().st_size
        return {"voice": voice_id, "sr": sr, "duration_s": dur,
                "synth_time_s": dt, "rtf": dt / dur, "size_kb": size / 1024,
                "wav": str(out_wav)}

    for voice in ["en_US-lessac-low", "en_US-lessac-medium", "en_US-lessac-high"]:
        out_wav = ASSETS / f"tts_{voice}.wav"
        r = piper_tts(voice, REF, out_wav)
        log(json.dumps(r, ensure_ascii=False))
        results["tts"].append(r)

    section("TASK 7: TTS -> STT (base.en)")
    for r in results["tts"]:
        text_t, dt_t = asr("base.en", Path(r["wav"]))
        w_t, diffs_t = wer_info(REF, text_t)
        log(f"{r['voice']}: WER={w_t:.4f}, transcript={text_t}")
        results["task7"].append({"voice": r["voice"], "wer": w_t,
                                 "transcript": text_t, "diffs": diffs_t})

    section("TASK 8: another Piper voice")
    another = None
    for cand in ["en_US-amy-medium", "en_US-ryan-high", "en_GB-alan-medium"]:
        try:
            out_wav = ASSETS / f"tts_{cand}.wav"
            r = piper_tts(cand, REF, out_wav)
            another = r
            log(f"another voice: {json.dumps(r, ensure_ascii=False)}")
            break
        except Exception as e:
            log(f"voice {cand} failed: {e}")
    results["task8"] = another

    section("SELF-STUDY 1: WAV/MP3/Opus + tiny.en")
    ffmpeg = shutil.which("ffmpeg")
    log(f"ffmpeg: {ffmpeg}")
    if ffmpeg:
        mp3 = ASSETS / "demo_speech.mp3"
        opus = ASSETS / "demo_speech.opus"
        subprocess.run([ffmpeg, "-y", "-i", str(DEMO), str(mp3)], check=True, capture_output=True)
        subprocess.run([ffmpeg, "-y", "-i", str(DEMO), "-c:a", "libopus", str(opus)], check=True, capture_output=True)
        sizes = {"wav": DEMO.stat().st_size, "mp3": mp3.stat().st_size, "opus": opus.stat().st_size}
        log(f"sizes: {sizes}")
        st = {}
        for label, path in [("wav", DEMO), ("mp3", mp3), ("opus", opus)]:
            text_x, dt_x = asr("tiny.en", path)
            w_x, _ = wer_info(REF, text_x)
            st[label] = {"wer": w_x, "time_s": dt_x, "transcript": text_x}
            log(f"{label}: WER={w_x:.4f} time={dt_x:.2f}s")
        results["selfstudy1"] = {"ffmpeg": True, "sizes": sizes, "results": st}
    else:
        results["selfstudy1"] = {"ffmpeg": False,
                                 "note": "ffmpeg not found; run winget install -e --id Gyan.FFmpeg then rerun"}
        log("ffmpeg not found; skipped conversions")

    section("SELF-STUDY 2: Kokoro install dry-run")
    try:
        proc = subprocess.run([sys.executable, "-m", "pip", "install", "kokoro", "--dry-run"],
                              capture_output=True, text=True, timeout=180)
        out = (proc.stdout + "\n" + proc.stderr)[-3000:]
    except Exception as e:
        out = f"error: {e}"
    log(out)
    results["selfstudy2"] = {"python": sys.version, "kokoro_dry_run": out}

    with open(SOL / "speech_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log("\nSaved speech_results.json")

# ---------- RAG ----------
def run_rag():
    section("TASK 9: build RAG index")
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    build_script = COURSE_ASSETS / "build_rag_index.py"
    proc = subprocess.run([sys.executable, str(build_script)],
                          capture_output=True, text=True, env=env)
    log(proc.stdout)
    log(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError("build_rag_index failed")

    src_db = COURSE_ASSETS / "chroma_db"
    dst_db = ASSETS / "chroma_db"
    if dst_db.exists():
        shutil.rmtree(dst_db)
    shutil.copytree(src_db, dst_db)

    import chromadb
    client = chromadb.PersistentClient(path=str(dst_db))
    col = client.get_collection("course_lessons")
    data = col.get(include=["metadatas"])
    metas = data["metadatas"]
    total = len(metas)
    counts = Counter(m["source"] for m in metas)
    top = counts.most_common(5)
    log(f"Total chunks: {total}")
    log(f"Top sources: {top}")
    results = {"task9": {"total_chunks": total, "top_sources": top}, "task10": None,
               "task11": None, "task12": None, "selfstudy3": []}

    from sentence_transformers import SentenceTransformer
    emb_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")

    def retrieve(question, k=3):
        q_emb = emb_model.encode([question], normalize_embeddings=True).tolist()
        res = col.query(query_embeddings=q_emb, n_results=k)
        return list(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]))

    from llama_cpp import Llama
    log("Loading Phi-4-mini GGUF...")
    llm = Llama.from_pretrained(
        repo_id="bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        filename="*Q4_K_M.gguf",
        n_ctx=4096,
        verbose=False,
    )

    def ask_plain(prompt, max_tokens=150):
        out = llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens, temperature=0.0,
        )
        return out["choices"][0]["message"]["content"].strip()

    def ask_rag(question, k=3, max_tokens=150):
        hits = retrieve(question, k)
        context = "\n\n---\n\n".join(doc for doc, meta, dist in hits)
        prompt = (
            "Answer the question using ONLY the context below. If the context "
            "does not contain the answer, say you don't know.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}"
        )
        ans = ask_plain(prompt, max_tokens=max_tokens)
        return hits, ans

    section("TASK 10: baseline without RAG")
    q10 = ("According to the practical lesson on neural network forecasting in the "
           "course 'Methods and Systems of Artificial Intelligence', what test MSE did "
           "the feedforward network get, and did it beat the gradient boosting test MSE?")
    ans10 = ask_plain(q10, max_tokens=150)
    log(f"Q: {q10}\nA: {ans10}")
    results["task10"] = {"question": q10, "answer": ans10}

    section("TASK 11: RAG answer")
    hits11, ans11 = ask_rag(q10, k=3, max_tokens=150)
    for doc, meta, dist in hits11:
        log(f"dist={dist:.4f} source={meta.get('source')} section={meta.get('section_title')}")
    log(f"RAG answer: {ans11}")
    results["task11"] = {
        "question": q10,
        "hits": [{"dist": float(d), "source": m.get("source"),
                  "section": m.get("section_title")} for doc, m, d in hits11],
        "answer": ans11,
    }

    section("TASK 12: out-of-corpus question")
    q12 = "What is the deadline for submitting the course project report?"
    hits12, ans12 = ask_rag(q12, k=3, max_tokens=150)
    for doc, meta, dist in hits12:
        log(f"dist={dist:.4f} source={meta.get('source')} section={meta.get('section_title')}")
    log(f"Q: {q12}\nA: {ans12}")
    results["task12"] = {
        "question": q12,
        "hits": [{"dist": float(d), "source": m.get("source"),
                  "section": m.get("section_title")} for doc, m, d in hits12],
        "answer": ans12,
    }

    section("SELF-STUDY 3: 5 questions baseline vs RAG")
    questions = [
        ("1.3", "In lesson 1.3 on regression, what test MSE did linear regression achieve on the California housing dataset?", "0.56"),
        ("2.2", "In lesson 2.2, for learning rate 0.5, what was the MSE after 2 iterations?", "589.781"),
        ("2.3", "In lesson 2.3, how many parameters does the CNN have and what is its test accuracy on Fashion-MNIST?", "105,866 parameters; 88.48%"),
        ("3.2", "In lesson 3.2, what cosine similarity score did the top-ranked sentence get for the query about transformer attention?", "0.3369"),
        ("3.3", "In lesson 3.3, what sample rate does Piper en_US-lessac-medium output?", "22050 Hz"),
    ]
    for lesson, q, real in questions:
        base = ask_plain(q, max_tokens=100)
        hits, rag = ask_rag(q, k=3, max_tokens=100)
        log(f"\n--- {lesson} ---\nQ: {q}\nREAL: {real}\nBASE: {base}\nRAG: {rag}")
        results["selfstudy3"].append({
            "lesson": lesson, "question": q, "real": real,
            "baseline": base, "rag": rag,
            "hits": [{"dist": float(d), "source": m.get("source"),
                      "section": m.get("section_title")} for doc, m, d in hits]
        })

    with open(SOL / "rag_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log("\nSaved rag_results.json")

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("speech", "all"):
        run_speech()
    if mode in ("rag", "all"):
        run_rag()