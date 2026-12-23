# Session 3.3. Practical: Speech Technologies and a RAG Assistant

*🇺🇦 [Переглянути українською](./README_ua.md)*

## Practical tasks

Work individually or in pairs. Use the code in "Detailed lesson material"
below as your reference — don't just copy it, run each step and check your
own numbers. Tasks 1-4 cover speech recognition (speech-to-text), tasks 5-8
cover speech synthesis (text-to-speech) and close the loop back into tasks
1-4's transcription tool, and tasks 9-12 build a small RAG assistant over
this course's own lesson content.

1. **Baseline: the smallest model.** Transcribe this lesson's demo clip
   (`assets/demo_speech.wav`) with faster-whisper's smallest English model,
   `tiny.en`, and compute its word error rate (WER) against the known
   ground truth in `assets/reference.txt`. *Done when:* you can state the
   exact WER and quote the one word (or phrase) it got wrong — this is the
   mandatory baseline every larger model below has to beat.
2. **Does a bigger model actually help?** Re-run the same clip through
   `base.en`, then `small.en`. *Done when:* you have a 3-row table (model
   size, WER, transcription time) and can state whether the larger models
   fixed task 1's error, and by how much the transcription time changed.
3. **Break the transcript on purpose.** Using any audio editor or a one-line
   script, corrupt the demo clip in one way — add background noise, cut the
   volume in half, or clip out a one-second chunk mid-sentence — and re-run
   `base.en` on the corrupted version. *Done when:* you can state whether
   the transcript degraded gracefully (still roughly right) or catastrophically
   (Whisper's known "hallucination" failure mode — confidently invented
   text that doesn't correspond to anything actually said).
4. **Framing exercise.** For each of these three real use cases, state
   whether speed (real-time, low-latency) or accuracy (offline, careful)
   should be prioritized, and name which of today's three model sizes you'd
   pick for each: (a) live closed captioning during a video call, (b)
   transcribing a 2-hour recorded lecture for a searchable archive, (c) a
   voice command on a battery-powered embedded device. *Done when:* all
   three have a size choice and a one-sentence justification.
5. **Baseline: the lowest quality tier.** Synthesize this lesson's reference
   paragraph (`assets/reference.txt`) with Piper's `en_US-lessac-low` voice,
   and measure its **real-time factor** (synthesis time ÷ audio duration)
   and output sample rate. *Done when:* you can state both numbers — this is
   the mandatory baseline the higher quality tiers below have to justify
   their extra cost against.
6. **Does a higher quality tier actually cost more?** Repeat task 5 with
   `en_US-lessac-medium` and `en_US-lessac-high`. *Done when:* you have a
   3-row table (tier, sample rate, real-time factor, file size) and can
   state which tier was slowest to synthesize — and whether it was the one
   you expected.
7. **Close the loop: TTS into STT.** Feed each of your three tier outputs
   from tasks 5-6 back into `faster-whisper` (`base.en`, from tasks 1-2
   above) and compute the Word Error Rate against the original reference
   text for each tier. *Done when:* you have a WER for all three tiers and
   can state whether a "lower quality" voice, by Piper's own labeling,
   actually produced a harder-to-transcribe recording.
8. **A different voice, a different language (if available).** Pick one
   more Piper voice — a different English voice, or a different language
   entirely if you speak one Piper supports — synthesize the same or a new
   short sentence, and describe, in your own words, what's identical about
   the pipeline versus task 5 and what's different (voice model file,
   sample rate, language-specific text handling).
9. **Build the index.** Run `assets/build_rag_index.py`, which walks this
   repository's own Module 1-3 lesson `README.md` files, chunks each one by
   section, embeds every chunk, and stores the result in a local Chroma
   collection. *Done when:* you can state the total number of chunks
   indexed and name one lesson whose content ended up split across the most
   chunks.
10. **No-RAG baseline.** Before touching retrieval at all, ask your local
    LLM this exact question with no added context: "According to the AI
    Methods and Systems course's neural network forecasting practical, what
    test MSE did the feedforward neural network achieve, and did it beat
    gradient boosting's test MSE?" *Done when:* you have the model's raw
    answer recorded verbatim — this is the mandatory baseline every RAG
    answer below has to beat, and this course's own lesson 2.3 (written
    after any current model's training data was collected) is exactly the
    kind of fact a raw LLM cannot possibly know.
11. **Retrieve, augment, and ask again.** Embed the same question, retrieve
    the top-3 most similar chunks from your index, assemble a prompt that
    includes them as context, and ask the same LLM again. *Done when:* you
    can show the retrieved chunks, the new answer, and a direct comparison
    against task 10's baseline and lesson 2.3's actual numbers (test MSE
    0.300, did not beat gradient boosting's 0.22).
12. **Break the RAG pipeline on purpose.** Ask your RAG pipeline a question
    this corpus genuinely does not answer (e.g., an administrative question
    like a submission deadline, never mentioned in any lesson README).
    *Done when:* you can state what got retrieved anyway (necessarily
    *something* — cosine similarity always returns a top-k, even if none of
    it is relevant), and whether the model's final answer correctly says it
    doesn't know or confidently invents one — and connect whichever
    happened to this lesson's prompt-instruction design.

## Detailed lesson material

> **Setup:** `pip install -r ../requirements.txt` (from this lesson's
> folder) before running any of the code below. Use the same `(.venv)` as
> lesson 1.3 — no new environment; the file includes Modules 1-2's packages
> and points pip at prebuilt `llama-cpp-python` wheels, so no compiler is
> needed. Confirm with `python modules/01-classical-ml/check_env.py 3` from the repository root. No separate system install
> is needed for phonemization (Piper embeds its own `espeak-ng` — see the
> note below) or for anything else used in this lesson.

### One wrong word, gone by moving up one model size

> Feed the same 16-second clip of clear, single-speaker English into three
sizes of the same speech recognition model — `tiny.en`, `base.en`,
`small.en` — and the smallest one gets 39 of 40 words exactly right,
mishearing only "lets" as "let's" (a genuine, native-English-speaker-style
homophone slip, not gibberish). The next size up gets all 40 words exactly
right, and stays right at the size after that too. This lesson runs that
comparison for real, then asks the harder question this course always asks
right after a clean win: does "the model transcribes my own synthesized
test clip perfectly" mean it's ready for a noisy, accented, real recording?

### Framing the task: automatic speech recognition

**Automatic speech recognition (ASR)** takes an audio waveform as input and
produces text as output — a sequence-to-sequence task, structurally similar
to translation (a sequence of one kind of token in, a sequence of another
kind out), except the input here isn't discrete tokens but a continuous
audio signal, first cut into short overlapping frames and turned into a
spectrogram-like numeric representation before ever reaching the model.
Modern ASR systems, including this lesson's, use the same decoder-only
transformer machinery lesson 3.1 introduced: an audio encoder (a transformer
that processes the whole clip's frames, similar in spirit to lesson 2.3's
vision-transformer image encoder) feeds into a text decoder that generates
the transcript one token at a time, exactly like an LLM generating one word
at a time, just conditioned on audio instead of a text prompt.

### The tool: faster-whisper

**faster-whisper** is a reimplementation of OpenAI's Whisper models using
the CTranslate2 inference engine, chosen for this lesson because it runs
efficiently on CPU with no GPU required — relevant on this course's
no-cloud-API, no-guaranteed-GPU setup — while producing the same
transcripts as the original Whisper checkpoints it's built from. It ships
several model sizes trained on the same underlying data, trading parameter
count (and therefore speed and memory) for accuracy:

```python
from faster_whisper import WhisperModel

model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
segments, info = model.transcribe("assets/demo_speech.wav", beam_size=5)

transcript = " ".join(segment.text.strip() for segment in segments)
print(transcript)
```

`compute_type="int8"` quantizes the model's weights to 8-bit integers for
faster CPU inference — a real accuracy/speed trade-off in principle, though
at these model sizes the effect on transcript quality is negligible enough
that this lesson's own numbers below use it throughout. `transcribe()`
returns a generator of `segments` (each with its own start/end timestamp,
useful for subtitles — not needed for this lesson's whole-clip WER, but
worth knowing it's there) rather than one flat string, which is why the
code above joins them.

### Measuring quality: Word Error Rate

Classification's accuracy (lesson 1.2) doesn't directly apply to a
free-form text output — a transcript can be *partially* right. **Word Error
Rate (WER)** measures this the same way lesson 2.3's IoU measured a
detector's box quality against a ground truth: align the predicted
transcript against the reference word by word (via edit distance), and
count substitutions, deletions, and insertions needed to turn one into the
other, divided by the number of reference words:

```
WER = (substitutions + deletions + insertions) / reference_word_count
```

`WER = 0.0` is a perfect transcript; there's no upper bound (a transcript
that inserts many extra words can exceed `1.0`). This lesson uses the
`jiwer` library (linked below) to compute it rather than hand-rolling edit
distance.

### This lesson's demo clip

To keep this lesson fully reproducible without depending on a downloaded or
copyrighted recording, its test clip is synthesized with a TTS tool (Piper
— this lesson's own text-to-speech section below, used here purely as a way
to generate a clip with an exactly known ground truth) from a fixed 40-word
reference paragraph about attention and transformers — deliberately reusing
lesson 3.1's own vocabulary, so a correct transcript is one this course has
already asked you to understand once:

> "Attention lets a transformer look at every word in a sentence at once.
> This is different from an older recurrent network, which reads text one
> word at a time. Modern speech recognition systems also rely on this same
> transformer architecture to convert spoken audio into written text."

[`assets/demo_speech.wav`](assets/demo_speech.wav) is the committed audio;
[`assets/reference.txt`](assets/reference.txt) is its ground truth;
[`assets/generate_demo_audio.py`](assets/generate_demo_audio.py) is the
generator script, in case you want to regenerate it or substitute your own
reference paragraph.

### Results: does the larger model earn its complexity?

Run for real, on this exact clip, on this lesson's CPU-only machine:

| Model | Parameters (approx.) | WER | Transcription time |
|---|---|---|---|
| `tiny.en` (baseline) | 39M | **0.0426** | 14.6s |
| `base.en` | 74M | **0.0000** | 2.8s |
| `small.en` | 244M | **0.0000** | 15.3s |

`tiny.en`'s one error: it transcribed "lets" as **"Attention, let's a
transformer..."** — inserting a comma and an apostrophe, a mistake any
native English *writer* could plausibly make on an ambiguous homophone,
which is worth noting as a specific *kind* of error, not a random one.
Moving up to `base.en` — under twice the parameters — eliminates it
entirely, and `small.en` doesn't improve on that further because there was
nothing left on this clip to fix. (Transcription time doesn't scale
monotonically with model size in this run — `base.en` in particular ran
faster than `tiny.en` here — a reminder that on CPU, with caching, thread
scheduling, and quantization effects all in play, wall-clock time is noisier
than the WER numbers; don't read too much into a single run's timing
without repeating it.) The honest conclusion task 2 asks you to state
yourself: on this clip, `base.en` earned its complexity outright, and
`small.en` did not earn *its* additional complexity over `base.en` — a
direct echo of lesson 2.3's gradient-boosting-vs-FNN framing, now with a
model that *did* clear the bar at a smaller size than the largest one
tried.

```mermaid
flowchart LR
    AUDIO["demo_speech.wav<br/>(16s, synthesized, clean)"] --> ENC["Audio encoder<br/>(transformer, per lesson 3.1)"]
    ENC --> DEC["Text decoder<br/>generates one token at a time"]
    DEC --> TXT["Transcript"]
    TXT --> WER["Compare to reference.txt<br/>via Word Error Rate"]
```

### Is a perfect WER here reason to trust this on real audio?

This lesson's near-zero WER is a real, honestly-measured result, and it is
also, per this course's running theme since lesson 2.3, not the whole
story. The demo clip is synthesized, single-voice, studio-clean audio with
no background noise, no overlapping speakers, and no accent variation —
about as easy as ASR input gets. Real deployments face all of that, and
Whisper-family models have a specific, well-documented failure mode worth
knowing before trusting one in production: on silence, background noise, or
music with no actual speech, they can **hallucinate** — confidently
generate fluent, plausible-sounding text that was never spoken at all,
rather than correctly outputting nothing. Practical task 3 asks you to
reproduce a milder version of exactly this by corrupting the clip yourself.
The lesson to take from both this section and lesson 2.3's "is 100% mAP
overfitting" section is the same one: a clean benchmark number describes
performance *on that benchmark's specific conditions*, and checking whether
those conditions resemble your real deployment is a separate, necessary
step the benchmark number itself cannot tell you.

Transcription turns speech into text. The next section turns text back into
speech — the mirror-image problem, and, per task 7, a way to close a loop
back onto the transcription pipeline just built above.

### Faster than real time, on a CPU, with no GPU in sight

> Synthesizing this lesson's own 40-word, 16-second reference paragraph with
Piper's smallest voice tier takes 8.5 seconds on this lesson's CPU-only
machine — barely half the length of the resulting audio clip. The largest
tier takes 11.9 seconds — still under real time. Both numbers, run for
real below, are why lightweight local TTS is practical at all for a
CPU-only classroom setup with no cloud API keys: modern small TTS models
don't just sound reasonable, they run faster than the speech they produce.

### Framing the task: text-to-speech

**Text-to-speech (TTS)** is the mirror image of this lesson's first task:
text in, an audio waveform out. Structurally it's a different kind of
generation problem than anything else in this module — lesson 3.1's
transformer generates discrete tokens one at a time, but *audio* is
continuous, and a naive one-sample-at-a-time approach (tens of thousands of
samples per second of audio) would be both extremely slow and hard to
train. Modern TTS systems instead typically split the problem into two
stages: an **acoustic model** that converts text (after **phonemization** —
converting written text into the phonetic sounds it represents, since
spelling and pronunciation diverge in every language, English especially)
into an intermediate representation (traditionally a mel-spectrogram; some
newer architectures predict raw audio features more directly), followed by
a **vocoder** that turns that intermediate representation into an actual
audio waveform. Piper's phonemizer is built on **espeak-ng** (linked
below) — worth knowing as the standard, widely-used open-source
phonemization engine behind many TTS projects, even though, per the next
section, you won't need to install it yourself for this lesson.

```mermaid
flowchart LR
    TEXT["Input text"] --> PHON["Phonemize<br/>(text -> phonetic sounds)"]
    PHON --> ACOUSTIC["Acoustic model<br/>(phonemes -> intermediate representation)"]
    ACOUSTIC --> VOCODER["Vocoder<br/>(-> raw audio waveform)"]
    VOCODER --> AUDIO["Output audio"]
```

### The tool: Piper

**Piper** is a small, fast, fully local neural TTS engine, chosen for this
lesson for the same reason as this lesson's `faster-whisper` above: it runs
efficiently on CPU with no GPU required. It ships many voices — different
languages, different speakers, and, for popular voices like this lesson's
`en_US-lessac`, three **quality tiers** (`low`, `medium`, `high`) trading
model size and synthesis time for output quality:

```python
import subprocess

subprocess.run([
    "python", "-m", "piper",
    "-m", "voices/en_US-lessac-medium.onnx",
    "-c", "voices/en_US-lessac-medium.onnx.json",
    "-i", "input.txt",
    "-f", "output.wav",
], check=True)
```

**A portability note, not just a style choice:** the code above passes
text via `-i <file>` rather than piping it into Piper's stdin
(`echo "..." | python -m piper ...`). Prefer this on any platform: stdin
piping behaves differently across shells (bash and zsh on macOS/Linux vs.
PowerShell or `cmd.exe` on Windows handle line endings and text encoding
for piped input differently, and some Python process-launching wrappers —
this course's own development tooling included — don't forward piped
stdin at all), while `-i <file>` behaves identically everywhere. Piper's
Python API (`from piper import PiperVoice`) is the more robust choice
still, if you're calling it from inside a larger Python program rather
than shelling out to its CLI.

**A no-compiler-needed check worth doing once, especially on Windows:**
`piper-tts` ships a prebuilt wheel for Windows, macOS, and Linux, so a
plain `pip install piper-tts` should never require a C/C++ compiler on any
of the three. If your `pip install` from `requirements.txt` instead starts
compiling something from source, stop and check the requirements.txt
comments — that's more likely `llama-cpp-python` (this lesson's own
RAG-assistant section's dependency, installed by the same file) than Piper.

### Results: does a higher quality tier earn its cost?

Run for real, on the exact same reference paragraph, on this lesson's
CPU-only machine:

| Tier | Sample rate | Real-time factor | Output size |
|---|---|---|---|
| `low` (baseline) | 16,000 Hz | 0.527 | 505 KB |
| `medium` | 22,050 Hz | **0.306** | 691 KB |
| `high` | 22,050 Hz | 0.731 | 700 KB |

Every tier synthesizes faster than real time (a real-time factor under
`1.0` means synthesis finishes before the audio would even finish playing),
which is what makes a fully local, CPU-only TTS pipeline usable at all for
this course's remaining practicals. The honest, slightly surprising result
worth sitting with, exactly per this course's "let unflattering numbers
stand" habit: synthesis time does **not** increase monotonically with
quality tier here — `medium` ran faster than the smaller, lower-quality
`low` tier, and only `high` was clearly the slowest. Piper's `low`/`medium`
distinction for this specific voice is mostly about the vocoder and target
sample rate (16kHz vs. 22050Hz), not strictly about "more compute, more
sequentially expensive work" — a reminder that a library's own naming
(`low`/`medium`/`high`) describes intended output quality, not a
guaranteed, monotonic runtime ordering, and checking that assumption in
your own tasks 5-6 numbers is exactly the point of this lesson's
baseline-first structure.

### Closing the loop with the speech-to-text results above

Practical task 7 asks you to feed each tier's output back into
`faster-whisper`, connecting this lesson's two halves directly: a
transcription pipeline's Word Error Rate is itself a rough, automatic proxy
for "how clear is this synthesized speech," standing in for the human
listening test this course can't administer through a README. A tier whose
audio is *harder* for an independent, unrelated model to transcribe
correctly is real (if indirect) evidence of lower intelligibility — a more
rigorous version of "does it sound worse" than expecting a text file to
answer that question for you.

```mermaid
flowchart LR
    TXT["reference.txt<br/>(this lesson's paragraph)"] --> TTS["Piper TTS<br/>(low / medium / high)"]
    TTS --> WAV["Synthesized audio,<br/>one file per tier"]
    WAV --> ASR["faster-whisper base.en<br/>(this lesson, tasks 1-2)"]
    ASR --> WER["Word Error Rate<br/>vs. the original reference.txt"]
```

Speech recognition and speech synthesis both give a fixed model new input
or output modalities without changing what it fundamentally is. The final
section returns to text, and to the module's other running thread —
grounding an LLM's answers in documents it wasn't trained on.

### Asking a model about a fact it cannot possibly know

> This lesson's own content — the exact test MSE lesson 2.3 measured for a
feedforward network on the California housing dataset — did not exist
anywhere on the internet when any current LLM's training data was
collected, because this course was written after that. Ask a raw model
directly and it can only guess, hedge, or occasionally simply invent a
plausible-sounding number. Give the same unmodified model three retrieved
paragraphs from lesson 2.3's own README at the moment it answers, and it
reports the real number, correctly. This lesson builds that exact pipeline,
end to end, over this repository's own lesson content.

### The corpus: this course's own lessons

Lesson 3.2 sketched, on paper, a RAG pipeline over this course's own
material (practical task 6 there). This lesson builds it for real. The
corpus is every English lesson `README.md` in Modules 1-3 of this
repository — real, varied markdown documents with headings, tables, code
blocks, and Mermaid diagrams, not a toy dataset built for the occasion.

### Chunking: splitting lessons at their natural seams

```python
import re

def chunk_markdown(text, source):
    title_match = re.search(r"^# (.+)$", text, flags=re.MULTILINE)
    lesson_title = title_match.group(1) if title_match else source

    sections = re.split(r"^## ", text, flags=re.MULTILINE)
    chunks = []
    for section in sections[1:]:
        lines = section.splitlines()
        section_title = lines[0].strip()
        body = "\n".join(lines[1:])

        # Split each section again on ### subsections, so one long
        # "Detailed lesson material" section becomes several small,
        # topically focused chunks instead of one large, diluted one.
        subsections = re.split(r"^### ", body, flags=re.MULTILINE)
        for i, sub in enumerate(subsections):
            sub_lines = sub.splitlines()
            sub_title = section_title if i == 0 else sub_lines[0].strip()
            sub_body = "\n".join(sub_lines if i == 0 else sub_lines[1:]).strip()
            if len(sub_body) < 30:
                continue
            chunk_text = f"Lesson: {lesson_title}\nSection: {section_title} > {sub_title}\n\n{sub_body}"
            chunks.append({"text": chunk_text[:2000], "source": source,
                            "lesson_title": lesson_title, "section_title": sub_title})
    return chunks
```

**This lesson's own first attempt got this wrong, and the fix is worth
keeping.** Chunking only on `##` headers — one chunk per top-level
section — first put roughly a third of lesson 2.3's entire "Detailed
lesson material" into a *single* chunk, and the embedding of that one
large, topically mixed chunk retrieved *worse* for a specific question
("what was the CNN's Fashion-MNIST accuracy?") than the lesson's shorter
"Practical tasks" and "External links" sections did — the actual answer
was buried inside a long chunk whose overall embedding got pulled toward
its other, unrelated content. Splitting further on `###` subsections fixed
it immediately: the specific subsection titled "Results: did the
convolution earn its complexity?" — which contains the real accuracy
numbers — became its own chunk and jumped to the top result. **Chunk size
is not a free parameter to ignore**: too large, and a chunk's embedding
represents an average of several unrelated ideas; too small, and a chunk
loses the surrounding context that makes it meaningful on its own. There is
no universally correct chunk size — checking retrieval quality against a
real question, the way this lesson just did, is how you find out whether
yours is too coarse.

### Embedding and storing: the same tools as lesson 3.2

```python
from sentence_transformers import SentenceTransformer
import chromadb

model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
embeddings = model.encode([c["text"] for c in chunks], normalize_embeddings=True)

client = chromadb.PersistentClient(path="chroma_db")
collection = client.create_collection("course_lessons")
collection.add(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    embeddings=embeddings.tolist(),
    documents=[c["text"] for c in chunks],
    metadatas=[{"source": c["source"], "section_title": c["section_title"]} for c in chunks],
)
```

Running this over Modules 1-3's lesson READMEs — at the time this lesson
was written, this lesson's own README (the one you're reading) did not
exist yet, so the corpus below is the other 17 lessons only — produces:

| | Count |
|---|---|
| Lesson files indexed | 17 |
| Total chunks | 206 |

Run `assets/build_rag_index.py` yourself today and you'll index 18 files
instead of 17 — this very README is now part of the corpus it describes,
and your own chunk count in practical task 9 will differ slightly from the
number above for exactly that harmless, self-referential reason.

### Retrieval, verified against two real questions

```python
def retrieve(question, k=3):
    q_emb = model.encode([question], normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=q_emb, n_results=k)
    return list(zip(results["documents"][0], results["metadatas"][0], results["distances"][0]))
```

Against *"Did the feedforward neural network in the forecasting practical
beat gradient boosting on test MSE?"*, the (post-fix) index's top hit is
lesson 2.3's own "Did the neural network earn its complexity?" subsection —
the exact paragraph containing the real answer — at a cosine distance of
`0.66`, well ahead of unrelated sections of the same lesson. This is the
same mechanism lesson 3.2 demonstrated by hand, now running over this
course's real content instead of five prepared sentences.

### Generation: the LLM never changes, only its input does

```python
from llama_cpp import Llama

llm = Llama.from_pretrained(
    repo_id="bartowski/microsoft_Phi-4-mini-instruct-GGUF",
    filename="*Q4_K_M.gguf",
    n_ctx=4096,
)

def ask_with_rag(question, k=3):
    hits = retrieve(question, k)
    context = "\n\n---\n\n".join(doc for doc, meta, dist in hits)
    prompt = (
        "Answer the question using ONLY the context below. If the context "
        "does not contain the answer, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    out = llm.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=150, temperature=0.0,
    )
    return out["choices"][0]["message"]["content"]
```

`Llama.from_pretrained` downloads a **quantized GGUF** build of
Phi-4-mini-instruct directly from Hugging Face — the same model named in
lesson 3.1's landscape table, run here via `llama-cpp-python` (built on
`llama.cpp`) rather than raw `transformers`, specifically because
`llama.cpp`'s 4-bit quantization (`Q4_K_M`) makes CPU inference practical:
this course's own environment testing found that loading the same model at
full 32-bit precision through plain `transformers` on this CPU-only machine
was too slow to be usable in a live practical, while the quantized
`llama.cpp` path runs it in a genuinely reasonable time — the same kind of
"verify a tool actually runs acceptably before committing a lesson to it"
check this course's environment notes have applied since Module 2. The
explicit "answer using ONLY the context... if it does not contain the
answer, say you don't know" instruction is doing real work here too, and
task 12 asks you to check exactly how much.

```mermaid
flowchart TD
    Q["Question"] --> BASE["No-RAG baseline:<br/>ask the LLM directly"]
    Q --> QEMB["Embed the question"]
    QEMB --> RETRIEVE["Retrieve top-3 chunks<br/>from this course's own lessons"]
    RETRIEVE --> PROMPT["Assemble prompt:<br/>context + question +<br/>'say you don't know if unsure'"]
    PROMPT --> RAG["RAG-augmented answer"]
    BASE --> COMPARE["Compare both answers<br/>against the real, verified<br/>lesson 2.3 numbers"]
    RAG --> COMPARE
```

### Results: baseline vs. RAG, against ground truth

The real ground truth, from lesson 2.3 itself: **test MSE 0.300** at epoch
150 (best checkpoint 0.270 at epoch 137), against gradient boosting's
**0.22** — the network did **not** beat gradient boosting. Run for real,
against the exact question at the top of this section:

| | Answer |
|---|---|
| **No-RAG baseline** (40.1s) | *"I don't have access to specific course materials or results from the AI Methods and Systems course's neural network forecasting practical. However, I can provide some general information on the topic... [explains what feedforward networks and gradient boosting are, in general] ... In practice, the performance of feedforward neural networks and GBMs can vary depending on"* (cut off at the 150-token limit) |
| **RAG-augmented** (40.6s) | *"The feedforward neural network achieved a test MSE of 0.30, and it did not beat gradient boosting's test MSE, which was 0.22."* |

The RAG-augmented answer matches the real ground truth exactly. The
baseline's behavior is worth reading carefully rather than dismissing as
"it just doesn't know": this particular model didn't hallucinate a fake
number (a real risk lesson 3.1 named, and not guaranteed to go this well
every time) — it correctly recognized it had no access to this course's
specific content and said so. But "honestly admits it doesn't know" is
still not a usable answer to the question that was actually asked, and
that gap — a well-behaved model that is nonetheless *useless* for a
question about private or recent content — is exactly what retrieval
closes, not by making the model smarter, but by giving it the one
paragraph it actually needed.

### Stress test: a question this corpus cannot answer

Practical task 12's question — a course-project submission deadline, never
mentioned in any lesson README — was run through the same RAG pipeline:

```
Retrieved chunks:
  dist=1.1547  modules/01-classical-ml/1.1-lecture-ml-intro-fundamentals/README.md :: The applied AI landscape, field by field
  dist=1.2175  modules/01-classical-ml/1.1-lecture-ml-intro-fundamentals/README.md :: Course roadmap
  dist=1.4263  modules/01-classical-ml/1.3-practical-regression-classification-clustering/README.md :: External links

Answer: "The context provided does not contain information regarding the
deadline for submitting the course project report."
```

Two things worth noticing together. First, the retrieval distances
themselves are a useful, checkable signal: `1.15-1.43` here versus
`0.74-0.75` for the known question above — cosine distance *did* correctly
register that none of these chunks are actually relevant, even though it
still had to return its top-3 regardless (a plain top-k query has no
built-in "nothing matched well enough" option; that threshold, if you want
one, is something you'd add yourself by checking the distance against a
cutoff). Second, the model still followed this lesson's prompt instruction
("if the context does not contain the answer, say you don't know") and
declined rather than inventing a submission date from the loosely related
chunks it was handed. That instruction is doing real, visible work — task
12 asks you to check whether it holds up as reliably on a question of your
own choosing, since a prompt instruction, per lesson 3.2, is a strong
suggestion to the model, not a guarantee.

## Diagrams and schemes

Four diagrams are embedded above, in the order they support the text:

1. The speech-to-text pipeline — audio in, transformer encoder/decoder,
   transcript out, compared against the ground truth via Word Error Rate.
2. The text-to-speech pipeline — text, phonemization, an acoustic model, a
   vocoder, audio out.
3. The TTS-into-STT loop from practical task 7 — synthesizing each quality
   tier, then transcribing it back with this lesson's own speech-to-text
   tool to get an automatic, comparable intelligibility proxy.
4. The full RAG-assistant pipeline — a no-RAG baseline running in parallel
   with the retrieve-augment-generate path, both compared against this
   lesson's real, independently verified ground truth.

## External links

- [faster-whisper — official GitHub repository](https://github.com/SYSTRAN/faster-whisper) —
  the library used throughout this lesson's speech-recognition section,
  including its full list of available model sizes and the `compute_type`
  quantization options.
- [OpenAI Whisper — official GitHub repository](https://github.com/openai/whisper) —
  the original model faster-whisper reimplements for faster CPU/GPU
  inference; its paper (linked from the repo) documents the hallucination
  failure mode discussed above.
- [WhisperX — official GitHub repository](https://github.com/m-bain/whisperX) —
  the other tool named in this lesson's official scope: adds word-level
  timestamp alignment and speaker diarization on top of Whisper-family
  transcription, useful when you need more than a flat transcript.
- [`jiwer` — official documentation](https://jitsi.github.io/jiwer/) —
  the library used to compute Word Error Rate in this lesson's results.
- [Piper — official GitHub repository](https://github.com/OHF-voice/piper1-gpl) —
  the engine used throughout this lesson's speech-synthesis section,
  including its full list of available voices and quality tiers across many
  languages.
- [Piper voice samples](https://rhasspy.github.io/piper-samples/) —
  a hosted page of audio samples across Piper's available voices and
  quality tiers, useful for the independent study below without needing to
  synthesize every candidate voice yourself first.
- [espeak-ng — official GitHub repository](https://github.com/espeak-ng/espeak-ng) —
  the phonemization engine behind Piper's text-to-phoneme step; Piper
  embeds it internally (its own description: "embeds espeak-ng for
  phonemization"), so `pip install piper-tts` is all you need — no separate
  install of this repository is required for this lesson.
- [Kokoro-82M — official model card (Hugging Face)](https://huggingface.co/hexgrad/Kokoro-82M) —
  a comparably lightweight, actively popular open-weight alternative to
  Piper; verifying whether it installs on your own machine is this lesson's
  independent study.
- [Sentence Transformers — official documentation](https://www.sbert.net/) —
  the embedding library used in this lesson's RAG-assistant section,
  identical to lesson 3.2.
- [Chroma — official documentation](https://docs.trychroma.com/) —
  the vector store used in this lesson's RAG-assistant section, identical
  to lesson 3.2's reference.
- [llama-cpp-python — official documentation](https://llama-cpp-python.readthedocs.io/) —
  the library used to load and run the quantized GGUF model in this
  lesson's generation step, including `Llama.from_pretrained`'s options.
- [bartowski/microsoft_Phi-4-mini-instruct-GGUF (Hugging Face)](https://huggingface.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF) —
  the specific quantized model used throughout this lesson's RAG-assistant
  section.

## Independent study

Audio file types. Comparing modern TTS engines by naturalness. Evaluating
RAG-assistant answer quality vs. answering without RAG.

Concretely, this lesson's independent study has three parts, one per
section of today's material:

**Part 1 — audio file types.** Using this lesson's demo clip (a 16-bit PCM
WAV, mono, sampled at whatever rate Piper produced it at — check with
`python -c "import wave; w=wave.open('assets/demo_speech.wav'); print(w.getframerate(), w.getnchannels(), w.getsampwidth())"`),
convert it to MP3 and to Opus with `ffmpeg` (install it first if you don't
already have it: `winget install -e --id Gyan.FFmpeg` on Windows,
`brew install ffmpeg` on macOS, `sudo apt-get install ffmpeg` on
Debian/Ubuntu Linux — verify with `ffmpeg -version` afterward, and restart
your terminal first if the command isn't found), and re-run task 1's
`tiny.en` transcription on both converted versions. Write a short (about
half a page) comparison covering:

1. File size for the original WAV vs. the MP3 vs. the Opus version of the
   *same* 16-second clip — both are **lossy** compressed formats, discarding
   audio detail to save space, unlike WAV's uncompressed PCM.
2. Did compression change the WER at all? (For clean speech at a reasonable
   bitrate, expect little to no change — lossy audio codecs are specifically
   designed to discard the frequency detail human hearing, and by extension
   most speech content, doesn't rely on much.)
3. Whisper-family models internally resample all audio to 16kHz mono before
   processing, regardless of the input file's original sample rate or
   channel count. Given that, explain why feeding a high-resolution
   48kHz stereo recording into faster-whisper doesn't necessarily produce a
   better transcript than feeding it a 16kHz mono one.

**Part 2 — comparing modern TTS engines for the naturalness of their
output.** **Kokoro-82M** is a strong, actively recommended alternative
lightweight TTS model as of this writing — this lesson deliberately does
not standardize on it, because it failed to install in this course's own
verified environment: at the time of writing, `pip install kokoro` requires
Python `<3.13`, and this machine's environment runs Python 3.13. Try
installing it in your own environment (a fresh virtual environment pinned
to Python 3.11 or 3.12 works, per Kokoro's own requirements) — if it
installs successfully for you, synthesize this lesson's reference paragraph
with it and compare, by ear, against your Piper `high` tier output from
task 6. If it does not install, that failure is itself worth recording: it
demonstrates exactly why this course's environment notes insist on
verifying a tool actually installs and runs *before* committing a lesson's
core content to it, rather than assuming a well-recommended tool will just
work. Either way, write a short (about half a page) reflection: which
sounded more natural (or, if you couldn't install Kokoro, what specific
error blocked it and what Python version your environment used), and name
one concrete use case where Piper's lower resource cost would matter more
than Kokoro's likely-higher voice quality.

**Part 3 — evaluating RAG-assistant answer quality against a no-RAG
baseline.** Write **five** more questions about this course's content,
covering at least three different lessons across at least two modules —
prefer questions with a specific, checkable numeric or factual answer
(a metric, a table value, a named technique), the same style as this
lesson's own worked question. For each: record the no-RAG baseline answer,
the RAG-augmented answer, and the real answer (found by reading the
relevant lesson yourself). Score each answer as correct, partially correct,
or wrong/hallucinated, and compute an accuracy percentage for the baseline
and for RAG separately across all five. Write a short (about one page)
reflection: did RAG improve accuracy on every question, or were there
cases where retrieval pulled the wrong chunk and RAG's answer was *worse*
than the baseline's honest "I don't know"? Connect any such case to this
lesson's own chunking-fix story above.

## Review questions

1. Why does automatic speech recognition use Word Error Rate instead of
   classification accuracy to measure quality, and what three types of
   error does WER combine into one number?
2. What does "hallucination" mean specifically for a speech recognition
   model, and under what input condition is it most likely to occur?
3. Name the two stages a typical modern TTS pipeline splits text-to-audio
   generation into, and explain in one sentence what each stage is
   responsible for.
4. What does a real-time factor below `1.0` mean in practice, and why does
   it matter specifically for the no-GPU, no-cloud-API setup this course's
   Module 3 and Module 4 practicals use?
5. Explain how practical task 7's TTS-into-STT loop gives you evidence about
   synthesized speech quality without requiring a human listener, and name
   one limitation of using Word Error Rate this way instead of an actual
   listening test.
6. Using this lesson's own two-attempt chunking story, explain why a chunk
   that mixes several unrelated ideas can retrieve worse than a shorter,
   more focused chunk, even though the mixed chunk technically contains
   the right answer somewhere inside it.
7. Why is asking this lesson's exact RAG question to a raw LLM, with no
   retrieval, a fair and even guaranteed way to demonstrate a knowledge gap
   rather than a lucky cherry-picked example?
8. Why does this lesson use a quantized GGUF model via `llama-cpp-python`
   instead of the full-precision model directly through `transformers`,
   and what course-established principle from Module 2 does that decision
   follow?
9. This lesson's RAG corpus is entirely this course's own lesson content.
   Name one advantage and one real limitation of using such a narrow,
   purpose-built corpus compared to a RAG system built over a much larger,
   general-purpose document collection.
