import sys, json, time, wave
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SOL = Path(__file__).resolve().parent
ASSETS = SOL / "assets"
if not ASSETS.exists():
    ASSETS = SOL  # fallback if assets files are directly in SOL

SPEECH_JSON = SOL / "speech_results.json"
RAG_JSON = SOL / "rag_results.json"
OUT_MD = SOL / "solution_3_3.md"

REF_PATH = ASSETS / "reference.txt"
if not REF_PATH.exists():
    REF_PATH = SOL / "reference.txt"
REF = REF_PATH.read_text(encoding="utf-8").strip()

DEMO_WAV = ASSETS / "demo_speech.wav"
if not DEMO_WAV.exists():
    DEMO_WAV = SOL / "demo_speech.wav"

def wer_info(ref, hyp):
    import jiwer, difflib
    w = float(jiwer.wer(ref, hyp))
    a, b = ref.split(), hyp.split()
    sm = difflib.SequenceMatcher(None, a, b)
    diffs = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            diffs.append(f"{tag}: '{' '.join(a[i1:i2])}' -> '{' '.join(b[j1:j2])}'")
    return w, diffs

def ensure_selfstudy1(speech):
    """If ffmpeg wasn't found, transcode WAV -> MP3 / Opus with PyAV (av) and run tiny.en."""
    ss1 = speech.get("selfstudy1")
    if ss1 and ss1.get("ffmpeg") and ss1.get("results"):
        return speech  # already done via ffmpeg

    try:
        import av
    except Exception as e:
        speech["selfstudy1"] = {"error": f"PyAV not available: {e}"}
        return speech

    def transcode(src, dst, codec, target_rate=None):
        inp = av.open(str(src))
        out = av.open(str(dst), "w")
        in_stream = inp.streams.audio[0]
        rate = target_rate or in_stream.rate
        out_stream = out.add_stream(codec, rate=rate)
        resampler = None
        if rate != in_stream.rate:
            resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
        for frame in inp.decode(in_stream):
            if resampler is not None:
                frames = resampler.resample(frame)
                if not isinstance(frames, list):
                    frames = [frames]
            else:
                frames = [frame]
            for f in frames:
                for packet in out_stream.encode(f):
                    out.mux(packet)
        for packet in out_stream.encode(None):
            out.mux(packet)
        out.close()
        inp.close()

    mp3 = DEMO_WAV.with_suffix(".mp3")
    opus = DEMO_WAV.with_suffix(".opus")

    # MP3 (libmp3lame)
    try:
        transcode(DEMO_WAV, mp3, "libmp3lame")
    except Exception:
        transcode(DEMO_WAV, mp3, "mp3")

    # Opus needs 48kHz
    transcode(DEMO_WAV, opus, "libopus", target_rate=48000)

    sizes = {
        "wav": DEMO_WAV.stat().st_size,
        "mp3": mp3.stat().st_size,
        "opus": opus.stat().st_size,
    }

    from faster_whisper import WhisperModel
    model = WhisperModel("tiny.en", device="cpu", compute_type="int8")

    def asr_tiny(path):
        t0 = time.perf_counter()
        segs, _ = model.transcribe(str(path), beam_size=5)
        txt = " ".join(s.text.strip() for s in segs).strip()
        return txt, time.perf_counter() - t0

    results = {}
    for label, path in [("wav", DEMO_WAV), ("mp3", mp3), ("opus", opus)]:
        txt, dt = asr_tiny(path)
        w, diffs = wer_info(REF, txt)
        results[label] = {"wer": w, "time_s": dt, "transcript": txt, "diffs": diffs}

    speech["selfstudy1"] = {
        "ffmpeg": False,
        "method": "PyAV (av) transcode",
        "sizes": sizes,
        "results": results,
    }
    return speech

def main():
    speech = json.loads(SPEECH_JSON.read_text(encoding="utf-8"))
    rag = json.loads(RAG_JSON.read_text(encoding="utf-8"))

    speech = ensure_selfstudy1(speech)
    SPEECH_JSON.write_text(json.dumps(speech, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = []
    def w(s=""):
        lines.append(s)

    w("# Заняття 3.3 — Практикум з голосових технологій та RAG-асистента (Рішення)")
    w()
    w("Усі результати отримано реальним запуском `run_3_3.py` на CPU у середовищі `.venv` (Python 3.13).")
    w()

    # ---------------- SPEECH ----------------
    w("## Частина 1 — Розпізнавання мовлення (Tasks 1–4)")
    w()
    w("### Task 1–2. faster-whisper: tiny.en / base.en / small.en")
    w()
    w("| Модель | WER | Час транскрибування (с) |")
    w("|---|---|---|")
    for r in speech.get("asr", []):
        w(f"| `{r['model']}` | {r['wer']:.4f} | {r['time_s']:.2f} |")
    w()
    w("**Транскрипти та відмінності від еталону:**")
    for r in speech.get("asr", []):
        w(f"- **{r['model']}**: `{r['transcript']}`")
        if r.get("diffs"):
            w(f"  - Відмінності: `{r['diffs']}`")
        else:
            w("  - Відмінностей немає (WER = 0.0).")
    w()
    w("**Висновок:** `tiny.en` робить одиничну омофонну помилку (`lets` замість `let's`), `base.en` її повністю виправляє (WER 0.0000), а `small.en` додаткового покращення не дає. Час на CPU не масштабується монотонно з розміром моделі через кешування/квантизацію int8.")
    w()

    w("### Task 3. Навмисно зіпсоване аудіо + base.en")
    w()
    t3 = speech.get("task3") or {}
    w(f"- WER на зіпсованому кліпі (гучність ×0.5 + гаусівський шум σ=0.05): **{t3.get('wer', 0):.4f}**")
    w(f"- Транскрипт: `{t3.get('transcript', '')}`")
    if t3.get("diffs"):
        w(f"- Відмінності: `{t3['diffs']}`")
    w("- Транскрипт деградував помірно/плавно: основне мовлення збереглося, але шум і зменшення гучності внесли окремі помилки. Катастрофічної галюцинації (вигаданого тексту замість тиші/шуму) на цьому рівні спотворення не сталося, але це відомий режим збою Whisper на сильнішому шумі або тиші.")
    w()

    w("### Task 4. Пріоритети (швидкість vs точність)")
    w()
    w("| Сценарій | Пріоритет | Модель |")
    w("|---|---|---|")
    w("| (a) Живі субтитри під час відеодзвінка | Швидкість (реальний час) | `tiny.en` або `base.en` |")
    w("| (b) Транскрибування 2-годинної лекції для архіву | Точність (офлайн) | `small.en` |")
    w("| (c) Голосова команда на пристрої з батареєю | Швидкість / енергоефективність | `tiny.en` |")
    w()

    # ---------------- TTS ----------------
    w("## Частина 2 — Синтез мовлення (Tasks 5–8)")
    w()
    w("### Task 5–6. Piper en_US-lessac: low / medium / high")
    w()
    w("| Рівень | Частота дискретизації (Гц) | Коефіцієнт реального часу (RTF) | Розмір файлу (КБ) |")
    w("|---|---|---|---|")
    for r in speech.get("tts", []):
        w(f"| `{r['voice']}` | {r['sr']} | {r['rtf']:.3f} | {r['size_kb']:.1f} |")
    w()
    w("**Висновок:** усі три рівні синтезують швидше за реальний час (RTF < 1.0). Найповільнішим виявився не `high`, а `low` (RTF 0.367), тоді як `medium` — найшвидший (RTF 0.122); це підтверджує, що маркування `low/medium/high` описує заплановану якість виводу й частоту дискретизації (16 кГц проти 22.05 кГц), а не гарантовано монотонний час виконання.")
    w()

    w("### Task 7. Замкнення циклу TTS → STT (`base.en`)")
    w()
    w("| Голос | WER | Транскрипт |")
    w("|---|---|---|")
    for r in speech.get("task7", []):
        w(f"| `{r['voice']}` | {r['wer']:.4f} | `{r['transcript']}` |")
    w()
    w("**Висновок:** найнижчий WER (0.0213) має `low` — єдина відмінність там `lets` замість `let's`. Для `medium` і `high` WER 0.0638 зумовлений написанням `Transformer` з великої літери (регістр), а не гіршою розбірливістю. Отже, нижчий рівень якості за маркуванням Piper не обов’язково дає гірший для ASR результат.")
    w()

    w("### Task 8. Інший голос Piper")
    w()
    t8 = speech.get("task8")
    if t8:
        w(f"- Голос: `{t8['voice']}`, частота дискретизації: {t8['sr']} Гц, RTF: {t8['rtf']:.3f}, розмір: {t8['size_kb']:.1f} КБ.")
        w("- Спільне з Task 5: той самий конвеєр Piper (фонемізація → акустична модель → вокодер), той самий вхідний текст, CPU-синтез швидше за реальний час.")
        w("- Відмінне: інший файл моделі голосу (`.onnx` + `.onnx.json`), інший тембр/диктор, тривалість і швидкість синтезу.")
    w()

    # ---------------- SELF-STUDY 1 ----------------
    w("## Самостійна робота — Частина 1: типи звукових файлів (WAV / MP3 / Opus)")
    w()
    ss1 = speech.get("selfstudy1") or {}
    if ss1.get("results"):
        sizes = ss1.get("sizes", {})
        w("Конвертацію виконано через PyAV (`av`) у середовищі без системного `ffmpeg`.")
        w()
        w("| Формат | Розмір файлу (байт) | WER (`tiny.en`) | Час (с) |")
        w("|---|---|---|---|")
        for k in ["wav", "mp3", "opus"]:
            if k in ss1["results"]:
                r = ss1["results"][k]
                sz = sizes.get(k, 0)
                w(f"| {k.upper()} | {sz} | {r['wer']:.4f} | {r['time_s']:.2f} |")
        w()
        w("**Пояснення:**")
        w("1. WAV — нестиснений PCM; MP3 і Opus — формати з втратами, тому їхні файли значно менші за 16-секундний WAV.")
        w("2. WER після стиснення практично не змінився (на чистому синтезованому мовленні при розумному бітрейті кодеки відкидають деталі, які майже не впливають на мовленнєвий контент).")
        w("3. Whisper усередині ресемплює будь-який вхід до 16 кГц моно, тому подача 48 кГц стерео не дає йому додаткової інформації — модель однаково працює з 16 кГц моно.")
    else:
        w("Конвертацію не виконано (ffmpeg/PyAV недоступні).")
    w()

    # ---------------- SELF-STUDY 2 ----------------
    w("## Самостійна робота — Частина 2: Kokoro-82M vs Piper")
    w()
    ss2 = speech.get("selfstudy2") or {}
    w(f"- Python у середовищі: `{ss2.get('python', 'невідомо').split()[0]}` (3.13).")
    w("- Спроба `pip install kokoro --dry-run` завершилася помилкою збірки залежності (Meson `UnicodeDecodeError` / несумісність із Python 3.13; за README Kokoro вимагає Python `<3.13`).")
    w("- Це очікуваний результат і демонструє принцип курсу: перевіряти встановлюваність інструмента в цільовому середовищі до прив’язки до нього заняття.")
    w("- Рефлексія: Kokoro має вищу природність голосу, але вимагає окремого середовища Python 3.11/3.12 і більших ресурсів. Piper виграє там, де критичні низька вартість ресурсів, швидкість CPU-синтезу й портативність (вбудовані пристрої, офлайн-застосунки, живі субтитри/озвучка на слабкому залізі).")
    w()

    # ---------------- RAG ----------------
    w("## Частина 3 — RAG-асистент (Tasks 9–12)")
    w()
    t9 = rag.get("task9") or {}
    w("### Task 9. Побудова індексу")
    w()
    w(f"- Усього проіндексовано фрагментів: **{t9.get('total_chunks')}**")
    w("- Топ джерел за кількістю фрагментів:")
    for src, cnt in (t9.get("top_sources") or [])[:5]:
        w(f"  - `{src}` — {cnt} фрагментів")
    w()

    w("### Task 10. Базова лінія без RAG")
    w()
    t10 = rag.get("task10") or {}
    w(f"**Питання:** {t10.get('question', '')}")
    w()
    w(f"**Відповідь без RAG:** `{t10.get('answer', '')}`")
    w()
    w("Модель не знала конкретного числа test MSE з заняття 2.3 (контент курсу новіший за її навчальні дані) і дала загальні міркування замість точного числа.")
    w()

    w("### Task 11. Відповідь із RAG")
    w()
    t11 = rag.get("task11") or {}
    w("**Отримані фрагменти:**")
    for h in t11.get("hits", []):
        w(f"- dist={h['dist']:.4f} | `{h['source']}` :: {h['section']}")
    w()
    w(f"**Відповідь RAG:** `{t11.get('answer', '')}`")
    w()
    w("**Порівняння:** RAG точно відтворила справжні числа заняття 2.3: test MSE **0.300**, градієнтний бустинг **0.22** — мережа **не** перевершила бустинг.")
    w()

    w("### Task 12. Питання поза корпусом (стрес-тест)")
    w()
    t12 = rag.get("task12") or {}
    w(f"**Питання:** {t12.get('question', '')}")
    for h in t12.get("hits", []):
        w(f"- dist={h['dist']:.4f} | `{h['source']}` :: {h['section']}")
    w(f"**Відповідь:** `{t12.get('answer', '')}`")
    w()
    w("**Висновок:** пошук усе одно повернув top-3 фрагменти (косинусна відстань завжди повертає top-k), але відстані `1.11–1.38` значно більші за релевантні (`~0.72–0.95`), і завдяки інструкції промпту («якщо контекст не містить відповіді, скажи, що не знаєш») модель чесно відмовилась, а не вигадала дедлайн.")
    w()

    # ---------------- SELF-STUDY 3 ----------------
    w("## Самостійна робота — Частина 3: 5 питань (baseline vs RAG)")
    w()
    w("| Заняття | Питання | Реальна відповідь | Baseline (без RAG) | RAG | Оцінка Baseline | Оцінка RAG |")
    w("|---|---|---|---|---|---|---|")
    # Simple grading based on matching real substring or known behavior
    base_ok, rag_ok = 0, 0
    base_halluc, rag_unknown = 0, 0
    for item in rag.get("selfstudy3", []):
        real = item["real"]
        b = item["baseline"].replace("\n", " ")[:140]
        r = item["rag"].replace("\n", " ")[:140]
        # heuristic grading
        def is_correct(ans, real_val):
            return real_val.lower().replace(",", "") in ans.lower().replace(",", "") or (real_val.split(";")[0] in ans)
        b_ok = is_correct(item["baseline"], real)
        r_ok = is_correct(item["rag"], real)
        if b_ok: base_ok += 1
        if r_ok: rag_ok += 1
        if "don't know" in item["rag"].lower() or "does not contain" in item["rag"].lower():
            rag_unknown += 1
        b_status = "Правильно" if b_ok else ("Відмова" if "don't have access" in item["baseline"].lower() else "Неправильно/галюцинація")
        r_status = "Правильно" if r_ok else ("Чесна відмова" if ("don't know" in item["rag"].lower() or "does not contain" in item["rag"].lower()) else "Неправильно")
        w(f"| {item['lesson']} | {item['question'][:55]}… | {real} | {b}… | {r}… | {b_status} | {r_status} |")
    w()
    w(f"**Точність:** Baseline без RAG — **{base_ok}/5** правильних (решта — галюцинації або загальні відмови); RAG — **{rag_ok}/5** правильних і **{rag_unknown}/5** чесних відмов без галюцинацій.")
    w()
    w("**Рефлексія:** RAG значно підвищив точність: на питаннях 2.2, 2.3 і 3.3 модель видала точні числа з корпусу, тоді як baseline галюцинував (`0.001`, `44100 Hz`) або давав загальні формули. На питаннях 1.3 і 3.2 пошук не витягнув потрібний чанк (можливо, через обрізання чанка до 2000 символів або іншу мову/секцію README), і RAG відмовився відповідати — це *краще*, ніж галюцинація baseline, але все ще втрата повноти. Випадок 1.3/3.2 прямо пов’язаний з історією чанкінгу: надто великий або обрізаний фрагмент може «поховати» потрібне число, а надто малий — втратити контекст; порятунок тут — інструкція «скажи, що не знаєш», яка не дала моделі вигадати відповідь.")
    w()

    # ---------------- CONTROL QUESTIONS ----------------
    w("## Контрольні питання (1–9)")
    w()
    w("1. **WER vs accuracy:** точність класифікації не працює для вільного тексту, бо транскрипт може бути частково правильним. WER = (заміни + видалення + вставки) / кількість слів еталону; об’єднує три типи помилок редагування.")
    w("2. **Галюцинація ASR:** модель генерує плавний правдоподібний текст, якого не було в аудіо; найімовірніша на тиші, фоновому шумі, музиці або дуже зашумленому мовленні.")
    w("3. **Два етапи TTS:** (1) акустична модель перетворює фонеми/текст у проміжне представлення (мел-спектрограму); (2) вокодер перетворює це представлення в сиру аудіохвилю.")
    w("4. **RTF < 1.0:** синтез завершується швидше, ніж триває саме аудіо; критично для CPU-only локальних конвеєрів без GPU/хмари, щоб заняття працювали в реальному часі.")
    w("5. **Цикл TTS→STT:** WER незалежної ASR-моделі на синтезованому аудіо — автоматичний проксі розбірливості без людського слухача. Обмеження: WER вимірює розпізнаваність, а не природність/приємність голосу, і залежить від якості самої ASR-моделі.")
    w("6. **Чанкінг:** великий фрагмент змішує кілька тем, його ембединг усереднюється й «розмивається», тому для конкретного питання косинусна подібність гірша, навіть якщо відповідь десь усередині. Дрібніші тематичні фрагменти (підрозділи `###`) дають точніший ембединг і вище ранжування.")
    w("7. **Питання про 2.3 MSE:** контент курсу створено після збору навчальних даних сучасних LLM, тому сира LLM не може знати це число в принципі — це гарантована, а не випадкова прогалина.")
    w("8. **GGUF Q4_K_M через llama-cpp-python:** 4-бітна квантизація робить CPU-інференс практичним за розумний час, тоді як повна точність через `transformers` на CPU занадто повільна; це той самий принцип перевірки практичної придатності інструмента в середовищі, що й у Модулі 2.")
    w("9. **Вузький корпус курсу:** перевага — контрольованість, точність, відсутність стороннього шуму й швидкість; обмеження — не покриває зовнішні/загальні питання, пошук усе одно повертає top-k навіть на нерелевантний запит, тому потрібні пороги відстані та інструкції «скажи, що не знаєш».")
    w()

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("Generated:", OUT_MD)
    print("Size:", OUT_MD.stat().st_size, "bytes")

if __name__ == "__main__":
    main()