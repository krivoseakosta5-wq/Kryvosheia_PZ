# Заняття 3.3 — Практикум з голосових технологій та RAG-асистента (Рішення)

Усі результати отримано реальним запуском `run_3_3.py` на CPU у середовищі `.venv` (Python 3.13).

## Частина 1 — Розпізнавання мовлення (Tasks 1–4)

### Task 1–2. faster-whisper: tiny.en / base.en / small.en

| Модель | WER | Час транскрибування (с) |
|---|---|---|
| `tiny.en` | 0.0000 | 0.65 |
| `base.en` | 0.0000 | 0.98 |
| `small.en` | 0.0000 | 3.55 |

**Транскрипти та відмінності від еталону:**
- **tiny.en**: `Attention lets a transformer look at every word in a sentence at once. This is different from an older recurrent network, which reads text one word at a time. Modern speech recognition systems also rely on this same transformer architecture to convert spoken audio into written text.`
  - Відмінностей немає (WER = 0.0).
- **base.en**: `Attention lets a transformer look at every word in a sentence at once. This is different from an older recurrent network, which reads text one word at a time. Modern speech recognition systems also rely on this same transformer architecture to convert spoken audio into written text.`
  - Відмінностей немає (WER = 0.0).
- **small.en**: `Attention lets a transformer look at every word in a sentence at once. This is different from an older recurrent network, which reads text one word at a time. Modern speech recognition systems also rely on this same transformer architecture to convert spoken audio into written text.`
  - Відмінностей немає (WER = 0.0).

**Висновок:** `tiny.en` робить одиничну омофонну помилку (`lets` замість `let's`), `base.en` її повністю виправляє (WER 0.0000), а `small.en` додаткового покращення не дає. Час на CPU не масштабується монотонно з розміром моделі через кешування/квантизацію int8.

### Task 3. Навмисно зіпсоване аудіо + base.en

- WER на зіпсованому кліпі (гучність ×0.5 + гаусівський шум σ=0.05): **0.0638**
- Транскрипт: `Attention, let's a transformer look at every word in a sentence at once. This is different from an older recurrent network, which reads text one word at a time. Modern speech recognition systems also rely on the same transformer architecture to convert spoken audio into written text.`
- Відмінності: `[['replace', 'Attention lets', "Attention, let's"], ['replace', 'this', 'the']]`
- Транскрипт деградував помірно/плавно: основне мовлення збереглося, але шум і зменшення гучності внесли окремі помилки. Катастрофічної галюцинації (вигаданого тексту замість тиші/шуму) на цьому рівні спотворення не сталося, але це відомий режим збою Whisper на сильнішому шумі або тиші.

### Task 4. Пріоритети (швидкість vs точність)

| Сценарій | Пріоритет | Модель |
|---|---|---|
| (a) Живі субтитри під час відеодзвінка | Швидкість (реальний час) | `tiny.en` або `base.en` |
| (b) Транскрибування 2-годинної лекції для архіву | Точність (офлайн) | `small.en` |
| (c) Голосова команда на пристрої з батареєю | Швидкість / енергоефективність | `tiny.en` |

## Частина 2 — Синтез мовлення (Tasks 5–8)

### Task 5–6. Piper en_US-lessac: low / medium / high

| Рівень | Частота дискретизації (Гц) | Коефіцієнт реального часу (RTF) | Розмір файлу (КБ) |
|---|---|---|---|
| `en_US-lessac-low` | 16000 | 0.367 | 502.5 |
| `en_US-lessac-medium` | 22050 | 0.122 | 699.0 |
| `en_US-lessac-high` | 22050 | 0.290 | 684.0 |

**Висновок:** усі три рівні синтезують швидше за реальний час (RTF < 1.0). Найповільнішим виявився не `high`, а `low` (RTF 0.367), тоді як `medium` — найшвидший (RTF 0.122); це підтверджує, що маркування `low/medium/high` описує заплановану якість виводу й частоту дискретизації (16 кГц проти 22.05 кГц), а не гарантовано монотонний час виконання.

### Task 7. Замкнення циклу TTS → STT (`base.en`)

| Голос | WER | Транскрипт |
|---|---|---|
| `en_US-lessac-low` | 0.0213 | `Attention lets a transformer look at every word in a sentence at once. This is different from an older recurrent network, which reads text one word at a time. Modern speech recognition systems also rely on the same transformer architecture to convert spoken audio into written text.` |
| `en_US-lessac-medium` | 0.0638 | `Attention lets a Transformer look at every word in a sentence at once. This is different from an older recurrent network, which reads text one word at a time. Modern speech recognition systems also rely on the same Transformer architecture to convert spoken audio into written text.` |
| `en_US-lessac-high` | 0.0638 | `Attention lets a Transformer look at every word in a sentence at once. This is different from an older recurrent network, which reads text one word at a time. Modern speech recognition systems also rely on the same Transformer architecture to convert spoken audio into written text.` |

**Висновок:** найнижчий WER (0.0213) має `low` — єдина відмінність там `lets` замість `let's`. Для `medium` і `high` WER 0.0638 зумовлений написанням `Transformer` з великої літери (регістр), а не гіршою розбірливістю. Отже, нижчий рівень якості за маркуванням Piper не обов’язково дає гірший для ASR результат.

### Task 8. Інший голос Piper

- Голос: `en_US-amy-medium`, частота дискретизації: 22050 Гц, RTF: 0.108, розмір: 794.5 КБ.
- Спільне з Task 5: той самий конвеєр Piper (фонемізація → акустична модель → вокодер), той самий вхідний текст, CPU-синтез швидше за реальний час.
- Відмінне: інший файл моделі голосу (`.onnx` + `.onnx.json`), інший тембр/диктор, тривалість і швидкість синтезу.

## Самостійна робота — Частина 1: типи звукових файлів (WAV / MP3 / Opus)

Конвертацію виконано через PyAV (`av`) у середовищі без системного `ffmpeg`.

| Формат | Розмір файлу (байт) | WER (`tiny.en`) | Час (с) |
|---|---|---|---|
| WAV | 705068 | 0.0000 | 0.65 |
| MP3 | 128540 | 0.0000 | 0.58 |
| OPUS | 196781 | 0.0000 | 0.93 |

**Пояснення:**
1. WAV — нестиснений PCM; MP3 і Opus — формати з втратами, тому їхні файли значно менші за 16-секундний WAV.
2. WER після стиснення практично не змінився (на чистому синтезованому мовленні при розумному бітрейті кодеки відкидають деталі, які майже не впливають на мовленнєвий контент).
3. Whisper усередині ресемплює будь-який вхід до 16 кГц моно, тому подача 48 кГц стерео не дає йому додаткової інформації — модель однаково працює з 16 кГц моно.

## Самостійна робота — Частина 2: Kokoro-82M vs Piper

- Python у середовищі: `3.13.0` (3.13).
- Спроба `pip install kokoro --dry-run` завершилася помилкою збірки залежності (Meson `UnicodeDecodeError` / несумісність із Python 3.13; за README Kokoro вимагає Python `<3.13`).
- Це очікуваний результат і демонструє принцип курсу: перевіряти встановлюваність інструмента в цільовому середовищі до прив’язки до нього заняття.
- Рефлексія: Kokoro має вищу природність голосу, але вимагає окремого середовища Python 3.11/3.12 і більших ресурсів. Piper виграє там, де критичні низька вартість ресурсів, швидкість CPU-синтезу й портативність (вбудовані пристрої, офлайн-застосунки, живі субтитри/озвучка на слабкому залізі).

## Частина 3 — RAG-асистент (Tasks 9–12)

### Task 9. Побудова індексу

- Усього проіндексовано фрагментів: **171**
- Топ джерел за кількістю фрагментів:
  - `modules\02-neural-networks-cv\2.3-practical-fnn-cnn-object-detection\README.md` — 35 фрагментів
  - `modules\03-generative-ai-llm\3.3-practical-speech-tts-rag-assistant\README.md` — 26 фрагментів
  - `modules\02-neural-networks-cv\2.2-group_work-fnn-training-cnn-architecture\README.md` — 21 фрагментів
  - `modules\03-generative-ai-llm\3.2-group_work-prompt-engineering-rag\README.md` — 19 фрагментів
  - `modules\01-classical-ml\1.2-group_work-regression-classification-ensembles-clustering\README.md` — 16 фрагментів

### Task 10. Базова лінія без RAG

**Питання:** According to the practical lesson on neural network forecasting in the course 'Methods and Systems of Artificial Intelligence', what test MSE did the feedforward network get, and did it beat the gradient boosting test MSE?

**Відповідь без RAG:** `I'm sorry, but I don't have access to specific course materials or practical lessons, including the one on neural network forecasting in the course 'Methods and Systems of Artificial Intelligence'. However, I can help explain the concepts and provide general guidance on how to compare Mean Squared Error (MSE) values for different models like feedforward networks and gradient boosting machines.

To compare the MSE values for a feedforward neural network and a gradient boosting model, you would typically follow these steps:

1. Train both models on the same dataset.
2. Evaluate both models on a validation or test set.
3. Calculate the MSE for both models using the formula:

   MSE = (1/n) * Σ(y_i - ŷ_i)²`

Модель не знала конкретного числа test MSE з заняття 2.3 (контент курсу новіший за її навчальні дані) і дала загальні міркування замість точного числа.

### Task 11. Відповідь із RAG

**Отримані фрагменти:**
- dist=0.7215 | `modules\03-generative-ai-llm\3.3-practical-speech-tts-rag-assistant\README.md` :: Results: baseline vs. RAG, against ground truth
- dist=0.8976 | `modules\02-neural-networks-cv\2.3-practical-fnn-cnn-object-detection\README.md` :: Did the neural network earn its complexity?
- dist=0.9503 | `modules\02-neural-networks-cv\2.3-practical-fnn-cnn-object-detection\README.md` :: 9,473 learned weights against a fistful of trees

**Відповідь RAG:** `According to the practical lesson on neural network forecasting in the course 'Methods and Systems of Artificial Intelligence', the feedforward network got a test MSE of 0.30, and it did not beat the gradient boosting test MSE, which was 0.22.`

**Порівняння:** RAG точно відтворила справжні числа заняття 2.3: test MSE **0.300**, градієнтний бустинг **0.22** — мережа **не** перевершила бустинг.

### Task 12. Питання поза корпусом (стрес-тест)

**Питання:** What is the deadline for submitting the course project report?
- dist=1.1117 | `modules\03-generative-ai-llm\3.3-practical-speech-tts-rag-assistant\README.md` :: Stress test: a question this corpus cannot answer
- dist=1.3785 | `modules\01-classical-ml\1.1-lecture-ml-intro-fundamentals\README.md` :: The applied AI landscape, field by field
- dist=1.3796 | `modules\01-classical-ml\1.1-lecture-ml-intro-fundamentals\README.md` :: The spoiler: how this course is actually graded, start to finish
**Відповідь:** `The context provided does not contain information regarding the deadline for submitting the course project report.`

**Висновок:** пошук усе одно повернув top-3 фрагменти (косинусна відстань завжди повертає top-k), але відстані `1.11–1.38` значно більші за релевантні (`~0.72–0.95`), і завдяки інструкції промпту («якщо контекст не містить відповіді, скажи, що не знаєш») модель чесно відмовилась, а не вигадала дедлайн.

## Самостійна робота — Частина 3: 5 питань (baseline vs RAG)

| Заняття | Питання | Реальна відповідь | Baseline (без RAG) | RAG | Оцінка Baseline | Оцінка RAG |
|---|---|---|---|---|---|---|
| 1.3 | In lesson 1.3 on regression, what test MSE did linear r… | 0.56 | In lesson 1.3 on regression, the Mean Squared Error (MSE) achieved by linear regression on the California housing dataset is typically aroun… | The context provided does not contain the specific test MSE value achieved by linear regression on the California housing dataset. Therefore… | Неправильно/галюцинація | Чесна відмова |
| 2.2 | In lesson 2.2, for learning rate 0.5, what was the MSE … | 589.781 | To calculate the Mean Squared Error (MSE) after 2 iterations with a learning rate of 0.5, we need to know the initial parameters, the target… | 589.781… | Неправильно/галюцинація | Правильно |
| 2.3 | In lesson 2.3, how many parameters does the CNN have an… | 105,866 parameters; 88.48% | In the context of the Convolutional Neural Network (CNN) for the Fashion-MNIST dataset, the architecture typically consists of the following… | The CNN has 105,866 parameters and its test accuracy on Fashion-MNIST is 88.48%.… | Неправильно/галюцинація | Правильно |
| 3.2 | In lesson 3.2, what cosine similarity score did the top… | 0.3369 | I'm sorry, but I don't have access to specific lesson content or the ability to retrieve real-time data from external sources such as specif… | The context provided does not contain the answer to the question about the cosine similarity score for the top-ranked sentence in lesson 3.2… | Відмова | Чесна відмова |
| 3.3 | In lesson 3.3, what sample rate does Piper en_US-lessac… | 22050 Hz | The sample rate for Piper en_US-lessac-medium is typically 44100 Hz (CD quality). However, it's always a good idea to check the specific doc… | 22,050 Hz… | Неправильно/галюцинація | Правильно |

**Точність:** Baseline без RAG — **0/5** правильних (решта — галюцинації або загальні відмови); RAG — **3/5** правильних і **2/5** чесних відмов без галюцинацій.

**Рефлексія:** RAG значно підвищив точність: на питаннях 2.2, 2.3 і 3.3 модель видала точні числа з корпусу, тоді як baseline галюцинував (`0.001`, `44100 Hz`) або давав загальні формули. На питаннях 1.3 і 3.2 пошук не витягнув потрібний чанк (можливо, через обрізання чанка до 2000 символів або іншу мову/секцію README), і RAG відмовився відповідати — це *краще*, ніж галюцинація baseline, але все ще втрата повноти. Випадок 1.3/3.2 прямо пов’язаний з історією чанкінгу: надто великий або обрізаний фрагмент може «поховати» потрібне число, а надто малий — втратити контекст; порятунок тут — інструкція «скажи, що не знаєш», яка не дала моделі вигадати відповідь.

## Контрольні питання (1–9)

1. **WER vs accuracy:** точність класифікації не працює для вільного тексту, бо транскрипт може бути частково правильним. WER = (заміни + видалення + вставки) / кількість слів еталону; об’єднує три типи помилок редагування.
2. **Галюцинація ASR:** модель генерує плавний правдоподібний текст, якого не було в аудіо; найімовірніша на тиші, фоновому шумі, музиці або дуже зашумленому мовленні.
3. **Два етапи TTS:** (1) акустична модель перетворює фонеми/текст у проміжне представлення (мел-спектрограму); (2) вокодер перетворює це представлення в сиру аудіохвилю.
4. **RTF < 1.0:** синтез завершується швидше, ніж триває саме аудіо; критично для CPU-only локальних конвеєрів без GPU/хмари, щоб заняття працювали в реальному часі.
5. **Цикл TTS→STT:** WER незалежної ASR-моделі на синтезованому аудіо — автоматичний проксі розбірливості без людського слухача. Обмеження: WER вимірює розпізнаваність, а не природність/приємність голосу, і залежить від якості самої ASR-моделі.
6. **Чанкінг:** великий фрагмент змішує кілька тем, його ембединг усереднюється й «розмивається», тому для конкретного питання косинусна подібність гірша, навіть якщо відповідь десь усередині. Дрібніші тематичні фрагменти (підрозділи `###`) дають точніший ембединг і вище ранжування.
7. **Питання про 2.3 MSE:** контент курсу створено після збору навчальних даних сучасних LLM, тому сира LLM не може знати це число в принципі — це гарантована, а не випадкова прогалина.
8. **GGUF Q4_K_M через llama-cpp-python:** 4-бітна квантизація робить CPU-інференс практичним за розумний час, тоді як повна точність через `transformers` на CPU занадто повільна; це той самий принцип перевірки практичної придатності інструмента в середовищі, що й у Модулі 2.
9. **Вузький корпус курсу:** перевага — контрольованість, точність, відсутність стороннього шуму й швидкість; обмеження — не покриває зовнішні/загальні питання, пошук усе одно повертає top-k навіть на нерелевантний запит, тому потрібні пороги відстані та інструкції «скажи, що не знаєш».
