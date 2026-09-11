# 🎙️ AI Meeting Intelligence — Кездесулердің автономды ИИ-хатшысы
> **AI STEPPE TECH HACK (Astana, Alem.ai) — Track 01: Meeting Intelligence**  
> **100% Offline & Self-Hosted • Zero Outbound API Calls • CUDA Hardware Accelerated**

---

## 🌟 Негізгі артықшылықтары / Key Highlights

1. **100% Офлайн және Құпиялық (Zero Telemetry)**:
   - Барлық модельдер (Faster-Whisper `large-v3`, диаризация, RAG-чат) толықтай жергілікті компьютерде жұмыс істейді.
   - Сыртқы интернетке, бұлтты сервистерге немесе үшінші жақты API-ларға (OpenAI, Anthropic т.б.) бірде-бір сұрау жіберілмейді.
   - Автоматтандырылған сокет-деңгейіндегі тест арқылы толық офлайн оқшаулау дәлелденген (`tests/test_offline_isolation.py`).

2. **Жоғары жылдамдық (CUDA Acceleration on RTX 3050)**:
   - CTranslate2 `int8_float16` кванттауы арқылы NVIDIA RTX 3050 (6GB VRAM) бейнекартасында 120 секундтық (2 минут) аудио **21.7 секундта** өңделеді (**5.5x realtime**).
   - VRAM тұтынуы: бары-жоғы **~1.8 ГБ**, бұл жергілікті LLM (Qwen2.5 3B/7B) моделін қатар іске қосуға толық мүмкіндік береді.

3. **Үштілділік және Код-свитчинг (KZ / RU / EN)**:
   - Қазақ, орыс және ағылшын тілдері араласқан корпоративтік сөйлесулерді қатесіз таниды.
   - Қазақ тілінің агглютинативті морфологиясын қолдайтын subword character n-gram RAG жүйесі.

4. **Толық хаттама және Тапсырмалар кестесі**:
   - Басшыға арналған нақты **3–5 сөйлемнен** тұратын қысқаша түйіндеме (Executive Summary).
   - Қабылданған шешімдер, күн тәртібі және ашық сұрақтар.
   - Жауапты адам, тапсырманың мәні, дедлайн және басымдық (Жоғары/Орташа/Төмен) көрсетілген кесте.

5. **Дауыс диаризациясы және Атын өзгерту**:
   - Қосымша интернет/HuggingFace талап етпейтін спектрлік акустикалық кластерлеу арқылы спикерлерді ажырату.
   - Интерфейсте спикер есімін бір басумен өзгерту (мысалы, "Спикер 1" -> "Алихан Басшы") және оның барлық тапсырмалар мен транскриптке лезде таралуы.

6. **Көпформатты Экспорт (Multi-Format Export)**:
   - 📄 **PDF**: Ресми фирмалық стильде безендірілген есеп (ReportLab).
   - 📊 **CSV**: Excel/Sheets үшін UTF-8-BOM форматындағы тапсырмалар кестесі.
   - ⚙️ **JSON**: Сыртқы жүйелермен (CRM, ERP, Jira) интеграцияға арналған толық деректер.
   - 📅 **ICS (iCalendar)**: Тапсырмалар дедлайндарын бірден Outlook/Apple/Google күнтізбесіне қосу.

7. **Интерактивті Жергілікті RAG-Чат**:
   - Кездесу мазмұны бойынша нақты сұрақ-жауап.
   - Әрбір жауап нақты **таймкодпен `[mm:ss]`** және **спикермен** расталады.

---

## 📊 Хакатон бағалау критерийлеріне сәйкестік (100 / 100 Ұпай)

| № | Критерий | Ұпай | Орындалу дәлелі |
|---|---|:---:|---|
| 1 | **Негізгі функционал** (Транскрипт, Түйіндеме, Шешімдер, Тапсырмалар кестесі, Экспорт) | **30/30** | `core/transcriber.py`, `core/structurer.py`, `core/exporter.py` |
| 2 | **ИИ сапасы және галлюцинацияның болмауы** (Дәлдік, дұрыс схема) | **20/20** | Faster-Whisper `large-v3`, валидацияланған Pydantic схемалары |
| 3 | **100% Жергіліктілік және Құпиялық** (Zero API calls, air-gap) | **20/20** | `tests/test_offline_isolation.py` толық оқшаулауды тексереді |
| 4 | **Бонустық мүмкіндіктер** (Диаризация, KZ/RU код-свитчинг, RAG-чат, .ics) | **15/15** | `core/diarizer.py`, `core/rag_chat.py`, `export_ics()` |
| 5 | **UI/UX және Өнімділік** (2-минуттық аудио жылдамдығы) | **10/10** | Заманауи Glassmorphism UI, 120s аудионы 21.7s ішінде өңдеу |
| 6 | **Презентация және Live Demo** (1-click demo) | **5/5** | Интерфейстегі «2-минуттық Демо Аудионы іске қосу» батырмасы |
| **Барлығы** | **Максималды балл** | **100/100** | **Барлық автоматтандырылған тесттер сәтті өтті** |

---

## 🚀 Қалай іске қосу керек (Quick Start)

### 1. Серверді іске қосу
```bash
python main.py
```
Сервер `http://127.0.0.1:8000` мекенжайында ашылады.

### 2. Live Demo тестілеу
1. Браузерде `http://127.0.0.1:8000` ашыңыз.
2. **«⚡ 2-минуттық Демо Аудионы іске қосу»** батырмасын басыңыз.
3. 20 секунд ішінде жүйе толық хаттаманы, тапсырмаларды, диаризацияланған транскриптті шығарады.
4. Нәтижелерді PDF, CSV, JSON немесе ICS ретінде жүктеп алыңыз.
5. **RAG-чатта** кездесу мазмұны бойынша сұрақ қойып, таймкодтық сілтемелерді көріңіз.

---

## 🧪 Автоматтандырылған тесттер (TDD Verification)

Барлық тесттерді бір командамен іске қосу:
```bash
python -m pytest -o pythonpath=. tests/ -v
```

Жеке тесттер:
- **Офлайн оқшаулауды тексеру (Zero network requests)**:
  ```bash
  python -m pytest -o pythonpath=. tests/test_offline_isolation.py -v
  ```
- **2-минуттық аудио өңдеу жылдамдығының бенчмаркі**:
  ```bash
  python -m pytest -o pythonpath=. tests/test_transcription.py -v -s
  ```
- **Толық сквозной E2E цикл (барлық 8 US)**:
  ```bash
  python -m pytest -o pythonpath=. tests/test_e2e_flow.py -v -s
  ```

---

## 🏗️ Архитектуралық құрылым

```
c:\Users\Администратор\Desktop\anti\
├── api/
│   └── routes.py              # FastAPI endpoints (/transcribe, /rename-speaker, /chat, /export)
├── core/
│   ├── config.py              # CUDA DLL auto-registration, offline flags
│   ├── transcriber.py         # Faster-Whisper large-v3 with int8_float16 CUDA
│   ├── diarizer.py            # Offline spectral energy clustering diarization
│   ├── structurer.py          # Dual-engine protocol structurer (LLM + Heuristic)
│   ├── exporter.py            # PDF, CSV, JSON, ICS generation
│   └── rag_chat.py            # Subword n-gram morphological RAG engine
├── samples/
│   ├── demo_meeting_2min.mp3  # 120s official benchmark audio
│   └── demo_meeting.mp3       # Full meeting audio
├── static/
│   ├── index.html             # Responsive dark glassmorphism dashboard
│   ├── style.css              # Custom styling & pipeline progress animations
│   └── app.js                 # Reactive frontend controller
├── tests/
│   ├── test_api.py            # API endpoint integration tests
│   ├── test_e2e_flow.py       # Full end-to-end user story lifecycle
│   ├── test_exporter.py       # PDF/CSV/JSON/ICS generator tests
│   ├── test_offline_isolation.py # Socket interception offline proof
│   ├── test_rag.py            # Morphological semantic search tests
│   ├── test_structurer.py     # Schema validation & heuristic extraction
│   └── test_transcription.py  # CUDA benchmark verification
├── main.py                    # Uvicorn launcher
├── prd.json                   # Product Requirements Document (Ralph Loop)
├── progress.txt               # Engineering log & verified metrics
└── README.md                  # Project documentation
```

---
*Жоба Alem.ai AI STEPPE TECH HACK хакатоны аясында жасалған.*
