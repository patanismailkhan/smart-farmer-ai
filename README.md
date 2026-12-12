# Smart Farmer AI (KisaanMitra)

A **Voice-First Agricultural AI Assistant** built to help Indian farmers make faster, higher-profit decisions in **English**, **Telugu (తెలుగు)**, and **Tanglish** (Romanized Telugu).

Farmers can speak or type open-ended questions, get simultaneous structured visual cards + voice answers, compare net profits across nearby mandis, view 7-day weather advisories, and discover government schemes through a guided eligibility interview.

---

## Core Features

1. **Multilingual Voice & AI Assistant (`voice/`, `agent/`)**
   - Strictly recognizes **Telugu**, **English**, and **Tanglish** speech (`voice/speech_to_text.py`, `voice/language_detection.py`), rejecting unrelated scripts.
   - Understands open-ended agricultural and general questions using LLM function calling with automatic provider failover across **Groq**, **Gemini**, **OpenAI**, and local **Ollama** (`agent/llm_client.py`).
   - Synthesizes natural spoken answers in Telugu (`te-IN-ShrutiNeural`) or English (`en-IN-NeerjaNeural`) using `edge-tts` with symbol sanitization (`₹`, `%`, `°C` spoken cleanly; markdown/symbols stripped) via `voice/text_to_speech.py`.
   - Half-duplex audio management prevents microphone capture from colliding with assistant voice playback.

2. **Live Mandi Prices & Maximum-Profit Routing (`tools/mandi/`)**
   - Supports Telugu, Tanglish, and English crop/vegetable aliases (`config/constants.py`, `shared/validators.py`).
   - Compares nearby APMC markets using modal prices, road distances, and transport/handling charges to recommend the market yielding maximum net profit (`tools/mandi/profit_calculator.py`, `tools/mandi/recommendation.py`).

3. **7-Day Weather Forecast & Crop Advisories (`tools/weather/`)**
   - Provides live Open-Meteo temperatures, humidity, wind speed, rainfall probability, 7-day forecast tables, and actionable agricultural advisories (`tools/weather/weather_api.py`).

4. **Government Schemes RAG & Step-by-Step Eligibility Interview (`tools/schemes/`, `knowledge_base/`)**
   - Hybrid search over 10 agricultural scheme documents (`knowledge_base/schemes/`), including PM-KISAN, PMFBY, Rythu Bharosa / Annadata Sukhibhava, KCC, PM-KUSUM, and PMKSY.
   - Stateful conversational interview (`agent/scheme_interview.py`) collects eligibility details one question at a time inside chat/voice—with dynamic option chips per question—stores them in session memory (`agent/conversation_memory.py`), and recommends matching schemes.

5. **Responsive Web Studio & Multi-Mode Interfaces (`ui/`, `streamlit_app.py`)**
   - **KisaanMitra Web Studio (`ui/index.html`)**: Responsive Slate-themed interface across desktop (`1280px` 12-column hero + 3-column modules + split-pane chat sidebar), tablet (`768px` 3-column grid + top mode pills), and mobile (`<= 640px` horizontal module cards + thumb voice dock + compact data tables), fully localized across **English**, **తెలుగు**, and **Tanglish**.
   - Also includes Streamlit UI (`streamlit_app.py`, `schemes_app.py`), interactive CLI (`--mode cli`), and live terminal mic loop (`--mode mic`).

---

## Project Structure

```text
smart-farmer-ai/
├── main.py                        # Unified CLI entrypoint (web / streamlit / schemes / cli / mic)
├── streamlit_app.py               # Streamlit multi-module interface
├── schemes_app.py                 # Standalone schemes RAG Streamlit app
├── requirements.txt               # Python dependencies
├── .env.example                   # Environment variable template
├── agent/                         # LLM client, intent extraction, memory, tool registry & scheme interview
├── api/                           # FastAPI app + modular REST routers (agent, voice, mandi, weather, schemes)
├── config/                        # Settings loader (.env), API keys & crop/language constants
├── data/                          # Persisted farmer profile data
├── knowledge_base/                # Scheme markdown documents, FAQs & cached vector index
├── shared/                        # Pydantic request/response schemas, validators & exceptions
├── tests/                         # Automated unit, contract, voice, mandi, schemes & UI tests
├── tools/
│   ├── mandi/                     # Mandi datasets, distance cache, transport cost & profit calculator
│   ├── schemes/                   # Embeddings, hybrid vector store, retriever & RAG pipeline
│   └── weather/                   # Weather fetcher, 7-day forecast & agricultural alerts
├── ui/
│   └── index.html                 # Responsive KisaanMitra Voice + Text Web Studio
└── voice/                         # Audio recording/normalization, STT, language detection & TTS
```

---

## Quick Start

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)
Copy `.env.example` to `.env` and add one or more LLM API keys:
```ini
LLM_PROVIDER=auto
GEMINI_API_KEY=your_gemini_key
GROQ_API_KEY=your_groq_key
OPENAI_API_KEY=your_openai_key
ALLOW_DEMO_FALLBACK=true
DEFAULT_FARMER_LOCATION=Guntur
API_HOST=127.0.0.1
API_PORT=8000
```

### 3. Run the Application
- **Web UI (Desktop / Localhost):**
  ```powershell
  python main.py --mode web
  ```
  Open `http://127.0.0.1:8000` in your browser.

- **Web UI on Mobile over Wi-Fi (HTTPS required for live mobile mic):**
  ```powershell
  python main.py --mode web --host 0.0.0.0 --https
  ```
  Open `https://<your-pc-wifi-ip>:8000` on your phone (accept the local dev certificate once via **Advanced → Proceed**; port `8000` auto-falls back if busy).

- **Other Modes:**
  ```powershell
  python main.py --mode streamlit   # Unified Streamlit app
  python main.py --mode schemes     # Dedicated Schemes RAG Streamlit app
  python main.py --mode cli         # Interactive terminal chat + spoken audio
  python main.py --mode mic         # Terminal push-to-talk microphone mode
  ```

---

## Hosting Live Online (Free Public HTTPS URL)

Hosting on a cloud platform gives your team a permanent `https://...` URL where **mobile live voice recording works automatically** with no self-signed certificate prompts.

> Note: `.gitignore` and `.dockerignore` automatically exclude your local `.env` secrets file. Always enter your API keys (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`) directly in the hosting dashboard's **Environment Variables / Secrets** settings.

### Option A: Render (Easiest with GitHub + `render.yaml`)
1. Push this folder to a GitHub repository.
2. In Render Dashboard, choose **New + → Blueprint** (or **Web Service**) and connect your GitHub repo (`render.yaml` configures `pip install -r requirements-web.txt` and `uvicorn api.app:app --host 0.0.0.0 --port $PORT`).
3. Under **Environment**, set `GEMINI_API_KEY`, `GROQ_API_KEY`, and `OPENAI_API_KEY`.
4. Deploy — Render serves your app live at `https://<your-service>.onrender.com`.

### Option B: Hugging Face Spaces (Recommended for Fast Live Demos, 16 GB RAM Free)
1. Create a new Space on Hugging Face (`huggingface.co/new-space`), select **Docker** SDK (`Blank` template), and keep `app_port: 7860` (matches `Dockerfile`).
2. Push this project folder to your Space repository (`Dockerfile` uses `requirements-web.txt` + `ffmpeg` + port `7860`).
3. Add `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, `LLM_PROVIDER=auto`, and `STT_BACKEND=auto` under **Space Settings → Variables and secrets**.
4. Open your live public Space URL on mobile or laptop (`https://<username>-<space-name>.hf.space`).

### Option C: Railway / Any Container Host
- Uses `Procfile` (`web: uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-8000}`), `runtime.txt` (`python-3.12.8`), `requirements-web.txt`, or `Dockerfile`.
- Health check endpoint: `/api/health`.

---

## Key REST API Endpoints

| Group | Endpoint | Method | Purpose |
|---|---|---|---|
| System & UI | `/` | `GET` | Serve the KisaanMitra Web Studio (`ui/index.html`) |
| System | `/api/health` | `GET` | Server health, active LLM provider, registered tools & status |
| Profile | `/api/profile` | `GET` / `POST` | Read or save `data/farmer_profile.json` |
| Agent | `/api/agent/query` | `POST` | Process text query (`{text, session_id, language_hint, farmer_location, include_audio}`) |
| Agent | `/api/agent/history/{session_id}` | `GET` / `DELETE` | Inspect or reset session memory & conversation history |
| Voice | `/api/voice/query` | `POST` | Upload recorded audio (`multipart/form-data`) for STT + Agent + TTS |
| Voice | `/api/voice/tts` | `POST` | Synthesize speech MP3/WAV URL for any text |
| Voice | `/api/voice/audio/{filename}` | `GET` | Stream generated audio from cache |
| Mandi | `/api/mandi/locations` | `GET` | List supported APMC mandis & city hubs |
| Mandi | `/api/mandi/crops` | `GET` | List supported commodities |
| Mandi | `/api/mandi/prices` | `GET` | Fetch current crop prices (`?crop=...&location=...`) |
| Mandi | `/api/mandi/best` | `POST` | Compute transport costs & net-profit comparison across mandis |
| Weather | `/api/weather` | `GET` | Fetch current weather, 7-day forecast & advisories (`?location=...`) |
| Schemes | `/api/schemes/list` | `GET` | List all 10 knowledge-base farmer schemes |
| Schemes | `/api/schemes/search` | `GET` | Keyword/semantic search (`?query=...`) |
| Schemes | `/api/schemes/ask` | `POST` | Ask RAG pipeline over scheme guidelines |
| Schemes | `/api/schemes/eligibility` | `POST` | Evaluate scheme eligibility from farmer profile fields |

---

## Running Tests

Run the full automated test suite (verifies voice processing, mandi profit calculations, weather advisories, schemes RAG, API routes, agent orchestration, and responsive/IoT-free UI contracts):

```powershell
python -m pytest tests -v
```
