# FitCoach App

<h3 align="center">Chat with my fine-tuned model — it calls real tools on SQLite and answers with the result</h3>

<p align="center">
  <a href="https://youtu.be/qjAQ2P7TH50"><img alt="Demo video" src="https://img.shields.io/badge/Demo-video-FF0000?logo=youtube&logoColor=white"></a>
  <a href="https://huggingface.co/foqunty/fitkoc-qwen-v4-gguf"><img alt="Model" src="https://img.shields.io/badge/Model-fitkoc--qwen--v4-yellow?logo=huggingface"></a>
  <img alt="React" src="https://img.shields.io/badge/React-Vite-61dafb">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-SQLite-009688">
  <img alt="Ollama" src="https://img.shields.io/badge/Ollama-local-black">
  <a href="https://github.com/foqunty/fitkoc-app/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/foqunty/fitkoc-app/actions/workflows/tests.yml/badge.svg"></a>
  <a href="#license"><img alt="License" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

<p align="center"><b><a href="https://polyester-trials-movement-ntsc.trycloudflare.com">Live demo</a></b> · <a href="https://github.com/foqunty/fitkoc-finetune">Training and evaluation</a> · <a href="https://foqunty.github.io/#/fine-tune">Portfolio page</a></p>

A Turkish gym and nutrition assistant running **FitCoach v4**, my Qwen3-4B fine-tune. The model decides when to call a tool (workout program, exercise search, calorie calculator, meal plan), the backend runs it on SQLite and the model answers with the real result.

![FitCoach app: a call with an invented day count is blocked, the model asks, then the real workout tool runs](docs/demo.gif)

## Architecture

```mermaid
flowchart LR
    UI["React UI<br/>(Vite)"] -->|POST /api/chat| API["FastAPI backend"]
    API -->|Qwen chat prompt, raw mode| LLM["Fine-tuned model<br/>fitkoc-qwen-v4 GGUF q4_k_m<br/>(Ollama)"]
    LLM -->|"&lt;tool_call&gt;"| API
    API -->|SQL| DB[("SQLite<br/>exercises · programs<br/>meal plans · chat log")]
    DB -->|tool result| API
    API -->|answer + tool trace| UI
```

One turn: the backend renders the prompt in the exact format the model was trained on (system prompt + 4 tool schemas) and sends it to Ollama. If the model answers with a `<tool_call>`, the backend runs the tool on SQLite and feeds the result back (up to 4 times). The answer and every tool call with its arguments and result go back to the UI, and the turn is logged in `chat_log`.

| Tool | Data |
|---|---|
| `egzersiz_ara` | `exercises` (83 exercises by muscle group, equipment, level) |
| `antrenman_programi_olustur` | `gym_programs`, `home_templates`, `substitutions` (2–7 days, home/gym, equipment swaps) |
| `kalori_hesapla` | Mifflin–St Jeor × activity factor ± goal |
| `beslenme_plani_olustur` | `meal_plans`, `substitutions`, `synonyms` (2–6 meals, vegan/vegetarian, allergies) |

The tools give the same results as the ones used to build the training data (checked on all 217 tool calls).

## Run it locally

Requirements: [Ollama](https://ollama.com), Python 3.11+, Node 20+.

```bash
./start.sh            # builds the UI and serves UI + API on http://localhost:8000
./start.sh --share    # also prints a temporary public link (Cloudflare quick tunnel, no account)
```

Step by step:

```bash
ollama pull hf.co/foqunty/fitkoc-qwen-v4-gguf:Q4_K_M                     # the model (≈2.5 GB)
(cd backend && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt)
(cd backend && .venv/bin/uvicorn app.main:app --port 8000)              # API → http://localhost:8000
(cd frontend && npm install && npm run dev)                             # UI → http://localhost:5173
(cd backend && .venv/bin/python -m pytest -q)                           # tests (fake model, real tools + DB)
```

![Terminal: the v4 model in Ollama, the API health check, 20 passing tests and one chat request where the model calls kalori_hesapla and answers with its numbers](docs/terminal_run.png)

The database is created from `backend/seed/*.json` on first start. Another model: `FITKOC_MODEL=<name> ./start.sh` (v3: `hf.co/foqunty/fitkoc-qwen-gguf:Q4_K_M`).

## Checks around the model

The 4B model still makes things up sometimes, so the backend checks each step ([`grounding.py`](backend/app/grounding.py), [`main.py`](backend/app/main.py)):

- **Invented required values** (age, weight, days per week… the user never gave for that field): the tool is not run and the model is told to ask. "Kas yapmak istiyorum, program lazım" → the model sent `gun_sayisi=4`, the call was blocked, and it asked "Haftada kaç gün gidebilirsin?".
- **Invented optional values** are dropped, so the tool uses its default.
- **Diet and allergies the user wrote** ("Veganım", "soya alerjim var", "süt içemiyorum", "çölyak") are added to the call if the model forgot them. For an allergen the tool doesn't know, it returns no menu and the chat shows its warning.
- **Numbers in the answer** that are in no message or tool result are shown as a warning; a plan more than 10 % off the calorie target gets a note.

These are app checks, not something the model learned.

## API

| Method | Path | |
|---|---|---|
| `GET` | `/api/health` | backend status and model name |
| `POST` | `/api/chat` | `{"messages": [...]}` → `{"answer", "trace", "messages", "answer_warnings", "ms"}` |
| `GET` | `/api/exercises?kas_grubu=sirt&seviye=orta` | direct exercise search |

## Why a tunnel and not a host

The model needs about 4–5 GB of RAM. Free app hosts give 512 MB–1 GB, free cloud VMs ask for a credit card, and Hugging Face Spaces that run code need a paid plan (a ready Docker setup is in [`space/`](space/)). A Cloudflare quick tunnel needs no account and no open ports, so the model runs on my Mac (3–10 s per answer on an M4). Trade-off: the link works only while the laptop is on and changes when the tunnel restarts.

## Limitations

- Not medical advice: injury, medication and illness questions go to a doctor.
- The model (v4) still sometimes calls a tool before asking and guesses the gap; the checks above stop those calls, but the model itself still tries.

## License

MIT

---

<p align="center">
  <a href="https://www.linkedin.com/in/sedat-%C3%A7oban-508b74386"><img alt="LinkedIn" src="https://img.shields.io/badge/LinkedIn-Sedat%20%C3%87oban-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white"></a>
  <a href="mailto:sedatcoban655@gmail.com"><img alt="Email" src="https://img.shields.io/badge/Email-sedatcoban655%40gmail.com-D14836?style=for-the-badge&logo=gmail&logoColor=white"></a>
  <a href="https://huggingface.co/foqunty"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-foqunty-FF9D00?style=for-the-badge&logo=huggingface&logoColor=white"></a>
</p>
