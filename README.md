# FitKoç App

A Turkish gym and nutrition assistant that runs on **my own fine-tuned model**. You chat with it, it decides when to call a tool (workout program, exercise search, calorie calculator, meal plan), the backend runs the tool against a SQLite database and the model answers with the real result.

The model is Qwen3-4B-Instruct fine-tuned with Unsloth on my FitKoç tool-calling dataset — data, training and evaluation (base vs fine-tuned) are in [fitkoc-finetune](https://github.com/foqunty/fitkoc-finetune#results).

## Architecture

```mermaid
flowchart LR
    UI["React UI<br/>(Vite)"] -->|POST /api/chat| API["FastAPI backend"]
    API -->|Qwen chat prompt, raw mode| LLM["Fine-tuned model<br/>fitkoc-qwen GGUF q4_k_m<br/>(Ollama)"]
    LLM -->|"&lt;tool_call&gt;"| API
    API -->|SQL| DB[("SQLite<br/>exercises · programs<br/>meal plans · chat log")]
    DB -->|tool result| API
    API -->|answer + tool trace| UI
```

One user turn:

1. The UI sends the conversation to `POST /api/chat`.
2. The backend renders the prompt in the exact chat format the model was trained on (system prompt + 4 tool schemas) and sends it to Ollama.
3. If the model answers with a `<tool_call>`, the backend runs the tool on SQLite and feeds the result back as a `<tool_response>`. This repeats up to 4 times.
4. The final answer and the list of tool calls (with arguments and results) go back to the UI. Every turn is logged in the `chat_log` table.

| Tool | Data |
|---|---|
| `egzersiz_ara` | `exercises` table (83 exercises by muscle group, equipment, level) |
| `antrenman_programi_olustur` | `gym_programs`, `home_templates`, `substitutions` (2–7 day programs, home/gym, equipment swaps) |
| `kalori_hesapla` | Mifflin–St Jeor × activity factor ± goal |
| `beslenme_plani_olustur` | `meal_plans`, `substitutions`, `synonyms` (2–6 meals, vegan/vegetarian, allergies) |

The tool code gives the same results as the tools used to build the training data (checked on all 217 tool calls of the synthetic set).

## Run it locally

Requirements: [Ollama](https://ollama.com), Python 3.11+, Node 20+.

**Quick start** — one command builds the UI and serves UI + API on http://localhost:8000:

```bash
./start.sh            # local
./start.sh --share    # also prints a temporary public link (Cloudflare quick tunnel, no account)
```

Step by step:

```bash
# 1. the fine-tuned model (≈2.5 GB)
ollama pull hf.co/foqunty/fitkoc-qwen-gguf:Q4_K_M

# 2. backend → http://localhost:8000
cd backend
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8000

# 3. frontend → http://localhost:5173
cd frontend
npm install && npm run dev
```

The SQLite database is created from `backend/seed/*.json` on first start. To use another Ollama model: `FITKOC_MODEL=<name> uvicorn ...`.

Tests (the model is replaced by a fake, the tools and database are real):

```bash
cd backend && .venv/bin/python -m pytest -q
```

## API

| Method | Path | |
|---|---|---|
| `GET` | `/api/health` | backend status and model name |
| `POST` | `/api/chat` | `{"messages": [...]}` → `{"answer", "trace", "messages", "ms"}` |
| `GET` | `/api/exercises?kas_grubu=sirt&seviye=orta` | direct exercise search |

## Demo

![FitKoç demo: calorie question → kalori_hesapla → answer, then "süt dokunuyor" → beslenme_plani_olustur with haric_tut: süt → dairy-free plan](docs/demo.gif)

Recorded on a MacBook (Apple M4) with the fine-tuned Qwen GGUF in Ollama; each turn takes 4–10 s. The grey cards show the tool call and, when opened, the result from SQLite.

Portfolio page with the evaluation: [foqunty.github.io/#/fine-tune](https://foqunty.github.io/#/fine-tune)

## Limitations

- Not medical advice: the model is trained to send injury, medication and illness questions to a doctor.
- Runs locally; a 4B model on a laptop answers in a few seconds per turn. `./start.sh --share` gives a temporary public link while the laptop is on.
- The fine-tuned model sometimes calls a tool before asking for missing details and fills them with guesses (see the evaluation).

## License

MIT
