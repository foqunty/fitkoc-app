# FitCoach App

A Turkish gym and nutrition assistant that runs on **my own fine-tuned model**. You chat with it, it decides when to call a tool (workout program, exercise search, calorie calculator, meal plan), the backend runs the tool against a SQLite database and the model answers with the real result.

The model is Qwen3-4B-Instruct fine-tuned with Unsloth on my FitCoach tool-calling dataset — data, training and evaluation (base vs fine-tuned) are in [fitkoc-finetune](https://github.com/foqunty/fitkoc-finetune#results).

**▶ Live app: [pin-hopefully-rankings-sage.trycloudflare.com](https://pin-hopefully-rankings-sage.trycloudflare.com)**. It runs on my laptop through a Cloudflare tunnel, so it works only while the laptop is on, and the address changes when the tunnel restarts. The current address is always on the [portfolio page](https://foqunty.github.io/#/fine-tune).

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
ollama pull hf.co/foqunty/fitkoc-qwen-v4-gguf:Q4_K_M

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

## Live demo: why Cloudflare Tunnel

The live demo runs on my laptop and is shared with a [Cloudflare quick tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-apps/do-more-with-tunnels/trycloudflare/) (`./start.sh --share`). I chose this because the project has a zero-cost rule and the model needs about 4–5 GB of RAM:

- **Free app hosts are too small.** Render, Railway, Vercel and Koyeb free tiers give 512 MB–1 GB of RAM; the 2.5 GB GGUF does not fit.
- **Free cloud VMs ask for a credit card** (Oracle, Google Cloud, AWS), which I did not want to use.
- **Hugging Face Spaces that run code need a paid plan.** Only static Spaces are free; Docker and Gradio Spaces require PRO. A ready Docker setup for a paid Space is in [`space/`](space/) (llama.cpp on CPU).
- **A quick tunnel needs no account and no open ports.** The model keeps running on my Mac with Ollama (3–10 s per answer on an M4) and Cloudflare forwards HTTPS requests to it.

Trade-offs: the link only works while my laptop is on and `start.sh --share` is running, and it changes every time the tunnel restarts. The portfolio page reads the current link from a file only I can publish, so nobody can point it at another server.

## API

| Method | Path | |
|---|---|---|
| `GET` | `/api/health` | backend status and model name |
| `POST` | `/api/chat` | `{"messages": [...]}` → `{"answer", "trace", "messages", "answer_warnings", "ms"}` |
| `GET` | `/api/exercises?kas_grubu=sirt&seviye=orta` | direct exercise search |

## Checks around the model

The 4B model still makes things up sometimes, and there is no time to retrain it before the deadline, so the backend checks each step (`backend/app/grounding.py`, `main.py`):

- **Invented required values** (age, height, weight, sex, days per week, calorie target that the user never gave for that field; "3 yıldır" is not 3 days a week, "42 yaşında, 70 kilo" swapped is not run, a bare "25" counts only as the answer to the coach's question): the tool is not run. The model gets "the user did not give X, ask first", and asks. Example: "Kas yapmak istiyorum, program lazım" → the model sent `gun_sayisi=4`, the call was blocked, and the answer was "Haftada kaç gün gidebilirsin?".
- **Invented optional values** (session length, meal count, weekdays): left out, so the tool uses its default.
- **Diet the user named**: "Veganım" without `diyet_tipi=vegan` in the call → it is added.
- **Allergies the user wrote**: "Veganım, soya alerjim var" with no `haric_tut` in the call used to give tofu menemen. Every restriction the user names in an allergy context ("alerjim var", "içemiyorum", "intolerans", "çölyak", "glutensiz"; not "alerjim yok" or "polen alerjisi") is added, and an unknown food allergen ("susama alerjim var") is added too, so the tool refuses the menu.
- **Allergies**: milk, lactose, egg, gluten, fish, nuts, soy, vegetarian and vegan are swapped out of the menu. For any other allergen, or a conflict that can't be fixed, the tool returns no menu, and the chat shows the tool's warning instead of the model's answer.
- **Numbers in the answer**: calories or grams that are in no user message or tool result (also "2000 civarında" without a unit) are shown as a warning under the answer.
- **Plan far from the target**: when the stored plan is more than 10 % off the calorie target and the answer doesn't say so, a note gives the difference.

These are app checks, not something the model learned. The real fix is more training data (see `docs/v4_data_plan.md` in fitkoc-finetune).

## Demo

Live app: [pin-hopefully-rankings-sage.trycloudflare.com](https://pin-hopefully-rankings-sage.trycloudflare.com) (while my laptop is on). Portfolio page with the evaluation and a chat box: [foqunty.github.io/#/fine-tune](https://foqunty.github.io/#/fine-tune)

## Limitations

- Not medical advice: the model is trained to send injury, medication and illness questions to a doctor.
- Runs locally; a 4B model on a laptop answers in a few seconds per turn. `./start.sh --share` gives a temporary public link while the laptop is on.
- The app runs **v4** (trained 2026-12-03 on the app's system prompt). v4 makes fewer unnecessary calls than v3 (26/79 vs 32/79 on the hand-written test set, base 5/79) but still sometimes calls a tool before asking and fills the gap with guesses (live: "program lazım" → `gun_sayisi: 4`). The checks above stop those calls, but the model itself still tries. v3 is still on Hugging Face: `FITKOC_MODEL=hf.co/foqunty/fitkoc-qwen-gguf:Q4_K_M ./start.sh`.

## License

MIT
