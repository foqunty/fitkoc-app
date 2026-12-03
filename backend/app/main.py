"""FitCoach API: UI -> this API -> fine-tuned model (Ollama) <-> tools (SQLite)."""
import json
import logging
import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import llm
from .db import SEED, connect
from .tools import Tools

app = FastAPI(title="FitCoach API")
# the dev UI and the portfolio site (foqunty.github.io) may call the API from another origin
ORIGINS = os.environ.get("FITKOC_ORIGINS", "http://localhost:5173,https://foqunty.github.io").split(",")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

con = connect()
tools = Tools(con)
TOOL_SCHEMAS = json.loads((SEED / "tools.json").read_text(encoding="utf-8"))
MAX_ROUNDS = 4
log = logging.getLogger("fitkoc")


class Message(BaseModel):
    role: str
    content: str | None = None
    tool_calls: list[dict] | None = None
    name: str | None = None


class ChatRequest(BaseModel):
    messages: list[Message] = Field(..., description="Conversation so far, ending with the user's message")


@app.get("/api/health")
async def health():
    return {"ok": True, "model": llm.MODEL}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """One user turn: let the model call tools (up to MAX_ROUNDS) and return its answer."""
    history = [m.model_dump(exclude_none=True) for m in req.messages]
    if not history or history[-1]["role"] != "user":
        raise HTTPException(400, "last message must be from the user")
    start, new_messages, trace = time.time(), [], []
    try:
        for _ in range(MAX_ROUNDS):
            raw = await llm.generate(llm.render_qwen(history + new_messages, TOOL_SCHEMAS))
            content, calls = llm.parse(raw)
            if not calls:
                new_messages.append({"role": "assistant", "content": content})
                break
            msg = {"role": "assistant", "tool_calls": calls}
            if content:
                msg["content"] = content
            new_messages.append(msg)
            for c in calls:
                f = c["function"]
                result = tools.run(f["name"], f["arguments"])
                trace.append({"tool": f["name"], "arguments": f["arguments"], "result": result})
                new_messages.append({"role": "tool", "name": f["name"], "content": json.dumps(result, ensure_ascii=False)})
        else:
            new_messages.append({"role": "assistant", "content": "Kanka bir şeyler ters gitti, tekrar dener misin?"})
    except Exception as e:  # Ollama down, model missing ...
        log.exception("model call failed")
        raise HTTPException(502, "Model şu an cevap veremiyor. Ollama açık mı?") from e

    answer = new_messages[-1].get("content", "")
    ms = int((time.time() - start) * 1000)
    con.execute("INSERT INTO chat_log (user_message, tool_calls_json, answer, model, ms) VALUES (?,?,?,?,?)",
                (history[-1]["content"], json.dumps(trace, ensure_ascii=False), answer, llm.MODEL, ms))
    con.commit()
    return {"answer": answer, "messages": new_messages, "trace": trace, "model": llm.MODEL, "ms": ms}


@app.get("/api/exercises")
async def exercises(kas_grubu: str, ekipman: str | None = None, seviye: str | None = None):
    """Direct access to the exercise table (used by the UI's quick search)."""
    return tools.egzersiz_ara(kas_grubu, ekipman, seviye)


# Serve the built UI (frontend/dist) from the same port, so one URL runs everything.
DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="ui")
