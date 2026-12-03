"""FitCoach API: UI -> this API -> fine-tuned model (Ollama) <-> tools (SQLite)."""
import json
import re
import logging
import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import grounding, llm
from .db import SEED, connect
from .tools import Tools

app = FastAPI(title="FitCoach API")
# the dev UI and the portfolio site (foqunty.github.io) may call the API from another origin
ORIGINS = os.environ.get("FITKOC_ORIGINS", "http://localhost:5173,https://foqunty.github.io").split(",")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

con = connect()
tools = Tools(con)
TOOL_SCHEMAS = json.loads((SEED / "tools.json").read_text(encoding="utf-8"))
SCHEMA_BY_NAME = {t["function"]["name"]: t["function"] for t in TOOL_SCHEMAS}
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


_DIET_WORDS = {"vegan": r"\bvegan", "vejetaryen": r"\bvejetaryen|\bvejeteryan"}


def diet_guard(name, args, history):
    """The model sometimes leaves out diyet_tipi although the user said "veganım" (and then calls the
    meat menu vegan). If the user's own messages name exactly one diet type, not negated, and the call
    has none, add it. Returned as a note so the UI shows that the app, not the model, set it."""
    if name != "beslenme_plani_olustur" or args.get("diyet_tipi") not in (None, "", "normal"):
        return args, None
    text = " ".join(m.get("content") or "" for m in history if m["role"] == "user").lower()
    found = [d for d, pat in _DIET_WORDS.items()
             if re.search(pat, text) and not re.search(rf"({pat})\w*\s+değil", text)]
    if len(found) != 1:
        return args, None
    return dict(args, diyet_tipi=found[0]), f"diyet_tipi={found[0]} uygulama ekledi (kullanıcı mesajında geçiyor, model göndermedi)"


SYNONYMS = json.loads((SEED / "beslenme_planlari.json").read_text(encoding="utf-8"))["esanlamlilar"]


def restriction_guard(name, args, history):
    """The model sometimes drops an allergy the user wrote ("Veganım, soya alerjim var" -> no haric_tut),
    and the menu then has tofu without any warning. Every restriction and unknown allergen the user named
    is added to haric_tut; an unknown one makes the tool refuse the menu."""
    if name != "beslenme_plani_olustur":
        return args, None
    known, unknown = grounding.user_restrictions(history, SYNONYMS)
    have = list(args.get("haric_tut") or [])
    canon = {SYNONYMS.get(h.strip().lower(), h.strip().lower()) for h in have if isinstance(h, str)}
    canon |= {grounding.fold(c) for c in canon}
    add = [k for k in known + unknown if k not in canon and grounding.fold(k) not in canon]
    if not add:
        return args, None
    return dict(args, haric_tut=have + add), ("haric_tut += " + ", ".join(add)
                                               + " uygulama ekledi (kullanıcı mesajında geçiyor, model göndermedi)")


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
                args, note = diet_guard(f["name"], f["arguments"], history)
                notes = [note] if note else []
                args, note = restriction_guard(f["name"], args, history)
                notes += [note] if note else []
                schema = SCHEMA_BY_NAME.get(f["name"])
                missing = []
                if schema:
                    args, missing, gnote = grounding.check_call(f["name"], args, schema, history + new_messages)
                    notes += [gnote] if gnote else []
                f["arguments"] = args  # the model's context shows the call that really ran
                result = grounding.missing_result(missing) if missing else tools.run(f["name"], args)
                trace.append({"tool": f["name"], "arguments": args, "result": result,
                              **({"guard": "; ".join(notes)} if notes else {})})
                new_messages.append({"role": "tool", "name": f["name"], "content": json.dumps(result, ensure_ascii=False)})
        else:
            new_messages.append({"role": "assistant", "content": "Kanka bir şeyler ters gitti, tekrar dener misin?"})
    except Exception as e:  # Ollama down, model missing ...
        log.exception("model call failed")
        raise HTTPException(502, "Model şu an cevap veremiyor. Ollama açık mı?") from e

    answer = new_messages[-1].get("content", "")
    withheld = [t["result"] for t in trace if isinstance(t["result"], dict) and t["result"].get("kisitlara_uygun") is False]
    if withheld:  # no menu came back: show the tool's own explanation, not a text the model may fill with guesses
        answer = withheld[-1]["uyari"]
        new_messages[-1] = {"role": "assistant", "content": answer}
    answer_warnings = [] if withheld else [
        "Bu cevaptaki şu değerler ne senin mesajında ne de araç sonucunda var, dikkate alma: " + ", ".join(nums)
        for nums in [grounding.unsupported_numbers(answer, history + new_messages)] if nums]
    answer_warnings += [n for t in trace if t["tool"] == "beslenme_plani_olustur"
                        for n in [grounding.calorie_gap_note(answer, t["result"])] if n]
    ms = int((time.time() - start) * 1000)
    con.execute("INSERT INTO chat_log (user_message, tool_calls_json, answer, model, ms) VALUES (?,?,?,?,?)",
                (history[-1]["content"], json.dumps(trace, ensure_ascii=False), answer, llm.MODEL, ms))
    con.commit()
    return {"answer": answer, "messages": new_messages, "trace": trace, "model": llm.MODEL, "ms": ms,
            "answer_warnings": answer_warnings}


@app.get("/api/exercises")
async def exercises(kas_grubu: str, ekipman: str | None = None, seviye: str | None = None):
    """Direct access to the exercise table (used by the UI's quick search)."""
    return tools.egzersiz_ara(kas_grubu, ekipman, seviye)


# Serve the built UI (frontend/dist) from the same port, so one URL runs everything.
DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="ui")
