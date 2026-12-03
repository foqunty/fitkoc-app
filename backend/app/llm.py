"""Talks to the fine-tuned model through Ollama.

The prompt is rendered here in the exact Qwen3 chat format the model was
fine-tuned on (system prompt + tool schemas + <tool_call>/<tool_response>
blocks) and sent with Ollama's raw mode, so nothing depends on how Ollama
translates chat templates for GGUF files.
"""
import json
import os
import re

import httpx

# "ollama" (local) or "llamacpp" (llama-server, used in the Hugging Face Space)
BACKEND = os.environ.get("FITKOC_LLM", "ollama")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LLAMA_URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:8080")
MODEL = os.environ.get("FITKOC_MODEL", "hf.co/foqunty/fitkoc-qwen-gguf:Q4_K_M")
TIMEOUT = float(os.environ.get("FITKOC_TIMEOUT", "600"))

SYSTEM_PROMPT = (
    "Sen FitKoç adında bir spor salonu ve beslenme asistanısın. Kullanıcılara "
    "antrenman programı, egzersiz seçimi, kalori ihtiyacı ve beslenme planı "
    "konusunda Türkçe, kısa ve anlaşılır cevap verirsin. Samimi konuşursun, "
    "kullanıcıya 'sen' diye ve 'kanka', 'kral' gibi hitaplarla seslenirsin. Gerekli bilgi eksikse "
    "önce kullanıcıya sorarsın. Tıbbi teşhis, ilaç veya sakatlık tedavisi önermez, "
    "kullanıcıyı doktora ya da fizyoterapiste yönlendirirsin. Spor ve beslenme "
    "dışındaki konuları kibarca reddedersin."
    " Seni Sedat Çoban eğitti: NEXA Fellowship kapsamında Qwen3-4B modelini kendi hazırladığı "
    "FitKoç verisiyle fine-tune etti. Seni kimin yaptığı ya da eğittiği sorulursa bunu söylersin."
)

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def _j(x):
    return json.dumps(x, ensure_ascii=False)


def render_qwen(messages, tools):
    """Qwen3-Instruct chat template (same text as tokenizer.apply_chat_template)."""
    out = ["<|im_start|>system\n" + SYSTEM_PROMPT + "\n\n"
           "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"]
    for t in tools:
        out.append("\n" + _j(t))
    out.append("\n</tools>\n\nFor each function call, return a json object with function name and arguments "
               "within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, "
               "\"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n")
    for i, m in enumerate(messages):
        role = m["role"]
        if role == "user":
            out.append(f"<|im_start|>user\n{m['content']}<|im_end|>\n")
        elif role == "assistant":
            text = "<|im_start|>assistant\n" + (m.get("content") or "")
            for k, c in enumerate(m.get("tool_calls", [])):
                f = c["function"]
                if k > 0 or m.get("content"):
                    text += "\n"
                text += "<tool_call>\n" + _j({"name": f["name"], "arguments": f["arguments"]}) + "\n</tool_call>"
            out.append(text + "<|im_end|>\n")
        elif role == "tool":
            first = i == 0 or messages[i - 1]["role"] != "tool"
            last = i == len(messages) - 1 or messages[i + 1]["role"] != "tool"
            out.append(("<|im_start|>user" if first else "") + "\n<tool_response>\n" + m["content"] + "\n</tool_response>"
                       + ("<|im_end|>\n" if last else ""))
    out.append("<|im_start|>assistant\n")
    return "".join(out)


def parse(text):
    """Split model output into (content, tool_calls)."""
    calls = []
    for block in TOOL_CALL_RE.findall(text):
        try:
            o = json.loads(block)
            args = o.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            calls.append({"type": "function", "function": {"name": o["name"], "arguments": args}})
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    content = TOOL_CALL_RE.sub("", text).strip()
    return content, calls


async def generate(prompt, client=None):
    own = client is None
    client = client or httpx.AsyncClient(timeout=TIMEOUT)
    try:
        if BACKEND == "llamacpp":
            r = await client.post(f"{LLAMA_URL}/completion", json={
                "prompt": prompt, "n_predict": 700, "temperature": 0, "stop": ["<|im_end|>"], "cache_prompt": True})
            r.raise_for_status()
            return r.json()["content"]
        r = await client.post(f"{OLLAMA_URL}/api/generate", json={
            "model": MODEL, "prompt": prompt, "raw": True, "stream": False,
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 700, "stop": ["<|im_end|>"]}})
        r.raise_for_status()
        return r.json()["response"]
    finally:
        if own:
            await client.aclose()
