import json
import os
import tempfile

os.environ["FITKOC_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")

from fastapi.testclient import TestClient  # noqa: E402

from app import llm, main  # noqa: E402

client = TestClient(main.app)


def test_tools_from_sqlite():
    t = main.tools
    assert t.kalori_hesapla("erkek", 25, 180, 80, "orta", "koru")["gunluk_kalori"] == 2800
    prog = t.antrenman_programi_olustur(gun_sayisi=3, gunler=["salı", "perşembe", "cumartesi"], seviye="baslangic")
    assert list(prog["gunler"]) == ["salı", "perşembe", "cumartesi"]
    plan = t.beslenme_plani_olustur(2400, ogun_sayisi=3, diyet_tipi="vegan", haric_tut=["gluten"])
    assert "tofulu menemen" in plan["ogunler"]["kahvalti"] and "glutensiz" in plan["ogunler"]["kahvalti"]
    assert t.egzersiz_ara("sirt", seviye="ileri")[0]["seviye"] == "ileri"
    assert "hata" in t.run("olmayan_tool", {})


def test_render_and_parse():
    msgs = [{"role": "user", "content": "selam"},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "egzersiz_ara", "arguments": {"kas_grubu": "gogus"}}}]},
            {"role": "tool", "name": "egzersiz_ara", "content": "[]"}]
    p = llm.render_qwen(msgs, main.TOOL_SCHEMAS)
    assert p.endswith("<|im_start|>assistant\n")
    assert '<tool_call>\n{"name": "egzersiz_ara", "arguments": {"kas_grubu": "gogus"}}\n</tool_call><|im_end|>' in p
    assert "<|im_start|>user\n<tool_response>\n[]\n</tool_response><|im_end|>" in p
    content, calls = llm.parse('<tool_call>\n{"name": "kalori_hesapla", "arguments": {"yas": 20}}\n</tool_call>')
    assert content == "" and calls[0]["function"]["arguments"] == {"yas": 20}


def test_chat_end_to_end_with_fake_model(monkeypatch):
    """UI -> API -> model (faked) -> tool (real SQLite) -> model -> answer."""
    replies = iter([
        '<tool_call>\n{"name": "kalori_hesapla", "arguments": {"cinsiyet": "erkek", "yas": 25, "boy_cm": 180, '
        '"kilo_kg": 80, "aktivite": "orta", "hedef": "koru"}}\n</tool_call>',
        "Günde yaklaşık 2800 kalori kanka.",
    ])

    async def fake_generate(prompt, client=None):
        return next(replies)

    monkeypatch.setattr(llm, "generate", fake_generate)
    r = client.post("/api/chat", json={"messages": [{"role": "user", "content": "erkek 25 180 80 orta koru"}]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["trace"][0]["tool"] == "kalori_hesapla"
    assert body["trace"][0]["result"]["gunluk_kalori"] == 2800
    assert body["answer"].startswith("Günde yaklaşık 2800")
    assert [m["role"] for m in body["messages"]] == ["assistant", "tool", "assistant"]
    row = main.con.execute("SELECT tool_calls_json FROM chat_log ORDER BY id DESC").fetchone()
    assert json.loads(row[0])[0]["tool"] == "kalori_hesapla"


def test_rejects_non_user_last_message():
    r = client.post("/api/chat", json={"messages": [{"role": "assistant", "content": "x"}]})
    assert r.status_code == 400
