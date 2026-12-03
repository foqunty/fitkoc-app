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


def test_diet_restrictions_hold_together():
    """Egg -> curd cheese used to break a milk allergy; vegan + egg had the same bug."""
    from app.restrictions import kisit_ihlalleri
    t = main.tools
    for kcal, diet, excl in ((2450, "normal", ["süt", "yumurta"]), (2450, "vegan", ["yumurta"]),
                             (1900, "vejetaryen", ["yumurta"]), (2450, "vegan", ["laktoz"])):
        plan = t.beslenme_plani_olustur(kcal, diyet_tipi=diet, haric_tut=excl)
        text = " ".join(plan["ogunler"].values())
        assert kisit_ihlalleri(text, excl + ([diet] if diet != "normal" else [])) == [], (diet, excl, text)
        assert "kisitlara_uygun" not in plan


def test_same_results_as_training_data():
    """Every tool call of the training data gives its recorded result (needs the fitkoc-finetune checkout)."""
    import pathlib
    import pytest
    data = pathlib.Path(os.environ.get("FITKOC_FINETUNE", pathlib.Path(__file__).resolve().parents[3] / "fitkoc-finetune")) / "data" / "sentetik.jsonl"
    if not data.exists():
        pytest.skip("fitkoc-finetune checkout not found")
    n = 0
    for line in data.read_text(encoding="utf-8").splitlines():
        msgs = json.loads(line)["messages"]
        for i, m in enumerate(msgs):
            calls = m.get("tool_calls") or []
            results = [x for x in msgs[i + 1:i + 1 + len(calls)] if x["role"] == "tool"]
            for c, r in zip(calls, results):
                f = c["function"]
                assert main.tools.run(f["name"], f["arguments"]) == json.loads(r["content"]), f
                n += 1
    assert n == 217
