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


def test_soy_and_unknown_allergens():
    t = main.tools
    plan = t.beslenme_plani_olustur(2450, diyet_tipi="vegan", haric_tut=["soya"])
    assert "tofu" not in " ".join(plan["ogunler"].values())
    plan = t.beslenme_plani_olustur(2450, haric_tut=["susam"])
    assert "ogunler" not in plan and plan["kisitlara_uygun"] is False and "susam" in plan["uyari"]


def test_same_menus_as_python_tool():
    """SQLite tool == Python tool of the dataset repo for every diet and up to three restrictions."""
    import importlib.util
    import itertools
    import pathlib
    import pytest
    py = pathlib.Path(os.environ.get("FITKOC_FINETUNE", pathlib.Path(__file__).resolve().parents[3] / "fitkoc-finetune")) / "scripts" / "fitkoc_tools.py"
    if not py.exists():
        pytest.skip("fitkoc-finetune checkout not found")
    spec = importlib.util.spec_from_file_location("fitkoc_tools", py)
    T = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, str(py.parent))
    spec.loader.exec_module(T)
    keys = T.BILINEN_KISITLAR + ["susam"]
    for n in (1, 2, 3):
        for excl in itertools.combinations(keys, n):
            for diet in ("normal", "vejetaryen", "vegan"):
                for kcal, meals in ((1500, 4), (2450, 6), (3200, 2)):
                    assert main.tools.beslenme_plani_olustur(kcal, meals, diet, list(excl)) == \
                        T.beslenme_plani_olustur(kcal, meals, diet, list(excl)), (excl, diet, kcal)


def test_diet_guard_adds_the_diet_the_user_named():
    hist = [{"role": "user", "content": "Veganım, soya da yiyemiyorum. 2400 kalorilik plan yazar mısın?"}]
    args, note = main.diet_guard("beslenme_plani_olustur", {"gunluk_kalori": 2400, "haric_tut": ["soya"]}, hist)
    assert args["diyet_tipi"] == "vegan" and "uygulama ekledi" in note
    # not negated, not overridden, not for other tools
    assert main.diet_guard("beslenme_plani_olustur", {"gunluk_kalori": 2400},
                           [{"role": "user", "content": "vegan değilim"}])[1] is None
    assert main.diet_guard("beslenme_plani_olustur", {"gunluk_kalori": 2400, "diyet_tipi": "vejetaryen"}, hist)[1] is None
    assert main.diet_guard("kalori_hesapla", {}, hist)[1] is None


def test_invented_values_are_not_used(monkeypatch):
    """"Kilo vermek istiyorum" -> a call with a made-up age, height and weight is not run;
    the model is told to ask, and numbers in the answer that nobody gave are flagged."""
    from app import grounding
    schema = main.SCHEMA_BY_NAME["kalori_hesapla"]
    msgs = [{"role": "user", "content": "Kilo vermek istiyorum, kalorimi hesaplar mısın?"}]
    args = {"cinsiyet": "erkek", "yas": 25, "boy_cm": 175, "kilo_kg": 80, "aktivite": "orta", "hedef": "kilo_ver"}
    _, missing, note = grounding.check_call("kalori_hesapla", args, schema, msgs)
    assert set(missing) == {"cinsiyet", "yas", "boy_cm", "kilo_kg"} and "çalıştırılmadı" in note
    msgs = [{"role": "user", "content": "Erkeğim, 1,78 boyundayım, 19 yaşındayım, 85 kiloyum"}]
    assert grounding.check_call("kalori_hesapla", dict(args, yas=19, boy_cm=178, kilo_kg=85), schema, msgs)[1] == []
    # optional values nobody gave are dropped, the tool default is used
    out, missing, _ = grounding.check_call("antrenman_programi_olustur", {"gun_sayisi": 3, "seans_dakika": 45,
                                           "gunler": ["pazartesi", "çarşamba", "cuma"]},
                                           main.SCHEMA_BY_NAME["antrenman_programi_olustur"],
                                           [{"role": "user", "content": "haftada 3 gün gidebilirim"}])
    assert out == {"gun_sayisi": 3} and missing == []
    assert grounding.unsupported_numbers("2450 kalori, 120 g protein", [{"role": "tool", "content": '{"yaklasik_kalori": 2450}'}]) == ["120 g"]

    replies = iter([
        '<tool_call>\n{"name": "kalori_hesapla", "arguments": ' + json.dumps(args) + '}\n</tool_call>',
        "Yaşın, boyun ve kilon kaç kanka?",
    ])

    async def fake_generate(prompt, client=None):
        return next(replies)

    monkeypatch.setattr(llm, "generate", fake_generate)
    body = client.post("/api/chat", json={"messages": [{"role": "user", "content": "Kilo vermek istiyorum, kalorimi hesaplar mısın?"}]}).json()
    assert "hata" in body["trace"][0]["result"] and "gunluk_kalori" not in body["trace"][0]["result"]
    assert body["answer"].startswith("Yaşın")


def test_withheld_menu_answer_is_the_tool_text(monkeypatch):
    replies = iter(['<tool_call>\n{"name": "beslenme_plani_olustur", "arguments": {"gunluk_kalori": 2400, "haric_tut": ["susam"]}}\n</tool_call>',
                    "Kas dengesi: 2450 kalori, 120 g protein."])

    async def fake_generate(prompt, client=None):
        return next(replies)

    monkeypatch.setattr(llm, "generate", fake_generate)
    body = client.post("/api/chat", json={"messages": [{"role": "user", "content": "2400 kalorilik plan, susam alerjim var"}]}).json()
    assert body["answer"].startswith("Menü vermiyorum") and "120 g" not in body["answer"]


def test_calorie_gap_note():
    from app import grounding
    res = {"hedef_kalori": 2100, "yaklasik_kalori": 2450, "ogunler": {"kahvalti": "x"}}
    assert "350 kcal fazla" in grounding.calorie_gap_note("4 öğünlük planın kanka: ...", res)
    assert grounding.calorie_gap_note("Bu plan 2450 kcal, hedefin 2100.", res) is None
    assert grounding.calorie_gap_note("...", dict(res, hedef_kalori=2400)) is None


def test_calorie_numbers_without_a_unit_are_flagged():
    from app import grounding
    msgs = [{"role": "user", "content": "25 yaş erkek 180 cm 80 kg"}, {"role": "tool", "content": '{"gunluk_kalori": 2300}'}]
    ans = "Günlük kalorin 2300 kcal. Bu sayıyı biraz düşürebilirsin, 2000 civarında da olur."
    assert grounding.unsupported_numbers(ans, msgs) == ["2000"]
    assert grounding.unsupported_numbers("Günlük kalorin 2300 kcal, 10000 adım at.", msgs) == []
