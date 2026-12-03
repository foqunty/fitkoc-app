"""Keep made-up values out of tool calls and answers.

The fine-tuned model sometimes fills a field the user never gave ("kilo vermek istiyorum" ->
kalori_hesapla with an invented age, height and weight) or writes numbers no tool returned. The
model cannot be retrained before the deadline, so the app checks every call and answer against
the conversation. Age, height, weight, days per week, meals, minutes and calories must be given for
that field ("42 yaşında, 70 kilo"; a bare "25" counts only as the answer to the coach's question about
it), so "3 yıldır spor yapıyorum" is not 3 days a week and a swapped age and weight is caught. This is
stricter than the scorer in fitkoc-finetune (scripts/eval_toolcall.py, invented_args), which only asks
whether the number appears anywhere in the conversation.
Allergies and foods the user cannot eat are read from the user's own messages, so a call that forgets
them still gets them (see user_restrictions).
"""
import re

_TR = str.maketrans("çğıöşüÇĞİÖŞÜâî", "cgiosuCGIOSUai")
_WORDS = {"bir": 1, "iki": 2, "uc": 3, "dort": 4, "bes": 5, "alti": 6, "yedi": 7, "sekiz": 8, "dokuz": 9, "on": 10,
          "yarim": 0.5}
_DAYS = ("pazartesi", "sali", "carsamba", "persembe", "cuma(?!rtesi)", "cumartesi", "pazar(?!tesi)")
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
_SEX = r"\b(erke[kg]|kadi[nm]|kiz|bayan|bay\b|adam|oglan)"
LABELS = {"yas": "yaş", "boy_cm": "boy", "kilo_kg": "kilo", "gun_sayisi": "haftada kaç gün",
          "gunluk_kalori": "günlük kalori hedefi", "cinsiyet": "cinsiyet"}


def fold(s):
    return (s or "").translate(_TR).lower()


def context_numbers(msgs):
    """Numbers the conversation gave (user messages, tool results, the coach's earlier text),
    plus 1,80 m -> 180 cm, 1 saat -> 60 dk and the number of weekdays named in one message."""
    nums = set()
    for m in msgs:
        if m["role"] not in ("user", "tool", "assistant"):
            continue
        text = fold(m.get("content") or "")
        days = {d for d in _DAYS if re.search(rf"\b{d}", text)}
        if days:
            nums.add(float(len(days)))
        for tok in _NUM_RE.findall(text):
            nums.add(float(tok.replace(",", ".")))
            if re.fullmatch(r"\d+[.]\d{3}", tok):
                nums.add(float(tok.replace(".", "")))
        for w in re.findall(r"[a-z]+", text):
            if w in _WORDS:
                nums.add(float(_WORDS[w]))
        for n in list(nums):
            if 1 < n < 2.5:
                nums.add(round(n * 100))
        for a, b in re.findall(r"(\d+(?:[.,]\d+)?|bir|iki|uc|yarim)\s*(bucuk)?\s*saat", text):
            h = float(_WORDS.get(a, 0) or a.replace(",", ".")) + (0.5 if b else 0)
            nums.add(round(h * 60))
    return nums


def _grounded(v, nums):
    return float(v) in nums or (v >= 100 and any(abs(n - v) <= 0.03 * v for n in nums))


# ---- numbers bound to their field -------------------------------------------------------------
_FIELDS = {"yas": "yas", "boy_cm": "boy", "kilo_kg": "kilo", "gun_sayisi": "gun", "ogun_sayisi": "ogun",
           "seans_dakika": "dk", "gunluk_kalori": "kcal"}
_ASKED = {"yas": r"\byas", "boy": r"\bboy", "kilo": r"\bkilo", "gun": r"\bgun|\bkac (gun|kez)|haftada",
          "ogun": r"\bogun", "dk": r"dakika|\bsure|\bne kadar", "kcal": r"kalori|kcal"}
_OWN = ("yasim", "boyum", "kilom", "haftada")
_PREV = {"haftada": "gun", "yasim": "yas", "yas": "yas", "boyum": "boy", "boy": "boy", "kilom": "kilo", "kilo": "kilo"}


def _label(w):
    """The field a unit word after a number gives it, "other" for units of something else, None for plain words."""
    if w.startswith("kilomet"):
        return "other"
    if w.startswith("yas"):
        return "yas"
    if w.startswith("boy") or w in ("cm", "santim", "santimetre", "metre", "m"):
        return "boy"
    if w.startswith("kilo") or w in ("kg", "kilogram"):
        return "kilo"
    if w.startswith("ogun"):
        return "ogun"
    if w.startswith("gun") or w in ("kez", "defa", "sefer", "kere", "antrenman", "seans", "gece"):
        return "gun"
    if w in ("dk", "dakika", "dakikalik", "dakikada", "saat", "saatlik") or w.startswith("dakika"):
        return "dk"
    if w.startswith("kalori") or w in ("kcal", "kkal"):
        return "kcal"
    if w.startswith(("yil", "sene", "ay", "hafta", "adim", "km", "set", "tekrar", "litre", "bardak")):
        return "other"
    return None


def field_values(msgs):
    """{field: set of values} the user gave for that field."""
    out = {f: set() for f in _ASKED}
    last_coach = ""
    for m in msgs:
        if m["role"] == "assistant":
            last_coach = fold(m.get("content") or "")
            continue
        if m["role"] != "user":
            continue
        text = fold(m.get("content") or "")
        days = {d for d in _DAYS if re.search(rf"\b{d}", text)}
        if days:
            out["gun"].add(float(len(days)))
        toks = [(mt.group(0), mt.start(), mt.end()) for mt in re.finditer(r"\d+(?:[.,]\d+)?|[a-z]+", text)]
        asked = [f for f, pat in _ASKED.items() if re.search(pat, last_coach)]
        for i, (tok, st, en) in enumerate(toks):
            if tok[0].isdigit():
                v = float(tok.replace(",", "."))
                if re.fullmatch(r"\d+[.]\d{3}", tok):
                    v = float(tok.replace(".", ""))
            elif tok in _WORDS and tok != "bir":
                v = float(_WORDS[tok])
            else:
                continue
            nxt = toks[i + 1] if i + 1 < len(toks) and toks[i + 1][1] - en <= 2 else None
            if nxt and nxt[0] == "bucuk" and i + 2 < len(toks):
                v, nxt = v + 0.5, toks[i + 2]
            prev = toks[i - 1][0] if i > 0 and st - toks[i - 1][2] <= 3 else ""
            colon = i > 0 and ":" in text[toks[i - 1][2]:st]
            field = _PREV.get(prev) if prev in _OWN or colon else None  # "boyum 180 kilom 80", "yaş: 30"
            if field is None:
                field = _label(nxt[0]) if nxt and not nxt[0][0].isdigit() else None
            if field is None:
                field = _PREV.get(prev)
            if field == "boy" and v < 3:
                v = round(v * 100)
            if field == "dk" and nxt and nxt[0].startswith("saat"):
                v = round(v * 60)
            if field and field != "other":
                out[field].add(v)
            elif field is None:  # a bare number answers the coach's last question
                for f in asked:
                    out[f].add(round(v * 100) if f == "boy" and v < 3 else v)
    return out


def check_call(name, args, schema, msgs):
    """(args to run, list of missing required fields, note).
    A required value nobody gave -> the call is not run and the model is told to ask.
    An optional value nobody gave (seans_dakika, ogun_sayisi, days) -> left out, the tool's default is used."""
    props = schema["parameters"].get("properties", {})
    required = set(schema["parameters"].get("required", []))
    nums = context_numbers(msgs)
    given = field_values(msgs)
    tool_nums = context_numbers([m for m in msgs if m["role"] == "tool"])
    user_text = fold(" ".join(m.get("content") or "" for m in msgs if m["role"] == "user"))
    out, missing, dropped = dict(args), [], []
    for k, v in args.items():
        t = props.get(k, {}).get("type")
        bad = False
        if t in ("integer", "number") and isinstance(v, (int, float)) and not isinstance(v, bool):
            f = _FIELDS.get(k)
            if f is None:
                bad = not _grounded(v, nums)
            elif f == "kcal":  # a calorie target may also come from kalori_hesapla's result
                bad = not _grounded(v, given[f] | tool_nums)
            else:
                bad = not _grounded(v, given[f])
        elif k == "gunler" and isinstance(v, list):
            bad = any(not re.search(rf"\b{fold(d)[:4]}", user_text) for d in v if isinstance(d, str))
        elif k == "cinsiyet":
            bad = not re.search(_SEX, user_text)
        if bad:
            if k in required:
                missing.append(k)
            else:
                out.pop(k)
                dropped.append(k)
    note = None
    if missing:
        note = "çalıştırılmadı, kullanıcı vermedi: " + ", ".join(LABELS.get(k, k) for k in missing)
    elif dropped:
        note = "kullanıcının vermediği alanlar çıkarıldı: " + ", ".join(dropped)
    return out, missing, note


def missing_result(missing):
    return {"hata": "Kullanıcı şu bilgileri vermedi: " + ", ".join(LABELS.get(k, k) for k in missing)
            + ". Değer uydurma; önce kullanıcıya sor."}


_UNIT = r"\s*(k?cal|kkal|kalori|g|gr|gram)\b"


def unsupported_numbers(answer, msgs):
    """Calories and grams in the final answer that no user message or tool result contains."""
    nums = context_numbers([m for m in msgs if m["role"] in ("user", "tool")])
    out = []
    for m in re.finditer(r"(?<![\d.,])(\d{1,3}(?:[.,]\d{3})+|\d+)" + _UNIT, answer or "", re.I):
        v = float(re.sub(r"[.,]", "", m.group(1)))
        if v >= 10 and not _grounded(v, nums):
            out.append(m.group(0).strip())
    # "2000 civarında da olur": calorie-sized numbers without a unit, in an answer about calories
    if re.search(r"kalori|kcal|kkal", fold(answer)):
        for m in re.finditer(r"(?<![\d.,])(\d{1,2}[.,]\d{3}|\d{4})(?![\d.,]*\s*(k?cal|kkal|kalori|g|gr|gram|adim|adım|m|km|dk|sn)\b)", answer or "", re.I):
            v = float(re.sub(r"[.,]", "", m.group(1)))
            if 500 <= v <= 6000 and not _grounded(v, nums):
                out.append(m.group(0).strip())
    return out


def calorie_gap_note(answer, result):
    """The nutrition tool picks the closest stored plan; when it is more than 10 % off the target and the
    answer does not give the plan's calories, the user should still learn it."""
    if not isinstance(result, dict) or "ogunler" not in result:
        return None
    t, y = result.get("hedef_kalori"), result.get("yaklasik_kalori")
    if not t or not y or abs(y - t) <= 0.10 * t:
        return None
    forms = {str(y), f"{y:,}".replace(",", ".")}
    if any(re.search(rf"(?<![\d.,]){re.escape(f)}(?![\d])", answer or "") for f in forms):
        return None
    side = "fazla" if y > t else "az"
    return (f"Bu plan yaklaşık {y} kcal, hedefin {t} kcal: günde yaklaşık {abs(y - t)} kcal {side}. "
            + ("Porsiyonları biraz küçült." if y > t else "Bir ara öğün ekle ya da porsiyonları biraz büyüt."))


# ---- allergies and foods the user cannot eat --------------------------------------------------
_EXTRA_SYN = {"ceviz": "kuruyemiş", "kaju": "kuruyemiş", "fistik": "kuruyemiş", "somon": "balık", "ton balig": "balık",
              "colyak": "gluten", "glut": "gluten", "sut": "süt", "laktoz": "laktoz", "yumurta": "yumurta",
              "balik": "balık", "kuruyemis": "kuruyemiş", "soya": "soya", "tofu": "soya", "gluten": "gluten"}
_CUE = (r"alerj|yiyemi|yiyemem|yemiyorum|yemem\b|icemi|icmiyorum|icemem|dokunuyor|intolerans|hassasiyet|colyak"
        r"|olmasin|olmamali|istemiyorum|haric|kacin|uzak dur|yasak")
_NEG = r"(alerj\w*|intolerans\w*|hassasiyet\w*)\s+(yok|degil)\w*"
_NOT_FOOD = {"bir", "bi", "ciddi", "gida", "besin", "hafif", "agir", "cok", "biraz", "asiri", "da", "de", "ve", "ilac",
             "polen", "toz", "kedi", "kopek", "ari", "penisilin", "bahar", "mevsimsel", "deri", "lateks", "gunes",
             "yun", "akar", "ev", "bazi", "baska", "hic", "her", "seye", "sey", "o", "bu", "sadece", "bende", "benim"}


def _lower_tr(s):
    return (s or "").replace("I", "ı").replace("İ", "i").lower()


def user_restrictions(msgs, synonyms):
    """(known restrictions, unknown allergens) the user's own messages name in an allergy context:
    "soya alerjim var", "süt içemiyorum", "glutensiz", "çölyak", not "süt alerjim yok".
    synonyms: word -> canonical restriction (the tool's table)."""
    syn = {fold(k): v for k, v in synonyms.items()}
    syn.update(_EXTRA_SYN)
    words = sorted(syn, key=len, reverse=True)
    known, unknown = [], []
    for m in msgs:
        if m["role"] != "user":
            continue
        for sent in re.split(r"[.!?;\n]|\bama\b|\bfakat\b", _lower_tr(m.get("content"))):
            f = re.sub(_NEG, " ", fold(sent))
            cue = re.search(_CUE, f)
            taken = []
            for w in words:
                for mt in re.finditer(rf"\b{re.escape(w)}", f):
                    if any(a <= mt.start() < b for a, b in taken):
                        continue
                    taken.append((mt.start(), mt.end()))
                    if cue or re.match(r"\w*?(siz|suz)\b", f[mt.end():]):
                        if syn[w] not in known:
                            known.append(syn[w])
            if "alerj" not in f:
                continue
            for mt in re.finditer(r"(\w+)\s+alerj", sent):  # "susam alerjim var": the tool will refuse a menu
                w = mt.group(1)
                if fold(w) in _NOT_FOOD or any(fold(w).startswith(x) for x in words):
                    continue
                if re.search(r"[^aeıioöuü][ae]$", w) and len(w) > 4:  # dative: susama -> susam, çileğe -> çilek
                    w = w[:-1]
                elif re.search(r"[aeıioöuü]y[ae]$", w):  # elmaya -> elma
                    w = w[:-2]
                w = re.sub("ğ$", "k", w)
                if w not in unknown:
                    unknown.append(w)
    return known, unknown
