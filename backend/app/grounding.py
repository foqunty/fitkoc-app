"""Keep made-up values out of tool calls and answers.

The fine-tuned model sometimes fills a field the user never gave ("kilo vermek istiyorum" ->
kalori_hesapla with an invented age, height and weight) or writes numbers no tool returned. The
model cannot be retrained before the deadline, so the app checks every call and answer against
the conversation. The value check is the same as scripts/eval_toolcall.py (invented_args) in
fitkoc-finetune, where it is used to count invented values.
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


def check_call(name, args, schema, msgs):
    """(args to run, list of missing required fields, note).
    A required value nobody gave -> the call is not run and the model is told to ask.
    An optional value nobody gave (seans_dakika, ogun_sayisi, days) -> left out, the tool's default is used."""
    props = schema["parameters"].get("properties", {})
    required = set(schema["parameters"].get("required", []))
    nums = context_numbers(msgs)
    user_text = fold(" ".join(m.get("content") or "" for m in msgs if m["role"] == "user"))
    out, missing, dropped = dict(args), [], []
    for k, v in args.items():
        t = props.get(k, {}).get("type")
        bad = False
        if t in ("integer", "number") and isinstance(v, (int, float)) and not isinstance(v, bool):
            bad = not _grounded(v, nums)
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
