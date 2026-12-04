"""Diet restriction check for the nutrition plan (same code as scripts/fitkoc_tools.py in fitkoc-finetune)."""
import re

# Every restriction as words that must not be left in the final menu. A substitution can bring in a
# food that breaks another restriction (egg -> curd cheese with a milk allergy, vegan + egg), so the
# finished menu is checked against all of them; a conflict gets a safe fallback or a clear warning.
_IZINLI = ["soya sütü", "bitkisel yoğurt", "badem sütü", "yulaf sütü", "mercimek köftesi"]  # not milk / not meat
_SUT = r"\b(süt|peynir|yoğurt|kefir|lor|ayran|tereyağ|krema)"
_YASAK = {
    "süt": _SUT,
    "laktoz": _SUT,
    "yumurta": r"\b(yumurta|omlet)",
    "gluten": r"\b(ekmek|bulgur|galeta|makarna|buğday)",
    "balık": r"\b(balık|somon|ton balığı)",
    "kuruyemiş": r"\b(badem|fındık|ceviz|fıstık|kaju)",
    "vejetaryen": r"\b(tavuk|balık|hindi|köfte|kıyma|et)\b",
    "soya": r"\b(soya|tofu|edamame)",
}
_YASAK["vegan"] = "|".join([_YASAK["vejetaryen"], _SUT, _YASAK["yumurta"], r"\bbal\b"])
_ON_EKLER = {"laktoz": r"laktozsuz \w+", "gluten": r"glutensiz \w+"}
_YEDEK = {  # safe replacement when the first substitution breaks another restriction
    "bol lorlu sebze kavurma": ["tofulu sebze kavurma (200 g tofu)", "nohutlu sebze kavurma (1 büyük kase nohut)"],
    "lorlu sebze kavurma": ["tofulu sebze kavurma (150 g tofu)", "nohutlu sebze kavurma (1 kase nohut)"],
    "150 g mercimek köftesi veya 2 yumurtalı omlet": "150 g mercimek köftesi",
    "laktozsuz yoğurt": "bitkisel yoğurt",
    "laktozsuz kefir": ["soya sütü", "yulaf sütü"],
    "laktozsuz peynir": "2 yemek kaşığı humus",
    "tofulu menemen (150 g tofu)": "nohutlu sebze kavurma (1 kase nohut)",
    "tofulu menemen (200 g tofu)": "nohutlu sebze kavurma (1 büyük kase nohut)",
    "tofulu sebze kavurma (150 g tofu)": "nohutlu sebze kavurma (1 kase nohut)",
    "tofulu sebze kavurma (200 g tofu)": "nohutlu sebze kavurma (1 büyük kase nohut)",
    "150 g mercimek köftesi veya 150 g tofu": "150 g mercimek köftesi",
    "soya sütü": "yulaf sütü",
}
BILINEN_KISITLAR = sorted(k for k in _YASAK if k not in ("vejetaryen", "vegan"))


def kisit_ihlalleri(metin, kisitlar):
    """[(restriction, word)] for every word in the text that a restriction forbids."""
    out = []
    for k in kisitlar:
        if k not in _YASAK:
            continue
        t = metin.lower()
        if k != "soya":
            for izinli in _IZINLI:
                t = t.replace(izinli, " ")
        if k in _ON_EKLER and k not in ("süt", "vegan"):
            t = re.sub(_ON_EKLER[k], " ", t)
        out += [(k, m.group(0)) for m in re.finditer(_YASAK[k], t)]
    return out


def _kisitlari_uygula(ogunler, kisitlar):
    """Fallbacks where a meal still breaks a restriction, then a warning for anything left."""
    if not kisitlar:
        return ogunler, []
    yeni = {}
    for ad, icerik in ogunler.items():
        if kisit_ihlalleri(icerik, kisitlar):
            for eski, adaylar in sorted(_YEDEK.items(), key=lambda kv: -len(kv[0])):
                if eski not in icerik:
                    continue
                guvenli = next((a for a in ([adaylar] if isinstance(adaylar, str) else adaylar)
                                if not kisit_ihlalleri(a, kisitlar)), None)
                if guvenli:
                    icerik = icerik.replace(eski, guvenli)
        yeni[ad] = icerik
    kalan = [f"{ad}: {w} ({k})" for ad, icerik in yeni.items() for k, w in kisit_ihlalleri(icerik, kisitlar)]
    return yeni, kalan
