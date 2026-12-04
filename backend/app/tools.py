"""The four FitCoach tools, backed by SQLite (app/db.py).

Same behaviour as scripts/fitkoc_tools.py in the dataset repo, so the model sees
the same kind of results it was trained on.
"""
import json
import re

from .restrictions import _YASAK, BILINEN_KISITLAR, _kisitlari_uygula

LEVEL_RANK = {"baslangic": 0, "orta": 1, "ileri": 2}
DEFAULT_DAYS = {
    1: ["pazartesi"], 2: ["pazartesi", "perşembe"], 3: ["pazartesi", "çarşamba", "cuma"],
    4: ["pazartesi", "salı", "perşembe", "cuma"], 5: ["pazartesi", "salı", "çarşamba", "cuma", "cumartesi"],
    6: ["pazartesi", "salı", "çarşamba", "perşembe", "cuma", "cumartesi"],
    7: ["pazartesi", "salı", "çarşamba", "perşembe", "cuma", "cumartesi", "pazar"],
}
LABELS = {"ust": "üst vücut", "alt": "alt vücut", "push": "push", "pull": "pull", "legs": "legs",
          "aktif_dinlenme": "aktif dinlenme"}
ACTIVITY = {"hareketsiz": 1.2, "az": 1.375, "orta": 1.55, "yuksek": 1.725}
GOAL_KCAL = {"kilo_ver": -500, "koru": 0, "kilo_al": 300}
PROTEIN_PER_KG = {"kilo_ver": 1.6, "koru": 1.8, "kilo_al": 1.8}


class Tools:
    def __init__(self, con):
        self.con = con

    # ---------------------------------------------------------- egzersiz_ara
    def egzersiz_ara(self, kas_grubu, ekipman=None, seviye=None):
        sql, args = "SELECT name, equipment, level, sets FROM exercises WHERE muscle_group = ?", [kas_grubu]
        if ekipman:
            sql += " AND equipment = ?"
            args.append(ekipman)
        rows = self.con.execute(sql + " ORDER BY id", args).fetchall()
        out = []
        for r in rows:
            if seviye and not 0 <= LEVEL_RANK[seviye] - LEVEL_RANK[r["level"]] <= 1:
                continue
            out.append({"ad": r["name"], "ekipman": r["equipment"], "seviye": r["level"], "set": r["sets"]})
        if seviye:
            out.sort(key=lambda e: LEVEL_RANK[seviye] - LEVEL_RANK[e["seviye"]])
        if not out:
            return {"sonuc": [], "mesaj": "Bu filtrelerle hareket bulunamadı. Ekipman veya seviye filtresini kaldırmayı dene."}
        return out[:5]

    # -------------------------------------------- antrenman_programi_olustur
    def _subst(self, text, kind):
        for r in self.con.execute("SELECT original, replacement FROM substitutions WHERE kind='equipment' AND key=?", (kind,)):
            text = re.sub(rf"(?<![\w]){re.escape(r['original'])}(?![\w])", r["replacement"], text)
        return text

    def antrenman_programi_olustur(self, gun_sayisi, hedef=None, seviye=None, ortam=None,
                                   seans_dakika=None, gunler=None, ekipman=None):
        days = gunler if gunler and len(gunler) == gun_sayisi else DEFAULT_DAYS[gun_sayisi]
        out = {}
        home = None
        if ortam == "ev":
            home = ekipman if ekipman in ("yok", "dambil", "lastik") else ("dambil" if ekipman else "yok")
        elif ekipman in ("yok", "dambil", "lastik"):
            home = ekipman

        if home:
            tpl = [r["exercises"] for r in self.con.execute(
                "SELECT exercises FROM home_templates WHERE equipment=? ORDER BY position", (home,))]
            out["program"] = f"{'ev' if ortam == 'ev' else 'salon'}_{home}_full_body_{gun_sayisi}"
            out["gunler"] = {d: tpl[i % len(tpl)] for i, d in enumerate(days)}
        else:
            if gun_sayisi == 1:
                row = self.con.execute("SELECT * FROM gym_programs WHERE days=3").fetchone()
                first = next(iter(json.loads(row["schedule_json"]).items()))
                prog = {"name": "full_body_1", "schedule": {"pazartesi": first[1]}, "extra": None, "warning": None}
            else:
                rows = {r["level"]: r for r in self.con.execute("SELECT * FROM gym_programs WHERE days=?", (gun_sayisi,))}
                row = rows.get("tum_seviyeler") or rows["orta_ileri" if seviye in ("orta", "ileri") else "baslangic"]
                prog = {"name": row["name"], "schedule": json.loads(row["schedule_json"]),
                        "extra": row["extra_days"], "warning": row["warning"]}
            out["program"] = prog["name"]
            blocks = list(prog["schedule"].items())
            if prog["extra"]:
                blocks += [("serbest", "Eksik kalan bölgeler ya da hafif full body")] * prog["extra"]
            sched = {}
            for (key, moves), day in zip(blocks, days):
                parts = key.split("_", 1)
                label = LABELS.get(parts[1]) if len(parts) == 2 else LABELS.get(key)
                if key == "serbest":
                    label = "serbest"
                if ekipman in ("makine", "barbell"):
                    moves = self._subst(moves, ekipman)
                sched[f"{day} ({label})" if label else day] = moves
            out["gunler"] = sched
            if prog["warning"]:
                out["uyari"] = prog["warning"]

        if seans_dakika and seans_dakika <= 40:
            out["gunler"] = {d: ", ".join(m.split(", ")[:3]) for d, m in out["gunler"].items()}
            out["seans_notu"] = f"{seans_dakika} dakikalık seans için her güne 3 ana hareket kondu."
        if hedef:
            out["not"] = self.con.execute("SELECT note FROM goal_notes WHERE goal=?", (hedef,)).fetchone()["note"]
        if seviye == "ileri" and not home and gun_sayisi != 5:
            out["seviye_notu"] = "İleri seviye: ana hareketlerde set sayısını 4'e çıkarabilirsin."
        return out

    # -------------------------------------------------------- kalori_hesapla
    def kalori_hesapla(self, cinsiyet, yas, boy_cm, kilo_kg, aktivite, hedef):
        bmr = 10 * kilo_kg + 6.25 * boy_cm - 5 * yas + (5 if cinsiyet == "erkek" else -161)
        kcal = round((bmr * ACTIVITY[aktivite] + GOAL_KCAL[hedef]) / 50) * 50
        protein = round(kilo_kg * PROTEIN_PER_KG[hedef])
        fat = round(kcal * 0.25 / 9)
        carbs = round((kcal - protein * 4 - fat * 9) / 4)
        return {"gunluk_kalori": kcal, "protein_g": protein, "karbonhidrat_g": carbs, "yag_g": fat}

    # ------------------------------------------------ beslenme_plani_olustur
    def beslenme_plani_olustur(self, gunluk_kalori, ogun_sayisi=4, diyet_tipi="normal", haric_tut=None):
        row = self.con.execute("SELECT * FROM meal_plans WHERE ? BETWEEN kcal_min AND kcal_max", (gunluk_kalori,)).fetchone()
        layouts = json.loads(row["meals_json"])
        if ogun_sayisi == 2:
            m3 = layouts["3"]
            meals = {"kahvalti_ogle": m3["kahvalti"] + "; " + m3["ogle"], "aksam": m3["aksam"]}
        elif ogun_sayisi == 6:
            meals = dict(layouts["5"])
            meals["gece"] = "yarım kase yoğurt (100 g)" if row["id"] == "kilo_ver" else "1 kase yoğurt (200 g)"
        else:
            meals = dict(layouts[str(ogun_sayisi)])

        table, applied, unknown = {}, [], []
        if diyet_tipi and diyet_tipi != "normal":
            table.update({r["original"]: r["replacement"] for r in self.con.execute(
                "SELECT original, replacement FROM substitutions WHERE kind='diet' AND key=?", (diyet_tipi,))})
            applied.append(diyet_tipi)
        for item in haric_tut or []:
            k = item.strip().lower()
            syn = self.con.execute("SELECT canonical FROM synonyms WHERE word=?", (k,)).fetchone()
            k = syn["canonical"] if syn else k
            rows = self.con.execute("SELECT original, replacement FROM substitutions WHERE kind='food' AND key=?", (k,)).fetchall()
            if rows or k in _YASAK:
                table.update({r["original"]: r["replacement"] for r in rows})
                applied.append(k)
            else:
                unknown.append(item)
        if table:
            pat = re.compile("|".join(re.escape(a) for a in sorted(table, key=len, reverse=True)))
            meals = {k: pat.sub(lambda m: table[m.group(0)], v) for k, v in meals.items()}
        meals, left = _kisitlari_uygula(meals, applied)
        note = row["note"]
        if table and "kefir" in note:
            note = note.split(". ")[0] + "."
        out = {"plan": row["id"], "hedef_kalori": gunluk_kalori, "yaklasik_kalori": row["approx_kcal"],
               "ogunler": meals, "not": note}
        if applied:
            out["uygulanan_degisimler"] = applied
        if unknown:
            out["uyari"] = "Şunlar için hazır değişim yok, planda geçiyorsa çıkar: " + ", ".join(unknown)
        if unknown or left:  # never hand out a menu that may contain what the user cannot eat
            out.pop("ogunler")
            out["kisitlara_uygun"] = False
            why = []
            if unknown:
                why.append(", ".join(unknown) + " için doğrulanmış bir değişimim yok")
            if left:
                why.append("kısıtlarına uymayan malzeme kaldı (" + "; ".join(left) + ")")
            out["uyari"] = ("Menü vermiyorum: " + " ve ".join(why) + ". Tanıdığım kısıtlar: "
                            + ", ".join(BILINEN_KISITLAR) + ". Başka bir alerjin varsa bir diyetisyene danış.")
        return out

    def run(self, name, args):
        fn = getattr(self, name, None)
        if fn is None or name.startswith("_") or name == "run":
            return {"hata": f"bilinmeyen tool: {name}"}
        try:
            return fn(**args)
        except (TypeError, KeyError, ValueError) as e:
            return {"hata": f"geçersiz argüman: {e}"}
