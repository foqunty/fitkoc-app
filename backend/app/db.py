"""SQLite database for the FitKoç tools.

The seed JSON files (backend/seed/) come from the dataset repo. On first start
they are loaded into data/fitkoc.db; the tools then read only from SQLite.
"""
import json
import os
import sqlite3
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
SEED = BASE / "seed"
DB_PATH = Path(os.environ.get("FITKOC_DB", BASE / "data" / "fitkoc.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS exercises (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, muscle_group TEXT NOT NULL,
    equipment TEXT NOT NULL, level TEXT NOT NULL, sets TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS gym_programs (
    days INTEGER NOT NULL, level TEXT NOT NULL, name TEXT NOT NULL,
    schedule_json TEXT NOT NULL, extra_days INTEGER, warning TEXT,
    PRIMARY KEY (days, level));
CREATE TABLE IF NOT EXISTS home_templates (
    equipment TEXT NOT NULL, position INTEGER NOT NULL, exercises TEXT NOT NULL,
    PRIMARY KEY (equipment, position));
CREATE TABLE IF NOT EXISTS substitutions (
    kind TEXT NOT NULL, key TEXT NOT NULL, original TEXT NOT NULL, replacement TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS goal_notes (goal TEXT PRIMARY KEY, note TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS meal_plans (
    id TEXT PRIMARY KEY, kcal_min INTEGER NOT NULL, kcal_max INTEGER NOT NULL,
    approx_kcal INTEGER NOT NULL, note TEXT NOT NULL, meals_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS synonyms (word TEXT PRIMARY KEY, canonical TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chat_log (
    id INTEGER PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    user_message TEXT, tool_calls_json TEXT, answer TEXT, model TEXT, ms INTEGER);
"""


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    seed(con)  # tool tables are rebuilt from seed/ on every start, so a data fix reaches an old database; chat_log stays
    return con


def _load(name):
    return json.loads((SEED / name).read_text(encoding="utf-8"))


STATIC_TABLES = ("exercises", "gym_programs", "home_templates", "substitutions", "goal_notes", "meal_plans", "synonyms")


def seed(con):
    for t in STATIC_TABLES:
        con.execute(f"DELETE FROM {t}")
    ex = _load("egzersizler.json")["egzersizler"]
    con.executemany(
        "INSERT INTO exercises (name, muscle_group, equipment, level, sets) VALUES (?,?,?,?,?)",
        [(e["ad"], e["kas_grubu"], e["ekipman"], e["seviye"], e["set"]) for e in ex])

    ant = _load("antrenman_programlari.json")
    for days, variants in ant["programlar"].items():
        for level, p in variants.items():
            con.execute("INSERT INTO gym_programs VALUES (?,?,?,?,?,?)",
                        (int(days), level, p["program"], json.dumps(p["gunler"], ensure_ascii=False),
                         p.get("kalan_gun"), p.get("uyari")))
    for eq, templates in ant["ev_programlari"].items():
        if eq.startswith("_"):
            continue
        for i, t in enumerate(templates):
            con.execute("INSERT INTO home_templates VALUES (?,?,?)", (eq, i, t))
    for kind, table in ant["ikameler"].items():
        if kind.startswith("_"):
            continue
        for a, b in table.items():
            con.execute("INSERT INTO substitutions VALUES ('equipment', ?, ?, ?)", (kind, a, b))
    for g, n in ant["hedef_notlari"].items():
        con.execute("INSERT INTO goal_notes VALUES (?,?)", (g, n))

    bes = _load("beslenme_planlari.json")
    for p in bes["planlar"]:
        con.execute("INSERT INTO meal_plans VALUES (?,?,?,?,?,?)",
                    (p["id"], p["kalori_araligi"][0], p["kalori_araligi"][1], p["yaklasik_kalori"],
                     p["not"], json.dumps(p["ogunler"], ensure_ascii=False)))
    for key, table in bes["degisimler"].items():
        if key.startswith("_"):
            continue
        for a, b in table.items():
            con.execute("INSERT INTO substitutions VALUES ('food', ?, ?, ?)", (key, a, b))
    for diet, table in bes["diyet_tipi_degisimleri"].items():
        for a, b in table.items():
            con.execute("INSERT INTO substitutions VALUES ('diet', ?, ?, ?)", (diet, a, b))
    for w, c in bes["esanlamlilar"].items():
        con.execute("INSERT INTO synonyms VALUES (?,?)", (w, c))
    con.commit()
