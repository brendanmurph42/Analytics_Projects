"""Where Bench Stats keeps its data.

SupabaseStore is used when Streamlit secrets hold SUPABASE_URL and SUPABASE_KEY.
Otherwise LocalStore saves to a JSON file, which is fine for trying the app on one
computer but is wiped on Streamlit Community Cloud whenever the app restarts.
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

GAME_FIELDS = ["id", "kind", "mode", "date", "opp", "site", "len", "period", "rem", "running", "tick_at",
               "status", "opp_score", "box", "on_court", "log"]
PLAYER_FIELDS = ["id", "num", "name", "pos", "grade", "active"]


def _clean(row: dict, fields: list[str]) -> dict:
    return {k: row.get(k) for k in fields if k in row}


def normalize_url(url: str) -> str:
    """Turn what people paste into the project URL the client wants: https://<ref>.supabase.co

    Accepts the REST endpoint (".../rest/v1/"), a trailing slash, a missing https://, stray
    quotes or spaces, and the dashboard address (supabase.com/dashboard/project/<ref>).
    """
    u = str(url).strip().strip('"').strip("'").strip()
    m = re.search(r"supabase\.com/dashboard/project/([a-z0-9]+)", u)
    if m:
        return f"https://{m.group(1)}.supabase.co"
    if not re.match(r"^https?://", u):
        u = "https://" + u
    u = u.rstrip("/")
    for suffix in ("/rest/v1", "/rest", "/auth/v1"):
        if u.endswith(suffix):
            u = u[: -len(suffix)]
    return u.rstrip("/")


class SupabaseStore:
    shared = True

    def __init__(self, url: str, key: str):
        from supabase import create_client
        self.url = normalize_url(url)
        self.db = create_client(self.url, str(key).strip().strip('"').strip("'"))

    def players(self) -> list[dict]:
        return self.db.table("players").select("*").execute().data or []

    def save_player(self, p: dict) -> None:
        self.db.table("players").upsert(_clean(p, PLAYER_FIELDS)).execute()

    def delete_player(self, pid: str) -> None:
        self.db.table("players").delete().eq("id", pid).execute()

    def games(self) -> list[dict]:
        return self.db.table("games").select("*").execute().data or []

    def game(self, gid: str) -> dict | None:
        rows = self.db.table("games").select("*").eq("id", gid).limit(1).execute().data
        return rows[0] if rows else None

    def save_game(self, g: dict) -> None:
        self.db.table("games").upsert(_clean(g, GAME_FIELDS)).execute()

    def delete_game(self, gid: str) -> None:
        self.db.table("games").delete().eq("id", gid).execute()

    def setting(self, key: str):
        rows = self.db.table("settings").select("value").eq("key", key).limit(1).execute().data
        return rows[0]["value"] if rows else None

    def save_setting(self, key: str, value) -> None:
        self.db.table("settings").upsert({"key": key, "value": value}).execute()


class LocalStore:
    shared = False
    _lock = threading.Lock()

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {"players": {}, "games": {}, "settings": {}}

    def _write(self, data: dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(self.path)

    def _update(self, table: str, key: str, value) -> None:
        with self._lock:
            data = self._read()
            if value is None:
                data[table].pop(key, None)
            else:
                data[table][key] = value
            self._write(data)

    def players(self):
        return list(self._read()["players"].values())

    def save_player(self, p):
        self._update("players", p["id"], _clean(p, PLAYER_FIELDS))

    def delete_player(self, pid):
        self._update("players", pid, None)

    def games(self):
        return list(self._read()["games"].values())

    def game(self, gid):
        return self._read()["games"].get(gid)

    def save_game(self, g):
        self._update("games", g["id"], _clean(g, GAME_FIELDS))

    def delete_game(self, gid):
        self._update("games", gid, None)

    def setting(self, key):
        return self._read()["settings"].get(key)

    def save_setting(self, key, value):
        self._update("settings", key, value)
