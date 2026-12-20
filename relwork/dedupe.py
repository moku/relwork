"""One paper, one node: citation indexes list some papers twice (arXiv and published version, German and
international edition of Angewandte Chemie, a dataset record under the paper's title)."""
from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections import defaultdict
from typing import Any

from loguru import logger

from relwork.graph import Graph
from relwork.venues import ARXIV, UNKNOWN, short_venue, venue_name

_MIN_KEY = 25  # short titles ("Editorial", "CO2 reduction") are shared by different papers
_MAX_YEARS = 2
_PREPRINT = re.compile(r"(?i)rxiv|\bssrn\b|social science research network|research square|preprint|meeting abstracts")


def title_key(title: str) -> str:
    """Letters and digits only, so CO<sub>2</sub>, CO₂ and "CO 2", or two kinds of hyphen, compare equal."""
    text = unicodedata.normalize("NFKD", re.sub(r"</?[a-zA-Z][^<>]*>", "", title or ""))
    return "".join(c for c in text.lower() if c.isalnum())


def _rows(db: sqlite3.Connection, table: str) -> dict[str, dict[str, Any]]:
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
        return {}
    cur = db.execute(f"SELECT * FROM {table}")
    names = [c[0] for c in cur.description]
    return {row[names.index("pid")]: dict(zip(names, row)) for row in cur}


def _first_author(meta: dict[str, Any] | None) -> set[str]:
    authors = json.loads((meta or {}).get("authors") or "[]")
    name = unicodedata.normalize("NFKD", str(authors[0])).lower() if authors else ""
    return {w for w in re.findall(r"[^\W\d_]+", name) if len(w) > 1}


def _same(a: dict[str, Any], b: dict[str, Any], meta: dict[str, dict[str, Any]]) -> bool:
    ya, yb = a["pub_date"][:4], b["pub_date"][:4]
    if ya.isdigit() and yb.isdigit() and abs(int(ya) - int(yb)) > _MAX_YEARS:
        return False
    fa, fb = _first_author(meta.get(a["pid"])), _first_author(meta.get(b["pid"]))
    return not fa or not fb or bool(fa & fb)


def merge_duplicates(graph: Graph) -> int:
    """Fold each duplicate into the seed, the published version, the one already on the map, or the most cited one.
    Returns how many went."""
    db = graph.db
    nodes, meta = _rows(db, "nodes"), _rows(db, "paper_meta")
    judged, triage = _rows(db, "judgments"), _rows(db, "triage")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for node in nodes.values():
        node["pub_date"] = node["pub_date"] or ""
        key = title_key(node["title"])
        if len(key) >= _MIN_KEY:
            groups[key].append(node)

    def rank(n: dict[str, Any]) -> tuple[Any, ...]:
        venue = venue_name((meta.get(n["pid"]) or {}).get("venue") or n["venue"])
        published = venue not in (ARXIV, UNKNOWN) and not _PREPRINT.search(venue)
        kept = ((judged.get(n["pid"]) or {}).get("grade") or 0) >= 2
        return n["is_seed"], published, kept, n["citation_count"] or 0, n["pid"]

    into: dict[str, str] = {}
    for group in groups.values():
        group.sort(key=rank, reverse=True)
        main = group[0]
        twins = [n for n in group[1:] if not n["is_seed"] and _same(main, n, meta)]
        if not twins:
            continue
        both = [main, *twins]
        pid = main["pid"]
        into.update({n["pid"]: pid for n in twins})
        dates = [n["pub_date"] for n in both if n["pub_date"]]
        db.execute(
            "UPDATE nodes SET pub_date=?, abstract=?, arxiv_id=?, citation_count=?, depth=? WHERE pid=?",
            (min(dates, default=""), max((n["abstract"] or "" for n in both), key=len),
             next((n["arxiv_id"] for n in both if n["arxiv_id"]), ""),
             max(n["citation_count"] or 0 for n in both), min(n["depth"] for n in both), pid))
        # The main node's own verdict stands unless a twin was graded higher.
        verdicts = [judged[n["pid"]] for n in both if n["pid"] in judged]
        if verdicts:
            best = max(verdicts, key=lambda v: v["grade"] or 0)
            _put(db, "judgments", best | {"pid": pid})
        if pid not in triage and (seen := next((triage[n["pid"]] for n in twins if n["pid"] in triage), None)):
            _put(db, "triage", seen | {"pid": pid})
        metas = [meta[n["pid"]] for n in both if n["pid"] in meta]
        if metas:
            filled = {k: next((m[k] for m in metas if m[k] not in (None, "", "[]")), metas[0][k]) for k in metas[0]}
            if pid not in meta and venue_name(main["venue"]) not in (ARXIV, UNKNOWN):
                filled["venue"] = short_venue(main["venue"]) or main["venue"]
                filled["year"] = int(main["pub_date"][:4]) if main["pub_date"][:4].isdigit() else filled["year"]
            _put(db, "paper_meta", filled | {"pid": pid})
    if not into:
        return 0

    for src, dst, contexts, intents, influential in db.execute("SELECT * FROM edges").fetchall():
        if src not in into and dst not in into:
            continue
        a, b = into.get(src, src), into.get(dst, dst)
        db.execute("DELETE FROM edges WHERE src=? AND dst=?", (src, dst))
        if a == b:
            continue
        old = db.execute("SELECT contexts, intents, influential FROM edges WHERE src=? AND dst=?", (a, b)).fetchone()
        if old:
            contexts = max(old[0] or "[]", contexts or "[]", key=len)
            intents, influential = max(old[1] or "[]", intents or "[]", key=len), max(old[2] or 0, influential or 0)
        db.execute("INSERT OR REPLACE INTO edges VALUES (?,?,?,?,?)", (a, b, contexts, intents, influential))
    for pid, direction, n in db.execute("SELECT pid, direction, n FROM expanded").fetchall():
        if pid in into:
            db.execute("INSERT INTO expanded VALUES (?,?,?) ON CONFLICT(pid, direction) DO UPDATE SET n=max(n, excluded.n)",
                       (into[pid], direction, n))
    refs = _rows(db, "paper_refs")
    for pid, row in refs.items():
        target = into.get(pid, pid)
        listed = json.loads(row["refs"] or "[]")
        fixed = list({into.get(r[0], r[0]): [into.get(r[0], r[0]), *r[1:]] for r in listed}.values())
        if target != pid and len(json.loads((refs.get(target) or {}).get("refs") or "[]")) >= len(fixed):
            continue
        if target != pid or fixed != listed:
            _put(db, "paper_refs", {"pid": target, "refs": json.dumps(fixed, ensure_ascii=False)})
    for table, rows in (("nodes", nodes), ("judgments", judged), ("triage", triage), ("paper_meta", meta),
                        ("paper_refs", refs)):
        if rows:
            db.executemany(f"DELETE FROM {table} WHERE pid=?", [(p,) for p in into])
    db.executemany("DELETE FROM expanded WHERE pid=?", [(p,) for p in into])
    db.commit()
    logger.info("merged {} duplicate papers", len(into))
    return len(into)


def _put(db: sqlite3.Connection, table: str, row: dict[str, Any]) -> None:
    db.execute(f"INSERT OR REPLACE INTO {table} ({','.join(row)}) VALUES ({','.join('?' * len(row))})", list(row.values()))
