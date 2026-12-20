"""timeline.html: the accepted papers on a publication-time axis, as three linked views.

- topics: every paper in its facet's lane, citations highlighted on hover
- paper: one paper between the work it cites and the work that cites it
- overview: papers per quarter and the best-known papers, for maps too large to read one by one
"""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

import yaml

from relwork.graph import Graph, format_authors
from relwork.models import FacetSet
from relwork.venues import conference_year, merge_spellings, place_in_year, venue_name

TEMPLATE = Path(__file__).with_name("timeline_template.html")
_SENTENCE_CHARS = 240


def _plain(title: str) -> str:
    """Publishers leave markup in titles: CO<sub>2</sub>."""
    return " ".join(re.sub(r"</?[a-zA-Z][^<>]*>", "", title).split())


def _short(title: str) -> str:
    head = re.split(r"[:：]", title)[0].strip()
    return head if len(head) <= 60 else head[:59].rstrip() + "…"


def decimal_date(date: str) -> float:
    """ISO date -> year fraction; a bare year sits at mid-year."""
    if len(date) < 10:
        return int(date[:4]) + (0.5 if len(date) < 7 else (int(date[5:7]) - 0.5) / 12)
    day = dt.date.fromisoformat(date[:10])
    return round(day.year + (day - dt.date(day.year, 1, 1)).days / 366, 4)


def best_sentence(sentences: list[str]) -> str:
    """Prefer a full prose sentence over table rows and fragments."""
    def penalty(text: str) -> float:
        bare = re.sub(r"\[[^\]]*\]", "", text)
        return (sum(c.isdigit() for c in bare) / max(len(text), 1) * 5 + (len(text) < 50)
                + 0.5 * (not text[:1].isupper()) + ("(cid" in text))
    return min(sentences, key=penalty)[:_SENTENCE_CHARS] if sentences else ""


def timeline_data(run_dir: Path) -> dict[str, Any]:
    g = Graph(run_dir / "graph.sqlite")
    facets = FacetSet.model_validate(yaml.safe_load((run_dir / "facets.yaml").read_text())).facets
    tables = {r[0] for r in g.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    meta: dict[str, dict[str, Any]] = {}
    if "paper_meta" in tables:
        cur = g.db.execute("SELECT * FROM paper_meta")
        names = [c[0] for c in cur.description]
        meta = {row["pid"]: row for row in (dict(zip(names, r)) for r in cur)}

    nodes: list[dict[str, Any]] = []
    index: dict[str, int] = {}
    undated = 0
    known = {f.id for f in facets}
    for pid, title, date, node_venue, arxiv, seed, facet, grade, reason, contrast in g.db.execute(
        "SELECT n.pid, n.title, n.pub_date, n.venue, n.arxiv_id, n.is_seed, j.facet, j.grade, j.reason, j.contrast "
        "FROM nodes n LEFT JOIN judgments j USING(pid) WHERE n.is_seed=1 OR j.grade>=2"
    ).fetchall():
        m = meta.get(pid, {})
        title = _plain(title)
        date = date or str(m.get("year") or "")
        if not date[:4].isdigit():
            undated += 1
            continue
        index[pid] = len(nodes)
        where = venue_name(m.get("venue") or node_venue or ("arXiv" if arxiv else ""))
        year = conference_year(where, int(m.get("year") or date[:4]), date)
        venue = f"{m['venue']} {year}" if m.get("venue") else ""
        nodes.append({
            "t": title, "s": _short(title), "d": date[:7], "x": decimal_date(date), "v": venue or str(year),
            # Where, in which year and when in that year it appeared: a conference paper belongs to the days
            # of the conference, although "x" (first public date, often arXiv) can be months earlier.
            "w": where, "y": year, "o": place_in_year(where, year, date),
            "f": facet if facet in known else "SEED", "g": grade or 0, "seed": int(bool(seed)), "c": 0,
            "a": format_authors(json.loads(m.get("authors") or "[]"), 3),
            "u": m.get("url") or (f"https://arxiv.org/abs/{arxiv}" if arxiv else ""),
            "why": reason or "", "con": contrast or "",
            "r": [], "n": None, "m": None,  # references outside the map, all references, all known citers
        })

    for node, name in zip(nodes, merge_spellings([n["w"] for n in nodes])):
        node["w"] = name

    edges: list[list[Any]] = []
    other: dict[str, int] = {}
    others: list[list[Any]] = []

    def outside(pid: str, title: str, year: Any, cites: int) -> int:
        if pid not in other:
            other[pid] = len(others)
            others.append([_plain(title or ""), year, cites])
        return other[pid]

    fetched = dict(g.db.execute("SELECT pid, n FROM expanded WHERE direction='references'"))
    cited = dict(g.db.execute("SELECT pid, n FROM expanded WHERE direction='citations'"))
    for src, dst, contexts, influential in g.db.execute("SELECT src, dst, contexts, influential FROM edges"):
        if src in index and dst in index and src != dst:
            nodes[index[dst]]["c"] += 1
            edges.append([index[src], index[dst], int(influential or 0), best_sentence(json.loads(contexts or "[]"))])
    for src, dst, title, date, cites in g.db.execute(
        "SELECT e.src, e.dst, n.title, n.pub_date, n.citation_count FROM edges e JOIN nodes n ON n.pid=e.dst"
    ):
        if src in index and dst not in index and src in fetched:
            nodes[index[src]]["r"].append(outside(dst, title, int(date[:4]) if date[:4].isdigit() else None, cites or 0))
    if "paper_refs" in tables:
        for src, refs in g.db.execute("SELECT pid, refs FROM paper_refs"):
            rows = json.loads(refs)
            if src in index and rows:
                fetched[src] = len(rows)
                nodes[index[src]]["r"] = [outside(*row) for row in rows if row[0] not in index]
    for pid, i in index.items():
        nodes[i]["n"] = fetched.get(pid) or None
        nodes[i]["m"] = cited.get(pid) or None
        nodes[i]["r"].sort(key=lambda k: -others[k][2])
    return {"name": run_dir.name, "facets": {f.id: f.name for f in facets}, "nodes": nodes, "edges": edges,
            "others": others, "undated": undated, "total": len(nodes) + undated}


def write_timeline(run_dir: Path) -> Path:
    payload = json.dumps(timeline_data(run_dir), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out = run_dir / "timeline.html"
    out.write_text(TEMPLATE.read_text().replace("__DATA__", payload))
    return out
