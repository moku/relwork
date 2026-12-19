"""Complete the reference lists of accepted papers.

The crawl expands only some accepted papers, so citations between two papers that were never
expanded are missing from the graph, and a paper's bibliography can look far shorter than it is.
This fetches the missing reference lists. References to other accepted papers become edges;
everything else goes to ``paper_refs`` only, so a later crawl does not pick it up as a candidate.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from relwork.graph import S2, Graph, S2Client
from relwork.openalex import OpenAlexClient
from relwork.scholar import norm_title

_BATCH = 100


def _short(url: str) -> str:
    return url.rsplit("/", 1)[-1]


def kept_ids(graph: Graph) -> set[str]:
    return {r[0] for r in graph.db.execute(
        "SELECT n.pid FROM nodes n LEFT JOIN judgments j USING(pid) WHERE n.is_seed=1 OR j.grade>=2")}


def _row(node: dict[str, Any]) -> list[Any]:
    year = node.get("year") or (node.get("publicationDate") or "")[:4]
    return [node["paperId"], node["title"], int(year) if str(year).isdigit() else None, node.get("citationCount") or 0]


async def _openalex_batch(client: OpenAlexClient, pids: list[str]) -> dict[str, list[dict[str, Any]]]:
    """Reference lists of many works with two kinds of bulk call (lists, then titles)."""
    lists: dict[str, list[str]] = {}
    for i in range(0, len(pids), _BATCH):
        data = await client._get("/works", {"filter": "openalex:" + "|".join(pids[i : i + _BATCH]),
                                            "select": "id,referenced_works", "per-page": _BATCH})
        for work in (data or {}).get("results") or []:
            lists[_short(work["id"])] = [_short(u) for u in work.get("referenced_works") or []]
    ids = sorted({r for refs in lists.values() for r in refs})
    nodes: dict[str, dict[str, Any]] = {}
    for i in range(0, len(ids), _BATCH):
        data = await client._get("/works", {"filter": "openalex:" + "|".join(ids[i : i + _BATCH]),
                                            "select": "id,title,publication_year,cited_by_count", "per-page": _BATCH})
        for work in (data or {}).get("results") or []:
            if work.get("title"):
                nodes[_short(work["id"])] = {"paperId": _short(work["id"]), "title": work["title"],
                                             "year": work.get("publication_year"),
                                             "citationCount": work.get("cited_by_count") or 0}
    return {pid: [nodes[r] for r in refs if r in nodes] for pid, refs in lists.items() if refs}


async def _s2_batch(client: S2Client, pids: list[str]) -> dict[str, list[dict[str, Any]]]:
    """Reference lists through S2's bulk endpoint: no citing sentences, but 100 papers a call."""
    out: dict[str, list[dict[str, Any]]] = {}
    fields = "references.paperId,references.title,references.year,references.citationCount"
    for i in range(0, len(pids), _BATCH):
        chunk = pids[i : i + _BATCH]
        for attempt in range(12):
            try:
                resp = await client._client.post(f"{S2}/paper/batch", params={"fields": fields}, json={"ids": chunk})
            except httpx.HTTPError as exc:
                logger.warning("s2 batch transport error: {}", exc)
                resp = None
            if resp is not None and resp.status_code == 200:
                for pid, paper in zip(chunk, resp.json()):
                    out[pid] = [n for n in (paper or {}).get("references") or [] if n.get("paperId") and n.get("title")]
                break
            await asyncio.sleep(min(30.0, 2.0 * (attempt + 1)))
        else:
            logger.warning("s2 stopped answering; {} reference lists left, run again later", len(pids) - i)
            break
        await asyncio.sleep(client._interval)
    return out


def store_refs(graph: Graph, pid: str, refs: list[dict[str, Any]], keep: set[str], by_title: dict[str, str]) -> int:
    """Save one reference list; returns how many citations inside the map were new."""
    new = 0
    for e in refs:
        node = e["node"]
        # The same paper can have another id in the source (preprint and published copies).
        dst = node["paperId"] if node["paperId"] in keep else by_title.get(norm_title(node["title"]), "")
        if dst and dst != pid:
            before = graph.db.total_changes
            graph.add_edge(pid, dst, e)
            new += graph.db.total_changes - before
            node["paperId"] = dst
    graph.db.execute("INSERT OR REPLACE INTO paper_refs VALUES (?,?)",
                     (pid, json.dumps([_row(e["node"]) for e in refs], ensure_ascii=False)))
    return new


async def complete_refs(run_dir: Path) -> None:
    graph = Graph(run_dir / "graph.sqlite")
    graph.db.execute("CREATE TABLE IF NOT EXISTS paper_refs (pid TEXT PRIMARY KEY, refs TEXT)")
    keep = kept_ids(graph)
    done = {r[0] for r in graph.db.execute(
        "SELECT pid FROM paper_refs UNION SELECT pid FROM expanded WHERE direction='references'")}
    todo = sorted(p for p in keep - done if not p.startswith("local:"))
    if not todo:
        logger.info("reference lists are complete ({} papers)", len(keep))
        return
    title = dict(graph.db.execute("SELECT pid, title FROM nodes"))
    by_title = {norm_title(title[p]): p for p in sorted(keep)}
    row = graph.db.execute("SELECT v FROM meta WHERE k='source'").fetchone()
    client: S2Client | OpenAlexClient
    if row and row[0] == "openalex":
        client = OpenAlexClient(run_dir / "cache" / "openalex.sqlite", os.environ.get("RELWORK_OPENALEX_API_KEY", ""))
    else:
        client = S2Client(run_dir / "cache" / "s2.sqlite", os.environ.get("RELWORK_S2_API_KEY", ""))
    logger.info("fetching reference lists of {} of {} papers", len(todo), len(keep))
    new = empty = 0
    try:
        if isinstance(client, OpenAlexClient):
            lists = await _openalex_batch(client, todo)
            for pid in todo:
                if pid not in lists:  # often a preprint record; the other versions may hold the list
                    lists[pid] = [e["node"] for e in await client.edges(pid, "references")]
        else:
            lists = await _s2_batch(client, todo)
        for pid, nodes in lists.items():
            refs = [{"node": n, "contexts": [], "intents": [], "influential": False} for n in nodes]
            empty += not refs
            new += store_refs(graph, pid, refs, keep, by_title)
    finally:
        graph.db.commit()
        await client.aclose()
    logger.info("added {} citations inside the map; {} papers have no reference list in the source", new, empty)
