"""Enrich accepted papers from OpenAlex, Crossref, S2, and paper PDFs."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
from pathlib import Path

import httpx
import pymupdf
from loguru import logger
from pydantic import BaseModel, Field

from relwork.crossref import CrossrefClient
from relwork.graph import Graph, S2Client
from relwork.llm import LLM
from relwork.openalex import OpenAlexClient
from relwork.scholar import Scholar, norm_title

SHORT_VENUES = [
    ("CVPR", r"computer vision and pattern recognition|\bcvpr"),
    ("ICCV", r"international conference on computer vision|\biccv"),
    ("ECCV", r"european conference on computer vision|\beccv"),
    ("NeurIPS", r"neural information processing|neurips"),
    ("ICLR", r"learning representations|\biclr"),
    ("ICML", r"international conference on machine learning|\bicml"),
    ("AAAI", r"\baaai"),
    ("ACL", r"association for computational linguistics|\bacl\b"),
    ("EMNLP", r"empirical methods in natural language|emnlp"),
    ("WACV", r"\bwacv|winter conference on applications"),
    ("ICRA", r"\bicra|robotics and automation"),
    ("CoRL", r"conference on robot learning|\bcorl"),
    ("TPAMI", r"pattern analysis and machine intelligence"),
]

AFFIL_SYSTEM = """Extract the author affiliations from the first page(s) of a paper.
Return institution names only (university, company, lab), in short canonical English form
(e.g. "UCLA", "Google DeepMind", "Tsinghua University"), deduplicated, in author order,
at most 8. Ignore emails, addresses and departments. If none are printed, return []."""


class Affiliations(BaseModel):
    affiliations: list[str] = Field(description="Institution names in author order")


def _short_venue(raw: str) -> str:
    low = raw.lower()
    for short, pat in SHORT_VENUES:
        if re.search(pat, low):
            return short + (" Findings" if "findings" in low else "")
    return ""


def _bib_meta(bib: dict | None, node_venue: str, pub: str, arxiv_id: str,
              hit: tuple[str, int, str] | None) -> tuple[str, int | None, list[str], str, str, str, str]:
    bib = bib or {}
    ext = bib.get("externalIds") or {}
    arxiv_id = arxiv_id or ext.get("ArXiv") or ""
    journal = bib.get("journal") or {}
    journal_name = journal.get("name") or "" if isinstance(journal, dict) else str(journal)
    raw_venue = journal_name or bib.get("venue") or node_venue or ""
    venue = (hit[0].replace("NEURIPS", "NeurIPS") if hit else
             _short_venue(raw_venue) or raw_venue or ("arXiv" if arxiv_id else ""))
    year = hit[1] if hit else bib.get("year") or (int(pub[:4]) if pub[:4].isdigit() else None)
    authors = [a["name"] for a in bib.get("authors") or [] if a.get("name")]
    doi = (ext.get("DOI") or "").removeprefix("https://doi.org/")
    url = (f"https://doi.org/{doi}" if doi else
           f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else bib.get("url") or "")
    oa_pdf = ((bib.get("openAccessPdf") or {}).get("url") or
              (f"https://arxiv.org/pdf/{arxiv_id}" if arxiv_id else ""))
    return venue, year, authors, doi, url, oa_pdf, arxiv_id


def _merge_bibs(bibs: list[tuple[str, dict | None]]) -> tuple[dict, dict[str, str]]:
    """Take each populated field from its first scholarly source."""
    merged: dict = {}
    origins: dict[str, str] = {}
    for source, bib in bibs:
        if not bib:
            continue
        ext = bib.get("externalIds") or {}
        journal = bib.get("journal") or {}
        fields = {
            "authors": [a for a in bib.get("authors") or [] if a.get("name")],
            "venue": (journal.get("name") if isinstance(journal, dict) else str(journal)) or bib.get("venue"),
            "year": bib.get("year"),
            "doi": ext.get("DOI"),
            "url": bib.get("url") or (f"https://doi.org/{ext['DOI']}" if ext.get("DOI") else ""),
            "affiliations": bib.get("affiliations") or [],
            "oa_pdf": (bib.get("openAccessPdf") or {}).get("url"),
            "arxiv_id": ext.get("ArXiv"),
        }
        if re.match(r"(?i)^arxiv\b", fields["venue"] or ""):
            fields["venue"] = ""
        for field, value in fields.items():
            if value and not merged.get(field):
                merged[field] = value
                origins[field] = source
    return merged, origins


def _choose_venue(bibs: list[tuple[str, dict | None]], node_venue: str, arxiv_id: str,
                  hit: tuple[str, int, str] | None) -> tuple[str, str]:
    if hit:
        return hit[0].replace("NEURIPS", "NeurIPS"), "corpus"
    options = []
    for source, bib in bibs:
        if bib:
            journal = bib.get("journal") or {}
            name = (journal.get("name") if isinstance(journal, dict) else str(journal)) or bib.get("venue") or ""
            if name and not re.match(r"(?i)^arxiv\b", name):
                options.append((source, name))
    if node_venue and not re.match(r"(?i)^arxiv\b", node_venue):
        options.append(("graph", node_venue))
    for source, name in options:
        short = _short_venue(name)
        if short:
            return short, source
    if options:
        return options[0][1], options[0][0]
    return ("arXiv", "arxiv") if arxiv_id or re.match(r"(?i)^arxiv\b", node_venue) else ("", "")


def _ensure_paper_meta(graph: Graph) -> None:
    graph.db.execute(
        "CREATE TABLE IF NOT EXISTS paper_meta (pid TEXT PRIMARY KEY, venue TEXT, year INTEGER, "
        "affiliations TEXT, authors TEXT, doi TEXT, url TEXT, oa_pdf TEXT, bib_src TEXT)"
    )
    columns = {row[1] for row in graph.db.execute("PRAGMA table_info(paper_meta)")}
    for name in ("authors", "doi", "url", "oa_pdf", "bib_src"):
        if name not in columns:
            graph.db.execute(f"ALTER TABLE paper_meta ADD COLUMN {name} TEXT")
    graph.db.commit()


def _corpus_lookup(corpus: sqlite3.Connection | None, title: str) -> tuple[str, int, str] | None:
    if corpus is None:
        return None
    nt = norm_title(title)
    for venue, year, t, pdf in corpus.execute(
        "SELECT venue, year, title, pdf_url FROM papers WHERE lower(substr(title,1,24))=?",
        (title.lower()[:24],),
    ):
        if norm_title(t) == nt:
            return venue, int(year), pdf
    return None


async def _first_pages(client: httpx.AsyncClient, url: str, cache: Path) -> str:
    if not cache.exists():
        resp = await client.get(url, follow_redirects=True)
        resp.raise_for_status()
        cache.write_bytes(resp.content)
    with pymupdf.open(cache) as doc:
        return "".join(doc[i].get_text() for i in range(min(2, doc.page_count)))[:5000]


async def enrich(run_dir: Path) -> None:
    graph = Graph(run_dir / "graph.sqlite")
    _ensure_paper_meta(graph)
    (run_dir / "cache").mkdir(exist_ok=True)
    corpus_env = os.environ.get("RELWORK_CORPUS_DB", "")
    corpus_path = Path(corpus_env) if corpus_env else None
    corpus = (
        sqlite3.connect(f"file:{corpus_path}?mode=ro", uri=True)
        if corpus_path and corpus_path.exists()
        else None
    )
    rows = graph.db.execute(
        "SELECT n.pid, n.title, n.venue, n.pub_date, n.arxiv_id, m.affiliations "
        "FROM nodes n LEFT JOIN judgments j USING(pid) LEFT JOIN paper_meta m ON m.pid=n.pid "
        "WHERE (n.is_seed=1 OR j.grade>=2) "
        "AND n.pid NOT LIKE 'local:%' "
        "AND m.bib_src IS NULL"
    ).fetchall()
    logger.info("enriching {} papers", len(rows))
    pdf_dir = run_dir / "cache" / "pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    llm = LLM()
    scholar = Scholar(run_dir / "cache" / "http.sqlite")
    source = graph.db.execute("SELECT v FROM meta WHERE k='source'").fetchone()
    graph_source = source[0] if source else "s2"
    oa_key = os.environ.get("RELWORK_OPENALEX_API_KEY", "")
    openalex = OpenAlexClient(run_dir / "cache" / "openalex.sqlite", oa_key) if oa_key else None
    crossref = CrossrefClient(run_dir / "cache" / "crossref.sqlite")
    s2 = (S2Client(run_dir / "cache" / "s2.sqlite", os.environ.get("RELWORK_S2_API_KEY", ""))
          if graph_source == "s2" else None)
    sem = asyncio.Semaphore(4)
    coverage: dict[str, dict[str, int]] = {f: {} for f in
                                           ("authors", "doi", "venue", "affiliations", "oa_pdf")}

    async with httpx.AsyncClient(headers={"User-Agent": "relwork/0.1"}, timeout=120.0) as client:

        async def one(pid: str, title: str, node_venue: str, pub: str, arxiv_id: str,
                      existing_affs: str | None) -> None:
            async with sem:
                bibs: list[tuple[str, dict | None]] = []
                if openalex:
                    try:
                        if graph_source == "openalex":
                            oa_bib = await openalex.bib(pid)
                        elif arxiv_id:
                            oa_bib = await openalex.bib_by_arxiv(arxiv_id)
                            if not oa_bib:
                                oa_bib = await openalex.bib_by_title(title)
                        else:
                            oa_bib = await openalex.bib_by_title(title)
                        bibs.append(("openalex", oa_bib))
                    except (RuntimeError, httpx.HTTPError) as exc:
                        logger.warning("openalex bibliography failed for {}: {}", title[:50], exc)
                merged, origins = _merge_bibs(bibs)
                try:
                    cr_bib = (await crossref.bib_by_doi(merged["doi"]) if merged.get("doi") else
                              await crossref.bib_by_title(title))
                    bibs.append(("crossref", cr_bib))
                except (RuntimeError, httpx.HTTPError) as exc:
                    logger.warning("crossref bibliography failed for {}: {}", title[:50], exc)
                merged, origins = _merge_bibs(bibs)
                if s2 and any(not merged.get(f) for f in ("authors", "venue", "year", "url")):
                    try:
                        bibs.append(("s2", await s2.bib(pid)))
                    except (RuntimeError, httpx.HTTPError) as exc:
                        logger.warning("s2 bibliography failed for {}: {}", title[:50], exc)
                    merged, origins = _merge_bibs(bibs)

                hit = _corpus_lookup(corpus, title)
                arxiv_id = arxiv_id or merged.get("arxiv_id") or ""
                venue, venue_src = _choose_venue(bibs, node_venue, arxiv_id, hit)
                year = hit[1] if hit else merged.get("year") or (int(pub[:4]) if pub[:4].isdigit() else None)
                authors = [a["name"] for a in merged.get("authors") or []]
                doi = (merged.get("doi") or "").removeprefix("https://doi.org/")
                url = merged.get("url") or (f"https://doi.org/{doi}" if doi else
                                            f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else "")
                oa_pdf = merged.get("oa_pdf") or (f"https://arxiv.org/pdf/{arxiv_id}" if arxiv_id else "")
                affs = merged.get("affiliations") or []
                field_src = {field: origins.get(field, "") for field in coverage}
                field_src["year"] = "corpus" if hit else origins.get("year") or ("graph" if year else "")
                field_src["url"] = origins.get("url") or ("arxiv" if url else "")
                field_src["venue"] = venue_src
                if not merged.get("oa_pdf") and oa_pdf:
                    field_src["oa_pdf"] = "arxiv"
                if not affs and existing_affs:
                    affs = json.loads(existing_affs)
                    if affs:
                        field_src["affiliations"] = "legacy"
                pdf_url = (hit[2] if hit else "") or oa_pdf
                if not affs and not pdf_url and not arxiv_id:
                    try:
                        found = await scholar.arxiv_by_title(title)
                    except (RuntimeError, httpx.HTTPError) as exc:
                        logger.warning("arxiv lookup failed for {}: {}", title[:50], exc)
                        found = None
                    if found:
                        arxiv_id = found.arxiv_id
                        if arxiv_id:
                            pdf_url = oa_pdf = f"https://arxiv.org/pdf/{arxiv_id}"
                            field_src["oa_pdf"] = "arxiv"
                            url = url or f"https://arxiv.org/abs/{arxiv_id}"
                            if url.startswith("https://arxiv.org/abs/"):
                                field_src["url"] = "arxiv"
                            venue = venue or "arXiv"
                            if venue == "arXiv":
                                field_src["venue"] = "arxiv"
                            if year is None and found.pub_date[:4].isdigit():
                                year = int(found.pub_date[:4])
                                field_src["year"] = "arxiv"
                if pdf_url and not affs:
                    try:
                        text = await _first_pages(client, pdf_url, pdf_dir / f"{pid}.pdf")
                        affs = (await llm.structured(AFFIL_SYSTEM, text, Affiliations, max_tokens=800)).affiliations
                        if affs:
                            field_src["affiliations"] = "pdf-llm"
                    except Exception as exc:  # noqa: BLE001 - a missing PDF only loses affiliations
                        logger.warning("affiliations failed for {}: {}", title[:50], exc)
                used = [s for s in ("openalex", "crossref", "s2", "pdf-llm", "legacy", "corpus", "graph", "arxiv")
                        if s in field_src.values()]
                graph.db.execute(
                    "INSERT OR REPLACE INTO paper_meta "
                    "(pid,venue,year,affiliations,authors,doi,url,oa_pdf,bib_src) VALUES (?,?,?,?,?,?,?,?,?)",
                    (pid, venue, year, json.dumps(affs, ensure_ascii=False),
                     json.dumps(authors, ensure_ascii=False), doi, url, oa_pdf, "+".join(used)),
                )
                graph.db.commit()
                for field, value in (("authors", authors), ("doi", doi), ("venue", venue),
                                     ("affiliations", affs), ("oa_pdf", oa_pdf)):
                    if value:
                        src = field_src[field] or "unknown"
                        coverage[field][src] = coverage[field].get(src, 0) + 1
                logger.info("{} | {} {} | sources={} | affiliations={}",
                            title[:50], venue, year, "+".join(used), ", ".join(affs[:4]))

        await asyncio.gather(*(one(*r) for r in rows))
    await llm.aclose()
    await scholar.aclose()
    if openalex:
        await openalex.aclose()
    await crossref.aclose()
    if s2:
        await s2.aclose()
    if corpus:
        corpus.close()
    for field, by_source in coverage.items():
        logger.info("{} coverage: {}/{} by source {}", field, sum(by_source.values()), len(rows), by_source)
