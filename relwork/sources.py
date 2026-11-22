"""Seed resolution and full-text fetching (arXiv first)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from pathlib import Path

import pymupdf
import httpx
from loguru import logger
from pydantic import BaseModel

ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")
_ATOM = "{http://www.w3.org/2005/Atom}"
_HEADERS = {"User-Agent": "relwork/0.1"}
_WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class SeedMeta(BaseModel):
    arxiv_id: str
    title: str
    year: int
    published: str
    authors: list[str]
    abstract: str
    local_path: str = ""


def local_seed_path(spec: str) -> Path | None:
    path = Path(spec).expanduser()
    return path.resolve() if path.is_file() and path.suffix.lower() in {".docx", ".pdf"} else None


def read_local_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as doc:
            return "".join(page.get_text() for page in doc)
    with zipfile.ZipFile(path) as doc:
        root = ET.fromstring(doc.read("word/document.xml"))
    return "\n".join(
        "".join(run.text or "" for run in para.iter(f"{_WORD}t"))
        for para in root.iter(f"{_WORD}p")
    )


def local_meta(path: Path, text: str) -> SeedMeta:
    lines = text.splitlines()
    title = next((line.strip() for line in lines if line.strip()), "")
    if not title:
        raise ValueError(f"local seed has no text: {path}")
    body, _ = split_references(text)
    body_lines = body.splitlines()
    abstract = body[:1500].strip()
    for i, line in enumerate(body_lines):
        if line.strip().lower() == "abstract":
            parts = []
            for para in body_lines[i + 1:]:
                heading = para.strip()
                if re.match(
                    r"^(?:\d+(?:\.\d+)*[.)]?\s+\S|"
                    r"(?:introduction|keywords|related work|background|methods?|conclusion)\b)",
                    heading, re.I,
                ):
                    break
                parts.append(heading)
            abstract = " ".join(part for part in parts if part) or abstract
            break
    published = datetime.fromtimestamp(path.stat().st_mtime).date().isoformat()
    return SeedMeta(arxiv_id="", title=title, year=int(published[:4]), published=published,
                    authors=[], abstract=abstract, local_path=str(path))


def parse_arxiv_id(text: str) -> str | None:
    m = ARXIV_ID_RE.search(text)
    return m.group(1) if m else None


async def arxiv_meta(client: httpx.AsyncClient, arxiv_id: str) -> SeedMeta:
    resp = await client.get(
        "https://export.arxiv.org/api/query", params={"id_list": arxiv_id}
    )
    resp.raise_for_status()
    entry = ET.fromstring(resp.text).find(f"{_ATOM}entry")
    if entry is None:
        raise ValueError(f"arXiv id not found: {arxiv_id}")
    published = (entry.findtext(f"{_ATOM}published") or "").strip()
    return SeedMeta(
        arxiv_id=arxiv_id,
        title=" ".join((entry.findtext(f"{_ATOM}title") or "").split()),
        year=int(published[:4]),
        published=published[:10],
        authors=[
            (a.findtext(f"{_ATOM}name") or "").strip()
            for a in entry.findall(f"{_ATOM}author")
        ],
        abstract=" ".join((entry.findtext(f"{_ATOM}summary") or "").split()),
    )


async def arxiv_search_title(client: httpx.AsyncClient, title: str) -> str:
    resp = await client.get(
        "https://export.arxiv.org/api/query",
        params={"search_query": f'ti:"{title}"', "max_results": 1},
    )
    resp.raise_for_status()
    entry = ET.fromstring(resp.text).find(f"{_ATOM}entry")
    if entry is None:
        raise ValueError(f"no arXiv match for title: {title}")
    arxiv_id = parse_arxiv_id(entry.findtext(f"{_ATOM}id") or "")
    if arxiv_id is None:
        raise ValueError(f"unparseable arXiv id for title: {title}")
    return arxiv_id


async def resolve_seed(client: httpx.AsyncClient, spec: str) -> SeedMeta:
    path = local_seed_path(spec)
    if path:
        return local_meta(path, read_local_text(path))
    arxiv_id = parse_arxiv_id(spec) or await arxiv_search_title(client, spec)
    return await arxiv_meta(client, arxiv_id)


async def fetch_pdf_text(client: httpx.AsyncClient, arxiv_id: str, cache_dir: Path) -> str:
    cache_dir.mkdir(parents=True, exist_ok=True)
    txt_path = cache_dir / f"{arxiv_id}.txt"
    if txt_path.exists():
        return txt_path.read_text()
    pdf_path = cache_dir / f"{arxiv_id}.pdf"
    if not pdf_path.exists():
        logger.info("downloading arXiv PDF {}", arxiv_id)
        resp = await client.get(f"https://arxiv.org/pdf/{arxiv_id}", follow_redirects=True)
        resp.raise_for_status()
        pdf_path.write_bytes(resp.content)
    with pymupdf.open(pdf_path) as doc:
        text = "".join(page.get_text() for page in doc)
    txt_path.write_text(text)
    return text


def split_references(text: str) -> tuple[str, str]:
    """Split full text into (body, references) at the last References heading.

    Appendices after the bibliography are kept in the body.
    """
    matches = list(re.finditer(r"^\s*(References|Bibliography|REFERENCES)\s*$", text, re.M))
    if not matches:
        return text, ""
    start = matches[-1].start()
    refs_and_after = text[start:]
    appendix = re.search(r"^\s*(A|Appendix)\s+[A-Z][^\n]{2,80}$", refs_and_after, re.M)
    if appendix and appendix.start() > 2000:
        return text[:start] + refs_and_after[appendix.start():], refs_and_after[: appendix.start()]
    return text[:start], refs_and_after


def http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(headers=_HEADERS, timeout=httpx.Timeout(30.0, read=120.0))
