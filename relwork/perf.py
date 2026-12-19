"""Extract full-text performance grids and write per-dataset leaderboards."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from typing import Literal

import httpx
import pymupdf
from loguru import logger
from pydantic import BaseModel

from relwork.llm import LLM
from relwork.openalex import OpenAlexClient

EXTRACTOR = "grid-v2"


def read_db(run_dir: Path) -> sqlite3.Connection:
    db = sqlite3.connect(f"file:{run_dir / 'graph.sqlite'}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def candidates(db: sqlite3.Connection, grades: tuple[int, ...] = (3,)) -> list[dict]:
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    meta = "LEFT JOIN paper_meta m ON m.pid=n.pid" if "paper_meta" in tables else ""
    columns = {row[1] for row in db.execute("PRAGMA table_info(paper_meta)")} if meta else set()
    oa_pdf = "COALESCE(m.oa_pdf,'')" if "oa_pdf" in columns else "''"
    doi = "COALESCE(m.doi,'')" if "doi" in columns else "''"
    year = "COALESCE(m.year, CAST(substr(n.pub_date,1,4) AS INTEGER))" if "year" in columns else "CAST(substr(n.pub_date,1,4) AS INTEGER)"
    venue = "COALESCE(NULLIF(m.venue,''),n.venue,'')" if "venue" in columns else "COALESCE(n.venue,'')"
    placeholders = ",".join("?" for _ in grades)
    return [dict(row) for row in db.execute(
        f"SELECT n.pid,n.title,n.abstract,n.arxiv_id,{oa_pdf} AS oa_pdf,{doi} AS doi,"
        f"{year} AS year,{venue} AS venue,COALESCE(j.grade,0) AS grade,n.is_seed "
        f"FROM nodes n LEFT JOIN judgments j ON j.pid=n.pid {meta} "
        f"WHERE (n.is_seed=1 AND (COALESCE(n.arxiv_id,'')<>'' OR {oa_pdf}<>'')) "
        f"OR j.grade IN ({placeholders}) "
        "ORDER BY n.is_seed DESC, j.grade DESC, n.pub_date DESC, n.pid",
        grades,
    )]

GRID_RULES = """Reproduce every model-performance results table in the main paper as a grid:
main comparisons, ablations, and per-benchmark tables. Copy every baseline row and
every value column; never summarize or skip columns. Use TABLE GRIDS to recover exact
row/column alignment because PDF TEXT flattens tables. For each column, include every
header level in header, joined with ' / ' (benchmark / split or sub-column / metric).
Use table-wide dataset, task, metric, split, and condition where shared; a non-empty
column field overrides the table default, while an empty column field uses it. Use the
page number from === PAGE k === markers, or 0 if unknown. Copy the printed caption,
which may be shortened to about 120 characters. List value columns only (never the row-label/method
column) and align values 1:1 with columns; copy
them exactly as printed (including ± and %; omit bold/underline formatting), and use
an empty string for empty or dash cells. Never calculate, infer, or import values.
Tables often group rows under spanning label rows or a label column (backbone, model size,
training data, protocol, category source, setting): put that label in each row's group,
or an empty string if none. method must name the full variant as a reader needs it
(e.g. "Ours (LLaVA-1.5 7B)", not just "w/ X"); if a header level names the model, say so
in that column's condition. Skip appendix tables unless the main body has no results table. Skip non-performance
tables such as dataset statistics, hyperparameters, and compute cost entirely.
Set each row's provenance to measured when this paper ran the results, cited when
results were copied or reported from another paper, or unclear if uncertain. Resolve
citation markers, †/* footnotes, captions, and notes such as 'results from [x]'. A
citation in the method name alone (e.g. MDETR [23]) only identifies the baseline and
does not by itself mean its numbers were copied. Put performance numbers stated only
in running text, and not already in a table, into prose with a short verbatim quote.
If no results are printed, return empty tables and prose lists. Use empty strings for
unknown string fields."""

class GridColumn(BaseModel):
    header: str
    dataset: str
    metric: str
    split: str
    condition: str


class GridRow(BaseModel):
    method: str
    group: str
    is_proposed: bool
    provenance: Literal["measured", "cited", "unclear"]
    values: list[str]


class GridTable(BaseModel):
    caption: str
    page: int
    dataset: str
    task: str
    metric: str
    split: str
    condition: str
    columns: list[GridColumn]
    rows: list[GridRow]


class GridProse(BaseModel):
    method: str
    is_proposed: bool
    dataset: str
    task: str
    metric: str
    value: str
    split: str
    condition: str
    provenance: Literal["measured", "cited", "unclear"]
    quote: str


class GridOut(BaseModel):
    tables: list[GridTable]
    prose: list[GridProse]

def pdf_pages(path: Path) -> list[str]:
    try:
        if not path.is_file():
            return []
        with path.open("rb") as pdf:
            if pdf.read(4) != b"%PDF":
                return []
        with pymupdf.open(path) as doc:
            return [page.get_text() for page in doc]
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning("unreadable PDF {}: {}", path, exc)
        return []


def pdf_text(path: Path) -> str:
    return "\n\n".join(pdf_pages(path)).strip()

async def recorded_links(paper: dict, openalex: OpenAlexClient | None) -> list[str]:
    """Other copies of the paper (repositories, author pages) that OpenAlex knows about."""
    doi = (paper.get("doi") or "").lower().removeprefix("https://doi.org/")
    if openalex is None or not doi:
        return []
    try:
        return await openalex.pdf_links(doi)
    except (RuntimeError, httpx.HTTPError) as exc:
        logger.warning("no PDF links from openalex for {}: {}", paper["pid"], exc)
        return []

async def obtain_pdf(paper: dict, run_dir: Path, client: httpx.AsyncClient,
                     openalex: OpenAlexClient | None = None) -> Path | None:
    path = run_dir / "cache" / "pdf" / f"{paper['pid']}.pdf"
    if path.exists() and pdf_text(path):
        return path
    arxiv_url = f"https://arxiv.org/pdf/{paper['arxiv_id']}" if paper["arxiv_id"] else ""
    tried = list(dict.fromkeys(filter(None, (arxiv_url, paper["oa_pdf"]))))
    if await _download_first(tried, paper, path, client):
        return path
    more = [url for url in await recorded_links(paper, openalex) if url not in tried]
    return path if await _download_first(more, paper, path, client) else None

async def _download_first(urls: list[str], paper: dict, path: Path, client: httpx.AsyncClient) -> bool:
    for url in urls:
        try:
            logger.info("download PDF {} {}", paper["pid"], url)
            response = await client.get(url)
            response.raise_for_status()
            if not response.content.startswith(b"%PDF"):
                logger.warning("non-PDF response for {}", paper["pid"])
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
            if pdf_text(path):
                return True
        except (httpx.HTTPError, OSError) as exc:
            logger.warning("PDF unavailable for {}: {}", paper["pid"], exc)
    return False

_TABLES_CHILD = """
import json, sys, pymupdf
out = []
with pymupdf.open(sys.argv[1]) as doc:
    for page in doc:
        try:
            out.append([t.to_markdown() for t in page.find_tables().tables])
        except Exception:
            out.append([])
print(json.dumps(out))
"""


def page_tables(path: Path) -> list[list[str]] | None:
    """find_tables segfaults on some PDFs, so it runs in a child process; None = crashed."""
    proc = subprocess.run([sys.executable, "-c", _TABLES_CHILD, str(path)], capture_output=True,
                          text=True, timeout=600, stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        logger.warning("find_tables crashed on {} (exit {}); using caption text only", path.name, proc.returncode)
        return None
    return json.loads(proc.stdout)

def verify_value(value: str, text: str) -> bool:
    normalize = lambda s: re.sub(r"\s+", "", s.replace("−", "-"))  # noqa: E731
    return bool(value.strip()) and normalize(value) in normalize(text)


def dedupe(rows: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for row in rows:
        get = row.get if isinstance(row, dict) else lambda name: getattr(row, name)
        key = tuple(get(name) for name in ("method", "dataset", "target", "metric", "split",
                                           "condition", "value", "provenance"))
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out

PAGE_MARKER_RE = re.compile(r"(?m)^(?:=== PAGE \d+ ===|---\s*Page\s+\d+\s*---|\[Page\s+\d+\])\s*$|\f")


def text_chunks(text: str, size: int = 40_000, overlap: int = 2_000) -> list[str]:
    """Split near page boundaries when available, retaining context across cuts."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than size")
    chunks = []
    start = 0
    boundaries = [m.start() for m in PAGE_MARKER_RE.finditer(text)]
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            candidates_at = [p for p in boundaries if start + size // 2 < p <= end]
            if candidates_at:
                end = candidates_at[-1]
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap if end - overlap > start else end
    return chunks


def split_failed_chunk(text: str, overlap: int = 2_000, minimum: int = 8_000) -> list[str]:
    if len(text) + overlap < 2 * minimum:
        return []
    half = len(text) // 2
    candidates = [m.start() for m in PAGE_MARKER_RE.finditer(text)
                  if minimum - overlap // 2 <= m.start() <= len(text) - minimum + overlap // 2]
    cut = min(candidates, key=lambda pos: abs(pos - half)) if candidates else half
    left_end = min(len(text), cut + overlap // 2)
    right_start = max(0, cut - overlap // 2)
    return [text[:left_end], text[right_start:]]


async def call_with_fallback(call, pid: str, stage: str, system: str, text: str,
                             prompt, schema: type[BaseModel]) -> tuple[list[BaseModel], bool, int]:
    result = await call(pid, stage, system, prompt(text), schema)
    if result is not None:
        return [result], False, 0

    async def retry(piece: str, label: str) -> tuple[list[BaseModel], int]:
        answer = await call(pid, label, system, prompt(piece), schema)
        if answer is not None:
            return [answer], 1
        halves = split_failed_chunk(piece)
        if not halves:
            return [], 1
        left, left_count = await retry(halves[0], label + "a")
        right, right_count = await retry(halves[1], label + "b")
        return left + right, left_count + right_count

    parts, pieces = [], 0
    for i, chunk in enumerate(text_chunks(text), 1):
        answers, count = await retry(chunk, f"{stage} chunk {i}")
        parts.extend(answers)
        pieces += count
    return parts, True, pieces


def merge_grid(parts: list[GridOut]) -> GridOut:
    tables: dict[tuple[str, tuple[str, ...]], GridTable] = {}
    prose = []
    for part in parts:
        prose.extend(part.prose)
        for table in part.tables:
            key = (" ".join(table.caption.lower().split()),
                   tuple(" ".join(col.header.lower().split()) for col in table.columns))
            if key not in tables or len(table.rows) > len(tables[key].rows):
                tables[key] = table
    return GridOut(tables=list(tables.values()), prose=prose)


def grid_misaligned(out: GridOut) -> int:
    """Rows whose values cannot be paired; one missing value = unlabeled row-label column, handled."""
    return sum(len(row.values) not in (len(table.columns), len(table.columns) - 1)
               for table in out.tables for row in table.rows)


def flatten_grid(out: GridOut) -> list[dict]:
    rows = []
    skip = {"", "-", "–", "—", "n/a"}
    for table in out.tables:
        for row in table.rows:
            columns = table.columns
            if len(row.values) == len(columns) - 1:
                # the model listed the row-label column (Model/Method) as a header without a value
                columns = columns[1:]
            for column, value in zip(columns, row.values):
                if value.strip().lower() in skip or not re.search(r"\d", value):
                    continue
                rows.append({"method": row.method, "is_proposed": row.is_proposed,
                             "dataset": column.dataset or table.dataset, "target": table.task,
                             "metric": column.metric or table.metric, "value": value, "unit": "",
                             "split": column.split or table.split,
                             "condition": "; ".join(filter(None, (table.condition, row.group,
                                                                   column.condition, f"col: {column.header}"))),
                             "evidence": f"{table.caption} | {row.method} | {column.header}",
                             "provenance": row.provenance, "table": table.caption, "page": table.page})
    for item in out.prose:
        if item.value.strip().lower() in skip:
            continue
        rows.append({"method": item.method, "is_proposed": item.is_proposed,
                     "dataset": item.dataset, "target": item.task, "metric": item.metric,
                     "value": item.value, "unit": "", "split": item.split,
                     "condition": item.condition, "evidence": item.quote,
                     "provenance": item.provenance})
    return rows


CALL_TIMEOUT = 900.0


def perf_concurrency() -> int:
    raw = os.environ.get("PERF_CONCURRENCY", "8")
    try:
        value = int(raw)
        if value > 0:
            return value
    except ValueError:
        pass
    logger.warning("invalid PERF_CONCURRENCY={!r}; using 8", raw)
    return 8


class PerfCaller:
    def __init__(self, llm: LLM) -> None:
        self.llm = llm
        self.sem = asyncio.Semaphore(perf_concurrency())

    async def __call__(self, pid: str, stage: str, system: str, user: str,
                       schema: type[BaseModel]):
        async with self.sem:
            try:
                # A degenerate (repeating) generation can run until the HTTP read timeout (1 h);
                # cap one call so the chunk fallback gets a chance instead.
                return await asyncio.wait_for(
                    self.llm.structured(system, user, schema, thinking=False,
                                        max_tokens=30000, retries=1),
                    timeout=CALL_TIMEOUT)
            except (RuntimeError, TimeoutError) as exc:
                logger.warning("perf {} {} failed: {}", pid, stage, type(exc).__name__ if isinstance(exc, TimeoutError) else exc)
                return None


def cache_path(perf_dir: Path, pid: str) -> Path:
    return perf_dir / "papers" / f"{hashlib.sha1(pid.encode()).hexdigest()[:16]}.json"


def cached(path: Path, force: bool = False) -> bool:
    if force or not path.exists():
        return False
    try:
        data = json.loads(path.read_text())
        return data.get("extractor") == EXTRACTOR and not data.get("failure")
    except (OSError, ValueError, AttributeError):
        return False


def grid_prompt(title: str, abstract: str, full_text: str,
                grids: list[list[str]] | None, body: str) -> str:
    user = f"TITLE: {title}\nABSTRACT:\n{abstract}\n\nPDF TEXT:\n{body}"
    if grids is not None:
        pages = {int(n) for n in re.findall(r"=== PAGE (\d+) ===", body)}
        start = full_text.find(body)
        if start > 0 and not re.match(r"=== PAGE \d+ ===", body):
            previous = re.findall(r"=== PAGE (\d+) ===", full_text[:start])
            if previous:
                pages.add(int(previous[-1]))
        markdown = "\n\n".join(f"Page {number}:\n{grid}"
                              for number, page in enumerate(grids, 1)
                              if number in pages for grid in page)[:120_000]
        user += f"\n\nTABLE GRIDS:\n{markdown}"
    return user


async def extract_paper(paper: dict, path: Path, call: PerfCaller) -> dict:
    start = time.monotonic()
    output = {key: paper.get(key) for key in
              ("pid", "title", "year", "venue", "arxiv_id", "grade", "is_seed")}
    output.update(rows=[], grid=None, grid_misaligned=0, fallback=None,
                  fallback_pieces=0, extractor=EXTRACTOR)
    try:
        full_text = "\n\n".join(f"=== PAGE {i} ===\n{page}"
                                for i, page in enumerate(await asyncio.to_thread(pdf_pages, path), 1)).strip()
        if not full_text:
            output["failure"] = "PDF has no extractable text"
            return output
        supplied_text = full_text[:250_000]
        try:
            grids = await asyncio.to_thread(page_tables, path)
        except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
            logger.warning("table grids unavailable for {}: {}", paper["pid"], exc)
            grids = None
        prompt = lambda body: grid_prompt(paper["title"], paper["abstract"] or "",  # noqa: E731
                                          supplied_text, grids, body)
        parts, chunked, pieces = await call_with_fallback(
            call, paper["pid"], "grid", GRID_RULES, supplied_text, prompt, GridOut)
        if not parts:
            output["failure"] = "Grid extraction returned no result"
            return output
        result = merge_grid(parts)
        output["grid"] = result.model_dump()
        output["grid_misaligned"] = grid_misaligned(result)
        output["fallback"] = "chunked" if chunked else None
        output["fallback_pieces"] = pieces
        rows = dedupe(flatten_grid(result))
        given = f"TITLE: {paper['title']}\nABSTRACT:\n{paper['abstract'] or ''}\n\nPDF TEXT:\n{supplied_text}"
        if grids is not None:
            given += "\n\nTABLE GRIDS:\n" + "\n\n".join(
                f"Page {number}:\n{markdown}" for number, page in enumerate(grids, 1)
                for markdown in page)[:120_000]
        output["rows"] = [{**row, "verified": verify_value(row["value"], given)} for row in rows]
    except (httpx.HTTPError, OSError, RuntimeError, ValueError) as exc:
        output["failure"] = (f"{type(exc).__name__}: {exc}")[:200]
    finally:
        grid = output["grid"] or {"tables": []}
        cells = sum(value.strip().lower() not in {"", "-", "–", "—", "n/a"}
                    for table in grid["tables"] for row in table["rows"] for value in row["values"])
        logger.info("perf {} tables={} cells={} seconds={:.1f}{}", paper["pid"],
                    len(grid["tables"]), cells, time.monotonic() - start,
                    f" failure={output['failure']}" if output.get("failure") else "")
    return output


FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
LOWER_RE = re.compile(r"error|err|loss|eer|fpr|fnr|mae|rmse|mse|fid|fde|ade|latency|time|ms\b|seconds|miss", re.I)
CSV_FIELDS = ("pid", "title", "year", "venue", "grade", "method", "is_proposed", "dataset",
              "target", "metric", "value", "split", "condition", "provenance", "verified", "table", "page")


def numeric_value(value: str) -> float | None:
    match = FLOAT_RE.search(value.replace("−", "-"))
    return float(match.group()) if match else None


def lower_is_better(metric: str) -> bool:
    return bool(LOWER_RE.search(metric))


def normalize_key(value: str, kind: str) -> str:
    value = value.casefold()
    if kind == "dataset":
        value = re.sub(r"\b(?:dataset|benchmark)\b", "", value)
        return re.sub(r"[\W_]+", "", value)
    if kind == "split":
        return re.sub(r"[\W_]+", "", value)
    value = re.sub(r"\(\s*%\s*\)|%|\s+", "", value)
    # "Frame-level AUC", "ROC-AUC" and "Micro-AUC" are the usual frame AUC; macro stays separate.
    bare = re.sub(r"^(?:framelevel|frame|roc|micro)+", "", value.replace("-", ""))
    return "auc" if bare in {"auc", "auroc"} else value


DATASET_SEP_RE = re.compile(r"\s*(?:[,;&]|\s{2,}|\band\b)\s*")


def _column_header(row: dict) -> str:
    match = re.search(r"col: (.*)$", str(row.get("condition") or ""))
    return match.group(1) if match else ""


def row_dataset(row: dict) -> str:
    """The single dataset a number belongs to; "" when the row names several and the column
    header does not pick one (e.g. dataset "CUHK Avenue, ShanghaiTech" with header "Avenue / AUC")."""
    raw = str(row.get("dataset") or "").strip()
    names = [name for name in DATASET_SEP_RE.split(raw) if name.strip()]
    if len(names) <= 1:
        return raw
    header = normalize_key(_column_header(row), "dataset")
    hits = [name for name in names
            if (key := normalize_key(name, "dataset")) and
            (key in header or (len(key) > 5 and key[-6:] in header))]
    return hits[0] if len(hits) == 1 else ""


def row_metric(row: dict) -> str:
    """Metric key, keeping a macro-average marker that only the column header carries."""
    metric = normalize_key(str(row.get("metric") or ""), "metric")
    if metric and "macro" not in metric and re.search(r"\bmacro", _column_header(row), re.I):
        metric += "macro"
    return metric


def _canonical_datasets(keys: set[str]) -> dict[str, str]:
    """Map a dataset key onto a shorter key it ends with after a short prefix
    ("cuhkavenue" -> "avenue", "ucsdped2" -> "ped2")."""
    mapping = {}
    for key in keys:
        shorter = [other for other in keys
                   if other != key and len(other) >= 4 and key.endswith(other)
                   and len(key) - len(other) <= 5]
        mapping[key] = min(shorter, key=len) if shorter else key
    return mapping


def _unify_scale(members: list[dict]) -> None:
    """Fractions (0.862) next to percentages (86.2) for the same metric: scale fractions by 100."""
    values = [row["numeric_value"] for row in members]
    if sum(value > 1.0 for value in values) <= len(values) / 2:
        return
    for row in members:
        if 0.0 < row["numeric_value"] <= 1.0:
            row["numeric_value"] *= 100.0
            row["scaled"] = True


def leaderboard_groups(rows: list[dict]) -> list[tuple[tuple[str, str, str], list[dict]]]:
    keyed = []
    for row in rows:
        value = numeric_value(str(row.get("value") or ""))
        key = (normalize_key(row_dataset(row), "dataset"), row_metric(row),
               normalize_key(str(row.get("split") or ""), "split"))
        if value is None or not key[0] or not key[1]:
            continue
        keyed.append((key, {**row, "dataset": row_dataset(row), "numeric_value": value}))
    canonical = _canonical_datasets({key[0] for key, _ in keyed})
    keyed = [((canonical[key[0]], key[1], key[2]), row) for key, row in keyed]
    # An empty split joins the only named split for that dataset and metric, else "test" if present.
    splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    for key, _ in keyed:
        if key[2]:
            splits[key[:2]].add(key[2])
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for key, row in keyed:
        named = splits[key[:2]]
        if not key[2] and (len(named) == 1 or "test" in named):
            key = (*key[:2], next(iter(named)) if len(named) == 1 else "test")
        groups[key].append(row)
    result = []
    for key, members in groups.items():
        by_paper: dict[str, list[dict]] = defaultdict(list)
        for row in members:
            by_paper[row["pid"]].append(row)
        if len(by_paper) < 2:
            continue
        lower = lower_is_better(key[1])
        if not lower:
            _unify_scale(members)
        def preference(row: dict) -> tuple[int, float]:
            provenance = row.get("provenance")
            tier = (0 if provenance == "measured" and row.get("is_proposed") else
                    1 if provenance == "measured" else 2 if provenance == "cited" else 3)
            return tier, row["numeric_value"] if lower else -row["numeric_value"]
        best = [min(paper_rows, key=preference) for paper_rows in by_paper.values()]
        best.sort(key=lambda row: row["numeric_value"], reverse=not lower)
        result.append((key, best))
    result.sort(key=lambda item: (-len(item[1]), item[0]))
    return result


def _label(best: list[dict], field: str, fallback: str) -> str:
    names = Counter(str(row.get(field) or "").strip() for row in best)
    names.pop("", None)
    return names.most_common(1)[0][0] if names else fallback


def md(value: object) -> str:
    return str(value if value is not None else "").replace("|", "\\|").replace("\n", "<br>")


def load_cache(perf_dir: Path) -> list[dict]:
    papers = []
    for path in sorted((perf_dir / "papers").glob("*.json")):
        try:
            data = json.loads(path.read_text())
            if data.get("extractor") == EXTRACTOR and data.get("pid"):
                papers.append(data)
        except (OSError, ValueError, AttributeError) as exc:
            logger.warning("invalid perf cache {}: {}", path, exc)
    return papers


def write_outputs(run_dir: Path, no_full_text: list[dict]) -> tuple[int, int, int]:
    perf_dir = run_dir / "perf"
    papers = load_cache(perf_dir)
    rows = [{**{key: paper.get(key, "") for key in
                ("pid", "title", "year", "venue", "grade")}, **row}
            for paper in papers if not paper.get("failure") for row in paper.get("rows", [])]
    with (perf_dir / "rows.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    groups = leaderboard_groups(rows)
    failures = sum(bool(paper.get("failure")) for paper in papers)
    lines = ["# 성능 리더보드", "", "자동 추출 — 원문 확인 필요", "",
             f"전체 텍스트: {len(papers)}편 / 없음: {len(no_full_text)}편 · "
             f"결과 행: {len(rows)}개 · 비교 그룹: {len(groups)}개 · 실패: {failures}편", ""]
    for key, best in groups:
        dataset = _label(best, "dataset", key[0])
        metric = _label(best, "metric", key[1])
        if key[1].endswith("macro") and "macro" not in metric.casefold():
            metric += " (macro)"
        split = _label(best, "split", key[2])
        lines.extend([f"## {md(dataset)} · {md(metric)}" + (f" · {md(split)}" if split else ""), "",
                      f"논문 {len(best)}편 · {'낮을수록 좋음' if lower_is_better(key[1]) else '높을수록 좋음'}", "",
                      "| 순위 | 값 | 방법 | 논문 | 출처 | 제안 |",
                      "| ---: | ---: | --- | --- | --- | :---: |"])
        for rank, row in enumerate(best[:10], 1):
            title = str(row.get("title") or "")[:60]
            paper = f"{title} ({row.get('year') or '?'})"
            provenance = {"measured": "측정", "cited": "인용", "unclear": "불명"}.get(
                row.get("provenance"), "불명")
            value = (f"{row['numeric_value']:.4g} ({row['value']})" if row.get("scaled")
                     else str(row["value"]))
            lines.append(f"| {rank} | {md(value)} | {md(row.get('method'))} | "
                         f"{md(paper)} | {provenance} | {'✓' if row.get('is_proposed') else ''} |")
        lines.append("")
    lines.extend(["## 전체 텍스트 없음", ""])
    lines.extend(f"- {md(paper['title'])} ({md(paper['pid'])})" for paper in no_full_text)
    if not no_full_text:
        lines.append("없음")
    (run_dir / "perf.md").write_text("\n".join(lines) + "\n")
    return len(rows), len(groups), failures


async def run_perf(run_dir: Path, grades: tuple[int, ...] = (3,), limit: int | None = None,
                   force: bool = False, extractor=extract_paper) -> None:
    start = time.monotonic()
    with closing(read_db(run_dir)) as db:
        papers = candidates(db, grades)
    if limit is not None:
        papers = papers[:limit]
    perf_dir = run_dir / "perf"
    (perf_dir / "papers").mkdir(parents=True, exist_ok=True)
    pending = []
    for paper in papers:
        if cached(cache_path(perf_dir, paper["pid"]), force):
            grid = json.loads(cache_path(perf_dir, paper["pid"]).read_text()).get("grid") or {"tables": []}
            cells = sum(value.strip().lower() not in {"", "-", "–", "—", "n/a"}
                        for table in grid["tables"] for row in table["rows"] for value in row["values"])
            logger.info("perf {} tables={} cells={} seconds=0.0 cached", paper["pid"], len(grid["tables"]), cells)
        else:
            pending.append(paper)
    pdf_sem = asyncio.Semaphore(4)
    oa_key = os.environ.get("RELWORK_OPENALEX_API_KEY", "")
    openalex = OpenAlexClient(run_dir / "cache" / "openalex.sqlite", oa_key) if oa_key else None
    async with httpx.AsyncClient(follow_redirects=True, timeout=120.0,
                                 headers={"User-Agent": "relwork/0.1"}) as client:
        async def pdf_for(paper: dict) -> tuple[Path | None, float]:
            async with pdf_sem:
                started = time.monotonic()
                return await obtain_pdf(paper, run_dir, client, openalex), time.monotonic() - started
        try:
            downloads = await asyncio.gather(*(pdf_for(paper) for paper in pending))
        finally:
            if openalex:
                await openalex.aclose()
    paths = [path for path, _ in downloads]
    no_full_text = [paper for paper, path in zip(pending, paths) if path is None]
    for paper, (path, seconds) in zip(pending, downloads):
        if path is None:
            logger.info("perf {} tables=0 cells=0 seconds={:.1f} no full text", paper["pid"], seconds)
    ready = [(paper, path) for paper, path in zip(pending, paths) if path is not None]
    if ready:
        llm = LLM()
        try:
            call = PerfCaller(llm)
            paper_sem = asyncio.Semaphore(perf_concurrency())
            async def one(paper: dict, path: Path) -> dict:
                async with paper_sem:
                    return await extractor(paper, path, call)
            results = await asyncio.gather(*(one(paper, path) for paper, path in ready))
        finally:
            await llm.aclose()
        for paper, result in zip((paper for paper, _ in ready), results):
            cache_path(perf_dir, paper["pid"]).write_text(
                json.dumps(result, ensure_ascii=False, indent=2))
    rows, groups, failures = write_outputs(run_dir, no_full_text)
    logger.info("perf summary papers={} full_text={} no_full_text={} rows={} groups={} failures={} seconds={:.1f}",
                len(papers), len(load_cache(perf_dir)), len(no_full_text), rows, groups, failures,
                time.monotonic() - start)
