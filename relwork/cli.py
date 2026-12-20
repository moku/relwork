"""Command-line entry point.

    relwork new <run> --seed <arxiv id|url|title|path to .docx/.pdf draft> [--seed ...]
    relwork seed <run>      # stage 1: read seeds -> seeds.yaml
    relwork facets <run>    # stage 2: seeds + context.md -> facets.yaml (human edits it)
    relwork crawl <run> [--depth 2]  # stage 3: citation-graph exploration -> report.md
    relwork enrich <run>    # venue/year + affiliations + complete reference lists for accepted papers
    relwork export <run>    # accepted subgraph -> nodes.csv, edges.csv, graph.mmd, graph.html, timeline.html
    relwork refs <run>      # only the reference-list part of enrich
    relwork timeline <run>  # only timeline.html
    relwork perf <run> [--grades 3] [--limit N] [--force]  # full-text performance leaderboard

context.md is free-form: research goal, idea, papers found so far, decisions, open
questions, low-interest areas. It steers facet design and later judgements.
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

import yaml
from loguru import logger

from relwork.dedupe import merge_duplicates
from relwork.enrich import enrich
from relwork.export import export
from relwork.graph import Graph, crawl, write_report
from relwork.models import FacetSet
from relwork.llm import LLM
from relwork.perf import run_perf
from relwork.refs import complete_refs
from relwork.seed import build_facets, build_seed
from relwork.timeline import write_timeline

RUNS_DIR = Path(os.environ.get("RELWORK_RUNS_DIR") or Path(__file__).resolve().parent.parent / "runs")

CONTEXT_TEMPLATE = """# 연구 맥락

> 자유 형식. 축 생성과 이후 판단의 기준이 된다. 비워 두면 시드만 보고 축을 만든다.

## 연구 목적 / 핵심 아이디어

## 시드와의 차이

## 지금까지 찾은 자료

## 결정·가정

## 열린 질문

## 관심 낮음
"""


def _dump(path: Path, data: object) -> None:
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100))


def cmd_new(run: str, seeds: list[str]) -> None:
    run_dir = RUNS_DIR / run
    run_dir.mkdir(parents=True, exist_ok=True)
    _dump(run_dir / "run.yaml", {"seeds": seeds})
    context_path = run_dir / "context.md"
    if not context_path.exists():
        context_path.write_text(CONTEXT_TEMPLATE)
    logger.info("created run {}", run_dir)


async def cmd_seed(run: str) -> None:
    run_dir = RUNS_DIR / run
    specs: list[str] = yaml.safe_load((run_dir / "run.yaml").read_text())["seeds"]
    llm = LLM()
    try:
        results = [await build_seed(run_dir, spec, llm) for spec in specs]
    finally:
        await llm.aclose()
    _dump(run_dir / "seeds.yaml", results)
    logger.info("wrote {}", run_dir / "seeds.yaml")


async def cmd_facets(run: str) -> None:
    run_dir = RUNS_DIR / run
    seeds = yaml.safe_load((run_dir / "seeds.yaml").read_text())
    context_path = run_dir / "context.md"
    context = context_path.read_text() if context_path.exists() else ""
    llm = LLM()
    try:
        facet_set = await build_facets(seeds, context, llm)
    finally:
        await llm.aclose()
    _dump(run_dir / "facets.yaml", facet_set.model_dump())
    logger.info("wrote {}", run_dir / "facets.yaml")


def render_images(run_dir: Path) -> None:
    """graph.png = network view of graph.html, timeline.png = first view of timeline.html,
    graph_tree.png = discovery tree (mermaid).

    Needs node + a puppeteer install (RELWORK_PUPPETEER_DIR, e.g. a mermaid-cli dir).
    """
    import subprocess

    LLM()  # loads .env into os.environ
    pdir = os.environ.get("RELWORK_PUPPETEER_DIR", "")
    if not pdir:
        logger.info("RELWORK_PUPPETEER_DIR not set; skipping PNG rendering")
        return
    script = Path(__file__).resolve().parent.parent / "scripts" / "screenshot.cjs"
    subprocess.run(["node", str(script), pdir, str(run_dir / "graph.html"), str(run_dir / "graph.png")],
                   check=True, stdin=subprocess.DEVNULL)
    subprocess.run(["node", str(script), pdir, str(run_dir / "timeline.html"), str(run_dir / "timeline.png"), "full"],
                   check=True, stdin=subprocess.DEVNULL)
    # mermaid's default limits replace large diagrams with an error image, and mmdc still exits 0.
    mmd_config = run_dir / "mermaid.config.json"
    mmd_config.write_text('{"maxTextSize": 10000000, "maxEdges": 100000}')
    subprocess.run([f"{pdir}/node_modules/.bin/mmdc", "-i", str(run_dir / "graph.mmd"), "-o",
                    str(run_dir / "graph_tree.png"), "-s", "2", "-b", "white", "-c", str(mmd_config)],
                   check=True, stdin=subprocess.DEVNULL, capture_output=True)
    logger.info("wrote {} and {}", run_dir / "graph.png", run_dir / "graph_tree.png")


def main() -> None:
    parser = argparse.ArgumentParser(prog="relwork")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_new = sub.add_parser("new")
    p_new.add_argument("run")
    p_new.add_argument("--seed", action="append", required=True)
    for name in ("seed", "facets"):
        sub.add_parser(name).add_argument("run")
    sub.add_parser("export").add_argument("run")
    sub.add_parser("enrich").add_argument("run")
    sub.add_parser("refs").add_argument("run")
    sub.add_parser("timeline").add_argument("run")
    p_crawl = sub.add_parser("crawl")
    p_crawl.add_argument("run")
    p_crawl.add_argument("--depth", type=int, default=2)
    p_crawl.add_argument("--source", choices=["s2", "openalex"], default="",
                         help="citation source for a new graph (default s2; an existing graph keeps its own)")
    p_perf = sub.add_parser("perf")
    p_perf.add_argument("run")
    p_perf.add_argument("--grades", default="3")
    p_perf.add_argument("--limit", type=int)
    p_perf.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.cmd == "new":
        cmd_new(args.run, args.seed)
    elif args.cmd == "seed":
        asyncio.run(cmd_seed(args.run))
    elif args.cmd == "facets":
        asyncio.run(cmd_facets(args.run))
    elif args.cmd == "enrich":
        LLM()  # loads .env into os.environ
        asyncio.run(enrich(RUNS_DIR / args.run))
        asyncio.run(complete_refs(RUNS_DIR / args.run))
        merge_duplicates(Graph(RUNS_DIR / args.run / "graph.sqlite"))  # last: it compares authors and reference lists
    elif args.cmd == "refs":
        LLM()  # loads .env into os.environ
        asyncio.run(complete_refs(RUNS_DIR / args.run))
    elif args.cmd == "timeline":
        logger.info("wrote {}", write_timeline(RUNS_DIR / args.run))
    elif args.cmd == "export":
        run_dir = RUNS_DIR / args.run
        if (run_dir / "graph.sqlite").exists() and (run_dir / "facets.yaml").exists():
            # enrich runs after crawl, so the report is rewritten here to pick up its metadata.
            facets = FacetSet.model_validate(yaml.safe_load((run_dir / "facets.yaml").read_text()))
            context = (run_dir / "context.md").read_text() if (run_dir / "context.md").exists() else ""
            write_report(run_dir, Graph(run_dir / "graph.sqlite"), facets, context)
        for path in export(RUNS_DIR / args.run).values():
            logger.info("wrote {}", path)
        logger.info("wrote {}", write_timeline(RUNS_DIR / args.run))
        render_images(RUNS_DIR / args.run)
    elif args.cmd == "crawl":
        LLM()  # loads .env into os.environ
        asyncio.run(crawl(RUNS_DIR / args.run, args.depth, os.environ.get("RELWORK_S2_API_KEY", ""),
                          os.environ.get("RELWORK_OPENALEX_API_KEY", ""), args.source))
    elif args.cmd == "perf":
        try:
            grades = tuple(int(grade.strip()) for grade in args.grades.split(","))
        except ValueError:
            parser.error("--grades must be comma-separated integers")
        if not grades or any(grade not in (2, 3) for grade in grades):
            parser.error("--grades must contain 2 and/or 3")
        if args.limit is not None and args.limit < 0:
            parser.error("--limit must be nonnegative")
        asyncio.run(run_perf(RUNS_DIR / args.run, grades, args.limit, args.force))


if __name__ == "__main__":
    main()
