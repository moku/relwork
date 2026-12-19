import asyncio
import json
import sqlite3
import sys

import httpx
import pymupdf

from relwork import cli, perf


def test_numeric_value():
    assert perf.numeric_value("58.22%") == 58.22
    assert perf.numeric_value("58.22 ± 0.4") == 58.22
    assert perf.numeric_value("58.22+3.09") == 58.22
    assert perf.numeric_value("-0.42") == -0.42
    assert perf.numeric_value("−0.42") == -0.42
    assert perf.numeric_value("N/A") is None


def test_metric_direction_and_normalization():
    assert perf.lower_is_better("RMSE")
    assert perf.lower_is_better("error rate")
    assert perf.lower_is_better("latency (ms)")
    assert not perf.lower_is_better("Accuracy")
    assert perf.normalize_key(" Ref-COCO Dataset ", "dataset") == "refcoco"
    assert perf.normalize_key("Benchmark: RefCOCO", "dataset") == "refcoco"
    assert perf.normalize_key(" Test-A ", "split") == "testa"
    assert perf.normalize_key("Frame-AUC (%)", "metric") == "auc"
    assert perf.normalize_key("AUROC", "metric") == "auc"
    assert perf.normalize_key("Pixel-AUC", "metric") == "pixel-auc"


def row(pid, value, provenance="measured", proposed=False, dataset="COCO Dataset",
        metric="Accuracy (%)", split="test"):
    return {"pid": pid, "title": pid, "year": 2025, "method": f"{pid}-{value}",
            "is_proposed": proposed, "dataset": dataset, "metric": metric,
            "split": split, "value": str(value), "provenance": provenance}


def test_grouping_filters_single_paper_and_prefers_measured_proposed():
    rows = [row("a", "90", "cited"), row("a", "85", "measured"),
            row("a", "80", "measured", True), row("a", "82", "measured", True),
            row("b", "81", "measured"), row("c", "5", dataset="Other")]
    groups = perf.leaderboard_groups(rows)
    assert len(groups) == 1
    key, best = groups[0]
    assert key == ("coco", "accuracy", "test")
    assert [(item["pid"], item["numeric_value"]) for item in best] == [("a", 82), ("b", 81)]


def test_grouping_uses_lowest_value_for_error_metric():
    groups = perf.leaderboard_groups([
        row("a", "1.2", metric="RMSE", proposed=True),
        row("a", "0.8", metric="RMSE", proposed=True),
        row("b", "1.0", metric="RMSE"),
    ])
    assert [item["numeric_value"] for item in groups[0][1]] == [0.8, 1.0]


def make_graph(run_dir):
    run_dir.mkdir()
    db = sqlite3.connect(run_dir / "graph.sqlite")
    db.executescript("""
        CREATE TABLE nodes (pid TEXT PRIMARY KEY, title TEXT, abstract TEXT,
            pub_date TEXT, venue TEXT, arxiv_id TEXT, is_seed INTEGER);
        CREATE TABLE judgments (pid TEXT PRIMARY KEY, grade INTEGER);
        CREATE TABLE paper_meta (pid TEXT PRIMARY KEY, year INTEGER, venue TEXT);
        INSERT INTO nodes VALUES ('seed', 'Seed', '', '2024-01-01', 'node venue', '1234.5678', 1);
        INSERT INTO nodes VALUES ('local', 'Local', '', '2025-01-01', 'draft', '', 1);
        INSERT INTO nodes VALUES ('graded', 'Graded', '', '2025-02-01', 'node venue', '2345.6789', 0);
        INSERT INTO judgments VALUES ('graded', 3);
        INSERT INTO paper_meta VALUES ('graded', 2026, 'meta venue');
    """)
    db.commit()
    db.close()


def test_candidates_include_pdf_seeds_and_old_meta_schema(tmp_path):
    run_dir = tmp_path / "run"
    make_graph(run_dir)
    with sqlite3.connect(run_dir / "graph.sqlite") as db:
        db.row_factory = sqlite3.Row
        papers = perf.candidates(db)
    assert [paper["pid"] for paper in papers] == ["seed", "graded"]
    assert papers[1]["year"] == 2026
    assert papers[1]["venue"] == "meta venue"
    assert papers[1]["oa_pdf"] == ""


def test_pdf_tries_arxiv_then_oa_without_network(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "Results 42.1")
        valid_pdf = doc.tobytes()
    seen = []

    class Response:
        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            pass

    class Client:
        async def get(self, url):
            seen.append(url)
            return Response(b"not a PDF" if len(seen) == 1 else valid_pdf)

    paper = {"pid": "paper", "arxiv_id": "1234.5678", "oa_pdf": "https://example.org/p.pdf"}
    path = asyncio.run(perf.obtain_pdf(paper, tmp_path, Client()))
    assert path == tmp_path / "cache" / "pdf" / "paper.pdf"
    assert seen == ["https://arxiv.org/pdf/1234.5678", "https://example.org/p.pdf"]


def test_pdf_falls_back_to_every_recorded_link(tmp_path):
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "Results 42.1")
        valid_pdf = doc.tobytes()
    seen = []

    def handler(request):
        seen.append(str(request.url))
        ok = request.url.host == "repo.edu"
        return httpx.Response(200 if ok else 403, content=valid_pdf if ok else b"")

    class OpenAlex:
        async def pdf_links(self, doi):
            assert doi == "10.1/x"
            return ["https://pub.org/p.pdf", "https://repo.edu/p.pdf", "https://never.org/p.pdf"]

    paper = {"pid": "p", "arxiv_id": "", "oa_pdf": "https://pub.org/p.pdf", "doi": "https://doi.org/10.1/X"}

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await perf.obtain_pdf(paper, tmp_path, client, OpenAlex())

    assert asyncio.run(run()) == tmp_path / "cache" / "pdf" / "p.pdf"
    assert seen == ["https://pub.org/p.pdf", "https://repo.edu/p.pdf"]


def test_grid_prompt_only_includes_pages_in_text_piece():
    text = "=== PAGE 1 ===\nfirst\n=== PAGE 2 ===\nsecond"
    prompt = perf.grid_prompt("Title", "Abstract", text, [["grid one"], ["grid two"]],
                              "=== PAGE 2 ===\nsecond")
    assert "Page 2:\ngrid two" in prompt
    assert "grid one" not in prompt


def test_cache_skip_force_and_failure_retry_without_network(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    make_graph(run_dir)
    seen = []

    async def fake_pdf(paper, run_dir, client, openalex=None):
        seen.append(("pdf", paper["pid"]))
        return tmp_path / "dummy.pdf"

    async def fake_extract(paper, path, call):
        seen.append(("extract", paper["pid"]))
        return {"pid": paper["pid"], "title": paper["title"], "year": paper["year"],
                "venue": paper["venue"], "arxiv_id": paper["arxiv_id"],
                "grade": paper["grade"], "is_seed": paper["is_seed"], "rows": [],
                "grid": {"tables": [], "prose": []}, "grid_misaligned": 0,
                "fallback": None, "fallback_pieces": 0, "extractor": perf.EXTRACTOR}

    class FakeLLM:
        async def aclose(self):
            pass

    monkeypatch.setattr(perf, "obtain_pdf", fake_pdf)
    monkeypatch.setattr(perf, "LLM", FakeLLM)
    def run(force=False):
        asyncio.run(perf.run_perf(run_dir, limit=1, force=force, extractor=fake_extract))

    run()
    assert seen == [("pdf", "seed"), ("extract", "seed")]
    path = perf.cache_path(run_dir / "perf", "seed")
    assert json.loads(path.read_text())["extractor"] == "grid-v2"
    (run_dir / "perf" / "rows.csv").unlink()
    run()
    assert len(seen) == 2
    assert (run_dir / "perf" / "rows.csv").exists()
    run(force=True)
    assert seen[-2:] == [("pdf", "seed"), ("extract", "seed")]
    data = json.loads(path.read_text())
    data["failure"] = "temporary"
    path.write_text(json.dumps(data))
    run()
    assert seen[-2:] == [("pdf", "seed"), ("extract", "seed")]
    assert (run_dir / "perf" / "rows.csv").exists()
    assert (run_dir / "perf.md").exists()


def test_cli_accepts_perf_options(monkeypatch):
    received = []

    async def fake_run(*args):
        received.append(args)

    monkeypatch.setattr(cli, "run_perf", fake_run)
    monkeypatch.setattr(sys, "argv", ["relwork", "perf", "run", "--grades", "2,3",
                                     "--limit", "5", "--force"])
    cli.main()
    assert received == [(cli.RUNS_DIR / "run", (2, 3), 5, True)]


def test_leaderboard_merges_aliases_scales_and_resolves_columns():
    from relwork.perf import leaderboard_groups, row_dataset, row_metric

    multi = {"dataset": "CUHK Avenue, ShanghaiTech", "condition": "col: Avenue / AUC / Micro"}
    assert row_dataset(multi) == "CUHK Avenue"
    assert row_dataset({"dataset": "CUHK Avenue, ShanghaiTech", "condition": "col: AUC"}) == ""
    assert row_dataset({"dataset": "ETH/UCY"}) == "ETH/UCY"
    assert row_metric({"metric": "AUC", "condition": "col: Avenue / AUC / Macro"}) == "aucmacro"
    assert row_metric({"metric": "Frame-level AUC (%)", "condition": ""}) == "auc"

    def row(pid, dataset, value, split="Test"):
        return {"pid": pid, "dataset": dataset, "metric": "AUC", "split": split, "value": value,
                "provenance": "measured", "is_proposed": True, "condition": ""}

    groups = leaderboard_groups([row("a", "CUHK Avenue", "90.1"), row("b", "Avenue", "0.88", ""),
                                 row("c", "Avenue", "85.0")])
    assert len(groups) == 1
    key, best = groups[0]
    assert key == ("avenue", "auc", "test")
    assert [r["pid"] for r in best] == ["a", "b", "c"]
    assert best[1]["numeric_value"] == 88.0 and best[1]["scaled"]
