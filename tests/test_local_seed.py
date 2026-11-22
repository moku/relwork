import asyncio
import hashlib
import zipfile

import pymupdf
import yaml

from relwork import graph as graph_module
from relwork import enrich as enrich_module
from relwork.export import export
from relwork.graph import Graph, S2Client, _fall_back_if_s2_down, crawl
from relwork.sources import read_local_text, resolve_seed


def test_docx_text_and_local_seed_detection(tmp_path, monkeypatch):
    path = tmp_path / "draft.docx"
    xml = (b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
           b'<w:body><w:p><w:r><w:t>A &amp; B</w:t></w:r><w:r><w:t> Draft</w:t></w:r></w:p>'
           b'<w:p><w:r><w:t>Abstract</w:t></w:r></w:p>'
           b'<w:p><w:r><w:t>Our summary.</w:t></w:r></w:p>'
           b'<w:p><w:r><w:t>1 Introduction</w:t></w:r></w:p>'
           b'<w:p><w:r><w:t>References</w:t></w:r></w:p></w:body></w:document>')
    with zipfile.ZipFile(path, "w") as doc:
        doc.writestr("word/document.xml", xml)
    assert read_local_text(path).splitlines() == ["A & B Draft", "Abstract", "Our summary.",
                                                "1 Introduction", "References"]

    class NoNetwork:
        async def get(self, *_args, **_kwargs):
            raise AssertionError("local seed used the network")

    meta = asyncio.run(resolve_seed(NoNetwork(), str(path)))
    assert (meta.title, meta.abstract, meta.arxiv_id, meta.local_path) == (
        "A & B Draft", "Our summary.", "", str(path))
    assert meta.published and meta.year == int(meta.published[:4])

    async def fake_arxiv_meta(_client, arxiv_id):
        return arxiv_id

    monkeypatch.setattr("relwork.sources.arxiv_meta", fake_arxiv_meta)
    assert asyncio.run(resolve_seed(NoNetwork(), "2307.03172")) == "2307.03172"


def test_pdf_text_extraction(tmp_path):
    path = tmp_path / "draft.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "PDF Draft")
        doc.save(path)
    assert "PDF Draft" in read_local_text(path)


def test_local_seed_crawl_setup_and_export(tmp_path, monkeypatch):
    title = "My Unpublished Draft"
    refs = [
        {"label": "14", "title": "A Study of Citation Graphs", "authors": "X. Ding", "year": 2023,
         "venue": "Journal", "doi": "10.1/graph", "arxiv_id": ""},
        {"label": "15", "title": "A Long Title About Local Document Citation Matching", "authors": "A. Author",
         "year": 2024, "venue": "arXiv", "doi": "", "arxiv_id": "2401.12345"},
        {"label": "16", "title": "A Third Paper", "authors": "B. Author", "year": 2022,
         "venue": "Venue", "doi": "", "arxiv_id": ""},
        {"label": "17", "title": "Missing Paper", "authors": "C. Author", "year": 2021,
         "venue": "Other", "doi": "", "arxiv_id": ""},
    ]
    (tmp_path / "seeds.yaml").write_text(yaml.safe_dump([{
        "meta": {"arxiv_id": "", "local_path": str(tmp_path / "draft.docx"), "title": title,
                 "abstract": "Draft abstract", "published": "2026-11-20"},
        "references": refs,
    }]))
    (tmp_path / "facets.yaml").write_text(yaml.safe_dump({"facets": [], "rationale": ""}))

    def node(pid, paper_title):
        return {"paperId": pid, "title": paper_title, "abstract": "", "publicationDate": "2024-01-01",
                "venue": "Venue", "externalIds": {}, "citationCount": 0}

    class FakeClient(S2Client):
        def __init__(self):
            self.calls = []

        async def paper(self, pid):
            self.calls.append(("paper", pid))
            return node("p14", refs[0]["title"])

        async def by_arxiv(self, arxiv_id):
            self.calls.append(("by_arxiv", arxiv_id))
            return node("p15", refs[1]["title"] + " Review")

        async def match_title(self, paper_title):
            self.calls.append(("match_title", paper_title))
            return node("p16", paper_title) if paper_title == refs[2]["title"] else None

        async def edges(self, *_args):
            raise AssertionError("virtual seed should not be expanded")

        async def aclose(self):
            pass

    class FakeLLM:
        async def aclose(self):
            pass

    client = FakeClient()
    monkeypatch.setattr(graph_module, "_source", lambda *_args: client)
    monkeypatch.setattr(graph_module, "LLM", FakeLLM)
    monkeypatch.setattr(graph_module, "MAX_ROUNDS", 0)
    asyncio.run(crawl(tmp_path, 2, ""))

    graph = Graph(tmp_path / "graph.sqlite")
    seed_pid = "local:" + hashlib.sha1(title.encode()).hexdigest()[:12]
    seed = graph.db.execute("SELECT title,abstract,pub_date,depth,is_seed,arxiv_id FROM nodes WHERE pid=?",
                            (seed_pid,)).fetchone()
    assert seed == (title, "Draft abstract", "2026-11-20", 0, 1, "")
    assert graph.db.execute("SELECT dst FROM edges WHERE src=? ORDER BY dst", (seed_pid,)).fetchall() == [
        ("p14",), ("p15",), ("p16",)]
    assert graph.db.execute("SELECT pid,depth FROM nodes WHERE depth=1 ORDER BY pid").fetchall() == [
        ("p14", 1), ("p15", 1), ("p16", 1)]
    assert yaml.safe_load((tmp_path / "unmatched_refs.yaml").read_text()) == [
        {key: refs[3][key] for key in ("label", "title", "authors", "year", "venue")}]
    assert ("paper", "DOI:10.1/graph") in client.calls
    assert ("by_arxiv", "2401.12345") in client.calls
    assert "## 시드 참고문헌 중 인용 그래프에 없는 것" in (tmp_path / "report.md").read_text()
    assert "Missing Paper" in (tmp_path / "report.md").read_text()
    outputs = export(tmp_path)
    assert all(path.exists() for path in outputs.values())
    monkeypatch.setattr(enrich_module, "LLM", FakeLLM)
    monkeypatch.setenv("RELWORK_CORPUS_DB", str(tmp_path / "missing.sqlite"))
    asyncio.run(enrich_module.enrich(tmp_path))
    assert graph.db.execute("SELECT COUNT(*) FROM paper_meta").fetchone()[0] == 0


def test_local_seed_probe_uses_first_reference(tmp_path):
    class FakeClient(S2Client):
        def __init__(self):
            self.calls = []
            self.gave_up = False
            self.max_attempts = S2Client.max_attempts

        async def match_title(self, title):
            self.calls.append(title)
            return None

    client = FakeClient()
    graph = Graph(tmp_path / "graph.sqlite")
    seeds = [{"meta": {"arxiv_id": "", "local_path": "/draft.docx"},
              "references": [{"title": "First Reference"}]}]
    assert asyncio.run(_fall_back_if_s2_down(client, tmp_path, graph, "", "key", seeds)) is client
    assert client.calls == ["First Reference"]
    assert client.max_attempts == S2Client.max_attempts
    seeds[0]["references"] = []
    assert asyncio.run(_fall_back_if_s2_down(client, tmp_path, graph, "", "key", seeds)) is client
    assert client.calls == ["First Reference"]
