import asyncio
import csv
import json
from types import SimpleNamespace

import pytest

from relwork import enrich as enrich_module
from relwork.crossref import CrossrefClient
from relwork.enrich import _bib_meta, _choose_venue, _merge_bibs
from relwork.export import export
from relwork.graph import BIB_FIELDS, Graph, S2Client, format_authors, write_report
from relwork.openalex import OpenAlexClient
from relwork.scholar import title_matches


@pytest.mark.parametrize(
    ("bib", "node_venue", "aid", "expected"),
    [
        ({"journal": {"name": "Urban Climate"}}, "", "", "Urban Climate"),
        ({"venue": "Building and Environment"}, "", "", "Building and Environment"),
        ({"venue": "IEEE/CVF Conference on Computer Vision and Pattern Recognition"}, "", "", "CVPR"),
        ({}, "", "2401.12345", "arXiv"),
        ({}, "", "", ""),
    ],
)
def test_venue_rule(bib, node_venue, aid, expected):
    assert _bib_meta(bib, node_venue, "2024-01-01", aid, None)[0] == expected


def test_author_formatting_and_link_priority():
    assert format_authors(["Ada", "Ben", "Cam", "Dee"]) == "Ada, Ben, Cam 외 1명"
    assert format_authors(["Ada", "Ben"]) == "Ada, Ben"
    assert format_authors([]) == ""
    bib = {"externalIds": {"DOI": "10.1234/paper", "ArXiv": "2401.12345"},
           "url": "https://example.org/paper", "openAccessPdf": {"url": "https://example.org/paper.pdf"}}
    assert _bib_meta(bib, "", "", "", None)[4:6] == (
        "https://doi.org/10.1234/paper", "https://example.org/paper.pdf")
    bib["externalIds"].pop("DOI")
    assert _bib_meta(bib, "", "", "", None)[4] == "https://arxiv.org/abs/2401.12345"
    bib["externalIds"].pop("ArXiv")
    assert _bib_meta(bib, "", "", "", None)[4] == "https://example.org/paper"


def test_field_wise_merge_order():
    merged, sources = _merge_bibs([
        ("openalex", {"authors": [{"name": "Ada"}], "externalIds": {"DOI": "10.1/a"},
                      "affiliations": ["University A"]}),
        ("crossref", {"authors": [{"name": "Other"}], "venue": "Journal B", "year": 2024,
                      "externalIds": {"DOI": "10.1/b"}, "affiliations": ["University B"]}),
        ("s2", {"venue": "Journal C", "openAccessPdf": {"url": "https://pdf.example/a"}}),
    ])
    assert merged == {"authors": [{"name": "Ada"}], "doi": "10.1/a",
                      "url": "https://doi.org/10.1/a", "affiliations": ["University A"],
                      "venue": "Journal B", "year": 2024, "oa_pdf": "https://pdf.example/a"}
    assert sources == {"authors": "openalex", "doi": "openalex", "url": "openalex",
                       "affiliations": "openalex", "venue": "crossref", "year": "crossref", "oa_pdf": "s2"}
    assert _choose_venue([("openalex", {"venue": "Generic Proceedings"}),
                          ("crossref", {"venue": "IEEE/CVF Conference on Computer Vision and Pattern Recognition"})],
                         "arXiv", "2401.12345", None) == ("CVPR", "crossref")
    assert _choose_venue([("openalex", {"venue": "arXiv (Cornell University)"}),
                          ("crossref", {"venue": "Journal B"})], "", "", None) == ("Journal B", "crossref")


@pytest.mark.parametrize(("expected", "found", "accepted"), [
    ("A Paper: A Study", "A Paper A Study", True),
    ("one two three four five six seven eight nine ten", "one two three four five six seven eight nine ten extra", True),
    ("one two three four five six seven eight nine ten", "one two three four five six seven eight other", False),
])
def test_title_acceptance(expected, found, accepted):
    assert title_matches(expected, found) is accepted


def test_openalex_title_search_and_affiliations(tmp_path, monkeypatch):
    async def fake_get(_self, path, params):
        assert path == "/works"
        assert "authorships" in params["select"]
        return {"results": [
            {"title": "Unrelated Paper", "id": "https://openalex.org/W0"},
            {"title": "A Paper A Study", "id": "https://openalex.org/W1",
             "authorships": [
                 {"author": {"display_name": "Ada"}, "institutions": [{"display_name": "University A"}]},
                 {"author": {"display_name": "Ben"}, "institutions": [],
                  "raw_affiliation_strings": ["Lab B", "University A"]},
             ]},
        ]}

    monkeypatch.setattr(OpenAlexClient, "_get", fake_get)
    client = OpenAlexClient(tmp_path / "oa.sqlite", "key")
    bib = asyncio.run(client.bib_by_title("A Paper: A Study"))
    assert bib["affiliations"] == ["University A", "Lab B"]
    assert [a["name"] for a in bib["authors"]] == ["Ada", "Ben"]
    asyncio.run(client.aclose())


def test_crossref_mapping_and_title_filter(tmp_path, monkeypatch):
    calls = []

    async def fake_get(_self, path, params=None):
        calls.append((path, params))
        work = {"title": ["A Paper A Study"], "author": [
            {"given": "Ada", "family": "Lovelace", "affiliation": [{"name": "University A"}]},
            {"given": "Ben", "family": "B", "affiliation": [{"name": "University A"}, {"name": "Lab B"}]},
        ], "container-title": ["Journal B"], "issued": {"date-parts": [[2024, 3]]},
                "DOI": "10.1234/a", "URL": "https://doi.org/10.1234/a"}
        return {"message": {"items": [{"title": ["Wrong"]}, work]} if params else work}

    monkeypatch.setattr(CrossrefClient, "_get", fake_get)
    client = CrossrefClient(tmp_path / "cr.sqlite")
    bib = asyncio.run(client.bib_by_title("A Paper: A Study"))
    assert bib["authors"] == [{"name": "Ada Lovelace"}, {"name": "Ben B"}]
    assert (bib["venue"], bib["year"], bib["externalIds"]["DOI"]) == ("Journal B", 2024, "10.1234/a")
    assert bib["affiliations"] == ["University A", "Lab B"]
    assert asyncio.run(client.bib_by_doi("10.1234/a")) == bib
    assert calls == [('/works', {"query.bibliographic": "A Paper: A Study", "rows": 5}),
                     ('/works/10.1234/a', None)]
    asyncio.run(client.aclose())


def test_bib_clients_use_their_cached_get(tmp_path, monkeypatch):
    calls = []

    async def fake_s2_get(_self, path, params):
        calls.append((path, params))
        return {"title": "Paper"}

    monkeypatch.setattr(S2Client, "_get", fake_s2_get)
    s2 = S2Client(tmp_path / "s2.sqlite")
    assert asyncio.run(s2.bib("p1")) == {"title": "Paper"}
    assert calls == [("/paper/p1", {"fields": BIB_FIELDS})]
    asyncio.run(s2.aclose())

    async def fake_oa_get(_self, path, params):
        calls.append((path, params))
        return {"id": "https://openalex.org/W1", "title": "Paper",
                "authorships": [{"author": {"display_name": "Ada"}}],
                "primary_location": {"source": {"display_name": "Urban Climate"}},
                "publication_year": 2024, "publication_date": "2024-02-01",
                "ids": {"doi": "https://doi.org/10.1234/paper"},
                "best_oa_location": {"pdf_url": "https://example.org/paper.pdf"}}

    monkeypatch.setattr(OpenAlexClient, "_get", fake_oa_get)
    oa = OpenAlexClient(tmp_path / "oa.sqlite", "key")
    result = asyncio.run(oa.bib("W1"))
    assert calls[-1][0] == "/works/W1"
    assert result["authors"] == [{"name": "Ada"}]
    assert result["venue"] == "Urban Climate"
    assert result["externalIds"]["DOI"] == "10.1234/paper"
    assert result["openAccessPdf"] == {"url": "https://example.org/paper.pdf"}
    asyncio.run(oa.aclose())


def test_enrich_merges_openalex_and_crossref_without_s2_or_pdf(tmp_path, monkeypatch):
    graph = Graph(tmp_path / "graph.sqlite")
    graph.upsert_node({"paperId": "p1", "title": "A Paper", "publicationDate": "2023-01-01",
                       "venue": "arXiv"}, 0, True)
    graph.db.commit()

    class FakeOpenAlex:
        def __init__(self, *_args):
            pass

        async def bib_by_title(self, _title):
            return {"authors": [{"name": "Ada"}], "venue": "arXiv",
                    "externalIds": {"DOI": "10.1234/paper"},
                    "affiliations": ["University A"],
                    "openAccessPdf": {"url": "https://example.org/paper.pdf"}}

        async def aclose(self):
            pass

    class FakeCrossref:
        def __init__(self, *_args):
            pass

        async def bib_by_doi(self, doi):
            assert doi == "10.1234/paper"
            return {"venue": "Journal B", "year": 2024,
                    "authors": [{"name": "Other"}], "affiliations": ["University B"]}

        async def aclose(self):
            pass

    class Unexpected:
        def __init__(self, *_args):
            pass

        async def bib(self, _pid):
            raise AssertionError("S2 should not be called")

        async def structured(self, *_args, **_kwargs):
            raise AssertionError("PDF LLM should not be called")

        async def aclose(self):
            pass

    monkeypatch.setenv("RELWORK_OPENALEX_API_KEY", "key")
    monkeypatch.setenv("RELWORK_CORPUS_DB", str(tmp_path / "missing.sqlite"))
    monkeypatch.setattr(enrich_module, "OpenAlexClient", FakeOpenAlex)
    monkeypatch.setattr(enrich_module, "CrossrefClient", FakeCrossref)
    monkeypatch.setattr(enrich_module, "S2Client", Unexpected)
    monkeypatch.setattr(enrich_module, "LLM", Unexpected)
    asyncio.run(enrich_module.enrich(tmp_path))
    assert graph.db.execute(
        "SELECT venue,year,authors,affiliations,doi,url,oa_pdf,bib_src FROM paper_meta"
    ).fetchone() == ("Journal B", 2024, '["Ada"]', '["University A"]', "10.1234/paper",
                     "https://doi.org/10.1234/paper", "https://example.org/paper.pdf", "openalex+crossref")
    asyncio.run(enrich_module.enrich(tmp_path))
    assert graph.db.execute("SELECT COUNT(*) FROM paper_meta").fetchone()[0] == 1


def test_old_paper_meta_is_migrated_and_affiliations_preserved(tmp_path, monkeypatch):
    graph = Graph(tmp_path / "graph.sqlite")
    graph.upsert_node({"paperId": "p1", "title": "Paper", "publicationDate": "2023-01-01",
                       "venue": "Wrong", "externalIds": {"ArXiv": "2301.12345"}}, 0, True)
    graph.db.execute("CREATE TABLE paper_meta (pid TEXT PRIMARY KEY, venue TEXT, year INTEGER, affiliations TEXT)")
    graph.db.execute("INSERT INTO paper_meta VALUES (?,?,?,?)",
                     ("p1", "arXiv", 2023, json.dumps(["Legacy University"])))
    graph.db.commit()

    class FakeClient:
        def __init__(self, *_args):
            pass

        async def bib(self, _pid):
            return {"authors": [{"name": "Ada"}, {"name": "Ben"}],
                    "journal": {"name": "Urban Climate"}, "year": 2024,
                    "externalIds": {"DOI": "10.1234/paper"}}

        async def aclose(self):
            pass

    class FakeLLM:
        async def structured(self, *_args, **_kwargs):
            raise AssertionError("existing affiliations should be kept")

        async def aclose(self):
            pass

    monkeypatch.setattr(enrich_module, "S2Client", FakeClient)
    class FakeCrossref:
        def __init__(self, *_args):
            pass

        async def bib_by_title(self, _title):
            return None

        async def aclose(self):
            pass

    monkeypatch.setattr(enrich_module, "CrossrefClient", FakeCrossref)
    monkeypatch.setattr(enrich_module, "LLM", FakeLLM)
    monkeypatch.delenv("RELWORK_OPENALEX_API_KEY", raising=False)
    monkeypatch.setenv("RELWORK_CORPUS_DB", str(tmp_path / "missing.sqlite"))
    asyncio.run(enrich_module.enrich(tmp_path))
    row = graph.db.execute("SELECT venue,year,affiliations,authors,doi,url,oa_pdf,bib_src FROM paper_meta").fetchone()
    assert row == ("Urban Climate", 2024, '["Legacy University"]', '["Ada", "Ben"]',
                   "10.1234/paper", "https://doi.org/10.1234/paper", "https://arxiv.org/pdf/2301.12345",
                   "s2+legacy+arxiv")
    assert "bib_src" in {r[1] for r in graph.db.execute("PRAGMA table_info(paper_meta)")}

    (tmp_path / "facets.yaml").write_text("facets: []\nrationale: ''\n")
    outputs = export(tmp_path)
    with outputs["nodes"].open() as fh:
        exported = list(csv.DictReader(fh))[0]
    assert (exported["authors"], exported["doi"], exported["url"]) == (
        "Ada; Ben", "10.1234/paper", "https://doi.org/10.1234/paper")
    assert '"authors": "Ada, Ben"' in outputs["html"].read_text()

    graph.db.execute("INSERT INTO judgments (pid,facet,grade,reason,contrast) VALUES (?,?,?,?,?)",
                     ("p1", "F1", 2, "Relevant", "Different"))
    graph.db.commit()
    facets = SimpleNamespace(facets=[SimpleNamespace(id="F1", name="Facet", priority="high")])
    write_report(tmp_path, graph, facets, "")
    report = (tmp_path / "report.md").read_text()
    assert "| 등급 | 논문 | 저자 | 학회·저널 | 연도 | 홉 |" in report
    assert "[Paper](https://doi.org/10.1234/paper) | Ada, Ben | Urban Climate | 2024" in report
