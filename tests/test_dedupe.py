import json

from relwork.dedupe import merge_duplicates, title_key
from relwork.enrich import _ensure_paper_meta
from relwork.graph import Graph

LONG = "Controllable Cu<sub>0</sub>–Cu<sup>+</sup> Sites for Electrocatalytic Reduction"


def _add(g, pid, title, date, venue="", cites=0, grade=None, authors=(), arxiv="", seed=False):
    g.upsert_node({"paperId": pid, "title": title, "publicationDate": date, "venue": venue, "citationCount": cites,
                   "abstract": pid, "externalIds": {"ArXiv": arxiv}}, 1, seed)
    if grade is not None:
        g.db.execute("INSERT INTO judgments VALUES (?,?,?,?,?,?,?,?)", (pid, 1, "F1", "[]", "r", grade, pid, ""))
        g.db.execute("INSERT INTO paper_meta (pid,venue,year,authors,doi) VALUES (?,?,?,?,?)",
                     (pid, venue, int(date[:4]), json.dumps(list(authors)), "10/" + pid))


def _edge(g, src, dst, contexts=()):
    g.add_edge(src, dst, {"contexts": list(contexts), "intents": [], "influential": False})


def test_title_key_ignores_markup_and_symbols():
    assert title_key("CO<sub>2</sub>‐to–C2") == title_key("CO₂-to-C 2") == title_key("CO2 to C2")


def test_duplicates_become_one_paper(tmp_path):
    g = Graph(tmp_path / "graph.sqlite")
    _ensure_paper_meta(g)
    g.db.execute("CREATE TABLE paper_refs (pid TEXT PRIMARY KEY, refs TEXT)")
    _add(g, "pre", LONG, "2024-03-01", "arXiv.org", 90, 3, ["Li Wei"], arxiv="2403.1")
    _add(g, "pub", LONG.replace("–", "‐"), "2025-01-05", "Nature Catalysis", 5, 2, ["Wei Li"])
    _add(g, "other", "Some other paper on copper catalysts and selectivity", "2025-02-01", "Small", 1, 2, ["Kim"])
    _edge(g, "other", "pre", ["a sentence"])
    _edge(g, "other", "pub")
    _edge(g, "pub", "pre")
    g.db.execute("INSERT INTO expanded VALUES ('pre','references',40)")
    g.db.execute("INSERT INTO paper_refs VALUES ('other', ?)", (json.dumps([["pre", "t", 2024, 1], ["pub", "t", 2025, 1]]),))
    assert merge_duplicates(g) == 1
    assert {r[0] for r in g.db.execute("SELECT pid FROM nodes")} == {"pub", "other"}
    assert g.db.execute("SELECT pub_date, arxiv_id, citation_count FROM nodes WHERE pid='pub'").fetchone() == ("2024-03-01", "2403.1", 90)
    assert g.db.execute("SELECT grade FROM judgments WHERE pid='pub'").fetchone() == (3,)
    assert g.db.execute("SELECT venue, year, doi FROM paper_meta WHERE pid='pub'").fetchone() == ("Nature Catalysis", 2025, "10/pub")
    assert g.db.execute("SELECT src, dst, contexts FROM edges").fetchall() == [("other", "pub", '["a sentence"]')]
    assert g.db.execute("SELECT pid, n FROM expanded").fetchall() == [("pub", 40)]
    assert [r[0] for r in json.loads(g.db.execute("SELECT refs FROM paper_refs").fetchone()[0])] == ["pub"]
    assert merge_duplicates(g) == 0


def test_different_papers_with_one_title_stay(tmp_path):
    g = Graph(tmp_path / "graph.sqlite")
    _ensure_paper_meta(g)
    for i, (title, date, author) in enumerate([("Editorial", "2025-01-01", "A Kim"), ("Editorial", "2025-02-01", "B Lee"),
                                               (LONG, "2015-01-01", "Wei Li"), (LONG, "2025-01-01", "Wei Li"),
                                               (LONG + " Again", "2025-01-01", "A Kim"), (LONG + " Again", "2025-01-01", "B Lee")]):
        _add(g, str(i), title, date, "Small", i, 2, [author])
    assert merge_duplicates(g) == 0
