import asyncio
import json

import yaml

from relwork import timeline
from relwork import refs as refs_mod
from relwork.graph import Graph
from relwork.refs import complete_refs
from relwork.timeline import best_sentence, decimal_date, timeline_data, write_timeline

EDGE = {"contexts": [], "intents": [], "influential": False}


def _run(tmp_path, monkeypatch=None):
    g = Graph(tmp_path / "graph.sqlite")
    for pid, title, date, seed in [("S", "Seed: a paper", "2025-03-01", True), ("A", "Alpha", "2024-01-01", False),
                                   ("B", "Beta </script>", "2023", False), ("U", "Undated", "", False),
                                   ("X", "Rejected", "2020-05-05", False)]:
        g.upsert_node({"paperId": pid, "title": title, "publicationDate": date}, 0 if seed else 1, seed)
    for pid, grade in [("A", 3), ("B", 2), ("U", 2), ("X", 1)]:
        g.db.execute("INSERT INTO judgments VALUES (?,?,?,?,?,?,?,?)", (pid, 1, "F1", "[]", "related", grade, "r", "c"))
    g.add_edge("S", "A", EDGE | {"contexts": ["[1] 3.2 4.5", "We build on the Alpha method for all of our experiments [1]."]})
    g.add_edge("S", "X", EDGE)
    g.db.execute("INSERT INTO expanded VALUES ('S','references',2)")
    g.db.commit()
    facet = dict(id="F1", origin="seed", priority="high", name="축", description="", include=[], exclude=[],
                 search_queries=[], anchor_labels=[], anchor_known=[], relation_types=[])
    (tmp_path / "facets.yaml").write_text(yaml.safe_dump({"facets": [facet], "rationale": ""}))
    return g


def test_timeline_counts_references_outside_the_map(tmp_path):
    _run(tmp_path)
    d = timeline_data(tmp_path)
    by = {n["t"]: n for n in d["nodes"]}
    assert d["undated"] == 1 and d["total"] == 4 and "Rejected" not in by
    seed = by["Seed: a paper"]
    assert seed["n"] == 2 and [d["others"][k][0] for k in seed["r"]] == ["Rejected"]
    assert by["Alpha"]["c"] == 1 and by["Alpha"]["n"] is None  # list never fetched
    assert d["edges"][0][3].startswith("We build on")
    assert "Beta </script>" not in write_timeline(tmp_path).read_text()


def test_dates_and_sentences():
    assert decimal_date("2023") == 2023.5
    assert 2024.4 < decimal_date("2024-06-15") < 2024.5
    assert best_sentence([]) == ""


def test_complete_refs_adds_map_edges_but_no_candidates(tmp_path, monkeypatch):
    g = _run(tmp_path)
    asked = []

    async def fake(client, pids):
        asked.append(pids)
        # "b-v2" is another record of Beta; "new" is not in the graph.
        return {"A": [{"paperId": "b-v2", "title": "Beta </script>", "year": 2023, "citationCount": 5},
                      {"paperId": "new", "title": "New one", "year": 2019, "citationCount": 9}], "B": []}

    monkeypatch.setattr(refs_mod, "_s2_batch", fake)
    (tmp_path / "cache").mkdir()
    asyncio.run(complete_refs(tmp_path))
    assert asked == [["A", "B", "U"]]
    assert g.db.execute("SELECT COUNT(*) FROM edges WHERE src='A' AND dst='B'").fetchone()[0] == 1
    assert g.db.execute("SELECT COUNT(*) FROM nodes WHERE pid IN ('new','b-v2')").fetchone()[0] == 0
    d = timeline_data(tmp_path)
    alpha = next(n for n in d["nodes"] if n["t"] == "Alpha")
    assert alpha["n"] == 2 and [d["others"][k] for k in alpha["r"]] == [["New one", 2019, 9]]
    assert json.loads(g.db.execute("SELECT refs FROM paper_refs WHERE pid='A'").fetchone()[0])[0][0] == "B"
    asyncio.run(complete_refs(tmp_path))
    assert asked[1:] in ([], [["U"]])  # papers the source did not return are asked again, nothing else


def test_title_markup_is_removed():
    assert timeline._plain("CO<sub>2</sub> reduction over <i>Cu</i> at x < 5 and y > 3") == "CO2 reduction over Cu at x < 5 and y > 3"


def test_venue_names():
    from relwork.venues import merge_spellings, venue_name
    for raw, name in {
        "IEEE Robotics and Automation Letters": "RA-L",
        "IEEE International Conference on Robotics and Automation": "ICRA",
        "2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)": "CVPR Workshops",
        "IEEE Workshop/Winter Conference on Applications of Computer Vision": "WACV",
        "Findings of the Association for Computational Linguistics: EMNLP (Findings of EMNLP)": "EMNLP Findings",
        "International Conference on Computer Vision Theory and Applications": "International Conference on Computer Vision Theory and Applications",
        "IEEE-RAS International Conference on Humanoid Robots (Humanoids)": "Humanoids",
        "Angewandte Chemie International Edition": "Angewandte Chemie",
        "arXiv.org": "arXiv", "Figshare": "", "": "",
    }.items():
        assert venue_name(raw) == name
    assert merge_spellings(["Inorganic Chemistry", "Inorganic chemistry", "Inorganic Chemistry"]) == ["Inorganic Chemistry"] * 3


def test_conference_year_is_the_year_it_took_place():
    from relwork.venues import conference_year
    assert conference_year("CoRL", 2025, "2024-06-13") == 2024  # proceedings dated January 2025
    assert conference_year("CoRL", 2025, "2025-03-17") == 2025
    assert conference_year("ECCV", 2023, "2022-07-01") == 2022
    assert conference_year("ICCV", 2026, "2026-03-01") == 2026  # cannot precede the paper itself
    assert conference_year("CVPR", 2026, "2025-11-20") == 2026
    assert conference_year("CoRL", 2025, "") == 2025
    assert conference_year("CoRL", 2023, "2022-12-08") == 2022  # held in December that year


def test_place_in_year_orders_conferences_and_months():
    from relwork.venues import place_in_year
    order = [place_in_year(v, 2025, "2024-12-01") for v in ("WACV", "ICLR", "ICRA", "CVPR", "ICML", "CoRL", "ICCV", "NeurIPS")]
    assert order == sorted(order) and None not in order
    assert place_in_year("CVPR Workshops", 2025, "") == place_in_year("CVPR", 2025, "")
    assert place_in_year("ECCV", 2018, "2018-03-01") is not None  # before the table starts
    assert place_in_year("Nature Catalysis", 2025, "2025-03-11") == round(2.5 / 12, 4)
    assert place_in_year("RA-L", 2026, "2025-09-01") is None
