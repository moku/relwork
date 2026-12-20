"""Venue names: one short, stable name per conference or journal, however a source spells it."""
from __future__ import annotations

import re
from collections import Counter

ARXIV, UNKNOWN = "arXiv", ""

# First match wins, so the more specific names come first.
SHORT_VENUES = [
    ("CVPR", r"computer vision and pattern recognition|\bcvpr"),
    ("ICCV", r"international conference on computer vision(?! theory)|\biccv"),
    ("ECCV", r"european conference on computer vision|\beccv"),
    ("NeurIPS", r"neural information processing systems|neurips"),
    ("ICLR", r"learning representations|\biclr"),
    ("ICML", r"international conference on machine learning(?! and)|\bicml"),
    ("AAAI", r"\baaai"),
    ("EMNLP", r"empirical methods in natural language|emnlp"),
    ("NAACL", r"north american chapter of the association for comp|\bnaacl"),
    ("ACL", r"association for computational linguistics|\bacl\b"),
    ("WACV", r"\bwacv|winter conference on applications"),
    ("RA-L", r"robotics and automation letters"),
    ("ICRA", r"\bicra|conference on robotics and automation"),
    ("IROS", r"\biros\b|intelligent robots and systems"),
    ("RSS", r"robotics: science and systems"),
    ("CoRL", r"conference on robot learning|\bcorl"),
    ("TPAMI", r"pattern analysis and machine intelligence"),
]
# Only merged for display: the stored name keeps what the source said.
_DISPLAY = [
    ("ACM MM", r"acm international conference on multimedia\b(?! (and|retrieval|asia))"),
    ("ICASSP", r"acoustics,? speech,? and signal processing"),
    ("ICIP", r"international conference on image processing(?! theory)"),
    ("ICME", r"conference on multimedia and expo"),
    ("IJCAI", r"international joint conferences? on artificial intelligence"),
    ("IJCNN", r"international joint conference on neural networks"),
    ("3DV", r"international conference on 3d vision"),
    ("BMVC", r"british machine vision conference"),
    ("KDD", r"knowledge discovery (and|&) data mining"),
    ("Angewandte Chemie", r"^angewandte chemie\b"),  # German and international editions
]
# First day (month * 100 + day) by year, from github.com/ccfddl/ccf-deadlines (read 2026-12-20).
CONFERENCE_START: dict[str, dict[int, int]] = {
    "AAAI": {2021: 204, 2022: 224, 2023: 209, 2024: 222, 2025: 227, 2026: 122, 2027: 216},
    "ACL": {2021: 802, 2022: 523, 2023: 710, 2024: 812, 2025: 728, 2026: 705, 2027: 820},
    "BMVC": {2021: 1122, 2022: 1121, 2023: 1120, 2024: 1125, 2025: 1124, 2026: 1123},
    "CoRL": {2021: 1108, 2022: 1215, 2023: 1107, 2024: 1106, 2025: 928, 2026: 1109},
    "CVPR": {2021: 621, 2022: 621, 2023: 620, 2024: 619, 2025: 613, 2026: 605, 2027: 622},
    "ECCV": {2022: 1025, 2024: 1001, 2026: 910},
    "EMNLP": {2021: 1107, 2022: 1209, 2023: 1208, 2024: 1112, 2025: 1105, 2026: 1025},
    "ICCV": {2021: 1012, 2023: 1004, 2025: 1021, 2027: 1005},
    "ICLR": {2021: 503, 2022: 425, 2023: 501, 2024: 507, 2025: 424, 2026: 423, 2027: 426},
    "ICML": {2021: 718, 2022: 717, 2023: 723, 2024: 721, 2025: 713, 2026: 706, 2027: 802},
    "ICRA": {2022: 524, 2023: 530, 2024: 514, 2025: 520, 2026: 602, 2027: 524},
    "IJCAI": {2021: 823, 2022: 725, 2023: 822, 2024: 806, 2025: 819, 2026: 818, 2027: 807},
    "IJCNN": {2022: 719, 2023: 619, 2024: 630, 2025: 701, 2026: 621, 2027: 614},
    "IROS": {2021: 928, 2022: 1023, 2023: 1002, 2024: 1015, 2025: 1021, 2026: 927, 2027: 927},
    "NAACL": {2021: 607, 2022: 711, 2024: 617, 2025: 430, 2027: 601},
    "NeurIPS": {2021: 1207, 2022: 1128, 2023: 1212, 2024: 1211, 2025: 1203, 2026: 1208},
    "RSS": {2021: 712, 2022: 627, 2023: 710, 2024: 715, 2025: 621, 2026: 713, 2027: 706},
    "WACV": {2021: 106, 2022: 105, 2023: 104, 2024: 104, 2025: 301, 2026: 308, 2027: 106},
    "3DV": {2021: 1201, 2022: 913, 2024: 319, 2025: 325, 2026: 320, 2027: 406},
    "ICASSP": {2021: 608, 2022: 507, 2023: 606, 2024: 415, 2025: 408, 2026: 505, 2027: 516},
    "ICIP": {2021: 920, 2022: 1003, 2023: 1009, 2024: 1028, 2025: 915, 2026: 914, 2027: 1129},
    "ICME": {2021: 706, 2022: 719, 2023: 711, 2024: 716, 2025: 630, 2026: 705, 2027: 713},
    "ACM MM": {2021: 1021, 2022: 1011, 2023: 1030, 2024: 1029, 2025: 1029, 2026: 1111, 2027: 1108},
    "KDD": {2021: 814, 2022: 815, 2023: 807, 2024: 825, 2025: 803, 2026: 810, 2027: 801},
}


def short_venue(raw: str) -> str:
    low = raw.lower()
    for short, pattern in SHORT_VENUES:
        if re.search(pattern, low):
            return short + (" Findings" if "findings" in low else " Workshops" if "workshops" in low else "")
    return ""


def venue_name(raw: str) -> str:
    """Name to group by: a short name, ARXIV, or UNKNOWN when nothing usable is recorded."""
    name = " ".join((raw or "").split())
    if not name or re.search(r"(?i)\brepository\b|^(draft|figshare|zenodo)$", name):
        return UNKNOWN
    if re.match(r"(?i)arxiv\b", name):
        return ARXIV
    for short, pattern in _DISPLAY:
        if re.search(pattern, name.lower()):
            return short
    acronym = re.search(r"\(([A-Z0-9][A-Za-z0-9-]{1,11})\)$", name)
    return short_venue(name) or (acronym.group(1) if acronym else name)


def merge_spellings(names: list[str]) -> list[str]:
    """Names that differ only in case, a leading "The" or "&"/"and" take their commonest spelling."""
    def key(name: str) -> str:
        return re.sub(r"^the ", "", name.lower().replace("&", "and"))
    best: dict[str, str] = {}
    for name, _ in Counter(names).most_common():
        best.setdefault(key(name), name)
    return [best[key(name)] for name in names]


def _start(name: str, year: int) -> int | None:
    """First day as month * 100 + day. Years outside the table take the conference's middle known date."""
    known = CONFERENCE_START.get(re.sub(r" (Findings|Workshops)$", "", name))
    return known.get(year) or sorted(known.values())[len(known) // 2] if known else None


def conference_year(name: str, year: int, first_public: str) -> int:
    """Year the conference took place. Indexes give the year of the proceedings, which can be the next one:
    CoRL's volume often appears after New Year; ECCV (even years) and ICCV (odd years) papers are sometimes
    dated a year late. A year before the paper was public is never returned."""
    if not first_public[:4].isdigit() or int(first_public[:4]) >= year:
        return year
    held = _start("CoRL", year - 1) or 0
    corl = name == "CoRL" and first_public[:4] == str(year - 1) and first_public[5:7] <= f"{held // 100:02d}"
    return year - 1 if corl or (name == "ECCV" and year % 2 == 1) or (name == "ICCV" and year % 2 == 0) else year


def place_in_year(name: str, year: int, first_public: str) -> float | None:
    """Position within the year (0 to 1): a conference's first day, otherwise the month of publication.
    None when the month is unknown, e.g. a journal issue of the year after the paper went public."""
    start = _start(name, year)
    if start:
        return round((start // 100 - 1 + (start % 100 - 1) / 31) / 12, 4)
    if first_public[:4] == str(year) and first_public[5:7].isdigit():
        return round((int(first_public[5:7]) - 0.5) / 12, 4)
    return None
