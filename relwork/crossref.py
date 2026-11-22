"""Cached Crossref bibliography lookup for enrichment."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from loguru import logger

from relwork.scholar import HttpCache, title_matches

API = "https://api.crossref.org"


class CrossrefClient:
    def __init__(self, cache_path: Path) -> None:
        self._cache = HttpCache(cache_path)
        self._client = httpx.AsyncClient(headers={"User-Agent": "relwork/0.1"}, timeout=30.0)
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
        url = str(httpx.URL(f"{API}{path}", params=params or {}))
        cached = self._cache.get(url)
        if cached is not None:
            return json.loads(cached) if cached else None
        for attempt in range(5):
            async with self._lock:
                wait = 0.25 - (time.monotonic() - self._last)
                if wait > 0:
                    await asyncio.sleep(wait)
                try:
                    response = await self._client.get(url)
                except httpx.HTTPError as exc:
                    logger.warning("crossref transport error {}: {}", path, exc)
                    response = None
                self._last = time.monotonic()
            if response is not None:
                if response.status_code == 200:
                    self._cache.put(url, response.text)
                    return response.json()
                if response.status_code == 404:
                    self._cache.put(url, "")
                    return None
                if response.status_code != 429 and response.status_code < 500:
                    response.raise_for_status()
            logger.warning("crossref {} on {} (attempt {})",
                           response.status_code if response is not None else "transport", path, attempt + 1)
            if attempt < 4:
                await asyncio.sleep(min(8, 2 * (attempt + 1)))
        return None

    @staticmethod
    def _bib_work(work: dict[str, Any]) -> dict[str, Any]:
        affiliations: list[str] = []
        for author in work.get("author") or []:
            for item in author.get("affiliation") or []:
                name = item.get("name") or ""
                if name and name not in affiliations:
                    affiliations.append(name)
        doi = work.get("DOI") or ""
        issued = ((work.get("issued") or {}).get("date-parts") or [[]])[0]
        return {
            "title": (work.get("title") or [""])[0],
            "authors": [{"name": " ".join(filter(None, (a.get("given"), a.get("family"))))}
                        for a in work.get("author") or []],
            "venue": (work.get("container-title") or [""])[0],
            "year": issued[0] if issued else None,
            "externalIds": {"DOI": doi},
            "url": work.get("URL") or (f"https://doi.org/{doi}" if doi else ""),
            "affiliations": affiliations[:8],
        }

    async def bib_by_doi(self, doi: str) -> dict[str, Any] | None:
        data = await self._get(f"/works/{quote(doi, safe='/')}")
        return self._bib_work(data["message"]) if data and data.get("message") else None

    async def bib_by_title(self, title: str) -> dict[str, Any] | None:
        data = await self._get("/works", {"query.bibliographic": title, "rows": 5})
        for work in ((data or {}).get("message") or {}).get("items") or []:
            if title_matches(title, (work.get("title") or [""])[0]):
                return self._bib_work(work)
        return None
