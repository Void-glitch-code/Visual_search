from __future__ import annotations

import os
import time
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

API_URL = "https://commons.wikimedia.org/w/api.php"


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def clean_metadata(value: Any) -> str:
    """Convert Commons extmetadata HTML values into readable plain text."""
    if value is None:
        return ""
    if isinstance(value, dict):
        value = value.get("value", "")
    parser = _TextExtractor()
    parser.feed(str(value))
    return " ".join(unescape(" ".join(parser.parts)).split())


@dataclass(frozen=True)
class CommonsFile:
    page_id: int
    title: str
    page_url: str
    download_url: str
    original_url: str
    mime: str
    source_sha1: str
    author: str
    credit: str
    license_name: str
    license_url: str
    attribution_required: str


class CommonsClient:
    """Small, sequential client for the Wikimedia Commons Action API."""

    def __init__(self, user_agent: str | None = None, request_delay: float | None = None):
        configured_agent = user_agent or os.getenv("WIKIMEDIA_USER_AGENT", "").strip()
        if not configured_agent:
            raise ValueError(
                "Set WIKIMEDIA_USER_AGENT to an identifiable application name and "
                "contact method before using the collector."
            )
        self.user_agent = configured_agent

        # A compliant, identifiable User-Agent should include a real contact method.
        # Keep a conservative delay even when one is supplied.
        if request_delay is None:
            request_delay = 1.0 if ("@" in configured_agent or "http" in configured_agent.lower()) else 6.5
        if request_delay < 0:
            raise ValueError("request_delay cannot be negative")
        self.request_delay = request_delay
        self._last_request_at = 0.0

        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": configured_agent,
            "Accept": "application/json, image/avif, image/webp, image/apng, image/*, */*;q=0.8",
        })
        retry = Retry(
            total=4,
            connect=4,
            read=3,
            status=4,
            backoff_factor=2,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            respect_retry_after_header=True,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=1, pool_maxsize=1)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def close(self) -> None:
        self.session.close()

    def _wait_turn(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        wait_for = self.request_delay - elapsed
        if wait_for > 0:
            time.sleep(wait_for)
        self._last_request_at = time.monotonic()

    def search_files(self, search_term: str, limit: int = 50) -> list[CommonsFile]:
        if not search_term.strip():
            raise ValueError("search_term cannot be empty")
        if not 1 <= limit <= 50:
            raise ValueError("limit must be between 1 and 50")

        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": search_term,
            "gsrnamespace": 6,
            "gsrlimit": limit,
            "prop": "imageinfo",
            "iiprop": "url|mime|sha1|extmetadata",
            "iiurlwidth": 1280,
            "format": "json",
            "formatversion": 2,
        }
        self._wait_turn()
        response = self.session.get(API_URL, params=params, timeout=(15, 45))
        response.raise_for_status()
        payload = response.json()

        if "error" in payload:
            error = payload["error"]
            raise RuntimeError(f"Wikimedia API error: {error.get('info', error)}")

        pages = payload.get("query", {}).get("pages", [])
        if isinstance(pages, dict):
            pages = list(pages.values())

        files: list[CommonsFile] = []
        for page in pages:
            imageinfo = page.get("imageinfo") or []
            if not imageinfo:
                continue
            info = imageinfo[0]
            mime = str(info.get("mime", "")).lower()
            if mime not in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
                continue

            metadata = info.get("extmetadata") or {}
            license_name = clean_metadata(metadata.get("LicenseShortName"))
            license_url = clean_metadata(metadata.get("LicenseUrl"))
            # Commons files should be freely reusable, but incomplete machine-readable
            # licence metadata is not sufficient for our collector to make that decision.
            if not license_name:
                continue

            title = str(page.get("title", ""))
            page_url = "https://commons.wikimedia.org/wiki/" + requests.utils.quote(
                title.replace(" ", "_"), safe=":/_()'-.,"
            )
            download_url = info.get("thumburl") or info.get("url")
            original_url = info.get("url") or download_url
            if not download_url or not original_url:
                continue

            try:
                page_id = int(page["pageid"])
            except (KeyError, TypeError, ValueError):
                continue

            files.append(CommonsFile(
                page_id=page_id,
                title=title,
                page_url=page_url,
                download_url=str(download_url),
                original_url=str(original_url),
                mime=mime,
                source_sha1=str(info.get("sha1", "")),
                author=clean_metadata(metadata.get("Artist")),
                credit=clean_metadata(metadata.get("Credit")),
                license_name=license_name,
                license_url=license_url,
                attribution_required=clean_metadata(metadata.get("AttributionRequired")),
            ))
        return files

    def download_bytes(self, url: str, max_bytes: int = 20 * 1024 * 1024) -> bytes:
        self._wait_turn()
        with self.session.get(url, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > max_bytes:
                raise ValueError(f"Image exceeds {max_bytes // (1024 * 1024)} MiB limit")

            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"Image exceeds {max_bytes // (1024 * 1024)} MiB limit")
                chunks.append(chunk)
            return b"".join(chunks)
