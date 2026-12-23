from __future__ import annotations

import os
import random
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
    description: str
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
    """Sequential Commons client with retries for API-level busy errors."""

    def __init__(
        self,
        user_agent: str | None = None,
        request_delay: float | None = None,
        api_retries: int = 4,
    ) -> None:
        agent = user_agent or os.getenv("WIKIMEDIA_USER_AGENT", "").strip()
        if not agent or not ("@" in agent or "http" in agent.lower()):
            raise ValueError(
                "Set WIKIMEDIA_USER_AGENT to an identifiable application name "
                "and contact method (email or URL)."
            )
        if api_retries < 0:
            raise ValueError("api_retries cannot be negative")
        self.request_delay = 1.0 if request_delay is None else request_delay
        if self.request_delay < 0:
            raise ValueError("request_delay cannot be negative")
        self.api_retries = api_retries
        self._last_request_at = 0.0
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": agent,
            "Accept": "application/json, image/*;q=0.9, */*;q=0.8",
        })
        retry = Retry(
            total=3, connect=3, read=2, status=3, backoff_factor=1.5,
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
        remaining = self.request_delay - (time.monotonic() - self._last_request_at)
        if remaining > 0:
            time.sleep(remaining)
        self._last_request_at = time.monotonic()

    def _get_json(self, params: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.api_retries + 1):
            try:
                self._wait_turn()
                response = self.session.get(API_URL, params=params, timeout=(15, 45))
                response.raise_for_status()
                payload = response.json()
                error = payload.get("error")
                if error:
                    info = str(error.get("info", error))
                    code = str(error.get("code", "")).lower()
                    is_busy = (
                        "busy" in info.lower()
                        or code in {"maxlag", "readonly", "ratelimited"}
                    )
                    if is_busy and attempt < self.api_retries:
                        delay = min(30.0, 2.0 ** (attempt + 1)) + random.uniform(0, 0.75)
                        print(f"  [retry] Commons API busy; waiting {delay:.1f}s")
                        time.sleep(delay)
                        last_error = RuntimeError(info)
                        continue
                    raise RuntimeError(f"Wikimedia API error: {info}")
                return payload
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                if attempt >= self.api_retries:
                    break
                delay = min(30.0, 2.0 ** (attempt + 1)) + random.uniform(0, 0.75)
                print(f"  [retry] API request failed; waiting {delay:.1f}s: {exc}")
                time.sleep(delay)
        raise RuntimeError(f"Wikimedia request failed after retries: {last_error}")

    def search_files(self, search_term: str, limit: int = 50) -> list[CommonsFile]:
        if not isinstance(search_term, str) or not search_term.strip():
            raise ValueError("search_term cannot be empty")
        if not 1 <= limit <= 50:
            raise ValueError("limit must be between 1 and 50")
        params = {
            "action": "query", "generator": "search", "gsrsearch": search_term,
            "gsrnamespace": 6, "gsrlimit": limit, "prop": "imageinfo",
            "iiprop": "url|mime|sha1|extmetadata", "iiurlwidth": 1280,
            "format": "json", "formatversion": 2,
        }
        payload = self._get_json(params)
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
            if mime not in {"image/jpeg", "image/png", "image/webp"}:
                continue
            metadata = info.get("extmetadata") or {}
            license_name = clean_metadata(metadata.get("LicenseShortName"))
            if not license_name:
                continue
            title = str(page.get("title", ""))
            description = clean_metadata(metadata.get("ImageDescription"))
            page_url = "https://commons.wikimedia.org/wiki/" + requests.utils.quote(
                title.replace(" ", "_"), safe=":/_()'!-.,"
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
                description=description,
                page_url=page_url,
                download_url=str(download_url),
                original_url=str(original_url),
                mime=mime,
                source_sha1=str(info.get("sha1", "")),
                author=clean_metadata(metadata.get("Artist")),
                credit=clean_metadata(metadata.get("Credit")),
                license_name=license_name,
                license_url=clean_metadata(metadata.get("LicenseUrl")),
                attribution_required=clean_metadata(metadata.get("AttributionRequired")),
            ))
        return files

    def download_bytes(self, url: str, max_bytes: int = 20 * 1024 * 1024) -> bytes:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self._wait_turn()
        with self.session.get(url, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            content_length = response.headers.get("Content-Length")
            if content_length:
                try:
                    too_large = int(content_length) > max_bytes
                except ValueError:
                    too_large = False
                if too_large:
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
