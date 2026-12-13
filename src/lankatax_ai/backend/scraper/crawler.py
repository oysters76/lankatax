from __future__ import annotations

import asyncio
import copy
import logging
import random
import re
from collections.abc import AsyncIterator, Callable
from types import TracebackType
from typing import ClassVar, Self
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup as bs
from httpx import Timeout

from lankatax_ai.backend.scraper.dates import extract_published
from lankatax_ai.backend.scraper.registry import ScrapableURL
from lankatax_ai.backend.scraper.tables import flatten_tables
from lankatax_ai.backend.scraper.types import (
    AsyncCrawlerErrorKind,
    AsyncCrawlerFetchResult,
    AsyncCrawlerParsedPage,
    AsyncCrawlerResult,
)
from lankatax_ai.backend.types import DocumentKind

logger = logging.getLogger(__name__)


class AsyncCrawler:
    CONTENT_SELECTORS: ClassVar[list[str]] = [
        "#ctl00_PlaceHolderMain",
        ".ms-rtestate-field",
        "#contentBox",
        ".ms-WPBody",
    ]

    def __init__(
        self,
        timeout: float = 10.0,
        connect: int = 5,
        retries: int = 3,
        headers: dict[str, str] | None = None,
        min_delay: float = 3,
        max_delay: float = 5,
        pdf_timeout: float = 60.0,
    ):
        self._timeout_size = timeout
        self._connect = connect
        self._retries = retries
        self._headers = headers or {"User-Agent": "LankaTaxAI"}
        self._timeout: httpx.Timeout | None = None
        self._transport: httpx.AsyncHTTPTransport | None = None
        self._client: httpx.AsyncClient | None = None
        self._lock: asyncio.Lock = asyncio.Lock()
        self._min_delay = min_delay
        self._max_delay = max_delay
        self._pdf_timeout = pdf_timeout

        self._regex_heading = re.compile(r"^h[1-6]$")

    async def __aenter__(self) -> Self:
        self._timeout = Timeout(self._timeout_size, connect=self._connect)
        self._transport = httpx.AsyncHTTPTransport(retries=self._retries)
        self._client = httpx.AsyncClient(
            timeout=self._timeout,
            transport=self._transport,
            headers=self._headers,
            follow_redirects=True,
        )
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._client is None:
            return
        if self._client.is_closed:
            return
        await self._client.aclose()
        self._client = None

    async def _rate_limit(self) -> None:
        async with self._lock:
            await asyncio.sleep(random.uniform(self._min_delay, self._max_delay))

    async def _wait_longer(self, attempt: int) -> None:
        await asyncio.sleep(2 ** (attempt + 2))

    async def _wait_shorter(self, attempt: int) -> None:
        await asyncio.sleep(2**attempt)

    async def fetch(
        self,
        url: str,
        attempts: int = 3,
        timeout: float | None = None,
    ) -> AsyncCrawlerResult:
        client = self._client
        if client is None:
            return AsyncCrawlerResult(
                url=url, status_code=-1, response=None, error=AsyncCrawlerErrorKind.exception
            )

        for attempt in range(attempts):
            await self._rate_limit()
            try:
                response = (
                    await client.get(url, timeout=timeout)
                    if timeout is not None
                    else await client.get(url)
                )
            except httpx.TransportError as error:
                # Timeouts and connection resets are common on the registry's
                # SharePoint server, so retry them like a 5xx.
                logger.warning(
                    "Fetch attempt %d/%d failed for %s: %s",
                    attempt + 1,
                    attempts,
                    url,
                    error,
                )
                if attempt + 1 >= attempts:
                    return AsyncCrawlerResult(
                        url=url,
                        status_code=-1,
                        response=None,
                        error=AsyncCrawlerErrorKind.exception,
                    )
                await self._wait_longer(attempt)
                continue
            except Exception:
                logger.exception("Unexpected fetch failure for %s", url)
                return AsyncCrawlerResult(
                    url=url,
                    status_code=-1,
                    response=None,
                    error=AsyncCrawlerErrorKind.exception,
                )

            sc = response.status_code

            if sc in (200, 201):
                return AsyncCrawlerResult(url=url, status_code=sc, response=response, error=None)
            elif sc == 404:
                return AsyncCrawlerResult(
                    url=url,
                    status_code=sc,
                    response=None,
                    error=AsyncCrawlerErrorKind.not_found,
                )
            elif sc == 401:
                return AsyncCrawlerResult(
                    url=url,
                    status_code=sc,
                    response=None,
                    error=AsyncCrawlerErrorKind.no_permission,
                )
            elif sc == 429:
                await self._wait_longer(attempt)
            elif 500 <= sc <= 503:
                await self._wait_shorter(attempt)
            else:
                return AsyncCrawlerResult(
                    url=url,
                    status_code=-1,
                    response=None,
                    error=AsyncCrawlerErrorKind.unknown_error,
                )

        return AsyncCrawlerResult(
            url=url,
            status_code=-1,
            response=None,
            error=AsyncCrawlerErrorKind.retries_exhausted,
        )

    def parse_page(
        self, html: str, base_url: str, selectors: list[str] = CONTENT_SELECTORS
    ) -> AsyncCrawlerParsedPage:
        """Turn a page into text, keeping each table row on one line.

        ``get_text`` emits one line per cell, which separates a rate from the
        label it belongs to; the IRR tables on ird.gov.lk then read as a list of
        numbers. Flattening rows to ``cell | cell`` keeps the association.
        """
        soup = bs(html, "html.parser")

        for noscript in soup.find_all("noscript"):
            noscript.decompose()

        title_tag = soup.find("title")
        title = title_tag.get_text(strip=True) if title_tag else ""

        # Collect content blocks from selectors
        parts_text: list[str] = []
        parts_html: list[str] = []
        seen: set[int] = set()

        for selector in selectors:
            for el in soup.select(selector):
                if id(el) in seen:
                    continue
                seen.add(id(el))
                for parent in el.parents:
                    seen.add(id(parent))
                # The chunker parses raw_html and needs the table markup, so
                # flatten a copy for the text and keep the element untouched.
                text_el = copy.copy(el)
                flatten_tables(text_el)
                text = text_el.get_text(separator="\n", strip=True)
                if text:
                    parts_text.append(text)
                    parts_html.append(str(el))

        # Fallback to body
        if not parts_text:
            body = soup.find("body") or soup
            body_text = body.get_text(separator="\n", strip=True)
            if body_text:
                parts_text.append(body_text)
                parts_html.append(str(body))

        # Collect PDF links
        pdf_links: list[str] = []
        for anchor in soup.find_all("a", href=True):
            href = anchor["href"]
            if isinstance(href, str) and href.lower().endswith(".pdf"):
                pdf_links.append(urljoin(base_url, href))

        published_at, published_source = extract_published(html)
        return AsyncCrawlerParsedPage(
            title=title,
            text="\n\n".join(parts_text),
            raw_html="\n".join(parts_html),
            pdf_links=pdf_links,
            published_at=published_at,
            published_source=published_source,
        )

    async def crawl_url(self, entry: ScrapableURL) -> AsyncCrawlerFetchResult:
        is_pdf = entry.kind == DocumentKind.pdf
        result = await self.fetch(
            entry.url,
            timeout=self._pdf_timeout if is_pdf else None,
        )

        if result.is_error:
            return AsyncCrawlerFetchResult(url=entry.url, entry=entry, error=result.error)

        response = result.response
        if response is None:
            return AsyncCrawlerFetchResult(
                url=entry.url, entry=entry, error=AsyncCrawlerErrorKind.unknown_error
            )

        if is_pdf:
            return AsyncCrawlerFetchResult(
                url=entry.url,
                entry=entry,
                pdf_bytes=response.content,
            )

        parsed = self.parse_page(response.text, entry.url)
        return AsyncCrawlerFetchResult(
            url=entry.url,
            entry=entry,
            parsed_page=parsed,
        )

    async def crawl_batches(
        self,
        entries: list[ScrapableURL],
        max_concurrent: int = 5,
        batch_size: int = 25,
    ) -> AsyncIterator[list[AsyncCrawlerFetchResult]]:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        semaphore = asyncio.Semaphore(max_concurrent)

        async def _limited(entry: ScrapableURL) -> AsyncCrawlerFetchResult:
            async with semaphore:
                try:
                    return await self.crawl_url(entry)
                except Exception:
                    logger.exception("Crawl failed for %s", entry.url)
                    return AsyncCrawlerFetchResult(
                        url=entry.url,
                        entry=entry,
                        error=AsyncCrawlerErrorKind.exception,
                    )

        for start in range(0, len(entries), batch_size):
            batch = entries[start : start + batch_size]
            yield await asyncio.gather(*[_limited(e) for e in batch])

    async def crawl_all(
        self,
        entries: list[ScrapableURL],
        max_concurrent: int = 5,
        on_result: Callable[[AsyncCrawlerFetchResult], None] | None = None,
    ) -> list[AsyncCrawlerFetchResult]:
        results: list[AsyncCrawlerFetchResult] = []
        async for batch in self.crawl_batches(entries, max_concurrent):
            results.extend(batch)
            if on_result:
                for result in batch:
                    on_result(result)
        return results
