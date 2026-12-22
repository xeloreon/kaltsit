"""Keenable web search and page fetch, one thin wrapper over the SDK.

Keyless works without an account; with ``KEENABLE_API_KEY`` the limits and the
batch size go up. The SDK is imported lazily so installs without the extra stay
light.
"""

from __future__ import annotations

import logging

from kaltsit.utils.errors import ProviderError

log = logging.getLogger(__name__)


class KeenableClient:
    def __init__(self, api_key: str = "") -> None:
        try:
            from keenable import Keenable
        except ImportError as exc:
            raise ProviderError(
                "keenable is not installed; run `make sync` or `uv sync --extra web`"
            ) from exc
        self._client = Keenable(api_key=api_key or None)

    def search(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        """Top hits as ``{"title", "url", "snippet"}`` dicts."""
        try:
            response = self._client.search(query, max_results=max_results, snippet_max_length=300)
        except Exception as exc:  # SDK raises its own error classes
            raise ProviderError(f"keenable search failed: {exc}") from exc
        log.info(
            "keenable search: query=%r results=%d mode=%s request_id=%s warnings=%s usage=%s",
            query,
            len(response.results),
            response.mode,
            response.request_id,
            [str(w) for w in response.warnings] or None,
            response.usage,
        )
        return [
            {"title": hit.title or "", "url": hit.url or "", "snippet": hit.snippet or ""}
            for hit in response.results
        ]

    def fetch(self, url: str, prompt: str | None = None) -> str:
        """Read one page as markdown, or as an answer when ``prompt`` is given."""
        try:
            response = self._client.fetch([url], prompt=prompt)
        except Exception as exc:
            raise ProviderError(f"keenable fetch failed: {exc}") from exc
        page = next((p for p in response.results if not p.error), None)
        log.info(
            "keenable fetch: url=%s ok=%s request_id=%s",
            url,
            page is not None,
            response.request_id,
        )
        if page is None:
            raise ProviderError(f"keenable could not read {url}")
        return f"{page.url}\n{(page.content or '').strip()}"
