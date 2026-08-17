from __future__ import annotations

import logging

import httpx

from graphrag.adapters.wiki.base import WikiPageRecord
from graphrag.config import Settings
from graphrag.exceptions import UpstreamModelError

logger = logging.getLogger(__name__)

_CREATE_MUTATION = """
mutation CreatePage($content: String!, $path: String!, $title: String!, $locale: String!) {
  pages {
    create(
      content: $content
      description: ""
      editor: "markdown"
      isPublished: true
      isPrivate: false
      locale: $locale
      path: $path
      tags: []
      title: $title
    ) {
      responseResult { succeeded errorCode message }
      page { id path title }
    }
  }
}
"""

_UPDATE_MUTATION = """
mutation UpdatePage($id: Int!, $content: String!, $title: String!) {
  pages {
    update(
      id: $id
      content: $content
      description: ""
      editor: "markdown"
      isPublished: true
      isPrivate: false
      tags: []
      title: $title
    ) {
      responseResult { succeeded errorCode message }
      page { id path title }
    }
  }
}
"""

_QUERY_BY_PATH = """
query PageByPath($path: String!, $locale: String!) {
  pages {
    singleByPath(path: $path, locale: $locale) {
      id
      path
      title
      content
    }
  }
}
"""


class WikiJsAdapter:
    """Wiki.js 2.x GraphQL API client."""

    def __init__(self, settings: Settings) -> None:
        self._base = settings.wiki_base_url.rstrip("/")
        self._locale = settings.wiki_locale
        self._token = settings.wiki_api_token
        self._timeout = settings.openai_timeout_seconds

    async def upsert_page(self, *, path: str, title: str, markdown: str) -> WikiPageRecord:
        existing = await self.get_page(path)
        if existing:
            page_id = int(existing.external_id)
            data = await self._graphql(
                _UPDATE_MUTATION,
                {"id": page_id, "content": markdown, "title": title},
            )
            page = data["pages"]["update"]["page"]
            result = data["pages"]["update"]["responseResult"]
        else:
            data = await self._graphql(
                _CREATE_MUTATION,
                {
                    "content": markdown,
                    "path": path,
                    "title": title,
                    "locale": self._locale,
                },
            )
            page = data["pages"]["create"]["page"]
            result = data["pages"]["create"]["responseResult"]

        if not result.get("succeeded"):
            raise UpstreamModelError(
                f"Wiki.js publish failed: {result.get('errorCode')} {result.get('message')}"
            )
        return WikiPageRecord(
            external_id=str(page["id"]),
            path=page["path"],
            title=page["title"],
            markdown=markdown,
        )

    async def get_page(self, path: str) -> WikiPageRecord | None:
        if not self._token:
            return None
        try:
            data = await self._graphql(
                _QUERY_BY_PATH,
                {"path": path, "locale": self._locale},
            )
        except UpstreamModelError:
            return None
        page = data.get("pages", {}).get("singleByPath")
        if not page:
            return None
        return WikiPageRecord(
            external_id=str(page["id"]),
            path=page["path"],
            title=page["title"],
            markdown=page.get("content") or "",
        )

    async def _graphql(self, query: str, variables: dict) -> dict:
        if not self._token:
            raise UpstreamModelError(
                "WIKI_API_TOKEN is not set; complete Wiki.js setup and add the API key to .env"
            )
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }
        url = f"{self._base}/graphql"
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                url,
                json={"query": query, "variables": variables},
                headers=headers,
            )
        if response.status_code >= 400:
            raise UpstreamModelError(f"Wiki.js HTTP {response.status_code}: {response.text[:500]}")
        payload = response.json()
        if payload.get("errors"):
            raise UpstreamModelError(f"Wiki.js GraphQL errors: {payload['errors']}")
        return payload["data"]
