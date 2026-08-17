"""Publish rendered markdown to Wiki.js / filesystem."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from graphrag.adapters.db.models import Node, WikiPage
from graphrag.adapters.wiki import build_wiki_adapter
from graphrag.config import Settings
from graphrag.domain.wiki_links import content_hash, slugify, wikijs_api_path
from graphrag.exceptions import ValidationAppError
from graphrag.services.wiki_link_service import sync_wiki_link_edges
from graphrag.services.wiki_render_service import WikiRenderService


class WikiPublishService:
    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self.session = session
        self.settings = settings
        self.renderer = WikiRenderService(session, settings)
        self.adapter = build_wiki_adapter(settings)

    async def publish_node(self, node_id: UUID) -> WikiPage:
        if not self.settings.wiki_enabled:
            raise ValidationAppError("wiki is disabled (WIKI_ENABLED=false)")

        title, path, markdown = await self.renderer.render_node(node_id)
        digest = content_hash(markdown)

        page = await self._get_by_node(node_id)
        if page and page.content_hash == digest and page.sync_status == "published":
            await sync_wiki_link_edges(
                self.session,
                source_node_id=node_id,
                markdown=markdown,
                discovered_by="ingest",
            )
            return page

        try:
            record = await self.adapter.upsert_page(path=path, title=title, markdown=markdown)
            page = await self._upsert_page_row(
                node_id=node_id,
                page=page,
                path=path,
                title=title,
                markdown=markdown,
                digest=digest,
                external_id=record.external_id,
                sync_status="published",
                error=None,
            )
        except Exception as exc:
            page = await self._upsert_page_row(
                node_id=node_id,
                page=page,
                path=path,
                title=title,
                markdown=markdown,
                digest=digest,
                external_id=page.wiki_external_id if page else None,
                sync_status="failed",
                error=str(exc),
            )
            return page

        await sync_wiki_link_edges(
            self.session,
            source_node_id=node_id,
            markdown=markdown,
            discovered_by="ingest",
        )
        await self.session.refresh(page)
        return page

    async def publish_after_ingest(self, document_node_id: UUID) -> dict[str, object]:
        if not self.settings.wiki_enabled or not self.settings.wiki_auto_publish:
            return {"published": 0, "paths": [], "skipped": True, "errors": []}

        node_ids = await self.renderer.nodes_for_document_publish(document_node_id)
        paths: list[str] = []
        errors: list[str] = []
        for nid in node_ids:
            try:
                page = await self.publish_node(nid)
                if page.sync_status == "published":
                    paths.append(page.path)
                elif page.error:
                    errors.append(page.error)
            except Exception as exc:
                errors.append(str(exc))

        return {
            "published": len(paths),
            "paths": paths,
            "errors": errors,
            "skipped": False,
        }

    async def list_pages(
        self,
        *,
        sync_status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[WikiPage]:
        stmt = select(WikiPage).order_by(WikiPage.updated_at.desc()).limit(limit).offset(offset)
        if sync_status:
            stmt = stmt.where(WikiPage.sync_status == sync_status)
        return list((await self.session.execute(stmt)).scalars().all())

    async def get_page_for_node(self, node_id: UUID) -> WikiPage | None:
        return await self._get_by_node(node_id)

    async def get_public_url(self, node_id: UUID) -> str | None:
        page = await self._get_by_node(node_id)
        if not page:
            node = await self.session.get(Node, node_id)
            if not node:
                return None
            slug = (node.props or {}).get("slug") or slugify(node.name)
            path = wikijs_api_path(node.type, slug)
        else:
            path = page.path
        base = self.settings.wiki_public_base_url.rstrip("/")
        return f"{base}/{self.settings.wiki_locale}/{path}"

    async def _get_by_node(self, node_id: UUID) -> WikiPage | None:
        stmt = select(WikiPage).where(WikiPage.node_id == node_id)
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def _upsert_page_row(
        self,
        *,
        node_id: UUID,
        page: WikiPage | None,
        path: str,
        title: str,
        markdown: str,
        digest: str,
        external_id: str | None,
        sync_status: str,
        error: str | None,
    ) -> WikiPage:
        slug = path.split("/")[-1]
        now = datetime.now(UTC)
        if page:
            page.slug = slug
            page.path = path
            page.title = title
            page.markdown = markdown
            page.content_hash = digest
            page.wiki_provider = self.settings.wiki_provider
            if external_id:
                page.wiki_external_id = external_id
            page.sync_status = sync_status
            page.error = error
            if sync_status == "published":
                page.published_at = now
        else:
            page = WikiPage(
                node_id=node_id,
                slug=slug,
                path=path,
                wiki_provider=self.settings.wiki_provider,
                wiki_external_id=external_id,
                title=title,
                markdown=markdown,
                content_hash=digest,
                sync_status=sync_status,
                error=error,
                published_at=now if sync_status == "published" else None,
            )
            self.session.add(page)
        await self.session.flush()
        await self.session.refresh(page)
        return page
