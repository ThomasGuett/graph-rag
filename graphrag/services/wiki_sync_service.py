"""Pull wiki page content and refresh wiki_link edges (v2 sync)."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from graphrag.adapters.db.models import WikiPage
from graphrag.adapters.wiki import build_wiki_adapter
from graphrag.config import Settings
from graphrag.domain.wiki_links import content_hash
from graphrag.services.wiki_link_service import sync_wiki_link_edges


class WikiSyncService:
    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self.session = session
        self.settings = settings
        self.adapter = build_wiki_adapter(settings)

    async def sync_all(self) -> dict[str, int]:
        pages = list((await self.session.execute(select(WikiPage))).scalars().all())
        synced = 0
        links = 0
        for page in pages:
            remote = await self.adapter.get_page(page.path)
            if not remote:
                page.sync_status = "stale"
                continue
            page.markdown = remote.markdown
            page.content_hash = content_hash(remote.markdown)
            page.title = remote.title
            page.sync_status = "published"
            stats = await sync_wiki_link_edges(
                self.session,
                source_node_id=page.node_id,
                markdown=remote.markdown,
                discovered_by="sync",
            )
            synced += 1
            links += stats.get("created", 0)
        await self.session.flush()
        return {"pages_synced": synced, "links_created": links}
