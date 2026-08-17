"""Parse wiki markdown links into graph edges."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from graphrag.adapters.db.models import Edge, Node, WikiPage
from graphrag.domain.wiki_links import ParsedWikiLink, parse_wiki_links, wikijs_api_path
from graphrag.services.wiki_slug_service import resolve_node_by_wiki_path


async def sync_wiki_link_edges(
    session: AsyncSession,
    *,
    source_node_id: UUID,
    markdown: str,
    discovered_by: str = "ingest",
) -> dict[str, int]:
    links = parse_wiki_links(markdown)
    created = 0
    resolved = 0
    target_ids: set[UUID] = set()

    for link in links:
        target = await _resolve_target(session, link)
        if not target or target.id == source_node_id:
            continue
        resolved += 1
        target_ids.add(target.id)
        if await _ensure_wiki_link(session, source_node_id, target.id, link, discovered_by):
            created += 1

    removed = await _remove_stale_links(
        session,
        source_node_id=source_node_id,
        keep_targets=target_ids,
        discovered_by=discovered_by,
    )
    return {"links_parsed": len(links), "resolved": resolved, "created": created, "removed": removed}


async def _resolve_target(session: AsyncSession, link: ParsedWikiLink) -> Node | None:
    node = await resolve_node_by_wiki_path(session, link.node_type, link.slug)
    if node:
        return node
    api_path = wikijs_api_path(link.node_type, link.slug)
    stmt = select(WikiPage).where(WikiPage.path == api_path)
    page = (await session.execute(stmt)).scalar_one_or_none()
    if page:
        return await session.get(Node, page.node_id)
    return None


async def _ensure_wiki_link(
    session: AsyncSession,
    src_id: UUID,
    dst_id: UUID,
    link: ParsedWikiLink,
    discovered_by: str,
) -> bool:
    stmt = select(Edge).where(
        Edge.src_id == src_id,
        Edge.dst_id == dst_id,
        Edge.type == "wiki_link",
    )
    existing = (await session.execute(stmt)).scalar_one_or_none()
    props = {
        "target_path": link.canonical_path,
        "anchor_text": link.anchor_text,
        "discovered_by": discovered_by,
    }
    if existing:
        merged = dict(existing.props or {})
        merged.update(props)
        existing.props = merged
        await session.flush()
        return False
    session.add(
        Edge(
            src_id=src_id,
            dst_id=dst_id,
            type="wiki_link",
            props=props,
        )
    )
    await session.flush()
    return True


async def _remove_stale_links(
    session: AsyncSession,
    *,
    source_node_id: UUID,
    keep_targets: set[UUID],
    discovered_by: str,
) -> int:
    stmt = select(Edge).where(
        Edge.src_id == source_node_id,
        Edge.type == "wiki_link",
    )
    edges = list((await session.execute(stmt)).scalars().all())
    removed = 0
    for edge in edges:
        props = edge.props or {}
        if props.get("discovered_by") != discovered_by:
            continue
        if edge.dst_id not in keep_targets:
            await session.delete(edge)
            removed += 1
    if removed:
        await session.flush()
    return removed
