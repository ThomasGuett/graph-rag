"""Ensure stable slugs and paths on graph nodes."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from graphrag.adapters.db.models import Node
from graphrag.domain.wiki_links import slugify, wiki_canonical_path, wikijs_api_path


async def ensure_node_slug(session: AsyncSession, node: Node) -> tuple[str, str, str]:
    """
    Return (slug, wikijs_path, canonical_path).
    Persists slug on node.props when missing or name changed.
    """
    props = dict(node.props or {})
    slug = props.get("slug")
    if not slug:
        slug = slugify(node.name)
        slug = await _dedupe_slug(session, node.type, slug, exclude_id=node.id)
        props["slug"] = slug
        props["wiki_path"] = wiki_canonical_path(node.type, slug)
        node.props = props
        await session.flush()
    wpath = wikijs_api_path(node.type, slug)
    return slug, wpath, wiki_canonical_path(node.type, slug)


async def resolve_node_by_wiki_path(
    session: AsyncSession,
    node_type: str,
    slug: str,
) -> Node | None:
    slug = slug.strip().lower()
    ntype = node_type.strip().lower()
    stmt = select(Node).where(
        Node.type == ntype,
        Node.props["slug"].astext == slug,
    )
    node = (await session.execute(stmt)).scalar_one_or_none()
    if node:
        return node
    # Fallback: slug derived from name
    stmt = select(Node).where(Node.type == ntype)
    for candidate in (await session.execute(stmt)).scalars().all():
        if slugify(candidate.name) == slug:
            return candidate
    return None


async def _dedupe_slug(
    session: AsyncSession,
    node_type: str,
    slug: str,
    *,
    exclude_id: UUID,
) -> str:
    candidate = slug
    n = 0
    while True:
        stmt = select(Node.id).where(
            Node.type == node_type,
            Node.props["slug"].astext == candidate,
            Node.id != exclude_id,
        )
        exists = (await session.execute(stmt)).scalar_one_or_none()
        if not exists:
            return candidate
        n += 1
        candidate = slugify(slug, suffix=str(n)[:8])
