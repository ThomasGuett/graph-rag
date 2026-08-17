"""Render graph nodes as wiki markdown."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from graphrag.adapters.db.models import Chunk, Community, CommunityMember, Document, Edge, Node
from graphrag.config import Settings
from graphrag.domain import wiki_templates as tpl
from graphrag.domain.wiki_links import rewrite_links_for_public_wiki
from graphrag.exceptions import NotFoundError
from graphrag.services.wiki_slug_service import ensure_node_slug


class WikiRenderService:
    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self.session = session
        self.settings = settings

    async def render_node(self, node_id: UUID) -> tuple[str, str, str]:
        """Return (title, wikijs_path, markdown)."""
        node = await self.session.get(Node, node_id)
        if not node:
            raise NotFoundError("node not found")
        slug, wpath, _ = await ensure_node_slug(self.session, node)

        if node.type == "document":
            md = await self._render_document(node, slug)
        elif node.type == "community":
            md = await self._render_community_node(node, slug)
        else:
            md = await self._render_entity(node, slug)

        md = rewrite_links_for_public_wiki(
            md,
            public_base=self.settings.wiki_public_base_url,
            locale=self.settings.wiki_locale,
        )
        return node.name, wpath, md

    async def _render_document(self, node: Node, slug: str) -> str:
        doc = (
            await self.session.execute(select(Document).where(Document.node_id == node.id))
        ).scalar_one_or_none()
        source_uri = doc.source_uri if doc else (node.props or {}).get("source_uri")
        updated = doc.updated_at if doc else node.updated_at

        chunks = list(
            (
                await self.session.execute(
                    select(Chunk)
                    .where(Chunk.node_id == node.id)
                    .order_by(Chunk.created_at.asc())
                )
            ).scalars().all()
        )
        excerpts = [
            (f"Section {i + 1}", tpl.truncate_excerpt(c.text))
            for i, c in enumerate(chunks[:12])
        ]
        summary = (node.props or {}).get("summary")
        if not summary and chunks:
            summary = tpl.truncate_excerpt(chunks[0].text, 400)

        mentioned = await self._mentioned_entities(node.id)
        relations = await self._outgoing_relations(node.id, exclude={"mentions", "wiki_link"})
        return tpl.render_document_page(
            title=node.name,
            slug=slug,
            source_uri=source_uri,
            updated_at=updated,
            summary=summary,
            excerpt_sections=excerpts,
            mentioned=mentioned,
            relations=relations,
        )

    async def _render_entity(self, node: Node, slug: str) -> str:
        desc = (node.props or {}).get("description")
        if not desc:
            chunk = (
                await self.session.execute(
                    select(Chunk).where(Chunk.node_id == node.id).limit(1)
                )
            ).scalar_one_or_none()
            if chunk:
                desc = tpl.truncate_excerpt(chunk.text, 600)

        mentioned_by = await self._documents_mentioning(node.id)
        related = await self._outgoing_relations(node.id, exclude={"mentions"})
        return tpl.render_entity_page(
            name=node.name,
            node_type=node.type,
            slug=slug,
            description=desc,
            mentioned_by=mentioned_by,
            related=related,
        )

    async def _render_community_node(self, node: Node, slug: str) -> str:
        community = (
            await self.session.execute(select(Community).where(Community.node_id == node.id))
        ).scalar_one_or_none()
        if not community:
            chunk = (
                await self.session.execute(
                    select(Chunk).where(Chunk.node_id == node.id).limit(1)
                )
            ).scalar_one_or_none()
            summary = chunk.text if chunk else None
            return tpl.render_community_page(
                label=node.name,
                slug=slug,
                summary=summary,
                members=[],
            )

        members_raw = list(
            (
                await self.session.execute(
                    select(CommunityMember).where(CommunityMember.community_id == community.id)
                )
            ).scalars().all()
        )
        members: list[tuple[str, str, str]] = []
        for m in members_raw[:50]:
            mn = await self.session.get(Node, m.node_id)
            if not mn or mn.type in ("document", "community"):
                continue
            mslug, _, _ = await ensure_node_slug(self.session, mn)
            members.append((mn.type, mslug, mn.name))

        return tpl.render_community_page(
            label=community.label,
            slug=slug,
            summary=community.summary,
            members=members,
        )

    async def _mentioned_entities(self, document_node_id: UUID) -> list[tuple[str, str, str]]:
        stmt = select(Edge).where(
            Edge.src_id == document_node_id,
            Edge.type == "mentions",
        )
        edges = list((await self.session.execute(stmt)).scalars().all())
        out: list[tuple[str, str, str]] = []
        for edge in edges:
            target = await self.session.get(Node, edge.dst_id)
            if not target:
                continue
            slug, _, _ = await ensure_node_slug(self.session, target)
            out.append((target.type, slug, target.name))
        return out

    async def _documents_mentioning(self, entity_id: UUID) -> list[tuple[str, str, str]]:
        stmt = select(Edge).where(Edge.dst_id == entity_id, Edge.type == "mentions")
        edges = list((await self.session.execute(stmt)).scalars().all())
        out: list[tuple[str, str, str]] = []
        for edge in edges:
            doc_node = await self.session.get(Node, edge.src_id)
            if not doc_node or doc_node.type != "document":
                continue
            slug, _, _ = await ensure_node_slug(self.session, doc_node)
            out.append((slug, doc_node.name, "document"))
        return out

    async def _outgoing_relations(
        self,
        node_id: UUID,
        *,
        exclude: set[str],
    ) -> list[tuple[str, str, str, str]]:
        stmt = select(Edge).where(
            (Edge.src_id == node_id) | (Edge.dst_id == node_id)
        )
        edges = list((await self.session.execute(stmt)).scalars().all())
        out: list[tuple[str, str, str, str]] = []
        for edge in edges:
            if edge.type in exclude:
                continue
            other_id = edge.dst_id if edge.src_id == node_id else edge.src_id
            other = await self.session.get(Node, other_id)
            if not other:
                continue
            slug, _, _ = await ensure_node_slug(self.session, other)
            out.append((edge.type, other.type, slug, other.name))
        return out[:30]

    async def nodes_for_document_publish(self, document_node_id: UUID) -> list[UUID]:
        """Node ids to publish after document ingest."""
        ids: list[UUID] = [document_node_id]
        if self.settings.wiki_publish_entities:
            stmt = select(Edge.dst_id).where(
                Edge.src_id == document_node_id,
                Edge.type == "mentions",
            )
            ids.extend(list((await self.session.execute(stmt)).scalars().all()))
        if self.settings.wiki_publish_communities:
            comm_stmt = select(Community.node_id).where(Community.node_id.is_not(None))
            for cid in (await self.session.execute(comm_stmt)).scalars().all():
                if cid:
                    ids.append(cid)
        # dedupe preserve order
        seen: set[UUID] = set()
        ordered: list[UUID] = []
        for nid in ids:
            if nid not in seen:
                seen.add(nid)
                ordered.append(nid)
        return ordered
