"""Markdown templates for wiki pages."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from graphrag.domain.wiki_links import wiki_canonical_path


def _link(node_type: str, slug: str, label: str) -> str:
    return f"[{label}]({wiki_canonical_path(node_type, slug)})"


def render_document_page(
    *,
    title: str,
    slug: str,
    source_uri: str | None,
    updated_at: datetime | None,
    summary: str | None,
    excerpt_sections: list[tuple[str, str]],
    mentioned: list[tuple[str, str, str]],  # type, slug, name
    relations: list[tuple[str, str, str, str]],  # edge_type, dst_type, dst_slug, dst_name
) -> str:
    lines = [f"# {title}", ""]
    meta = []
    if source_uri:
        meta.append(f"source: `{source_uri}`")
    if updated_at:
        meta.append(f"updated: {updated_at.date().isoformat()}")
    if meta:
        lines.append("> " + " · ".join(meta))
        lines.append("")

    if summary:
        lines.extend(["## Summary", "", summary.strip(), ""])

    if mentioned:
        lines.append("## Topics mentioned")
        lines.append("")
        for ntype, nslug, name in mentioned:
            lines.append(f"- {_link(ntype, nslug, name)}")
        lines.append("")

    if excerpt_sections:
        lines.append("## Source excerpts")
        lines.append("")
        for heading, text in excerpt_sections:
            lines.append(f"### {heading}")
            lines.append("")
            lines.append(text.strip())
            lines.append("")

    if relations:
        lines.append("## Graph relations")
        lines.append("")
        for edge_type, dst_type, dst_slug, dst_name in relations:
            lines.append(f"- `{edge_type}` → {_link(dst_type, dst_slug, dst_name)}")
        lines.append("")

    lines.append("---")
    lines.append(f"*Graph node: document · slug `{slug}`*")
    return "\n".join(lines).strip() + "\n"


def render_entity_page(
    *,
    name: str,
    node_type: str,
    slug: str,
    description: str | None,
    mentioned_by: list[tuple[str, str, str]],  # doc slug, doc title, document
    related: list[tuple[str, str, str, str]],  # edge_type, type, slug, name
) -> str:
    lines = [f"# {name}", "", f"> Entity type: `{node_type}`", ""]

    if description:
        lines.extend(["## Description", "", description.strip(), ""])

    if mentioned_by:
        lines.extend(["## Mentioned in", ""])
        for doc_slug, doc_title, _ in mentioned_by:
            lines.append(f"- {_link('document', doc_slug, doc_title)}")
        lines.append("")

    if related:
        lines.extend(["## Related", ""])
        for edge_type, rtype, rslug, rname in related:
            lines.append(f"- `{edge_type}` → {_link(rtype, rslug, rname)}")
        lines.append("")

    lines.append("---")
    lines.append(f"*Graph node: {node_type} · slug `{slug}`*")
    return "\n".join(lines).strip() + "\n"


def render_community_page(
    *,
    label: str,
    slug: str,
    summary: str | None,
    members: list[tuple[str, str, str]],  # type, slug, name
) -> str:
    lines = [f"# {label}", "", "> Community cluster", ""]

    if summary:
        lines.extend(["## Summary", "", summary.strip(), ""])

    if members:
        lines.extend(["## Members", ""])
        for mtype, mslug, mname in members:
            lines.append(f"- {_link(mtype, mslug, mname)}")
        lines.append("")

    lines.append("---")
    lines.append(f"*Community · slug `{slug}`*")
    return "\n".join(lines).strip() + "\n"


def truncate_excerpt(text: str, max_chars: int = 800) -> str:
    t = text.strip()
    if len(t) <= max_chars:
        return t
    return t[: max_chars - 1].rstrip() + "…"
