"""Wiki path, slug, and markdown link parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from uuid import UUID

_WIKI_LINK_RE = re.compile(
    r"\[([^\]]*)\]\((?:https?://[^/]+)?/?wiki/([^/)]+)/([^/)#]+)\)|"
    r"\[\[([^/\]]+)/([^\]]+)\]\]"
)
_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True, slots=True)
class ParsedWikiLink:
    anchor_text: str
    node_type: str
    slug: str
    canonical_path: str  # /wiki/{type}/{slug}


def slugify(name: str, *, suffix: str | None = None) -> str:
    base = _SLUG_RE.sub("-", name.strip().lower()).strip("-") or "page"
    if suffix:
        return f"{base}-{suffix}"
    return base


def wiki_canonical_path(node_type: str, slug: str) -> str:
    return f"/wiki/{node_type.strip().lower()}/{slug}"


def wikijs_api_path(node_type: str, slug: str) -> str:
    """Wiki.js page path (no locale prefix)."""
    return f"{node_type.strip().lower()}/{slug}"


def public_wiki_url(public_base: str, locale: str, node_type: str, slug: str) -> str:
    base = public_base.rstrip("/")
    return f"{base}/{locale}/{wikijs_api_path(node_type, slug)}"


def parse_wiki_links(markdown: str) -> list[ParsedWikiLink]:
    links: list[ParsedWikiLink] = []
    seen: set[tuple[str, str]] = set()
    for match in _WIKI_LINK_RE.finditer(markdown):
        if match.group(2):
            anchor, node_type, slug = match.group(1), match.group(2), match.group(3)
        else:
            node_type, slug = match.group(4), match.group(5)
            anchor = slug.replace("-", " ").title()
        node_type = node_type.strip().lower()
        slug = slug.strip().lower()
        key = (node_type, slug)
        if key in seen:
            continue
        seen.add(key)
        links.append(
            ParsedWikiLink(
                anchor_text=anchor.strip(),
                node_type=node_type,
                slug=slug,
                canonical_path=wiki_canonical_path(node_type, slug),
            )
        )
    return links


def rewrite_links_for_public_wiki(
    markdown: str,
    *,
    public_base: str,
    locale: str,
) -> str:
    """Make /wiki/type/slug links clickable in Wiki.js (locale-prefixed URLs)."""

    def _replace_md(match: re.Match[str]) -> str:
        anchor, node_type, slug = match.group(1), match.group(2), match.group(3)
        url = public_wiki_url(public_base, locale, node_type, slug)
        return f"[{anchor}]({url})"

    def _replace_wiki(match: re.Match[str]) -> str:
        node_type, slug = match.group(1), match.group(2)
        label = slug.replace("-", " ").title()
        url = public_wiki_url(public_base, locale, node_type, slug)
        return f"[{label}]({url})"

    out = re.sub(
        r"\[([^\]]*)\]\(/wiki/([^/)]+)/([^/)#]+)\)",
        _replace_md,
        markdown,
    )
    return re.sub(r"\[\[([^/\]]+)/([^\]]+)\]\]", _replace_wiki, out)


def content_hash(markdown: str) -> str:
    import hashlib

    return hashlib.sha256(markdown.encode("utf-8")).hexdigest()
