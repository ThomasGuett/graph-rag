import pytest

from graphrag.domain.wiki_links import (
    content_hash,
    parse_wiki_links,
    public_wiki_url,
    rewrite_links_for_public_wiki,
    slugify,
    wiki_canonical_path,
    wikijs_api_path,
)


def test_slugify_basic():
    assert slugify("Billing Guide") == "billing-guide"
    assert slugify("Account") == "account"


def test_wiki_paths():
    assert wiki_canonical_path("document", "billing-guide") == "/wiki/document/billing-guide"
    assert wikijs_api_path("concept", "account") == "concept/account"


def test_parse_markdown_and_wiki_syntax():
    md = """
# Title
See [Account](/wiki/concept/account) and [[document/billing-guide]].
"""
    links = parse_wiki_links(md)
    assert len(links) == 2
    assert links[0].node_type == "concept"
    assert links[0].slug == "account"
    assert links[1].node_type == "document"


def test_rewrite_links_for_public():
    md = "[Account](/wiki/concept/account)"
    out = rewrite_links_for_public_wiki(
        md, public_base="http://localhost:3000", locale="en"
    )
    assert out == f"[Account]({public_wiki_url('http://localhost:3000', 'en', 'concept', 'account')})"


def test_content_hash_stable():
    assert content_hash("hello") == content_hash("hello")
    assert content_hash("a") != content_hash("b")
