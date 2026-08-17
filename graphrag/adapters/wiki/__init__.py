from graphrag.adapters.wiki.base import WikiPageRecord
from graphrag.adapters.wiki.filesystem import FilesystemWikiAdapter
from graphrag.adapters.wiki.wikijs import WikiJsAdapter
from graphrag.config import Settings


def build_wiki_adapter(settings: Settings) -> FilesystemWikiAdapter | WikiJsAdapter:
    if settings.wiki_provider == "filesystem" or not settings.wiki_enabled:
        return FilesystemWikiAdapter(settings)
    return WikiJsAdapter(settings)


__all__ = ["WikiPageRecord", "FilesystemWikiAdapter", "WikiJsAdapter", "build_wiki_adapter"]
