from __future__ import annotations

from pathlib import Path

from graphrag.adapters.wiki.base import WikiPageRecord
from graphrag.config import Settings


class FilesystemWikiAdapter:
    """Write markdown pages under wiki/content for dev / fallback."""

    def __init__(self, settings: Settings) -> None:
        self._root = Path(settings.wiki_content_root)
        self._root.mkdir(parents=True, exist_ok=True)

    async def upsert_page(self, *, path: str, title: str, markdown: str) -> WikiPageRecord:
        rel = path.strip("/").replace("/", "-") + ".md"
        file_path = self._root / rel
        file_path.parent.mkdir(parents=True, exist_ok=True)
        front = f"---\ntitle: {title}\npath: {path}\n---\n\n"
        file_path.write_text(front + markdown, encoding="utf-8")
        return WikiPageRecord(external_id=str(file_path), path=path, title=title, markdown=markdown)

    async def get_page(self, path: str) -> WikiPageRecord | None:
        rel = path.strip("/").replace("/", "-") + ".md"
        file_path = self._root / rel
        if not file_path.exists():
            return None
        text = file_path.read_text(encoding="utf-8")
        if text.startswith("---"):
            parts = text.split("---", 2)
            body = parts[2].lstrip("\n") if len(parts) > 2 else text
        else:
            body = text
        return WikiPageRecord(external_id=str(file_path), path=path, title=path, markdown=body)
