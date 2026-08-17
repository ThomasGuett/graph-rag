from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status

from graphrag.api.deps import get_db_session, get_wiki_publish_service, get_wiki_sync_service, settings_dep
from graphrag.api.schemas import (
    NodeWikiOut,
    WikiPageDetailOut,
    WikiPageOut,
    WikiPublishOut,
    WikiSyncOut,
)
from graphrag.config import Settings
from graphrag.services.wiki_publish_service import WikiPublishService
from graphrag.services.wiki_sync_service import WikiSyncService

router = APIRouter(prefix="/wiki", tags=["wiki"])


def _page_out(page, *, public_url: str | None = None) -> WikiPageOut:
    return WikiPageOut(
        id=page.id,
        node_id=page.node_id,
        slug=page.slug,
        path=page.path,
        wiki_provider=page.wiki_provider,
        wiki_external_id=page.wiki_external_id,
        title=page.title,
        sync_status=page.sync_status,
        error=page.error,
        published_at=page.published_at,
        public_url=public_url,
        created_at=page.created_at,
        updated_at=page.updated_at,
    )


@router.get("/pages", response_model=list[WikiPageOut])
async def list_wiki_pages(
    sync_status: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    service: WikiPublishService = Depends(get_wiki_publish_service),
    settings: Settings = Depends(settings_dep),
) -> list[WikiPageOut]:
    pages = await service.list_pages(sync_status=sync_status, limit=limit, offset=offset)
    out: list[WikiPageOut] = []
    for page in pages:
        url = f"{settings.wiki_public_base_url.rstrip('/')}/{settings.wiki_locale}/{page.path}"
        out.append(_page_out(page, public_url=url))
    return out


@router.get("/pages/{node_id}", response_model=WikiPageDetailOut)
async def get_wiki_page(
    node_id: UUID,
    service: WikiPublishService = Depends(get_wiki_publish_service),
    settings: Settings = Depends(settings_dep),
) -> WikiPageDetailOut:
    page = await service.get_page_for_node(node_id)
    if not page:
        raise HTTPException(status_code=404, detail="wiki page not found")
    url = f"{settings.wiki_public_base_url.rstrip('/')}/{settings.wiki_locale}/{page.path}"
    base = _page_out(page, public_url=url)
    return WikiPageDetailOut(**base.model_dump(), markdown=page.markdown)


@router.post("/pages/{node_id}/publish", response_model=WikiPublishOut, status_code=status.HTTP_200_OK)
async def publish_wiki_page(
    node_id: UUID,
    service: WikiPublishService = Depends(get_wiki_publish_service),
    settings: Settings = Depends(settings_dep),
) -> WikiPublishOut:
    page = await service.publish_node(node_id)
    url = await service.get_public_url(node_id)
    return WikiPublishOut(page=_page_out(page, public_url=url))


@router.post("/sync", response_model=WikiSyncOut)
async def sync_wiki(
    service: WikiSyncService = Depends(get_wiki_sync_service),
) -> WikiSyncOut:
    stats = await service.sync_all()
    return WikiSyncOut(**stats)


@router.get("/nodes/{node_id}", response_model=NodeWikiOut)
async def node_wiki_link(
    node_id: UUID,
    service: WikiPublishService = Depends(get_wiki_publish_service),
) -> NodeWikiOut:
    page = await service.get_page_for_node(node_id)
    url = await service.get_public_url(node_id)
    wiki_page = _page_out(page, public_url=url) if page else None
    return NodeWikiOut(node_id=node_id, public_url=url, wiki_page=wiki_page)
