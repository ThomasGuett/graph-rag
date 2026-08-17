from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


SearchMode = Literal["auto", "local", "global", "hybrid"]


class NodeCreate(BaseModel):
    type: str = Field(min_length=1)
    name: str = Field(min_length=1)
    props: dict = Field(default_factory=dict)


class NodeUpdate(BaseModel):
    type: str | None = Field(default=None, min_length=1)
    name: str | None = Field(default=None, min_length=1)
    props: dict | None = None


class NodeOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    type: str
    name: str
    props: dict
    created_at: datetime
    updated_at: datetime


class EdgeCreate(BaseModel):
    src_id: UUID
    dst_id: UUID
    type: str = Field(min_length=1)
    props: dict = Field(default_factory=dict)


class EdgeUpdate(BaseModel):
    type: str | None = Field(default=None, min_length=1)
    props: dict | None = None


class EdgeOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    src_id: UUID
    dst_id: UUID
    type: str
    props: dict
    created_at: datetime


class ChunkCreate(BaseModel):
    node_id: UUID
    text: str = Field(min_length=1)
    props: dict = Field(default_factory=dict)


class ChunkBatchCreate(BaseModel):
    chunks: list[ChunkCreate] = Field(min_length=1)


class ChunkUpdate(BaseModel):
    text: str | None = Field(default=None, min_length=1)
    props: dict | None = None


class ChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    node_id: UUID
    text: str
    props: dict
    created_at: datetime
    updated_at: datetime
    embedding: list[float] | None = None


class SubgraphOut(BaseModel):
    nodes: list[NodeOut] = Field(default_factory=list)
    edges: list[EdgeOut] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    mode: SearchMode = "auto"
    top_k: int | None = Field(default=None, ge=1, le=100)
    node_types: list[str] | None = None
    expand_hops: int | None = Field(default=None, ge=0, le=5)
    edge_types: list[str] | None = None


class SearchHit(BaseModel):
    chunk_id: UUID
    node_id: UUID
    node_name: str
    node_type: str
    text: str
    score: float
    hop: int = 0


class SearchResponse(BaseModel):
    hits: list[SearchHit]
    subgraph: SubgraphOut
    mode_used: SearchMode = "hybrid"


class QARequest(BaseModel):
    question: str = Field(min_length=1)
    mode: SearchMode = "auto"
    top_k: int | None = Field(default=None, ge=1, le=100)
    expand_hops: int | None = Field(default=None, ge=0, le=5)
    node_types: list[str] | None = None
    edge_types: list[str] | None = None
    include_sources: bool = True


class QASource(BaseModel):
    chunk_id: UUID
    node_id: UUID
    node_name: str
    excerpt: str
    score: float | None = None


class QAResponse(BaseModel):
    answer: str
    sources: list[QASource] = Field(default_factory=list)
    subgraph: SubgraphOut | None = None
    mode_used: SearchMode = "hybrid"
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Aggregate retrieval confidence from top source scores",
    )
    generation_error: str | None = Field(
        default=None,
        description="Set when retrieval succeeded but LLM generation failed or was skipped",
    )


class HealthOut(BaseModel):
    status: str
    embedding_dim: int
    db: bool
    llm_model: str
    embedding_model: str
    llm_ok: bool = False
    embeddings_ok: bool = False


class DocumentCreate(BaseModel):
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source_uri: str | None = None
    props: dict = Field(default_factory=dict)


class IngestJobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    stage: str
    status: str
    progress: dict
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str
    text: str
    source_uri: str | None = None
    status: str
    node_id: UUID | None = None
    error: str | None = None
    props: dict
    created_at: datetime
    updated_at: datetime
    counts: dict[str, int] = Field(default_factory=dict)
    job: IngestJobOut | None = None


class DocumentCreateResponse(BaseModel):
    document: DocumentOut
    job: IngestJobOut


class CommunityOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    label: str
    summary: str | None = None
    node_id: UUID | None = None
    member_count: int
    props: dict
    created_at: datetime
    updated_at: datetime


class CommunityDetailOut(CommunityOut):
    members: list[NodeOut] = Field(default_factory=list)


class WikiPageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    node_id: UUID
    slug: str
    path: str
    wiki_provider: str
    wiki_external_id: str | None = None
    title: str
    sync_status: str
    error: str | None = None
    published_at: datetime | None = None
    public_url: str | None = None
    created_at: datetime
    updated_at: datetime


class WikiPageDetailOut(WikiPageOut):
    markdown: str


class WikiSyncOut(BaseModel):
    pages_synced: int
    links_created: int


class WikiPublishOut(BaseModel):
    page: WikiPageOut


class NodeWikiOut(BaseModel):
    node_id: UUID
    public_url: str | None = None
    wiki_page: WikiPageOut | None = None


class CommunityRebuildOut(BaseModel):
    communities: list[CommunityOut]
