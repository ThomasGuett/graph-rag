-- GraphRAG core schema (loaded by Postgres on first boot)
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS nodes (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    type        TEXT NOT NULL,
    name        TEXT NOT NULL,
    props       JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT nodes_type_nonempty CHECK (length(trim(type)) > 0),
    CONSTRAINT nodes_name_nonempty CHECK (length(trim(name)) > 0)
);

CREATE INDEX IF NOT EXISTS nodes_type_idx ON nodes (type);
CREATE INDEX IF NOT EXISTS nodes_name_idx ON nodes (name);
CREATE INDEX IF NOT EXISTS nodes_props_gin ON nodes USING gin (props);

CREATE TABLE IF NOT EXISTS edges (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    src_id      UUID NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    dst_id      UUID NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    type        TEXT NOT NULL,
    props       JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT edges_type_nonempty CHECK (length(trim(type)) > 0),
    CONSTRAINT edges_no_self_loop CHECK (src_id <> dst_id),
    CONSTRAINT edges_unique_triple UNIQUE (src_id, dst_id, type)
);

CREATE INDEX IF NOT EXISTS edges_src_idx ON edges (src_id);
CREATE INDEX IF NOT EXISTS edges_dst_idx ON edges (dst_id);
CREATE INDEX IF NOT EXISTS edges_type_idx ON edges (type);
CREATE INDEX IF NOT EXISTS edges_src_type_idx ON edges (src_id, type);
CREATE INDEX IF NOT EXISTS edges_dst_type_idx ON edges (dst_id, type);

CREATE TABLE IF NOT EXISTS chunks (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    node_id     UUID NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    text        TEXT NOT NULL,
    embedding   vector(2000),
    props       JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT chunks_text_nonempty CHECK (length(trim(text)) > 0)
);

CREATE INDEX IF NOT EXISTS chunks_node_idx ON chunks (node_id);
CREATE INDEX IF NOT EXISTS chunks_props_gin ON chunks USING gin (props);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS nodes_set_updated_at ON nodes;
CREATE TRIGGER nodes_set_updated_at
    BEFORE UPDATE ON nodes
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

DROP TRIGGER IF EXISTS chunks_set_updated_at ON chunks;
CREATE TRIGGER chunks_set_updated_at
    BEFORE UPDATE ON chunks
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE IF NOT EXISTS documents (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title       TEXT NOT NULL,
    text        TEXT NOT NULL,
    source_uri  TEXT,
    status      TEXT NOT NULL DEFAULT 'pending',
    node_id     UUID REFERENCES nodes(id) ON DELETE SET NULL,
    error       TEXT,
    props       JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT documents_title_nonempty CHECK (length(trim(title)) > 0),
    CONSTRAINT documents_text_nonempty CHECK (length(trim(text)) > 0),
    CONSTRAINT documents_status_valid CHECK (
        status IN (
            'pending', 'chunking', 'extracting', 'resolving',
            'building_communities', 'wikifying', 'publishing_wiki',
            'ready', 'failed'
        )
    )
);

CREATE INDEX IF NOT EXISTS documents_status_idx ON documents (status);
CREATE INDEX IF NOT EXISTS documents_node_idx ON documents (node_id);
CREATE INDEX IF NOT EXISTS documents_props_gin ON documents USING gin (props);

CREATE TABLE IF NOT EXISTS ingest_jobs (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id  UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    stage        TEXT NOT NULL DEFAULT 'pending',
    status       TEXT NOT NULL DEFAULT 'pending',
    progress     JSONB NOT NULL DEFAULT '{}'::jsonb,
    error        TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT ingest_jobs_status_valid CHECK (
        status IN ('pending', 'running', 'completed', 'failed')
    )
);

CREATE INDEX IF NOT EXISTS ingest_jobs_document_idx ON ingest_jobs (document_id);
CREATE INDEX IF NOT EXISTS ingest_jobs_status_idx ON ingest_jobs (status);

CREATE TABLE IF NOT EXISTS communities (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    label         TEXT NOT NULL,
    summary       TEXT,
    node_id       UUID REFERENCES nodes(id) ON DELETE SET NULL,
    member_count  INTEGER NOT NULL DEFAULT 0,
    props         JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT communities_label_nonempty CHECK (length(trim(label)) > 0),
    CONSTRAINT communities_member_count_nonneg CHECK (member_count >= 0)
);

CREATE INDEX IF NOT EXISTS communities_node_idx ON communities (node_id);

CREATE TABLE IF NOT EXISTS community_members (
    community_id  UUID NOT NULL REFERENCES communities(id) ON DELETE CASCADE,
    node_id       UUID NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    PRIMARY KEY (community_id, node_id)
);

CREATE INDEX IF NOT EXISTS community_members_node_idx ON community_members (node_id);

DROP TRIGGER IF EXISTS documents_set_updated_at ON documents;
CREATE TRIGGER documents_set_updated_at
    BEFORE UPDATE ON documents
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

DROP TRIGGER IF EXISTS ingest_jobs_set_updated_at ON ingest_jobs;
CREATE TRIGGER ingest_jobs_set_updated_at
    BEFORE UPDATE ON ingest_jobs
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

DROP TRIGGER IF EXISTS communities_set_updated_at ON communities;
CREATE TRIGGER communities_set_updated_at
    BEFORE UPDATE ON communities
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE IF NOT EXISTS wiki_pages (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    node_id          UUID NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    slug             TEXT NOT NULL,
    path             TEXT NOT NULL,
    wiki_provider    TEXT NOT NULL DEFAULT 'wikijs',
    wiki_external_id TEXT,
    title            TEXT NOT NULL,
    markdown         TEXT NOT NULL,
    content_hash     TEXT NOT NULL,
    published_at     TIMESTAMPTZ,
    sync_status      TEXT NOT NULL DEFAULT 'pending',
    error            TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT wiki_pages_node_unique UNIQUE (node_id),
    CONSTRAINT wiki_pages_path_unique UNIQUE (path),
    CONSTRAINT wiki_pages_sync_status_valid CHECK (
        sync_status IN ('pending', 'published', 'failed', 'stale', 'skipped')
    )
);

CREATE INDEX IF NOT EXISTS wiki_pages_slug_idx ON wiki_pages (slug);
CREATE INDEX IF NOT EXISTS wiki_pages_sync_status_idx ON wiki_pages (sync_status);
CREATE INDEX IF NOT EXISTS wiki_pages_path_idx ON wiki_pages (path);

DROP TRIGGER IF EXISTS wiki_pages_set_updated_at ON wiki_pages;
CREATE TRIGGER wiki_pages_set_updated_at
    BEFORE UPDATE ON wiki_pages
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();
