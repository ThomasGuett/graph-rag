-- Wiki integration: wiki_pages table + extended document ingest stages.
-- Safe to re-run on existing volumes.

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

-- Extend document status values (drop/recreate constraint).
ALTER TABLE documents DROP CONSTRAINT IF EXISTS documents_status_valid;
ALTER TABLE documents ADD CONSTRAINT documents_status_valid CHECK (
    status IN (
        'pending', 'chunking', 'extracting', 'resolving',
        'building_communities', 'wikifying', 'publishing_wiki',
        'ready', 'failed'
    )
);
