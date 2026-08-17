# On-Prem Wiki Integration (Wiki.js)

Human-readable overview of the knowledge graph. Wiki pages are **generated from ingest**; **URL links in markdown become `wiki_link` graph edges**.

## Architecture

```
Ingest (POST /documents)
  → chunk → extract → resolve → communities
  → wikifying (render markdown)
  → publishing_wiki (Wiki.js GraphQL API)
  → parse links → edges(type=wiki_link)

Wiki.js (:3000)  ←── markdown pages
Postgres       ←── wiki_pages + nodes/edges/chunks (canonical for RAG)
```

## Wiki.js setup (first run)

1. `docker compose up -d`
2. Open http://localhost:3000 and complete the Wiki.js setup wizard
3. Administration → API Access → create token
4. Set `WIKI_API_TOKEN` in `.env` and restart the `api` service

## Configuration (`.env`)

| Variable | Purpose |
|----------|---------|
| `WIKI_ENABLED` | Enable wiki pipeline stages |
| `WIKI_PROVIDER` | `wikijs` (default) or `filesystem` |
| `WIKI_BASE_URL` | Internal API URL (`http://wiki:3000` in compose) |
| `WIKI_PUBLIC_BASE_URL` | Links in generated markdown (`http://localhost:3000`) |
| `WIKI_API_TOKEN` | Wiki.js GraphQL bearer token |
| `WIKI_LOCALE` | Page locale (default `en`) |
| `WIKI_AUTO_PUBLISH` | Publish after each ingest job |
| `WIKI_PUBLISH_ENTITIES` | Also publish mentioned entity pages |
| `WIKI_PUBLISH_COMMUNITIES` | Also publish community overview pages |

## URL conventions

- Canonical internal link: `/wiki/{node_type}/{slug}`
- Wiki.js API path: `{node_type}/{slug}`
- Public URL: `{WIKI_PUBLIC_BASE_URL}/{locale}/{node_type}/{slug}`

## API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/v1/wiki/pages` | List published wiki page records |
| `GET` | `/api/v1/wiki/pages/{node_id}` | Page metadata + markdown |
| `POST` | `/api/v1/wiki/pages/{node_id}/publish` | Force re-render + publish |
| `POST` | `/api/v1/wiki/sync` | Pull from Wiki.js → refresh `wiki_link` edges |
| `GET` | `/api/v1/wiki/nodes/{node_id}` | Public URL + page record |

## Migration

Existing Docker volumes: run once:

```bash
psql $DATABASE_URL -f migrations/002_wiki_pages.sql
```

## Filesystem fallback

Set `WIKI_PROVIDER=filesystem` to write markdown under `wiki/content/` (no Wiki.js required).
