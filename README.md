# Reelio

Reelio is a FastAPI service that finds movies, TV series, tracks, music releases, and books mentioned in public social videos.
Submit a video URL and receive the source details, its transcript, and catalog-enriched results.

## How it works

1. FastAPI durably admits an Extraction Job to PostgreSQL and returns its opaque identifier.
2. A separate Reelio worker claims queued work and asks Textify to inspect the public Source and acquire its Transcript.
3. The worker runs the selected LLM and catalog providers, then stores the complete Extraction result for frontend polling.
4. Reelio coordinates active Textify work in dedicated PostgreSQL and represents exact submitted-URL identities with its environment-scoped HMAC.
5. An optional shared Redis cache stores successful Textify results and Mention interpretation results without becoming an availability dependency.

Each category is returned independently.
An item is `resolved` when catalog metadata is found or `unresolved` when the original mention could not be matched.

## Quick start

Requirements:

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- Dedicated PostgreSQL 17 for durable Extraction Jobs and active Textify coordination
- An optional Redis-compatible cache for successful results and Mention interpretation reuse

```bash
uv sync
cp .env.example .env
```

### API

The API needs the PostgreSQL database URL, anonymous-owner HMAC secret, and shared active-job cap.
It does not need Textify, cache, LLM, or catalog-provider credentials.

```bash
uv run uvicorn reelio.main:app --reload
```

The local API is available at `http://127.0.0.1:8000`.
OpenAPI documentation is available at `http://127.0.0.1:8000/docs` outside production.

### Worker

The worker needs the same database and active-job-cap settings plus the worker-only cache, Textify, LLM, and catalog-provider settings from [`.env.example`](.env.example).
Configure the selected LLM provider and its API key, TMDB, Spotify, Open Library, and a reachable Textify service before starting it.
`REELIO_COORDINATION_RETENTION_SECONDS` controls Textify coordination retention separately from terminal Extraction Job retention.
Terminal Extraction Job results or errors remain for a fixed seven days, and each job permits exactly three attempts.

```bash
uv run reelio-worker
```

## Compose deployment

The local Compose deployment requires Docker Engine, Docker Compose 2.20 or newer, a configured ignored `.env`, worker provider credentials, and outbound public-network access.
Captionless transcription also requires the NVIDIA driver and NVIDIA Container Toolkit required by Textify's GPU worker.

The external private-beta gate is a deployment prerequisite outside Reelio.
No Reelio environment variable provisions that gate.

Copy the template without modifying the ignored real `.env` in version control:

```shell
cp .env.example .env
```

`REELIO_POSTGRES_PASSWORD` is required and must be URL-safe because Compose interpolates it into Reelio's asyncpg URL.
Compose also requires nonblank values for `REELIO_ANONYMOUS_OWNER_HMAC_SECRET`, `REELIO_COORDINATION_HMAC_SECRET`, `REELIO_CACHE_KEY_SECRET`, `REELIO_LLM_PROVIDER`, `REELIO_TMDB_API_KEY`, `REELIO_SPOTIFY_CLIENT_ID`, `REELIO_SPOTIFY_CLIENT_SECRET`, and `REELIO_OPEN_LIBRARY_CONTACT_EMAIL`.
Every real secret in `.env.example` is blank.
Set only the selected provider's key: `REELIO_OPENAI_API_KEY` for `REELIO_LLM_PROVIDER=openai`, or `REELIO_DEEPSEEK_API_KEY` for `REELIO_LLM_PROVIDER=deepseek`.

`migrate` completes after PostgreSQL is healthy, and both runtime roles wait for that successful migration.
The API inherits the image's one-process Uvicorn command and receives database, application, admission-cap, and anonymous-owner digest authority only.
It joins only the default network and has no provider, cache, coordination, or Textify credentials.
The single `reelio-worker` process receives coordination, cache, Textify, LLM, and catalog-provider settings and is the only Reelio role attached to `reelio-textify`.
Compose fixes the worker cache URL to `redis://redis:6379/0` and defaults its Textify origin to `http://textify:8182`.

`REELIO_COMPATIBILITY_CALLER_ALLOWLIST` is an API-only JSON array of non-secret stable labels for temporary synchronous caller inventory.
For example, `["frontend_legacy","partner_batch"]` allowlists exactly those operational labels.
An empty array is the safe default and groups every caller as `unidentified`.

Source execution outside containers must instead use host-reachable endpoints, such as `http://127.0.0.1:8182` for Textify and a loopback Redis URL when caching is enabled.

Start Textify first from its checkout with the `textify` project name and the GPU profile.
This creates the independently managed `reelio-textify` network that Reelio joins.

```shell
cd /path/to/textify/backend
docker compose --project-name textify --profile gpu up --build -d --wait
```

Then validate and start Reelio:

```shell
cd /path/to/reelio/backend
docker compose --env-file .env config --quiet
docker compose --env-file .env up --build -d --wait
docker compose ps -a
curl --fail http://127.0.0.1:8181/health
```

The API is the only service that publishes a port: `127.0.0.1:${REELIO_API_HOST_PORT:-8181}`.
PostgreSQL owns durable Extraction Job queue and result state in the `reelio-postgres-data` named volume.
Redis is optional and disposable cache capacity, with no startup gate, volume, RDB persistence, or AOF persistence.
It limits cache data to 512 MiB with LFU eviction.

Textify's `/health` is strict full-topology readiness.
Reelio API startup and `/health` do not call Textify's health endpoint.
When strict Textify readiness is intentionally unnecessary, request Textify's `/openapi.json` from the worker to check its process and private network connectivity.

### Live deployment verification

Run this opt-in smoke only when authorized to spend real provider quota and hard-restart services in a dedicated Reelio and Textify deployment.
It recreates only the deployment's disposable Reelio Redis service, restarts the Reelio API, and sends `SIGKILL` to worker PID 1 so Docker must restart the same worker container and its lease reclaim must finish the two admitted jobs.
Do not use a shared, production, or otherwise non-disposable deployment.

Set the opt-in switch and five nonblank live settings explicitly.
Enter each approved public source URL with `read -rs` so the shell does not echo it.
Keep both source URLs private.

```shell
export REELIO_LIVE_PROVIDER_SMOKE=1
export REELIO_LIVE_BASE_URL=http://127.0.0.1:8181
export REELIO_LIVE_TEXTIFY_BASE_URL=http://127.0.0.1:8182
export REELIO_LIVE_TEXTIFY_PROJECT_DIRECTORY=/path/to/textify/backend
read -rs -p 'First approved public source URL: ' REELIO_LIVE_SOURCE_URL_1
printf '\n'
export REELIO_LIVE_SOURCE_URL_1
read -rs -p 'Second approved public source URL: ' REELIO_LIVE_SOURCE_URL_2
printf '\n'
export REELIO_LIVE_SOURCE_URL_2
uv run --locked pytest -m live tests/test_live_compose.py --log-cli-level=INFO
```

Use two fresh uncached sources with distinct Screen Work, Music, and Book Work mentions, enough runtime for both fresh jobs to be `running` together, worker concurrency exactly two, and an active-job cap of at least three.
The harness proves that two jobs occupy worker slots while a third queue probe stays `queued`, and that API health and owner-authorized status reads remain responsive in that state.
It then restarts the API, hard-restarts the worker, verifies lease recovery for both interrupted jobs, and rejects any replacement Textify admission.
It also proves two cookie-preserving owner profiles cannot observe each other's repeat jobs, and that exact-source repeats reuse cached work.
Its telemetry contains allowlisted provider names, counts, response-status buckets, and timings only.
It never prints source URLs, transcripts, credentials, capability links, provider request or response bodies, cookies, cache keys, raw worker logs, or full environments.
Cleanup deletes only the five UUIDs admitted by this invocation and waits for the corresponding Reelio coordination count to return to its baseline.
It does not stop either deployment, clear provider records, clear Textify jobs, purge Redis after setup, or delete cache entries.

### Shutdown and rollback

Normal shutdown preserves Reelio's PostgreSQL volume:

```shell
docker compose down
```

Do not add `--volumes` during normal shutdown or rollback because it destroys named data volumes.

On `SIGINT` or `SIGTERM`, the worker stops claiming work, cancels active attempts, and requeues its owned jobs.
If a process ends before that graceful path completes, another worker can reclaim the work when its lease expires.
Stop Textify's worker before its remaining services according to Textify's documented shutdown procedure.

For a clean release-level rollback, select a retained `REELIO_IMAGE_TAG` and its matching Compose release, then run:

```shell
REELIO_IMAGE_TAG=<retained-backend-tag> docker compose --env-file .env up -d --no-build
```

This preserves `reelio-postgres-data` and the independent Textify stack.
Never run `docker compose down --volumes` during rollback.
Never enable or reintroduce an in-process transcription fallback.

## API

### Health check

```http
GET /health
```

```json
{"status": "ok"}
```

### Durable Extraction Jobs

`POST /api/extraction-jobs` is the recommended API for new callers.
It admits one Source Extraction Job and returns `202 Accepted`, a `Location` header for its status resource, and an anonymous HttpOnly owner cookie.
Supply an `Idempotency-Key` UUID for each owner-scoped admission and retain the owner cookie when polling the returned location.
Admission and status responses use `Cache-Control: no-store`.

```bash
curl -c reelio-owner.cookie \
  -X POST http://127.0.0.1:8000/api/extraction-jobs \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: 00000000-0000-4000-8000-000000000001' \
  -d '{"url":"https://www.youtube.com/watch?v=dQw4w9WgXcQ"}'

curl -b reelio-owner.cookie \
  http://127.0.0.1:8000/api/extraction-jobs/<job_id>
```

Queued and running projections include `Retry-After: 1`.
The status resource returns `queued`, `running`, `succeeded` with the complete Extraction result, or `failed` with a stable public error payload.
Expired and unauthorized jobs return the same `404 extraction_job_not_found` response.
Admission capacity and durable-store failures return `503 extraction_capacity_exceeded` or `503 extraction_unavailable` with `Retry-After: 2`.
When a job becomes terminal, Reelio atomically removes its raw Source URL or Transcript input before retaining the public result or error.
The API provides no list, cancellation, manual-retry, webhook, SSE, or streaming endpoint for Extraction Jobs.

### Synchronous compatibility extraction

```bash
curl -X POST http://127.0.0.1:8000/api/extractions \
  -H 'Content-Type: application/json' \
  -H 'X-Reelio-Compatibility-Caller: frontend_legacy' \
  -d '{"url":"https://www.youtube.com/watch?v=dQw4w9WgXcQ"}'
```

`POST /api/extractions` is a deprecated temporary compatibility endpoint for existing synchronous callers.
It accepts a public video `url` and an optional two-letter Spotify `market`, such as `US` or `JP`.
The endpoint privately admits one durable Source Extraction Job and waits for its worker-completed terminal result without canceling that work when the caller disconnects.
It returns the established synchronous response without a job identifier or owner cookie.
New callers should use the durable Extraction Job workflow above.
Remove this endpoint only through issue 16 after every known label and the `unidentified` bucket are zero for the deployment's declared observation window.

#### Caller inventory and retirement gate

Inventory every supported synchronous integration before cutover and assign each a non-secret stable label that matches `^[a-z0-9][a-z0-9_-]{0,63}$`.
Set `REELIO_COMPATIBILITY_CALLER_ALLOWLIST` on the API to a JSON array containing exactly those labels.
Each integration sends its label in the optional `X-Reelio-Compatibility-Caller` request header.
Compatibility request logs retain `stage=extraction_compatibility` and add only the safe `caller` field.
Missing, malformed, and unlisted header values are grouped as `caller=unidentified`; their raw values are never logged.
Inspect `stage=extraction_compatibility` counts grouped by `caller` for the declared observation window.
Block endpoint removal while any known caller label or `unidentified` appears in that window.

The response contains:

- `source`: Canonical platform, video ID, URL, title, channel, and duration.
- `transcript`: Normalized text, detected language, and acquisition method.
- `statistics`: Mention, resolved, and unresolved counts for each category.
- `results`: Grouped `movies`, `tv_series`, `tracks`, `music_releases`, and `books` lists.

Each result includes the interpreted mention, a `status`, and provider metadata when resolved.

```json
{
  "market": "US",
  "results": {
    "movies": [
      {
        "status": "resolved",
        "movie_mention": {"title": "Dune: Part One", "year": 2021},
        "movie": {
          "title": "Dune: Part One",
          "year": 2021,
          "tmdb_id": 438631
        }
      }
    ],
    "tv_series": [],
    "tracks": [],
    "music_releases": [],
    "books": []
  }
}
```

Unmatched mentions remain in their category with `status: "unresolved"` and `null` provider metadata.
The OpenAPI schema documents every response field.

Failures use a stable response shape:

```json
{
  "error": {
    "code": "error_code",
    "message": "Human-readable message."
  }
}
```


### Direct Transcript Submission

`POST /api/internal/extractions` is available only in local and staging environments.
It accepts directly submitted normalized Transcript text and an optional `market`, then returns `202 Accepted` with the same `Location`, owner-cookie, idempotency, and polling contract as Source admission.
Its `succeeded` result has `transcript.method` set to `text_submission`, omits `source`, and otherwise preserves the market, statistics, and grouped results contract.
Direct Transcript Submission bypasses Textify.

## Shared-cache operations

Provision the optional Redis-compatible cache per environment with `maxmemory-policy allkeys-lfu`, `save ""`, and `appendonly no`.

Run provider cleanup only through the CLI:

```bash
uv run reelio-cache-purge \
  --provider <spotify|tmdb|open-library|source> \
  --environment <local|staging|production>
```

A `source` purge removes successful Textify results and Mention interpretation cache entries without touching active PostgreSQL coordination.

## Development

Install the development dependency group with `uv sync`, then run:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
```
