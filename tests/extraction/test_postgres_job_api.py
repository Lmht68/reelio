"""PostgreSQL-backed HTTP contracts for durable Extraction Jobs."""

from uuid import UUID

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, Cookies
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import create_async_engine

from reelio.config import Environment
from reelio.extraction.jobs.anonymous_owner import AnonymousOwnerConfig, AnonymousOwnerManager
from reelio.extraction.jobs.postgres import PostgresExtractionJobStore
from reelio.main import create_app

_OWNER_SECRET = "postgres-job-api-test-owner-secret"
_SOURCE_URL = "https://example.invalid/source"


def _uuid(number: int) -> UUID:
    """Return one deterministic valid idempotency identity."""
    return UUID(f"00000000-0000-4000-8000-{number:012d}")


def _headers(idempotency_key: UUID) -> dict[str, str]:
    """Build one public idempotency request header."""
    return {"Idempotency-Key": str(idempotency_key)}


def _owner_manager() -> AnonymousOwnerManager:
    """Build one fresh manager that recognizes the test's persisted owner cookie."""
    return AnonymousOwnerManager(
        AnonymousOwnerConfig(
            hmac_secret=SecretStr(_OWNER_SECRET),
            environment=Environment.LOCAL,
        )
    )


def _application(database_url: str) -> FastAPI:
    """Compose one application with a fresh PostgreSQL store and owner manager."""

    async def job_store_factory() -> PostgresExtractionJobStore:
        """Create the store owned by this application's lifespan."""
        return PostgresExtractionJobStore(create_async_engine(database_url))

    return create_app(
        job_store_factory=job_store_factory,
        anonymous_owner_manager=_owner_manager(),
    )


async def test_owner_scoped_postgresql_api_reads_share_one_not_found_response(
    migrated_coordination_database: str,
) -> None:
    """Hide a stored job from other, absent, and malformed anonymous owners equally."""
    application = _application(migrated_coordination_database)
    async with application.router.lifespan_context(application):
        transport = ASGITransport(app=application)
        async with (
            AsyncClient(transport=transport, base_url="http://test") as owner_a,
            AsyncClient(transport=transport, base_url="http://test") as owner_b,
            AsyncClient(transport=transport, base_url="http://test") as missing_cookie,
            AsyncClient(transport=transport, base_url="http://test") as malformed_cookie,
        ):
            first = await owner_a.post(
                "/api/extraction-jobs",
                json={"url": _SOURCE_URL},
                headers=_headers(_uuid(1)),
            )
            second = await owner_b.post(
                "/api/extraction-jobs",
                json={"url": _SOURCE_URL},
                headers=_headers(_uuid(1)),
            )
            first_location = first.headers["Location"]
            unauthorized = await owner_b.get(first_location)
            missing = await owner_b.get(f"/api/extraction-jobs/{_uuid(2)}")
            absent_owner = await missing_cookie.get(first_location)
            malformed_cookie.cookies.set("reelio_anonymous_owner", "malformed-owner-cookie")
            malformed_owner = await malformed_cookie.get(first_location)

    assert first.status_code == 202
    assert second.status_code == 202
    assert first.json()["job_id"] != second.json()["job_id"]
    assert unauthorized.status_code == 404
    assert missing.status_code == 404
    assert absent_owner.status_code == 404
    assert malformed_owner.status_code == 404
    assert (
        unauthorized.content == missing.content == absent_owner.content == malformed_owner.content
    )
    assert (
        unauthorized.headers["Cache-Control"]
        == missing.headers["Cache-Control"]
        == absent_owner.headers["Cache-Control"]
        == malformed_owner.headers["Cache-Control"]
        == "no-store"
    )


async def test_postgresql_job_survives_a_new_application_lifespan(
    migrated_coordination_database: str,
) -> None:
    """Persist queued job status across independently composed API resources."""
    first_application = _application(migrated_coordination_database)
    retained_cookies = Cookies()
    async with first_application.router.lifespan_context(first_application):
        first_transport = ASGITransport(app=first_application)
        async with AsyncClient(
            transport=first_transport,
            base_url="http://test",
        ) as first_client:
            accepted = await first_client.post(
                "/api/extraction-jobs",
                json={"url": _SOURCE_URL},
                headers=_headers(_uuid(10)),
            )
            persisted_location = accepted.headers["Location"]
            retained_cookies.update(first_client.cookies)

    second_application = _application(migrated_coordination_database)
    async with second_application.router.lifespan_context(second_application):
        second_transport = ASGITransport(app=second_application)
        async with AsyncClient(
            transport=second_transport,
            base_url="http://test",
            cookies=retained_cookies,
        ) as second_client:
            resumed = await second_client.get(persisted_location)

    assert accepted.status_code == 202
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "queued"
    assert resumed.headers["Cache-Control"] == "no-store"
