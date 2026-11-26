"""Application composition and documentation lifecycle tests."""

import io
import logging
from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient

import reelio.main as main_module
from reelio.config import Environment, app_settings
from reelio.extraction.jobs.memory import InMemoryExtractionJobStore
from reelio.main import create_app


class _FakeJobStore(InMemoryExtractionJobStore):
    def __init__(self) -> None:
        super().__init__()
        self.close_calls = 0

    async def aclose(self) -> None:
        self.close_calls += 1


@pytest.mark.parametrize(
    ("environment", "expected_status"),
    [(Environment.PRODUCTION, 404), (Environment.LOCAL, 200)],
)
async def test_docs_are_gated_by_environment(
    monkeypatch: pytest.MonkeyPatch,
    environment: Environment,
    expected_status: int,
) -> None:
    """Expose docs only in non-production environments."""
    monkeypatch.setattr(app_settings, "environment", environment)
    application = create_app()
    transport = ASGITransport(app=application)

    async with AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/docs")

    assert response.status_code == expected_status


@pytest.mark.parametrize(
    ("environment", "expected_status"),
    [
        (Environment.LOCAL, 202),
        (Environment.STAGING, 202),
        (Environment.PRODUCTION, 404),
    ],
)
async def test_internal_transcript_route_is_gated_by_environment(
    monkeypatch: pytest.MonkeyPatch,
    environment: Environment,
    expected_status: int,
) -> None:
    """Expose the internal Transcript route only outside production."""
    monkeypatch.setattr(app_settings, "environment", environment)
    application = create_app()
    application.state.extraction_job_store = InMemoryExtractionJobStore()
    transport = ASGITransport(app=application)

    async with AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/api/internal/extractions",
            json={"transcript": "Dune: Part One (2021) was excellent."},
            headers={"Idempotency-Key": str(UUID("00000000-0000-4000-8000-000000000001"))},
        )

    assert response.status_code == expected_status
    assert not hasattr(application.state, "extraction_pipeline")


async def test_injected_job_store_factory_owns_one_store_per_lifespan() -> None:
    """Publish only the store during its lifespan and release it on shutdown."""
    store = _FakeJobStore()
    store_calls = 0

    async def job_store_factory() -> _FakeJobStore:
        nonlocal store_calls
        store_calls += 1
        return store

    application = create_app(job_store_factory=job_store_factory)
    assert not hasattr(application.state, "extraction_pipeline")
    assert not hasattr(application.state, "extraction_job_store")

    async with application.router.lifespan_context(application):
        assert application.state.extraction_job_store is store
        assert not hasattr(application.state, "extraction_pipeline")
        assert store_calls == 1

    assert not hasattr(application.state, "extraction_pipeline")
    assert not hasattr(application.state, "extraction_job_store")
    assert store.close_calls == 1

    async with application.router.lifespan_context(application):
        assert application.state.extraction_job_store is store
        assert not hasattr(application.state, "extraction_pipeline")
        assert store_calls == 2
    assert store.close_calls == 2


async def test_production_lifespan_delegates_to_the_job_store_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Own the production durable store without composing a provider pipeline."""
    store = _FakeJobStore()
    store_calls = 0

    async def job_store_factory() -> _FakeJobStore:
        nonlocal store_calls
        store_calls += 1
        return store

    monkeypatch.setattr(
        main_module,
        "create_production_extraction_job_store",
        job_store_factory,
    )
    application = create_app()

    async with application.router.lifespan_context(application):
        assert application.state.extraction_job_store is store
        assert not hasattr(application.state, "extraction_pipeline")
        assert store_calls == 1

    assert not hasattr(application.state, "extraction_pipeline")
    assert not hasattr(application.state, "extraction_job_store")
    assert store.close_calls == 1


async def test_unhandled_error_response_and_log_exclude_private_exception_text() -> None:
    """Return the generic error without rendering an unexpected exception's text."""
    private_exception_text = "credential-and-provider-sentinel"
    store = _FakeJobStore()

    async def job_store_factory() -> _FakeJobStore:
        """Return the deterministic lifespan store."""
        return store

    application = create_app(job_store_factory=job_store_factory)

    @application.get("/unhandled-error-regression")
    async def raise_unexpected_error() -> None:
        raise RuntimeError(private_exception_text)

    rendered_records = io.StringIO()
    reelio_handler = logging.getLogger("reelio").handlers[0]
    assert isinstance(reelio_handler, logging.StreamHandler)
    previous_stream = reelio_handler.setStream(rendered_records)
    try:
        async with application.router.lifespan_context(application):
            transport = ASGITransport(app=application, raise_app_exceptions=False)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/unhandled-error-regression")
    finally:
        reelio_handler.setStream(previous_stream)

    assert response.status_code == 500
    assert response.json() == {
        "error": {
            "code": "internal_error",
            "message": "An unexpected error occurred.",
        }
    }
    assert private_exception_text not in response.text
    assert private_exception_text not in rendered_records.getvalue()
