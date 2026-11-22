"""Compatibility coverage for queue-backed synchronous extraction."""

import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import cast
from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient

from reelio.extraction.compatibility import ExtractionCompatibilityService
from reelio.extraction.compatibility_telemetry import CompatibilityTelemetryConfig
from reelio.extraction.exceptions import (
    CatalogProviderError,
    DurationLimitExceededError,
    EnrichmentError,
    ExtractionError,
    InterpretationInputTooLargeError,
    InvalidLLMResponseError,
    InvalidSourceError,
    MentionInterpretationError,
    MetadataProviderError,
    PipelineTimeoutError,
    SourceUnavailableError,
    TranscriptionError,
    TranscriptionUnavailableError,
    UnsupportedPlatformError,
    extraction_failure_response,
)
from reelio.extraction.job_store import InMemoryExtractionJobStore
from reelio.extraction.jobs import (
    AdmittedExtractionJob,
    ExtractionJobStateError,
    ExtractionJobStore,
    ExtractionJobStoreUnavailableError,
    SucceededExtractionJob,
)
from reelio.extraction.market import SpotifyMarket
from reelio.extraction.router import get_compatibility_service
from reelio.extraction.schemas import ExtractResponse, TranscriptExtractResponse
from reelio.extraction.types import (
    BookResults,
    ExtractionResults,
    MusicResults,
    PipelineResult,
    Platform,
    ScreenWorkResults,
    Source,
    Transcript,
    TranscriptMethod,
    TranscriptPipelineResult,
)
from reelio.main import create_app
from tests.extraction.compatibility_harness import ExtractionCompatibilityHarness

_SUBMITTED_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
_OWNER_DIGEST = b"compatibility-owner-digest"
_IDEMPOTENCY_KEY = UUID("00000000-0000-4000-8000-000000000001")


def _response() -> ExtractResponse:
    """Build one source extraction response that preserves the existing wire contract."""
    return ExtractResponse.model_validate(
        {
            "market": "US",
            "source": {
                "platform": "youtube",
                "video_id": "dQw4w9WgXcQ",
                "url": _SUBMITTED_URL,
                "title": "Compatibility source",
                "description": "Compatibility description.",
                "channel": "Compatibility channel",
                "duration_seconds": 42,
            },
            "transcript": {
                "text": "Compatibility transcript.",
                "language": "en",
                "method": "youtube_captions",
            },
            "statistics": {
                "movies": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
                "tv_series": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
                "tracks": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
                "music_releases": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
                "books": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
            },
            "results": {
                "movies": [],
                "tv_series": [],
                "tracks": [],
                "music_releases": [],
                "books": [],
            },
        }
    )


async def test_service_admits_and_projects_a_source_success() -> None:
    """Admit one source job and return its worker-completed source response."""
    store = InMemoryExtractionJobStore()

    async def complete_queued_job(_: float) -> None:
        running = await store.claim_next()
        assert running is not None
        await store.complete_success(running.job_id, running.lease_token, _response())

    service = ExtractionCompatibilityService(
        store,
        sleep=complete_queued_job,
        idempotency_key_factory=lambda: _IDEMPOTENCY_KEY,
    )

    completed = await service.extract(_SUBMITTED_URL, None, _OWNER_DIGEST)

    assert isinstance(completed, SucceededExtractionJob)
    assert completed.result == _response()


async def test_endpoint_returns_a_completed_source_result_without_job_metadata() -> None:
    """Preserve the synchronous wire response without exposing durable job internals."""
    store = InMemoryExtractionJobStore()

    async def complete_queued_job(_: float) -> None:
        running = await store.claim_next()
        assert running is not None
        await store.complete_success(running.job_id, running.lease_token, _response())

    async def job_store_factory() -> InMemoryExtractionJobStore:
        return store

    application = create_app(job_store_factory=job_store_factory)
    application.dependency_overrides[get_compatibility_service] = lambda: (
        ExtractionCompatibilityService(
            store,
            sleep=complete_queued_job,
            idempotency_key_factory=lambda: _IDEMPOTENCY_KEY,
        )
    )

    async with application.router.lifespan_context(application):
        transport = ASGITransport(app=application)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/api/extractions", json={"url": _SUBMITTED_URL})

    assert response.status_code == 200
    assert response.json() == _response().model_dump(mode="json")
    assert "set-cookie" not in response.headers
    assert "job_id" not in response.text
    assert "status" not in response.text


def _pipeline_result(source_url: str, market: SpotifyMarket | None) -> PipelineResult:
    """Build one worker-owned source result."""
    return PipelineResult(
        source=Source(
            platform=Platform.YOUTUBE,
            video_id="dQw4w9WgXcQ",
            url=source_url,
            title="Compatibility source",
            description="Compatibility description.",
            channel="Compatibility channel",
            duration_seconds=42,
        ),
        transcript=Transcript(
            text="Compatibility transcript.",
            language="en",
            method=TranscriptMethod.YOUTUBE_CAPTIONS,
        ),
        results=ExtractionResults(
            screen_works=ScreenWorkResults(movies=[], tv_series=[]),
            music=MusicResults(tracks=[], music_releases=[]),
            books=BookResults(books=[]),
        ),
        market=market or SpotifyMarket("US"),
    )


class _RecordingPipeline:
    """Run source work only when the independent worker claims an admitted job."""

    def __init__(
        self,
        *,
        error: ExtractionError | None = None,
        release: asyncio.Event | None = None,
    ) -> None:
        self.calls: list[tuple[str, SpotifyMarket | None]] = []
        self.error = error
        self.release = release
        self.started = asyncio.Event()

    async def run(
        self,
        url: str,
        market: SpotifyMarket | None = None,
    ) -> PipelineResult:
        """Record the worker invocation and return or raise the configured outcome."""
        self.calls.append((url, market))
        self.started.set()
        if self.release is not None:
            await self.release.wait()
        if self.error is not None:
            raise self.error
        return _pipeline_result(url, market)

    async def run_transcript(
        self,
        transcript_text: str,
        market: SpotifyMarket | None = None,
    ) -> TranscriptPipelineResult:
        """Reject Transcript work because these tests exercise the source endpoint."""
        del transcript_text, market
        raise AssertionError("unexpected transcript pipeline call")

    async def aclose(self) -> None:
        """Meet the worker-owned pipeline lifecycle protocol."""


class _ResponseLostAdmissionStore(InMemoryExtractionJobStore):
    """Commit once, then emulate a lost first admission response."""

    def __init__(self) -> None:
        super().__init__()
        self.admissions: list[tuple[str, SpotifyMarket | None, bytes, UUID]] = []
        self.committed_job_id: UUID | None = None

    async def admit_source(
        self,
        source_url: str,
        market: SpotifyMarket | None,
        owner_digest: bytes,
        idempotency_key: UUID,
    ) -> AdmittedExtractionJob:
        """Record every request while making the first successful commit ambiguous."""
        self.admissions.append((source_url, market, owner_digest, idempotency_key))
        admitted = await super().admit_source(
            source_url,
            market,
            owner_digest,
            idempotency_key,
        )
        self.committed_job_id = admitted.job_id
        if len(self.admissions) == 1:
            raise ExtractionJobStoreUnavailableError("lost admission response")
        return admitted


class _UnavailableAdmissionStore(InMemoryExtractionJobStore):
    """Refuse every source admission as if the durable store were unavailable."""

    async def admit_source(
        self,
        source_url: str,
        market: SpotifyMarket | None,
        owner_digest: bytes,
        idempotency_key: UUID,
    ) -> AdmittedExtractionJob:
        """Raise the durable-store failure without starting provider work."""
        del source_url, market, owner_digest, idempotency_key
        raise ExtractionJobStoreUnavailableError("database unavailable")


@dataclass(frozen=True)
class _FixedOwner:
    """Expose a deterministic private owner digest to the route dependency."""

    digest: bytes


class _FixedOwnerManager:
    """Resolve every compatibility request to one test-only private owner."""

    def __init__(self, owner: _FixedOwner) -> None:
        self._owner = owner

    def resolve_or_issue(self, token: str | None) -> _FixedOwner:
        """Reject a public owner token because compatibility requests are private."""
        assert token is None
        return self._owner


class _TerminalJobStore:
    """Return one configured owner-scoped terminal lookup after source admission."""

    def __init__(self, terminal_job: object | None) -> None:
        self._terminal_job = terminal_job

    async def admit_source(
        self,
        source_url: str,
        market: SpotifyMarket | None,
        owner_digest: bytes,
        idempotency_key: UUID,
    ) -> AdmittedExtractionJob:
        """Return a stable job identity for the configured lookup result."""
        del source_url, market, owner_digest, idempotency_key
        return AdmittedExtractionJob(_IDEMPOTENCY_KEY)

    async def get_for_owner(self, job_id: UUID, owner_digest: bytes) -> object | None:
        """Return the configured state without exposing another owner."""
        assert job_id == _IDEMPOTENCY_KEY
        assert owner_digest == _OWNER_DIGEST
        return self._terminal_job


def _transcript_succeeded_job() -> SucceededExtractionJob:
    """Build an invalid Source-job terminal state carrying a Transcript response."""
    completed_at = datetime(2026, 1, 1, tzinfo=UTC)
    return SucceededExtractionJob(
        job_id=_IDEMPOTENCY_KEY,
        submitted_at=completed_at,
        updated_at=completed_at,
        attempt_count=1,
        started_at=completed_at,
        finished_at=completed_at,
        expires_at=completed_at,
        result_version="transcript-v1",
        result=TranscriptExtractResponse.model_validate(
            {
                "market": "US",
                "transcript": {
                    "text": "Transcript-only result.",
                    "language": "en",
                    "method": "text_submission",
                },
                "statistics": {
                    "movies": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
                    "tv_series": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
                    "tracks": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
                    "music_releases": {
                        "n_mentions": 0,
                        "n_resolved": 0,
                        "n_unresolved": 0,
                    },
                    "books": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
                },
                "results": {
                    "movies": [],
                    "tv_series": [],
                    "tracks": [],
                    "music_releases": [],
                    "books": [],
                },
            }
        ),
    )


@pytest.mark.parametrize(
    ("terminal_job", "expected_message"),
    [
        (None, "Admitted Source Extraction Job is no longer available"),
        (object(), "Admitted Source Extraction Job has an invalid state"),
        (
            _transcript_succeeded_job(),
            "Admitted Source Extraction Job completed with a Transcript response",
        ),
    ],
)
async def test_service_rejects_missing_or_invalid_source_job_states(
    terminal_job: object | None,
    expected_message: str,
) -> None:
    """Reject missing, malformed, and Transcript-only terminal jobs from Source waiting."""
    service = ExtractionCompatibilityService(
        cast(ExtractionJobStore, _TerminalJobStore(terminal_job)),
        idempotency_key_factory=lambda: _IDEMPOTENCY_KEY,
    )

    with pytest.raises(ExtractionJobStateError, match=expected_message):
        await service.extract(_SUBMITTED_URL, None, _OWNER_DIGEST)


async def test_endpoint_waits_for_worker_owned_provider_execution() -> None:
    """Keep the provider dormant until the independent worker claims the durable job."""
    release_provider = asyncio.Event()
    pipeline = _RecordingPipeline(release=release_provider)
    harness = ExtractionCompatibilityHarness(pipeline, auto_run_worker=False)

    async with harness.lifespan():
        async with harness.client() as client:
            request = await harness.start_request(client, _SUBMITTED_URL)
            assert pipeline.calls == []

            worker_run = asyncio.create_task(harness.worker.run_until_idle())
            await pipeline.started.wait()
            assert not request.done()

            release_provider.set()
            assert await worker_run == 1
            harness.release_waiter()
            response = await request

    assert response.status_code == 200
    assert response.json() == _response().model_dump(mode="json")
    assert pipeline.calls == [(_SUBMITTED_URL, None)]


async def test_cancelled_waiter_leaves_the_admitted_job_for_the_worker() -> None:
    """Do not delete, requeue, or cancel durable work when the HTTP waiter cancels."""
    pipeline = _RecordingPipeline()
    harness = ExtractionCompatibilityHarness(pipeline, auto_run_worker=False)

    async with harness.lifespan():
        async with harness.client() as client:
            request = await harness.start_request(client, _SUBMITTED_URL)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request

            assert pipeline.calls == []
            assert await harness.worker.run_until_idle() == 1

    assert pipeline.calls == [(_SUBMITTED_URL, None)]


async def test_ambiguous_admission_replays_one_private_idempotency_key() -> None:
    """Retry one unavailable admission without duplicating durable or provider work."""
    store = _ResponseLostAdmissionStore()
    pipeline = _RecordingPipeline()
    harness = ExtractionCompatibilityHarness(pipeline, store=store)

    async with harness.lifespan():
        async with harness.client() as client:
            response = await client.post("/api/extractions", json={"url": _SUBMITTED_URL})

    assert response.status_code == 200
    assert len(store.admissions) == 2
    assert store.admissions[0] == store.admissions[1]
    assert pipeline.calls == [(_SUBMITTED_URL, None)]
    assert store.committed_job_id is not None
    completed = await store.get_for_owner(
        store.committed_job_id,
        store.admissions[0][2],
    )
    assert isinstance(completed, SucceededExtractionJob)


async def test_endpoint_returns_the_shared_store_unavailable_contract() -> None:
    """Fail admission closed after its single replay without invoking a provider."""
    pipeline = _RecordingPipeline()
    harness = ExtractionCompatibilityHarness(
        pipeline,
        store=_UnavailableAdmissionStore(),
    )

    async with harness.lifespan():
        async with harness.client() as client:
            response = await client.post("/api/extractions", json={"url": _SUBMITTED_URL})

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "2"
    assert response.json() == {
        "error": {
            "code": "extraction_unavailable",
            "message": "Extraction is temporarily unavailable.",
        }
    }
    assert pipeline.calls == []


async def test_endpoint_returns_the_shared_capacity_contract() -> None:
    """Project an active-capacity rejection without a compatibility retry."""
    pipeline = _RecordingPipeline()
    harness = ExtractionCompatibilityHarness(
        pipeline,
        store=InMemoryExtractionJobStore(active_job_cap=1),
    )
    await harness.store.admit_source(
        _SUBMITTED_URL,
        None,
        b"active-owner",
        UUID("00000000-0000-4000-8000-000000000002"),
    )

    async with harness.lifespan():
        async with harness.client() as client:
            response = await client.post("/api/extractions", json={"url": _SUBMITTED_URL})

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "2"
    assert response.json() == {
        "error": {
            "code": "extraction_capacity_exceeded",
            "message": "Extraction capacity is temporarily full.",
        }
    }
    assert pipeline.calls == []


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (InvalidSourceError("bad source"), 400),
        (UnsupportedPlatformError("unsupported"), 400),
        (SourceUnavailableError("missing"), 404),
        (DurationLimitExceededError("too long"), 413),
        (InterpretationInputTooLargeError("too much"), 413),
        (MetadataProviderError("metadata unavailable"), 502),
        (TranscriptionError("no transcript"), 502),
        (TranscriptionUnavailableError("temporarily unavailable"), 503),
        (MentionInterpretationError("interpretation unavailable"), 502),
        (InvalidLLMResponseError("invalid response"), 502),
        (EnrichmentError("enrichment unavailable"), 502),
        (CatalogProviderError("catalog unavailable"), 502),
        (PipelineTimeoutError("timed out"), 504),
    ],
)
async def test_endpoint_projects_all_terminal_domain_failures(
    error: ExtractionError,
    expected_status: int,
) -> None:
    """Preserve each original error code, message, status, and retry contract."""
    pipeline = _RecordingPipeline(error=error)
    harness = ExtractionCompatibilityHarness(pipeline)

    async with harness.lifespan():
        async with harness.client() as client:
            response = await client.post("/api/extractions", json={"url": _SUBMITTED_URL})

    assert response.status_code == expected_status
    assert response.json() == {
        "error": {
            "code": error.code,
            "message": str(error),
        }
    }
    assert response.headers.get("Retry-After") == (
        str(error.retry_after_seconds) if error.retry_after_seconds is not None else None
    )
    assert len(pipeline.calls) == (3 if error.retryable else 1)


@pytest.mark.parametrize(
    ("caller_header", "expected_caller"),
    [
        ("frontend_legacy", "frontend_legacy"),
        (None, "unidentified"),
        ("unlisted-header-sentinel", "unidentified"),
        ("malformed caller label", "unidentified"),
    ],
)
async def test_endpoint_logs_only_an_allowlisted_compatibility_caller(
    caller_header: str | None,
    expected_caller: str,
) -> None:
    """Keep raw compatibility headers, request data, and private owner data out of logs."""
    source_url = f"{_SUBMITTED_URL}&telemetry=url-body-sentinel"
    owner_digest = b"owner-digest-sentinel"
    pipeline = _RecordingPipeline()
    harness = ExtractionCompatibilityHarness(pipeline)
    harness.application.state.anonymous_owner_manager = _FixedOwnerManager(
        _FixedOwner(owner_digest)
    )
    harness.application.state.compatibility_telemetry_config = CompatibilityTelemetryConfig(
        caller_allowlist=frozenset({"frontend_legacy"}),
    )
    records: list[logging.LogRecord] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logger = logging.getLogger("reelio.extraction.router")
    handler = _CaptureHandler()
    logger.addHandler(handler)
    try:
        async with harness.lifespan():
            async with harness.client() as client:
                response = await client.post(
                    "/api/extractions",
                    json={"url": source_url},
                    headers=(
                        {"X-Reelio-Compatibility-Caller": caller_header}
                        if caller_header is not None
                        else None
                    ),
                )
    finally:
        logger.removeHandler(handler)

    assert response.status_code == 200
    assert [record.getMessage() for record in records] == [
        "synchronous extraction compatibility request"
    ]
    assert records[0].__dict__["stage"] == "extraction_compatibility"
    assert records[0].__dict__["caller"] == expected_caller
    private_values = [
        source_url,
        "Compatibility transcript.",
        owner_digest.decode(),
    ]
    if caller_header is not None and caller_header != "frontend_legacy":
        private_values.append(caller_header)
    for private_value in private_values:
        assert private_value not in str(records[0].__dict__)

def test_unknown_stored_failure_code_is_projected_as_generic_internal_error() -> None:
    """Do not expose an unrecognized persisted failure classification or message."""
    response = extraction_failure_response("unrecognized_code", "private failure detail")

    assert response.status_code == 500
    assert json.loads(bytes(response.body)) == {
        "error": {
            "code": "internal_error",
            "message": "An unexpected error occurred.",
        }
    }
