"""Production-shaped mocked lifecycle coverage for durable Extraction Jobs."""

import asyncio
import io
import logging
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

from fastapi import FastAPI, Response
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from reelio.config import Environment
from reelio.extraction.exceptions import InvalidSourceError, PipelineTimeoutError
from reelio.extraction.jobs.anonymous_owner import (
    ANONYMOUS_OWNER_COOKIE_NAME,
    AnonymousOwnerConfig,
    AnonymousOwnerManager,
    ResolvedAnonymousOwner,
)
from reelio.extraction.jobs.memory import InMemoryExtractionJobStore
from reelio.extraction.jobs.worker import ExtractionJobWorker
from reelio.extraction.pipeline import ExtractionPipeline
from reelio.extraction.types import Platform, Source, Transcript, TranscriptMethod
from reelio.main import create_app
from tests.extraction.fakes import FakeInterpretationService, FakeResultAggregator

_SUBMITTED_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
_SUBMITTED_TRANSCRIPT = "Dune: Part One (2021) was excellent."
_OWNER_DIGEST = b"mocked-lifecycle-owner-digest"


def _idempotency_key(number: int) -> UUID:
    """Return one deterministic idempotency key for a distinct admission."""
    return UUID(f"10000000-0000-4000-8000-{number:012d}")


def _job_id(number: int) -> UUID:
    """Return one deterministic public job identity."""
    return UUID(f"00000000-0000-4000-8000-{number:012d}")


def _headers(number: int) -> dict[str, str]:
    """Build one valid unique idempotency header."""
    return {"Idempotency-Key": str(_idempotency_key(number))}


def _source_and_transcript(
    source_url: str,
    *,
    title: str = "Lifecycle source",
    transcript_text: str = "Lifecycle transcript.",
) -> tuple[Source, Transcript]:
    """Build a complete deterministic Source acquisition result."""
    return (
        Source(
            platform=Platform.YOUTUBE,
            video_id="dQw4w9WgXcQ",
            url=source_url,
            title=title,
            description="Lifecycle description.",
            channel="Lifecycle channel",
            duration_seconds=42,
        ),
        Transcript(
            text=transcript_text,
            language="en",
            method=TranscriptMethod.YOUTUBE_CAPTIONS,
        ),
    )


def _expected_source_result(
    source_url: str, *, title: str = "Lifecycle source"
) -> dict[str, object]:
    """Build the exact public result produced by the deterministic boundaries."""
    return {
        "market": "JP",
        "source": {
            "platform": "youtube",
            "video_id": "dQw4w9WgXcQ",
            "url": source_url,
            "title": title,
            "description": "Lifecycle description.",
            "channel": "Lifecycle channel",
            "duration_seconds": 42,
        },
        "transcript": {
            "text": "Lifecycle transcript.",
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


class _MutableClock:
    """Advance the deterministic authority time used by one in-memory job store."""

    def __init__(self, now: datetime = datetime(2026, 10, 15, tzinfo=UTC)) -> None:
        """Initialize the clock at one known UTC instant."""
        self.now = now

    def __call__(self) -> datetime:
        """Return the current authority instant."""
        return self.now

    def advance(self, seconds: float) -> None:
        """Advance authority time by an exact number of seconds."""
        self.now += timedelta(seconds=seconds)


type SourceOutcome = tuple[Source, Transcript] | Exception


class _QueuedSourceTranscriptProvider:
    """Return queued Source outcomes while optionally holding initial worker slots."""

    def __init__(
        self,
        outcomes: list[SourceOutcome],
        *,
        block_first_n_calls: int = 0,
    ) -> None:
        """Initialize deterministic acquisition outcomes and synchronization controls."""
        self._outcomes = deque(outcomes)
        self._block_first_n_calls = block_first_n_calls
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[str] = []

    async def acquire(self, submitted_url: str) -> tuple[Source, Transcript]:
        """Return, raise, or hold the next configured Source acquisition outcome."""
        self.calls.append(submitted_url)
        outcome = self._outcomes.popleft()
        if len(self.calls) == self._block_first_n_calls:
            self.started.set()
        if len(self.calls) <= self._block_first_n_calls:
            await self.release.wait()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def aclose(self) -> None:
        """Release no resources for the deterministic acquisition adapter."""


@dataclass(frozen=True, slots=True)
class _FixedOwner:
    """Expose one deterministic owner digest and bearer cookie in a smoke test."""

    token: str
    digest: bytes


class _FixedOwnerManager(AnonymousOwnerManager):
    """Issue and resolve one explicit cookie without deriving its private token."""

    def __init__(self, owner: _FixedOwner) -> None:
        """Initialize the real manager shape around the fixed test-only owner."""
        super().__init__(
            AnonymousOwnerConfig(
                hmac_secret=SecretStr("fixed-owner-manager-test-secret"),
                environment=Environment.LOCAL,
            )
        )
        self._owner = owner

    def resolve_existing(self, cookie_value: str | None) -> ResolvedAnonymousOwner | None:
        """Resolve only the exact deterministic smoke-test cookie."""
        if cookie_value != self._owner.token:
            return None
        return ResolvedAnonymousOwner(_token=self._owner.token, digest=self._owner.digest)

    def resolve_or_issue(self, cookie_value: str | None) -> ResolvedAnonymousOwner:
        """Reuse the fixed cookie or issue it for this test client."""
        resolved = self.resolve_existing(cookie_value)
        if resolved is not None:
            return resolved
        return ResolvedAnonymousOwner(_token=self._owner.token, digest=self._owner.digest)

    def set_cookie(self, response: Response, owner: ResolvedAnonymousOwner) -> None:
        """Set the fixed HttpOnly owner cookie required by status polling."""
        assert owner.digest == self._owner.digest
        response.set_cookie(
            key=ANONYMOUS_OWNER_COOKIE_NAME,
            value=self._owner.token,
            httponly=True,
            samesite="lax",
        )


class _RecordCaptureHandler(logging.Handler):
    """Capture structured worker log records without changing logger propagation."""

    def __init__(self) -> None:
        """Initialize the in-memory record collection."""
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Retain one emitted record for private-field assertions."""
        self.records.append(record)


def _application(
    store: InMemoryExtractionJobStore,
    *,
    anonymous_owner_manager: AnonymousOwnerManager | None = None,
) -> FastAPI:
    """Build one app whose public routes share the supplied in-memory authority."""

    async def job_store_factory() -> InMemoryExtractionJobStore:
        """Return the application-owned deterministic store."""
        return store

    return create_app(
        job_store_factory=job_store_factory,
        anonymous_owner_manager=anonymous_owner_manager,
    )


def _pipeline(provider: _QueuedSourceTranscriptProvider) -> ExtractionPipeline:
    """Compose the real pipeline with deterministic boundary adapters."""
    return ExtractionPipeline(
        source_transcript_provider=provider,
        interpretation_service=FakeInterpretationService(),
        result_aggregator=FakeResultAggregator(),
    )


async def test_public_application_exposes_only_source_job_admission_and_status() -> None:
    """Expose the public Source Job routes and reject the removed synchronous route."""
    application = create_app()
    transport = ASGITransport(app=application)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        document_response = await client.get("/openapi.json")
        removed_route_response = await client.post(
            "/api/extractions",
            json={"url": _SUBMITTED_URL},
        )

    assert document_response.status_code == 200
    paths = document_response.json()["paths"]
    assert "/api/extraction-jobs" in paths
    assert "/api/extraction-jobs/{job_id}" in paths
    assert "/api/extractions" not in paths
    assert paths["/api/extraction-jobs"]["post"]["summary"] == "Admit a Source Extraction Job"
    assert paths["/api/extraction-jobs"]["post"]["description"] == (
        "Durably commit one owner-scoped Source Extraction Job and return its polling "
        "location without executing provider work in the API process."
    )
    assert paths["/api/extraction-jobs/{job_id}"]["get"]["summary"] == (
        "Get a Source Extraction Job"
    )
    assert paths["/api/extraction-jobs/{job_id}"]["get"]["description"] == (
        "Return the owner-scoped queued, running, succeeded, or failed projection for "
        "one Source Extraction Job."
    )
    assert removed_route_response.status_code == 404


async def test_public_source_job_http_lifecycle_runs_real_pipeline_and_mapper() -> None:
    """Expose queued, running, then the unchanged successful Source result."""
    job_id = _job_id(1)
    store = InMemoryExtractionJobStore(uuid_factory=lambda: job_id)
    source_provider = _QueuedSourceTranscriptProvider(
        [_source_and_transcript(_SUBMITTED_URL)],
        block_first_n_calls=1,
    )
    worker = ExtractionJobWorker(store, _pipeline(source_provider))
    application = _application(store)

    async with application.router.lifespan_context(application):
        transport = ASGITransport(app=application)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            admitted = await client.post(
                "/api/extraction-jobs",
                json={"url": _SUBMITTED_URL, "market": "JP"},
                headers=_headers(1),
            )
            queued = await client.get(f"/api/extraction-jobs/{job_id}")
            worker_run = asyncio.create_task(worker.run_until_idle())
            await asyncio.wait_for(source_provider.started.wait(), timeout=1)
            running = await client.get(f"/api/extraction-jobs/{job_id}")
            source_provider.release.set()
            assert await worker_run == 1
            succeeded = await client.get(f"/api/extraction-jobs/{job_id}")

    assert admitted.status_code == 202
    assert admitted.json() == {"job_id": str(job_id), "status": "queued"}
    assert "reelio_anonymous_owner=" in admitted.headers["set-cookie"]
    assert queued.status_code == running.status_code == succeeded.status_code == 200
    assert queued.json() == {"job_id": str(job_id), "status": "queued"}
    assert running.json() == {"job_id": str(job_id), "status": "running"}
    assert succeeded.json() == {
        "job_id": str(job_id),
        "status": "succeeded",
        "result": _expected_source_result(_SUBMITTED_URL),
    }
    assert source_provider.calls == [_SUBMITTED_URL]
    for response in (queued, running, succeeded):
        assert response.headers["Cache-Control"] == "no-store"


async def test_internal_transcript_job_http_lifecycle_bypasses_source_acquisition() -> None:
    """Run one admitted Transcript Submission without Source or Textify work."""
    job_id = _job_id(2)
    store = InMemoryExtractionJobStore(uuid_factory=lambda: job_id)
    source_provider = _QueuedSourceTranscriptProvider([])
    worker = ExtractionJobWorker(store, _pipeline(source_provider))
    application = _application(store)

    async with application.router.lifespan_context(application):
        transport = ASGITransport(app=application)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            admitted = await client.post(
                "/api/internal/extractions",
                json={"transcript": _SUBMITTED_TRANSCRIPT, "market": "JP"},
                headers=_headers(2),
            )
            assert await worker.run_until_idle() == 1
            succeeded = await client.get(f"/api/extraction-jobs/{job_id}")

    assert admitted.status_code == 202
    assert succeeded.status_code == 200
    assert succeeded.json()["status"] == "succeeded"
    assert succeeded.json()["result"]["transcript"] == {
        "text": _SUBMITTED_TRANSCRIPT,
        "language": "und",
        "method": "text_submission",
    }
    assert "source" not in succeeded.json()["result"]
    assert source_provider.calls == []


async def test_retryable_source_timeout_returns_to_queued_then_succeeds() -> None:
    """Expose a retryable timeout as queued until its one-second retry becomes eligible."""
    job_id = _job_id(3)
    clock = _MutableClock()
    store = InMemoryExtractionJobStore(clock=clock, uuid_factory=lambda: job_id)
    source_provider = _QueuedSourceTranscriptProvider(
        [
            PipelineTimeoutError("Pipeline request timed out."),
            _source_and_transcript(_SUBMITTED_URL),
        ]
    )
    worker = ExtractionJobWorker(store, _pipeline(source_provider), jitter=lambda: 0.0)
    application = _application(store)

    async with application.router.lifespan_context(application):
        transport = ASGITransport(app=application)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            admitted = await client.post(
                "/api/extraction-jobs",
                json={"url": _SUBMITTED_URL, "market": "JP"},
                headers=_headers(3),
            )
            assert await worker.run_until_idle() == 0
            retried = await client.get(f"/api/extraction-jobs/{job_id}")
            clock.advance(0.999)
            assert await worker.run_until_idle() == 0
            before_eligibility = await client.get(f"/api/extraction-jobs/{job_id}")
            clock.advance(0.001)
            assert await worker.run_until_idle() == 1
            succeeded = await client.get(f"/api/extraction-jobs/{job_id}")

    assert admitted.status_code == 202
    assert retried.status_code == before_eligibility.status_code == succeeded.status_code == 200
    assert (
        retried.json()
        == before_eligibility.json()
        == {
            "job_id": str(job_id),
            "status": "queued",
        }
    )
    assert retried.headers["Retry-After"] == "1"
    assert succeeded.json()["status"] == "succeeded"
    assert source_provider.calls == [_SUBMITTED_URL, _SUBMITTED_URL]


async def test_invalid_source_is_exposed_as_one_safe_terminal_failure() -> None:
    """Persist and project only the stable invalid-source failure contract."""
    job_id = _job_id(4)
    store = InMemoryExtractionJobStore(uuid_factory=lambda: job_id)
    source_provider = _QueuedSourceTranscriptProvider([InvalidSourceError("Invalid source URL.")])
    worker = ExtractionJobWorker(store, _pipeline(source_provider))
    application = _application(store)

    async with application.router.lifespan_context(application):
        transport = ASGITransport(app=application)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            admitted = await client.post(
                "/api/extraction-jobs",
                json={"url": _SUBMITTED_URL},
                headers=_headers(4),
            )
            assert await worker.run_until_idle() == 0
            failed = await client.get(f"/api/extraction-jobs/{job_id}")

    assert admitted.status_code == 202
    assert failed.status_code == 200
    assert failed.json() == {
        "job_id": str(job_id),
        "status": "failed",
        "error": {"code": "invalid_source", "message": "Invalid source URL."},
    }
    assert failed.headers["Cache-Control"] == "no-store"
    assert "Retry-After" not in failed.headers


async def test_reclaimed_attempt_cannot_replace_the_second_workers_success() -> None:
    """Fence a stale completion after another worker reclaims and commits the job."""
    job_id = _job_id(5)
    stale_lease_token = UUID("00000000-0000-4000-8000-000000000501")
    replacement_lease_token = UUID("00000000-0000-4000-8000-000000000502")
    clock = _MutableClock()
    store = InMemoryExtractionJobStore(
        clock=clock,
        uuid_factory=lambda: job_id,
        lease_token_factory=iter((stale_lease_token, replacement_lease_token)).__next__,
    )
    source_provider = _QueuedSourceTranscriptProvider(
        [
            _source_and_transcript(_SUBMITTED_URL, title="Stale attempt result"),
            _source_and_transcript(_SUBMITTED_URL, title="Replacement attempt result"),
        ],
        block_first_n_calls=1,
    )
    first_worker = ExtractionJobWorker(store, _pipeline(source_provider))
    second_worker = ExtractionJobWorker(store, _pipeline(source_provider))
    application = _application(store)

    async with application.router.lifespan_context(application):
        transport = ASGITransport(app=application)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            admitted = await client.post(
                "/api/extraction-jobs",
                json={"url": _SUBMITTED_URL, "market": "JP"},
                headers=_headers(5),
            )
            first_run = asyncio.create_task(first_worker.run_until_idle())
            await asyncio.wait_for(source_provider.started.wait(), timeout=1)
            clock.advance(60)
            assert await second_worker.run_until_idle() == 1
            replacement = await client.get(f"/api/extraction-jobs/{job_id}")
            source_provider.release.set()
            assert await first_run == 0
            final = await client.get(f"/api/extraction-jobs/{job_id}")

    assert admitted.status_code == 202
    assert replacement.status_code == final.status_code == 200
    assert replacement.json() == final.json()
    assert final.json()["result"]["source"]["title"] == "Replacement attempt result"
    assert source_provider.calls == [_SUBMITTED_URL, _SUBMITTED_URL]


async def test_health_remains_available_while_two_worker_slots_are_busy() -> None:
    """Keep API liveness responsive while the default two-slot scheduler is occupied."""
    job_ids = (_job_id(6), _job_id(7))
    store = InMemoryExtractionJobStore(uuid_factory=iter(job_ids).__next__)
    source_provider = _QueuedSourceTranscriptProvider(
        [
            _source_and_transcript(f"{_SUBMITTED_URL}&job=one"),
            _source_and_transcript(f"{_SUBMITTED_URL}&job=two"),
        ],
        block_first_n_calls=2,
    )
    worker = ExtractionJobWorker(store, _pipeline(source_provider))
    application = _application(store)

    async with application.router.lifespan_context(application):
        transport = ASGITransport(app=application)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            first_admission = await client.post(
                "/api/extraction-jobs",
                json={"url": f"{_SUBMITTED_URL}&job=one"},
                headers=_headers(6),
            )
            second_admission = await client.post(
                "/api/extraction-jobs",
                json={"url": f"{_SUBMITTED_URL}&job=two"},
                headers=_headers(7),
            )
            worker_run = asyncio.create_task(worker.run_until_idle())
            try:
                await asyncio.wait_for(source_provider.started.wait(), timeout=1)
                health = await asyncio.wait_for(client.get("/health"), timeout=0.1)
                assert health.status_code == 200
                assert health.json() == {"status": "ok"}
            finally:
                source_provider.release.set()
                await worker_run
                await worker.shutdown()

    assert first_admission.status_code == second_admission.status_code == 202
    assert source_provider.calls == [
        f"{_SUBMITTED_URL}&job=one",
        f"{_SUBMITTED_URL}&job=two",
    ]


async def test_unexpected_worker_failure_logs_only_fixed_safe_event() -> None:
    """Exclude private Source, Transcript, owner, lease, and provider values from logs."""
    source_url = "https://source-url-sentinel.invalid/video"
    source_transcript = "source-transcript-sentinel"
    submitted_transcript = "submitted-transcript-sentinel"
    owner_token = "owner-token-sentinel"
    textify_capability_link = "/capabilities/textify-capability-link-sentinel"
    provider_payload = "provider-payload-sentinel"
    credential = "credential-sentinel"
    lease_tokens = (
        UUID("00000000-0000-4000-8000-000000006001"),
        UUID("00000000-0000-4000-8000-000000006002"),
    )
    private_values = (
        source_url,
        source_transcript,
        submitted_transcript,
        owner_token,
        *(str(token) for token in lease_tokens),
        textify_capability_link,
        provider_payload,
        credential,
    )
    job_ids = (_job_id(8), _job_id(9))
    store = InMemoryExtractionJobStore(
        uuid_factory=iter(job_ids).__next__,
        lease_token_factory=iter(lease_tokens).__next__,
    )
    source_provider = _QueuedSourceTranscriptProvider(
        [_source_and_transcript(source_url, transcript_text=source_transcript)]
    )
    private_exception = RuntimeError(
        " ".join((textify_capability_link, provider_payload, credential))
    )
    pipeline = ExtractionPipeline(
        source_transcript_provider=source_provider,
        interpretation_service=FakeInterpretationService(error=private_exception),
        result_aggregator=FakeResultAggregator(),
    )
    worker = ExtractionJobWorker(store, pipeline)
    owner_manager = _FixedOwnerManager(_FixedOwner(owner_token, _OWNER_DIGEST))
    application = _application(store, anonymous_owner_manager=owner_manager)
    rendered_records = io.StringIO()
    reelio_handler = logging.getLogger("reelio").handlers[0]
    assert isinstance(reelio_handler, logging.StreamHandler)
    previous_stream = reelio_handler.setStream(rendered_records)
    record_handler = _RecordCaptureHandler()
    worker_logger = logging.getLogger("reelio.extraction.jobs.worker")
    worker_logger.addHandler(record_handler)

    try:
        async with application.router.lifespan_context(application):
            transport = ASGITransport(app=application)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                source_admission = await client.post(
                    "/api/extraction-jobs",
                    json={"url": source_url},
                    headers=_headers(8),
                )
                transcript_admission = await client.post(
                    "/api/internal/extractions",
                    json={"transcript": submitted_transcript},
                    headers=_headers(9),
                )
                assert await worker.run_until_idle() == 0
                source_status = await client.get(f"/api/extraction-jobs/{job_ids[0]}")
                transcript_status = await client.get(f"/api/extraction-jobs/{job_ids[1]}")
    finally:
        worker_logger.removeHandler(record_handler)
        reelio_handler.setStream(previous_stream)

    expected_failure = {"code": "internal_error", "message": "An unexpected error occurred."}
    assert source_admission.status_code == transcript_admission.status_code == 202
    assert source_status.json() == {
        "job_id": str(job_ids[0]),
        "status": "failed",
        "error": expected_failure,
    }
    assert transcript_status.json() == {
        "job_id": str(job_ids[1]),
        "status": "failed",
        "error": expected_failure,
    }
    assert [record.getMessage() for record in record_handler.records] == [
        "Extraction Job attempt failed unexpectedly",
        "Extraction Job attempt failed unexpectedly",
    ]
    assert all(record.__dict__["stage"] == "job_worker" for record in record_handler.records)
    assert all(
        record.__dict__["reason"] == "unexpected_failure" for record in record_handler.records
    )
    for private_value in private_values:
        assert private_value not in rendered_records.getvalue()
        assert private_value not in source_status.text
        assert private_value not in transcript_status.text
        assert all(private_value not in str(record.__dict__) for record in record_handler.records)
