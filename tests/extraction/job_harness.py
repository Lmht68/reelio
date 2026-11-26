"""Reusable API-and-worker harness for durable Source Extraction Job tests."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, Response

from reelio.extraction.jobs.memory import InMemoryExtractionJobStore
from reelio.extraction.jobs.worker import ExtractionJobWorker
from reelio.extraction.pipeline import ExtractionPipelineProtocol
from reelio.main import create_app

_MAX_RETRY_DELAY_SECONDS = 30


class MutableUTCClock:
    """Provide one deterministic UTC clock that tests can advance."""

    def __init__(self, now: datetime | None = None) -> None:
        """Initialize the clock at a fixed UTC instant when one is not supplied.

        Args:
            now: Initial UTC instant used by the in-memory job store.
        """
        self._now = now or datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        """Return the current deterministic UTC instant."""
        return self._now

    def advance(self, seconds: float) -> None:
        """Move the clock forward by a positive worker retry interval.

        Args:
            seconds: Whole or fractional seconds to advance.
        """
        self._now += timedelta(seconds=seconds)


class ExtractionJobHarness:
    """Drive durable Source Extraction Job admission, execution, and polling."""

    def __init__(
        self,
        pipeline: ExtractionPipelineProtocol,
        *,
        application: FastAPI | None = None,
        active_job_cap: int = 10,
        clock: MutableUTCClock | None = None,
        store: InMemoryExtractionJobStore | None = None,
    ) -> None:
        """Initialize one store, worker, and HTTP application.

        Args:
            pipeline: Worker-owned extraction pipeline executed outside API routes.
            application: Optional application that receives this harness's job store.
            active_job_cap: Maximum concurrently active jobs admitted by the test store.
            clock: Shared mutable clock for retry and replacement-worker scenarios.
            store: Shared in-memory store for replacement-worker scenarios.
        """
        self.clock = clock or MutableUTCClock()
        self.store = store or InMemoryExtractionJobStore(
            clock=self.clock,
            active_job_cap=active_job_cap,
        )
        self._pipeline = pipeline
        self.worker = ExtractionJobWorker(self.store, pipeline, jitter=lambda: 1.0)
        self.application = application or create_app(job_store_factory=self._job_store_factory)
        self._owns_application = application is None
        self.application.state.extraction_job_store = self.store
        self._lifespan_active = False

    async def _job_store_factory(self) -> InMemoryExtractionJobStore:
        """Return this harness's store to its application's lifespan."""
        return self.store

    @asynccontextmanager
    async def lifespan(self) -> AsyncIterator[FastAPI]:
        """Yield the configured application and close its worker-owned pipeline."""
        try:
            async with self.application.router.lifespan_context(self.application):
                self._lifespan_active = True
                yield self.application
        finally:
            self._lifespan_active = False
            await self.aclose()

    @asynccontextmanager
    async def client(self) -> AsyncIterator[AsyncClient]:
        """Yield an HTTP client connected to this harness's application."""
        if self._owns_application and not self._lifespan_active:
            async with self.application.router.lifespan_context(self.application):
                transport = ASGITransport(app=self.application)
                async with AsyncClient(
                    transport=transport,
                    base_url="http://test",
                ) as client:
                    yield client
            return

        transport = ASGITransport(app=self.application)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client

    async def admit_source(
        self,
        client: AsyncClient,
        source_url: str,
        market: str | None = None,
        idempotency_key: UUID | None = None,
    ) -> Response:
        """Admit one Source Extraction Job without running its provider work.

        Args:
            client: HTTP client connected to the job application.
            source_url: Valid Source URL submitted to the public admission route.
            market: Optional public Spotify market.
            idempotency_key: Optional caller-provided idempotency key.

        Returns:
            The admission response from the public job route.
        """
        payload = {"url": source_url}
        if market is not None:
            payload["market"] = market
        return await client.post(
            "/api/extraction-jobs",
            json=payload,
            headers={"Idempotency-Key": str(idempotency_key or uuid4())},
        )

    async def run_worker_attempts(self) -> None:
        """Run the worker until all eligible retry attempts become terminal.

        Retries advance beyond the worker's bounded delay before the next pass.
        """
        for _ in range(3):
            await self.worker.run_until_idle()
            self.clock.advance(_MAX_RETRY_DELAY_SECONDS + 1)

    async def run_source(
        self,
        client: AsyncClient,
        source_url: str,
        market: str | None = None,
        idempotency_key: UUID | None = None,
    ) -> Response:
        """Admit, execute, and poll one terminal Source Extraction Job.

        Args:
            client: HTTP client connected to the job application.
            source_url: Valid Source URL submitted to the public admission route.
            market: Optional public Spotify market.
            idempotency_key: Optional caller-provided idempotency key.

        Returns:
            The final owner-scoped job status response.

        Raises:
            AssertionError: If Source Job admission does not return 202 Accepted.
        """
        admission = await self.admit_source(client, source_url, market, idempotency_key)
        assert admission.status_code == 202
        await self.run_worker_attempts()
        return await client.get(admission.headers["Location"])

    async def aclose(self) -> None:
        """Stop the worker and close its worker-owned extraction pipeline."""
        await self.worker.shutdown()
        await self._pipeline.aclose()

    def detach(self) -> None:
        """Remove this harness's store from an application supplied by a test."""
        if (
            not self._owns_application
            and getattr(self.application.state, "extraction_job_store", None) is self.store
        ):
            del self.application.state.extraction_job_store
