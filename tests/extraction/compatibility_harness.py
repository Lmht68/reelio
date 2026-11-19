"""Reusable API-and-worker harness for synchronous extraction compatibility tests."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, Response

from reelio.extraction.compatibility import ExtractionCompatibilityService
from reelio.extraction.job_store import InMemoryExtractionJobStore
from reelio.extraction.router import get_compatibility_service
from reelio.extraction.service import ExtractionPipelineProtocol
from reelio.extraction.worker import ExtractionJobWorker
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


class ExtractionCompatibilityHarness:
    """Drive the compatibility endpoint with an independent durable job worker."""

    def __init__(
        self,
        pipeline: ExtractionPipelineProtocol,
        *,
        application: FastAPI | None = None,
        active_job_cap: int = 10,
        auto_run_worker: bool = True,
        clock: MutableUTCClock | None = None,
        store: InMemoryExtractionJobStore | None = None,
    ) -> None:
        """Initialize one store, coordinator, worker, and HTTP application.

        Args:
            pipeline: Worker-owned extraction pipeline exercised outside the API route.
            application: Optional application that receives the coordinator override.
            active_job_cap: Maximum concurrently active jobs admitted by the test store.
            auto_run_worker: Whether each compatibility poll runs worker attempts automatically.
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
        self.polling_started = asyncio.Event()
        self._allow_next_poll = asyncio.Event()
        self._auto_run_worker = auto_run_worker
        self.service = ExtractionCompatibilityService(self.store, sleep=self._sleep)
        self.application = application or create_app(job_store_factory=self._job_store_factory)
        self._owns_application = application is None
        self.application.state.extraction_job_store = self.store
        self.application.dependency_overrides[get_compatibility_service] = lambda: self.service
        self._lifespan_active = False

    async def _job_store_factory(self) -> InMemoryExtractionJobStore:
        """Return this harness's store to its application's lifespan."""
        return self.store

    async def _sleep(self, seconds: float) -> None:
        """Hold the compatibility waiter or execute durable worker attempts.

        Args:
            seconds: Compatibility polling delay requested by the coordinator.
        """
        assert seconds == 1.0
        self.polling_started.set()
        if self._auto_run_worker:
            await self.run_worker_attempts()
            return
        await self._allow_next_poll.wait()
        self._allow_next_poll.clear()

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

    async def start_request(
        self,
        client: AsyncClient,
        source_url: str,
        market: str | None = None,
    ) -> asyncio.Task[Response]:
        """Start one compatibility request and wait for its post-admission poll.

        Args:
            client: HTTP client connected to the compatibility application.
            source_url: Valid Source URL submitted to the endpoint.
            market: Optional public Spotify market.

        Returns:
            The pending HTTP request task after durable admission and polling begin.
        """
        payload = {"url": source_url}
        if market is not None:
            payload["market"] = market
        request_task = asyncio.create_task(client.post("/api/extractions", json=payload))
        await asyncio.wait_for(self.polling_started.wait(), timeout=1)
        return request_task

    async def run_worker_attempts(self) -> None:
        """Run the worker independently until a terminal response can be observed.

        Retries advance beyond the worker's bounded delay before the next pass.
        """
        for _ in range(3):
            worker_task = asyncio.create_task(self.worker.run_until_idle())
            await worker_task
            self.clock.advance(_MAX_RETRY_DELAY_SECONDS + 1)

    def release_waiter(self) -> None:
        """Allow one manually controlled compatibility polling delay to complete."""
        self._allow_next_poll.set()

    async def aclose(self) -> None:
        """Stop the worker and close its worker-owned extraction pipeline."""
        await self.worker.shutdown()
        await self._pipeline.aclose()

    def detach(self) -> None:
        """Remove this harness from an application supplied by a test."""
        self.application.dependency_overrides.pop(get_compatibility_service, None)
        if (
            not self._owns_application
            and getattr(self.application.state, "extraction_job_store", None) is self.store
        ):
            del self.application.state.extraction_job_store
