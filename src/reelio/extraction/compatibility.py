"""Queue-backed compatibility coordination for synchronous Source extraction."""

import asyncio
from collections.abc import Awaitable, Callable
from uuid import UUID, uuid4

from reelio.extraction.jobs import (
    ExtractionJobStateError,
    ExtractionJobStore,
    ExtractionJobStoreUnavailableError,
    FailedExtractionJob,
    QueuedSourceJob,
    RunningSourceJob,
    SucceededExtractionJob,
)
from reelio.extraction.market import SpotifyMarket
from reelio.extraction.schemas import ExtractResponse, TranscriptExtractResponse

_POLL_INTERVAL_SECONDS = 1.0


class ExtractionCompatibilityService:
    """Admit one durable Source job and wait for its compatible terminal result."""

    def __init__(
        self,
        store: ExtractionJobStore,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        idempotency_key_factory: Callable[[], UUID] = uuid4,
    ) -> None:
        """Initialize durable admission and polling dependencies.

        Args:
            store: Durable Source-job admission and owner-scoped lookup boundary.
            sleep: Awaitable delay used between queued or running job polls.
            idempotency_key_factory: UUID4 factory used once per compatibility request.
        """
        self._store = store
        self._sleep = sleep
        self._idempotency_key_factory = idempotency_key_factory

    async def extract(
        self,
        source_url: str,
        market: SpotifyMarket | None,
        owner_digest: bytes,
    ) -> SucceededExtractionJob | FailedExtractionJob:
        """Return a terminal Source job after durable admission and independent execution.

        Args:
            source_url: Validated public Source URL to admit.
            market: Optional validated Spotify market.
            owner_digest: Private owner identity used only for this request's job lookup.

        Returns:
            The terminal Source job owned by the supplied digest.

        Raises:
            ExtractionJobCapacityExceededError: If durable active-job capacity is full.
            ExtractionJobStoreUnavailableError: If admission or polling storage is unavailable.
            ExtractionJobStateError: If the admitted Source job disappears or has an invalid state.
        """
        idempotency_key = self._idempotency_key_factory()
        try:
            admitted = await self._store.admit_source(
                source_url,
                market,
                owner_digest,
                idempotency_key,
            )
        except ExtractionJobStoreUnavailableError:
            admitted = await self._store.admit_source(
                source_url,
                market,
                owner_digest,
                idempotency_key,
            )

        while True:
            job = await self._store.get_for_owner(admitted.job_id, owner_digest)
            if job is None:
                raise ExtractionJobStateError(
                    "Admitted Source Extraction Job is no longer available"
                )
            if isinstance(job, QueuedSourceJob | RunningSourceJob):
                await self._sleep(_POLL_INTERVAL_SECONDS)
                continue
            if isinstance(job, SucceededExtractionJob):
                if isinstance(job.result, ExtractResponse):
                    return job
                if isinstance(job.result, TranscriptExtractResponse):
                    raise ExtractionJobStateError(
                        "Admitted Source Extraction Job completed with a Transcript response"
                    )
            if isinstance(job, FailedExtractionJob):
                return job
            raise ExtractionJobStateError("Admitted Source Extraction Job has an invalid state")
