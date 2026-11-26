"""Storage protocol for durable Extraction Jobs."""

from datetime import timedelta
from typing import Protocol
from uuid import UUID

from reelio.extraction.jobs.state import (
    AdmittedExtractionJob,
    ExtractionJob,
    FailedExtractionJob,
    RunningExtractionJob,
    SucceededExtractionJob,
)
from reelio.extraction.market import SpotifyMarket
from reelio.extraction.schemas import ExtractResponse, TranscriptExtractResponse


class ExtractionJobStore(Protocol):
    """Persist and atomically transition Extraction Job snapshots."""

    async def admit_source(
        self,
        source_url: str,
        market: SpotifyMarket | None,
        owner_digest: bytes,
        idempotency_key: UUID,
    ) -> AdmittedExtractionJob:
        """Commit or replay one owner-scoped Source admission.

        Args:
            source_url: Validated public Source URL submitted by the caller.
            market: Optional requested Effective Market.
            owner_digest: HMAC-derived anonymous owner identity.
            idempotency_key: Caller-supplied owner-scoped replay identity.

        Returns:
            The committed or replayed job identity.

        Raises:
            ExtractionJobCapacityExceededError: If active admission capacity is full.
            ExtractionJobStoreUnavailableError: If durable admission cannot commit.
        """
        ...

    async def admit_transcript(
        self,
        transcript: str,
        market: SpotifyMarket | None,
        owner_digest: bytes,
        idempotency_key: UUID,
    ) -> AdmittedExtractionJob:
        """Commit or replay one owner-scoped Transcript Submission admission.

        Args:
            transcript: Validated normalized Transcript submitted by the caller.
            market: Optional requested Effective Market.
            owner_digest: HMAC-derived anonymous owner identity.
            idempotency_key: Caller-supplied owner-scoped replay identity.

        Returns:
            The committed or replayed job identity.

        Raises:
            ExtractionJobCapacityExceededError: If active admission capacity is full.
            ExtractionJobStoreUnavailableError: If durable admission cannot commit.
        """
        ...

    async def get_for_owner(
        self,
        job_id: UUID,
        owner_digest: bytes,
    ) -> ExtractionJob | None:
        """Return one current Extraction Job for its anonymous owner.

        Args:
            job_id: Opaque Extraction Job identity.
            owner_digest: HMAC-derived anonymous owner identity.

        Returns:
            The current snapshot, or None when the job is absent or has another owner.

        Raises:
            ExtractionJobStoreUnavailableError: If storage cannot complete the read.
        """
        ...

    async def claim_next(self) -> RunningExtractionJob | None:
        """Atomically claim the oldest queued or expired Extraction Job.

        Returns:
            The committed running snapshot, or None when no job is eligible to run.

        Raises:
            ExtractionJobStoreUnavailableError: If storage cannot complete the claim.
        """
        ...

    async def renew_attempt(self, job_id: UUID, lease_token: UUID) -> bool:
        """Renew one currently owned running attempt.

        Args:
            job_id: Claimed Extraction Job identity.
            lease_token: Opaque token issued with the claimed attempt.

        Returns:
            True after extending the lease, or False when ownership was lost.

        Raises:
            ExtractionJobStoreUnavailableError: If storage cannot complete the renewal.
        """
        ...

    async def complete_success(
        self,
        job_id: UUID,
        lease_token: UUID,
        result: ExtractResponse | TranscriptExtractResponse,
    ) -> SucceededExtractionJob:
        """Commit a mapped response only for one currently owned running attempt.

        Args:
            job_id: Claimed Extraction Job identity.
            lease_token: Opaque token issued with the claimed attempt.
            result: Existing public Extraction response produced by the worker.

        Returns:
            The committed succeeded snapshot.

        Raises:
            ExtractionJobStateError: If the attempt is absent, expired, or replaced.
            ExtractionJobStoreUnavailableError: If storage cannot complete the update.
        """
        ...

    async def complete_failure(
        self,
        job_id: UUID,
        lease_token: UUID,
        error_code: str,
        error_message: str,
    ) -> FailedExtractionJob:
        """Commit one failure only for a currently owned running attempt.

        Args:
            job_id: Claimed Extraction Job identity.
            lease_token: Opaque token issued with the claimed attempt.
            error_code: Stable failure classification.
            error_message: Safe human-readable failure detail.

        Returns:
            The committed failed snapshot.

        Raises:
            ExtractionJobStateError: If the attempt is absent, expired, or replaced.
            ExtractionJobStoreUnavailableError: If storage cannot complete the update.
        """
        ...

    async def retry_attempt(
        self,
        job_id: UUID,
        lease_token: UUID,
        retry_delay: timedelta,
    ) -> bool:
        """Reschedule one owned running attempt after a positive delay.

        Args:
            job_id: Claimed Extraction Job identity.
            lease_token: Opaque token issued with the claimed attempt.
            retry_delay: Positive wait before another worker can claim the job.

        Returns:
            True after rescheduling the owned attempt, or False when ownership was lost.

        Raises:
            ValueError: If retry_delay is not positive.
            ExtractionJobStoreUnavailableError: If storage cannot complete the update.
        """
        ...

    async def requeue_attempt(self, job_id: UUID, lease_token: UUID) -> bool:
        """Return one currently owned running attempt to the immediate queue.

        Args:
            job_id: Claimed Extraction Job identity.
            lease_token: Opaque token issued with the claimed attempt.

        Returns:
            True after requeueing the owned attempt, or False when ownership was lost.

        Raises:
            ExtractionJobStoreUnavailableError: If storage cannot complete the update.
        """
        ...

    async def aclose(self) -> None:
        """Release resources owned by this job store."""
        ...
