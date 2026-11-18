"""Application-owned Extraction Job state and storage protocol."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Protocol
from uuid import UUID

from pydantic import ValidationError

from reelio.extraction.market import SpotifyMarket
from reelio.extraction.schemas import ExtractResponse, TranscriptExtractResponse

EXTRACTION_RESPONSE_VERSION = "extraction-response-v1"
TRANSCRIPT_EXTRACTION_RESPONSE_VERSION = "transcript-extraction-response-v1"


class ExtractionJobStatus(StrEnum):
    """Represent durable lifecycle states for one Extraction Job."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class ExtractionJobCapacityExceededError(RuntimeError):
    """Indicate that active Extraction Job capacity is full."""


class ExtractionJobStoreUnavailableError(RuntimeError):
    """Indicate that durable Extraction Job storage is unavailable."""


class ExtractionJobStateError(RuntimeError):
    """Indicate that an Extraction Job cannot make the requested transition."""


def decode_stored_extraction_response(
    result_version: str,
    stored_result: object,
) -> ExtractResponse | TranscriptExtractResponse:
    """Decode one stored successful response through its recorded contract version.

    Args:
        result_version: Version recorded with the durable successful result.
        stored_result: JSON object returned from durable storage.

    Returns:
        Validated public Extraction response for its recorded input variant.

    Raises:
        ExtractionJobStateError: If the stored version is unsupported or the payload is
            malformed.
    """
    try:
        if result_version == EXTRACTION_RESPONSE_VERSION:
            return ExtractResponse.model_validate(stored_result)
        if result_version == TRANSCRIPT_EXTRACTION_RESPONSE_VERSION:
            return TranscriptExtractResponse.model_validate(stored_result)
    except ValidationError as exc:
        raise ExtractionJobStateError("Extraction Job has a malformed stored result") from exc
    raise ExtractionJobStateError("Extraction Job has an unsupported stored result version")


@dataclass(frozen=True, slots=True)
class AdmittedExtractionJob:
    """Contain only the public identity returned by Extraction Job admission."""

    job_id: UUID


@dataclass(frozen=True, slots=True)
class _ExtractionJobSnapshot:
    """Contain lifecycle state shared by active and terminal job snapshots."""

    job_id: UUID
    submitted_at: datetime
    updated_at: datetime
    attempt_count: int


@dataclass(frozen=True, slots=True)
class QueuedSourceJob(_ExtractionJobSnapshot):
    """Represent a committed Source Extraction Job awaiting a worker claim."""

    source_url: str
    market: SpotifyMarket | None
    eligible_at: datetime
    status: ExtractionJobStatus = field(
        init=False,
        default=ExtractionJobStatus.QUEUED,
    )


@dataclass(frozen=True, slots=True)
class QueuedTranscriptJob(_ExtractionJobSnapshot):
    """Represent a committed Transcript Submission Job awaiting a worker claim."""

    transcript: str
    market: SpotifyMarket | None
    eligible_at: datetime
    status: ExtractionJobStatus = field(
        init=False,
        default=ExtractionJobStatus.QUEUED,
    )


@dataclass(frozen=True, slots=True)
class RunningSourceJob(_ExtractionJobSnapshot):
    """Represent one Source Extraction Job exclusively claimed by a worker."""

    source_url: str
    market: SpotifyMarket | None
    started_at: datetime
    lease_token: UUID
    lease_expires_at: datetime
    status: ExtractionJobStatus = field(
        init=False,
        default=ExtractionJobStatus.RUNNING,
    )


@dataclass(frozen=True, slots=True)
class RunningTranscriptJob(_ExtractionJobSnapshot):
    """Represent one Transcript Submission Job exclusively claimed by a worker."""

    transcript: str
    market: SpotifyMarket | None
    started_at: datetime
    lease_token: UUID
    lease_expires_at: datetime
    status: ExtractionJobStatus = field(
        init=False,
        default=ExtractionJobStatus.RUNNING,
    )


@dataclass(frozen=True, slots=True)
class SucceededExtractionJob(_ExtractionJobSnapshot):
    """Represent an Extraction Job with its versioned public response."""

    started_at: datetime
    finished_at: datetime
    expires_at: datetime
    result_version: str
    result: ExtractResponse | TranscriptExtractResponse
    status: ExtractionJobStatus = field(
        init=False,
        default=ExtractionJobStatus.SUCCEEDED,
    )


@dataclass(frozen=True, slots=True)
class FailedExtractionJob(_ExtractionJobSnapshot):
    """Represent a terminal Extraction Job failure retained for later projection."""

    started_at: datetime | None
    finished_at: datetime
    expires_at: datetime
    error_code: str
    error_message: str
    status: ExtractionJobStatus = field(
        init=False,
        default=ExtractionJobStatus.FAILED,
    )


type QueuedExtractionJob = QueuedSourceJob | QueuedTranscriptJob
type RunningExtractionJob = RunningSourceJob | RunningTranscriptJob
type ExtractionJob = (
    QueuedExtractionJob | RunningExtractionJob | SucceededExtractionJob | FailedExtractionJob
)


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
