"""Application-owned Extraction Job lifecycle state."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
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
