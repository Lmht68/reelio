"""Public HTTP schemas for durable Extraction Jobs."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from reelio.extraction.schemas import (
    ErrorDetail,
    ExtractResponse,
    TranscriptExtractResponse,
)


class AcceptedExtractionJob(BaseModel):
    """Represent a newly committed Extraction Job admission."""

    job_id: UUID
    status: Literal["queued"]


class QueuedExtractionJob(BaseModel):
    """Represent an Extraction Job waiting for one worker claim."""

    job_id: UUID
    status: Literal["queued"]


class RunningExtractionJob(BaseModel):
    """Represent an Extraction Job being processed by one worker."""

    job_id: UUID
    status: Literal["running"]


class SucceededExtractionJob(BaseModel):
    """Represent one Extraction Job with its unchanged public result."""

    job_id: UUID
    status: Literal["succeeded"]
    result: ExtractResponse | TranscriptExtractResponse


class FailedExtractionJob(BaseModel):
    """Represent one terminal Extraction Job failure safely."""

    job_id: UUID
    status: Literal["failed"]
    error: ErrorDetail


type ExtractionJobStatusResponse = Annotated[
    QueuedExtractionJob | RunningExtractionJob | SucceededExtractionJob | FailedExtractionJob,
    Field(discriminator="status"),
]
