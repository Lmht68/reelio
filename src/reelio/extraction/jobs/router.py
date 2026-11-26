"""Admission and status routing for durable Extraction Jobs."""

from collections.abc import Awaitable, Callable
from typing import Annotated, cast
from uuid import UUID

from fastapi import APIRouter, Cookie, Depends, Header, Request, status
from fastapi.responses import JSONResponse

import reelio.extraction.jobs.schemas as job_schemas
from reelio.extraction import schemas as extraction_schemas
from reelio.extraction.jobs.anonymous_owner import (
    ANONYMOUS_OWNER_COOKIE_NAME,
    AnonymousOwnerManager,
    ResolvedAnonymousOwner,
)
from reelio.extraction.jobs.state import (
    AdmittedExtractionJob,
    ExtractionJobCapacityExceededError,
    ExtractionJobStoreUnavailableError,
    FailedExtractionJob,
    QueuedSourceJob,
    QueuedTranscriptJob,
    RunningSourceJob,
    RunningTranscriptJob,
    SucceededExtractionJob,
)
from reelio.extraction.jobs.store import ExtractionJobStore

router = APIRouter(prefix="/api", tags=["extraction jobs"])
internal_router = APIRouter(prefix="/api/internal", tags=["internal extraction"])

_NO_STORE_HEADERS = {"Cache-Control": "no-store"}
_POLL_HEADERS = {**_NO_STORE_HEADERS, "Retry-After": "1"}
_UNAVAILABLE_HEADERS = {**_NO_STORE_HEADERS, "Retry-After": "2"}
_Admission = Callable[[], Awaitable[AdmittedExtractionJob]]


def get_job_store(request: Request) -> ExtractionJobStore:
    """Provide the lifespan-owned Extraction Job store.

    Args:
        request: Current request whose application owns the job store.

    Returns:
        The application-owned durable Extraction Job store.
    """
    return cast(ExtractionJobStore, request.app.state.extraction_job_store)


JobStoreDependency = Annotated[ExtractionJobStore, Depends(get_job_store)]


def get_anonymous_owner_manager(request: Request) -> AnonymousOwnerManager:
    """Provide the application-owned anonymous owner-cookie manager.

    Args:
        request: Current request whose application owns the manager.

    Returns:
        The manager that resolves and issues anonymous job owners.
    """
    return cast(AnonymousOwnerManager, request.app.state.anonymous_owner_manager)


AnonymousOwnerManagerDependency = Annotated[
    AnonymousOwnerManager,
    Depends(get_anonymous_owner_manager),
]
OwnerCookie = Annotated[str | None, Cookie(alias=ANONYMOUS_OWNER_COOKIE_NAME)]
IdempotencyKeyHeader = Annotated[UUID, Header(alias="Idempotency-Key")]


@router.post(
    "/extraction-jobs",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=job_schemas.AcceptedExtractionJob,
    summary="Admit a Source Extraction Job",
    description=(
        "Durably commit one owner-scoped Source Extraction Job and return its polling "
        "location without executing provider work in the API process."
    ),
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": extraction_schemas.ErrorResponse,
            "description": (
                "Extraction Job admission is temporarily unavailable because service "
                "capacity is full or durable storage is unavailable."
            ),
        },
    },
)
async def admit_source_extraction_job(
    payload: extraction_schemas.ExtractRequest,
    idempotency_key: IdempotencyKeyHeader,
    store: JobStoreDependency,
    owner_manager: AnonymousOwnerManagerDependency,
    owner_cookie: OwnerCookie = None,
) -> JSONResponse:
    """Commit an owner-scoped queued Source Extraction Job.

    Args:
        payload: Validated Source URL and optional requested Effective Market.
        idempotency_key: Required caller-supplied owner-scoped replay identity.
        store: Durable job store supplied by application lifespan ownership.
        owner_manager: Cookie owner resolver supplied by application state.
        owner_cookie: Optional existing HttpOnly anonymous owner cookie.

    Returns:
        An accepted queued-job projection with no-store polling headers and a refreshed
        owner cookie.
    """
    owner = owner_manager.resolve_or_issue(owner_cookie)
    return await _admit_job(
        lambda: store.admit_source(
            payload.url,
            payload.market,
            owner.digest,
            idempotency_key,
        ),
        owner,
        owner_manager,
    )


@internal_router.post(
    "/extractions",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=job_schemas.AcceptedExtractionJob,
    summary="Queue submitted Transcript text for extraction",
    description=(
        "Accept normalized Transcript text supplied directly for internal testing and "
        "commit an asynchronous Extraction Job. The job bypasses Source inspection and "
        "Transcript acquisition, then returns its unchanged Transcript Submission "
        "response from its job status resource. The optional market must use uppercase "
        "ISO 3166-1 alpha-2 syntax; an omitted market uses configured US."
    ),
    response_description="Queued Transcript Submission Extraction Job identity.",
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": extraction_schemas.ErrorResponse,
            "description": (
                "Extraction Job admission is temporarily unavailable because service "
                "capacity is full or durable storage is unavailable."
            ),
        },
    },
)
async def admit_transcript_extraction_job(
    payload: extraction_schemas.TranscriptExtractRequest,
    idempotency_key: IdempotencyKeyHeader,
    store: JobStoreDependency,
    owner_manager: AnonymousOwnerManagerDependency,
    owner_cookie: OwnerCookie = None,
) -> JSONResponse:
    """Commit an owner-scoped queued Transcript Submission Extraction Job.

    Args:
        payload: Validated normalized Transcript and optional Effective Market.
        idempotency_key: Required caller-supplied owner-scoped replay identity.
        store: Durable job store supplied by application lifespan ownership.
        owner_manager: Cookie owner resolver supplied by application state.
        owner_cookie: Optional existing HttpOnly anonymous owner cookie.

    Returns:
        An accepted queued-job projection with no-store polling headers and a refreshed
        owner cookie.
    """
    owner = owner_manager.resolve_or_issue(owner_cookie)
    return await _admit_job(
        lambda: store.admit_transcript(
            payload.transcript,
            payload.market,
            owner.digest,
            idempotency_key,
        ),
        owner,
        owner_manager,
    )


async def _admit_job(
    admit: _Admission,
    owner: ResolvedAnonymousOwner,
    owner_manager: AnonymousOwnerManager,
) -> JSONResponse:
    """Commit one input-specific admission and project its common HTTP response."""
    try:
        job = await admit()
    except ExtractionJobCapacityExceededError:
        response = capacity_response()
    except ExtractionJobStoreUnavailableError:
        response = unavailable_response()
    else:
        accepted = job_schemas.AcceptedExtractionJob(
            job_id=job.job_id,
            status="queued",
        )
        response = JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content=accepted.model_dump(mode="json"),
            headers={
                **_POLL_HEADERS,
                "Location": f"/api/extraction-jobs/{job.job_id}",
            },
        )
    owner_manager.set_cookie(response, owner)
    return response


@router.get(
    "/extraction-jobs/{job_id}",
    response_model=job_schemas.ExtractionJobStatusResponse,
    summary="Get a Source Extraction Job",
    description=(
        "Return the owner-scoped queued, running, succeeded, or failed projection for "
        "one Source Extraction Job."
    ),
    responses={
        status.HTTP_404_NOT_FOUND: {
            "model": extraction_schemas.ErrorResponse,
            "description": "The Extraction Job does not exist.",
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": extraction_schemas.ErrorResponse,
            "description": "Durable Extraction Job storage is temporarily unavailable.",
        },
    },
)
async def get_extraction_job(
    job_id: UUID,
    store: JobStoreDependency,
    owner_manager: AnonymousOwnerManagerDependency,
    owner_cookie: OwnerCookie = None,
) -> JSONResponse:
    """Project an Extraction Job only for its anonymous owner.

    Args:
        job_id: Opaque Extraction Job identifier.
        store: Durable job store supplied by application lifespan ownership.
        owner_manager: Cookie owner resolver supplied by application state.
        owner_cookie: Optional existing HttpOnly anonymous owner cookie.

    Returns:
        A no-store public job projection containing queued, running, succeeded, or
        terminal failed state.
    """
    owner = owner_manager.resolve_existing(owner_cookie)
    if owner is None:
        return _not_found_response()
    try:
        job = await store.get_for_owner(job_id, owner.digest)
    except ExtractionJobStoreUnavailableError:
        return unavailable_response()

    if job is None:
        return _not_found_response()
    if isinstance(job, QueuedSourceJob | QueuedTranscriptJob):
        return _response(
            job_schemas.QueuedExtractionJob(
                job_id=job.job_id,
                status="queued",
            ),
            _POLL_HEADERS,
        )
    if isinstance(job, RunningSourceJob | RunningTranscriptJob):
        return _response(
            job_schemas.RunningExtractionJob(
                job_id=job.job_id,
                status="running",
            ),
            _POLL_HEADERS,
        )
    if isinstance(job, SucceededExtractionJob):
        return _response(
            job_schemas.SucceededExtractionJob(
                job_id=job.job_id,
                status="succeeded",
                result=job.result,
            ),
            _NO_STORE_HEADERS,
        )
    if isinstance(job, FailedExtractionJob):
        return _response(
            job_schemas.FailedExtractionJob(
                job_id=job.job_id,
                status="failed",
                error=extraction_schemas.ErrorDetail(
                    code=job.error_code,
                    message=job.error_message,
                ),
            ),
            _NO_STORE_HEADERS,
        )
    raise RuntimeError("Extraction Job has an unsupported public state")


def _response(
    body: job_schemas.ExtractionJobStatusResponse,
    headers: dict[str, str],
) -> JSONResponse:
    """Serialize one validated public job projection with explicit cache headers.

    Args:
        body: Validated public job projection.
        headers: Cache-control and polling headers for this lifecycle state.

    Returns:
        JSON response containing only the public job projection.
    """
    return JSONResponse(content=body.model_dump(mode="json"), headers=headers)


def _not_found_response() -> JSONResponse:
    """Return the shared unobservable response for absent and unauthorized jobs."""
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={
            "error": {
                "code": "extraction_job_not_found",
                "message": "Extraction job was not found.",
            }
        },
        headers=_NO_STORE_HEADERS,
    )


def unavailable_response() -> JSONResponse:
    """Return the shared safe response for durable job-store outages.

    Returns:
        Retryable no-store extraction-unavailable error response.
    """
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "error": {
                "code": "extraction_unavailable",
                "message": "Extraction is temporarily unavailable.",
            }
        },
        headers=_UNAVAILABLE_HEADERS,
    )


def capacity_response() -> JSONResponse:
    """Return the safe retryable response for temporarily full job capacity.

    Returns:
        Retryable no-store extraction-capacity error response.
    """
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "error": {
                "code": "extraction_capacity_exceeded",
                "message": "Extraction capacity is temporarily full.",
            }
        },
        headers=_UNAVAILABLE_HEADERS,
    )
