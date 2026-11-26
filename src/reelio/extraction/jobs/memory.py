"""In-memory durable Extraction Job storage adapter."""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from reelio.extraction.exceptions import INTERNAL_ERROR_CODE, INTERNAL_ERROR_MESSAGE
from reelio.extraction.jobs.state import (
    EXTRACTION_RESPONSE_VERSION,
    TRANSCRIPT_EXTRACTION_RESPONSE_VERSION,
    AdmittedExtractionJob,
    ExtractionJob,
    ExtractionJobCapacityExceededError,
    ExtractionJobStateError,
    FailedExtractionJob,
    QueuedSourceJob,
    QueuedTranscriptJob,
    RunningExtractionJob,
    RunningSourceJob,
    RunningTranscriptJob,
    SucceededExtractionJob,
    decode_stored_extraction_response,
)
from reelio.extraction.market import SpotifyMarket
from reelio.extraction.schemas import ExtractResponse, TranscriptExtractResponse

_DEFAULT_LEASE_LIFETIME = timedelta(seconds=60)
_TERMINAL_RETENTION = timedelta(days=7)
_EXPIRATION_CLEANUP_BATCH_SIZE = 100


class InMemoryExtractionJobStore:
    """Store Extraction Jobs deterministically for tests and local composition."""

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        uuid_factory: Callable[[], UUID] = uuid4,
        lease_token_factory: Callable[[], UUID] = uuid4,
        active_job_cap: int = 10,
        lease_lifetime: timedelta = _DEFAULT_LEASE_LIFETIME,
    ) -> None:
        """Initialize an empty store with injectable identity and UTC time sources.

        Args:
            clock: UTC clock used for every committed lifecycle timestamp.
            uuid_factory: UUID4 factory used when admitting jobs.
            lease_token_factory: UUID4 factory used when claiming jobs.
            active_job_cap: Maximum queued and running jobs admitted at once.
            lease_lifetime: Positive duration granted to every claimed job.

        Raises:
            ValueError: If active_job_cap or lease_lifetime is not positive.
        """
        if active_job_cap <= 0:
            raise ValueError("active_job_cap must be positive")
        if lease_lifetime <= timedelta():
            raise ValueError("lease_lifetime must be positive")

        self._clock = clock
        self._uuid_factory = uuid_factory
        self._lease_token_factory = lease_token_factory
        self._active_job_cap = active_job_cap
        self._lease_lifetime = lease_lifetime
        self._jobs: dict[UUID, ExtractionJob] = {}
        self._owners: dict[UUID, bytes] = {}
        self._admissions: dict[tuple[bytes, UUID], UUID] = {}
        self._admission_keys: dict[UUID, tuple[bytes, UUID]] = {}
        self._lock = asyncio.Lock()

    async def admit_source(
        self,
        source_url: str,
        market: SpotifyMarket | None,
        owner_digest: bytes,
        idempotency_key: UUID,
    ) -> AdmittedExtractionJob:
        """Commit or replay one owner-scoped Source Job admission."""
        return await self._admit(
            owner_digest,
            idempotency_key,
            lambda job_id, now: QueuedSourceJob(
                job_id=job_id,
                source_url=source_url,
                market=market,
                submitted_at=now,
                updated_at=now,
                attempt_count=0,
                eligible_at=now,
            ),
        )

    async def admit_transcript(
        self,
        transcript: str,
        market: SpotifyMarket | None,
        owner_digest: bytes,
        idempotency_key: UUID,
    ) -> AdmittedExtractionJob:
        """Commit or replay one owner-scoped Transcript Submission Job admission."""
        return await self._admit(
            owner_digest,
            idempotency_key,
            lambda job_id, now: QueuedTranscriptJob(
                job_id=job_id,
                transcript=transcript,
                market=market,
                submitted_at=now,
                updated_at=now,
                attempt_count=0,
                eligible_at=now,
            ),
        )

    async def _admit(
        self,
        owner_digest: bytes,
        idempotency_key: UUID,
        create_job: Callable[[UUID, datetime], QueuedSourceJob | QueuedTranscriptJob],
    ) -> AdmittedExtractionJob:
        """Commit or replay one input-specific owner-scoped job admission."""
        async with self._lock:
            now = self._clock()
            self._cleanup_expired(now)
            admission_key = (owner_digest, idempotency_key)
            admitted_job_id = self._admissions.get(admission_key)
            if admitted_job_id is not None:
                return AdmittedExtractionJob(job_id=admitted_job_id)

            active_job_count = sum(
                isinstance(
                    job,
                    (
                        QueuedSourceJob,
                        QueuedTranscriptJob,
                        RunningSourceJob,
                        RunningTranscriptJob,
                    ),
                )
                for job in self._jobs.values()
            )
            if active_job_count >= self._active_job_cap:
                raise ExtractionJobCapacityExceededError(
                    "Extraction Job capacity is temporarily full"
                )

            job = create_job(self._uuid_factory(), now)
            self._jobs[job.job_id] = job
            self._owners[job.job_id] = owner_digest
            self._admissions[admission_key] = job.job_id
            self._admission_keys[job.job_id] = admission_key
            return AdmittedExtractionJob(job_id=job.job_id)

    async def get_for_owner(
        self,
        job_id: UUID,
        owner_digest: bytes,
    ) -> ExtractionJob | None:
        """Return one immutable Extraction Job snapshot for its owner."""
        async with self._lock:
            if self._owners.get(job_id) != owner_digest:
                return None
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if (
                isinstance(job, SucceededExtractionJob | FailedExtractionJob)
                and job.expires_at <= self._clock()
            ):
                return None
            return _copy_job(job)

    async def claim_next(self) -> RunningExtractionJob | None:
        """Atomically claim the oldest queued or expired Extraction Job."""
        async with self._lock:
            now = self._clock()
            self._cleanup_expired(now)
            for job_id, job in self._jobs.items():
                if (
                    isinstance(job, QueuedSourceJob | QueuedTranscriptJob)
                    and job.attempt_count == 3
                ) or (
                    isinstance(job, RunningSourceJob | RunningTranscriptJob)
                    and job.attempt_count == 3
                    and job.lease_expires_at <= now
                ):
                    self._jobs[job_id] = _terminalize_exhausted_attempt(job, now)

            claimable_jobs = (
                job
                for job in self._jobs.values()
                if (
                    isinstance(job, QueuedSourceJob | QueuedTranscriptJob)
                    and job.eligible_at <= now
                    and job.attempt_count < 3
                )
                or (
                    isinstance(job, RunningSourceJob | RunningTranscriptJob)
                    and job.lease_expires_at <= now
                    and job.attempt_count < 3
                )
            )
            claimable_job = min(
                claimable_jobs,
                default=None,
                key=lambda job: (job.submitted_at, job.job_id.int),
            )
            if claimable_job is None:
                return None

            running_job = _running_from_active_job(
                claimable_job,
                updated_at=now,
                attempt_count=claimable_job.attempt_count + 1,
                started_at=now,
                lease_token=self._lease_token_factory(),
                lease_expires_at=now + self._lease_lifetime,
            )
            self._jobs[running_job.job_id] = running_job
            return running_job

    async def renew_attempt(self, job_id: UUID, lease_token: UUID) -> bool:
        """Renew one currently owned running Extraction Job attempt."""
        async with self._lock:
            now = self._clock()
            running_job = self._owned_running_job(job_id, lease_token, now)
            if running_job is None:
                return False

            self._jobs[job_id] = _running_from_active_job(
                running_job,
                updated_at=now,
                attempt_count=running_job.attempt_count,
                started_at=running_job.started_at,
                lease_token=running_job.lease_token,
                lease_expires_at=now + self._lease_lifetime,
            )
            return True

    async def complete_success(
        self,
        job_id: UUID,
        lease_token: UUID,
        result: ExtractResponse | TranscriptExtractResponse,
    ) -> SucceededExtractionJob:
        """Commit a mapped response for one currently owned Extraction Job attempt."""
        async with self._lock:
            finished_at = self._clock()
            job = self._owned_running_job(job_id, lease_token, finished_at)
            if job is None:
                raise ExtractionJobStateError(
                    "Extraction Job attempt must be owned before it can succeed"
                )

            succeeded_job = SucceededExtractionJob(
                job_id=job.job_id,
                submitted_at=job.submitted_at,
                updated_at=finished_at,
                attempt_count=job.attempt_count,
                started_at=job.started_at,
                finished_at=finished_at,
                expires_at=finished_at + _TERMINAL_RETENTION,
                result_version=_result_version_for_running_job(job, result),
                result=result.model_copy(deep=True),
            )
            self._jobs[job_id] = succeeded_job
            return _copy_succeeded_job(succeeded_job)

    async def complete_failure(
        self,
        job_id: UUID,
        lease_token: UUID,
        error_code: str,
        error_message: str,
    ) -> FailedExtractionJob:
        """Commit one failure for a currently owned Extraction Job attempt."""
        async with self._lock:
            finished_at = self._clock()
            job = self._owned_running_job(job_id, lease_token, finished_at)
            if job is None:
                raise ExtractionJobStateError(
                    "Extraction Job attempt must be owned before it can fail"
                )

            failed_job = FailedExtractionJob(
                job_id=job.job_id,
                submitted_at=job.submitted_at,
                updated_at=finished_at,
                attempt_count=job.attempt_count,
                started_at=job.started_at,
                finished_at=finished_at,
                expires_at=finished_at + _TERMINAL_RETENTION,
                error_code=error_code,
                error_message=error_message,
            )
            self._jobs[job_id] = failed_job
            return failed_job

    async def retry_attempt(
        self,
        job_id: UUID,
        lease_token: UUID,
        retry_delay: timedelta,
    ) -> bool:
        """Reschedule one currently owned Extraction Job attempt after a delay.

        Raises:
            ValueError: If retry_delay is not positive.
        """
        if retry_delay <= timedelta():
            raise ValueError("retry_delay must be positive")

        async with self._lock:
            now = self._clock()
            job = self._owned_running_job(job_id, lease_token, now)
            if job is None:
                return False

            self._jobs[job_id] = _queued_from_running_job(
                job,
                updated_at=now,
                eligible_at=now + retry_delay,
            )
            return True

    async def requeue_attempt(self, job_id: UUID, lease_token: UUID) -> bool:
        """Return one currently owned Extraction Job attempt to the immediate queue."""
        async with self._lock:
            now = self._clock()
            job = self._owned_running_job(job_id, lease_token, now)
            if job is None:
                return False

            self._jobs[job_id] = _queued_from_running_job(
                job,
                updated_at=now,
                eligible_at=now,
            )
            return True

    def _cleanup_expired(self, now: datetime) -> None:
        """Delete at most one ordered batch of expired terminal jobs."""
        expired_job_ids = tuple(
            job.job_id
            for job in sorted(
                (
                    job
                    for job in self._jobs.values()
                    if isinstance(job, SucceededExtractionJob | FailedExtractionJob)
                    and job.expires_at <= now
                ),
                key=lambda job: (job.expires_at, job.job_id.int),
            )[:_EXPIRATION_CLEANUP_BATCH_SIZE]
        )
        for job_id in expired_job_ids:
            job = self._jobs.get(job_id)
            if not (
                isinstance(job, SucceededExtractionJob | FailedExtractionJob)
                and job.expires_at <= now
            ):
                continue
            del self._jobs[job_id]
            self._owners.pop(job_id, None)
            admission_key = self._admission_keys.pop(job_id, None)
            if admission_key is not None:
                self._admissions.pop(admission_key, None)

    def _owned_running_job(
        self,
        job_id: UUID,
        lease_token: UUID,
        now: datetime,
    ) -> RunningExtractionJob | None:
        """Return a running job only while its supplied attempt owns a live lease."""
        job = self._jobs.get(job_id)
        if (
            not isinstance(job, RunningSourceJob | RunningTranscriptJob)
            or job.lease_token != lease_token
            or job.lease_expires_at <= now
        ):
            return None
        return job

    async def aclose(self) -> None:
        """Release resources owned by the in-memory store."""


def _running_from_active_job(
    job: QueuedSourceJob | QueuedTranscriptJob | RunningSourceJob | RunningTranscriptJob,
    *,
    updated_at: datetime,
    attempt_count: int,
    started_at: datetime,
    lease_token: UUID,
    lease_expires_at: datetime,
) -> RunningExtractionJob:
    """Create a running snapshot with the active input variant preserved."""
    if isinstance(job, QueuedSourceJob | RunningSourceJob):
        return RunningSourceJob(
            job_id=job.job_id,
            source_url=job.source_url,
            market=job.market,
            submitted_at=job.submitted_at,
            updated_at=updated_at,
            attempt_count=attempt_count,
            started_at=started_at,
            lease_token=lease_token,
            lease_expires_at=lease_expires_at,
        )
    if isinstance(job, QueuedTranscriptJob | RunningTranscriptJob):
        return RunningTranscriptJob(
            job_id=job.job_id,
            transcript=job.transcript,
            market=job.market,
            submitted_at=job.submitted_at,
            updated_at=updated_at,
            attempt_count=attempt_count,
            started_at=started_at,
            lease_token=lease_token,
            lease_expires_at=lease_expires_at,
        )
    raise ExtractionJobStateError("Extraction Job has an unsupported active input")


def _queued_from_running_job(
    job: RunningExtractionJob,
    *,
    updated_at: datetime,
    eligible_at: datetime,
) -> QueuedSourceJob | QueuedTranscriptJob:
    """Create a queued snapshot with the running input variant preserved."""
    if isinstance(job, RunningSourceJob):
        return QueuedSourceJob(
            job_id=job.job_id,
            source_url=job.source_url,
            market=job.market,
            submitted_at=job.submitted_at,
            updated_at=updated_at,
            attempt_count=job.attempt_count,
            eligible_at=eligible_at,
        )
    if isinstance(job, RunningTranscriptJob):
        return QueuedTranscriptJob(
            job_id=job.job_id,
            transcript=job.transcript,
            market=job.market,
            submitted_at=job.submitted_at,
            updated_at=updated_at,
            attempt_count=job.attempt_count,
            eligible_at=eligible_at,
        )
    raise ExtractionJobStateError("Extraction Job has an unsupported running input")


def _result_version_for_running_job(
    job: RunningExtractionJob,
    result: ExtractResponse | TranscriptExtractResponse,
) -> str:
    """Return the result version only when it matches the claimed input variant."""
    if isinstance(job, RunningSourceJob) and isinstance(result, ExtractResponse):
        return EXTRACTION_RESPONSE_VERSION
    if isinstance(job, RunningTranscriptJob) and isinstance(
        result,
        TranscriptExtractResponse,
    ):
        return TRANSCRIPT_EXTRACTION_RESPONSE_VERSION
    raise ExtractionJobStateError("Extraction Job response does not match its active input")


def _terminalize_exhausted_attempt(
    job: QueuedSourceJob | QueuedTranscriptJob | RunningSourceJob | RunningTranscriptJob,
    finished_at: datetime,
) -> FailedExtractionJob:
    """Return the generic terminal failure for a job that exhausted its attempts."""
    return FailedExtractionJob(
        job_id=job.job_id,
        submitted_at=job.submitted_at,
        updated_at=finished_at,
        attempt_count=job.attempt_count,
        started_at=(
            job.started_at if isinstance(job, RunningSourceJob | RunningTranscriptJob) else None
        ),
        finished_at=finished_at,
        expires_at=finished_at + _TERMINAL_RETENTION,
        error_code=INTERNAL_ERROR_CODE,
        error_message=INTERNAL_ERROR_MESSAGE,
    )


def _copy_job(job: ExtractionJob) -> ExtractionJob:
    """Return a caller-isolated immutable snapshot."""
    if isinstance(job, SucceededExtractionJob):
        return _copy_succeeded_job(job)
    return job


def _copy_succeeded_job(job: SucceededExtractionJob) -> SucceededExtractionJob:
    """Decode a caller-isolated successful result through its stored contract."""
    return SucceededExtractionJob(
        job_id=job.job_id,
        submitted_at=job.submitted_at,
        updated_at=job.updated_at,
        attempt_count=job.attempt_count,
        started_at=job.started_at,
        finished_at=job.finished_at,
        expires_at=job.expires_at,
        result_version=job.result_version,
        result=decode_stored_extraction_response(
            job.result_version,
            job.result.model_dump(mode="json"),
        ),
    )
