"""Durable storage adapters for Extraction Jobs."""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import cast
from uuid import UUID, uuid4

from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    and_,
    delete,
    func,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import RowMapping
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine
from sqlalchemy.sql.elements import ColumnElement

from reelio.database import CURRENT_SCHEMA_REVISION, DatabaseConfig
from reelio.extraction.exceptions import INTERNAL_ERROR_CODE, INTERNAL_ERROR_MESSAGE
from reelio.extraction.job_config import ExtractionJobConfig
from reelio.extraction.jobs import (
    EXTRACTION_RESPONSE_VERSION,
    TRANSCRIPT_EXTRACTION_RESPONSE_VERSION,
    AdmittedExtractionJob,
    ExtractionJob,
    ExtractionJobCapacityExceededError,
    ExtractionJobStateError,
    ExtractionJobStatus,
    ExtractionJobStoreUnavailableError,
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


_EXTRACTION_JOB_TABLE = Table(
    "extraction_job",
    MetaData(),
    Column("job_id", postgresql.UUID(as_uuid=True), primary_key=True),
    Column("source_url", Text(), nullable=True),
    Column("transcript", Text(), nullable=True),
    Column("market", String(length=2), nullable=True),
    Column("status", Text(), nullable=False),
    Column("submitted_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("attempt_count", Integer(), nullable=False),
    Column("eligible_at", DateTime(timezone=True), nullable=True),
    Column("started_at", DateTime(timezone=True), nullable=True),
    Column("finished_at", DateTime(timezone=True), nullable=True),
    Column("expires_at", DateTime(timezone=True), nullable=True),
    Column("result_version", Text(), nullable=True),
    Column("result", postgresql.JSONB(), nullable=True),
    Column("error_code", Text(), nullable=True),
    Column("error_message", Text(), nullable=True),
    Column("owner_digest", postgresql.BYTEA(), nullable=False),
    Column("idempotency_key", postgresql.UUID(as_uuid=True), nullable=False),
    Column("lease_token", postgresql.UUID(as_uuid=True), nullable=True),
    Column("lease_expires_at", DateTime(timezone=True), nullable=True),
)


class PostgresExtractionJobStore:
    """Persist Extraction Jobs through an owned async SQLAlchemy engine."""

    def __init__(
        self,
        engine: AsyncEngine,
        *,
        active_job_cap: int = 10,
        lease_lifetime: timedelta = _DEFAULT_LEASE_LIFETIME,
    ) -> None:
        """Initialize the store with an exclusively owned database engine.

        Args:
            engine: Async engine used only for Extraction Job storage.
            active_job_cap: Maximum queued and running jobs admitted at once.
            lease_lifetime: Positive duration granted to every claimed job.

        Raises:
            ValueError: If active_job_cap or lease_lifetime is not positive.
        """
        if active_job_cap <= 0:
            raise ValueError("active_job_cap must be positive")
        if lease_lifetime <= timedelta():
            raise ValueError("lease_lifetime must be positive")

        self._engine = engine
        self._active_job_cap = active_job_cap
        self._lease_lifetime = lease_lifetime

    async def admit_source(
        self,
        source_url: str,
        market: SpotifyMarket | None,
        owner_digest: bytes,
        idempotency_key: UUID,
    ) -> AdmittedExtractionJob:
        """Commit or replay one owner-scoped Source Job admission."""
        return await self._admit(
            source_url=source_url,
            transcript=None,
            market=market,
            owner_digest=owner_digest,
            idempotency_key=idempotency_key,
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
            source_url=None,
            transcript=transcript,
            market=market,
            owner_digest=owner_digest,
            idempotency_key=idempotency_key,
        )

    async def _admit(
        self,
        *,
        source_url: str | None,
        transcript: str | None,
        market: SpotifyMarket | None,
        owner_digest: bytes,
        idempotency_key: UUID,
    ) -> AdmittedExtractionJob:
        """Commit or replay one owner-scoped input-specific job admission."""
        if (source_url is None) == (transcript is None):
            raise ValueError("exactly one active job input is required")

        try:
            async with self._engine.begin() as connection:
                await connection.execute(
                    text(
                        "SELECT pg_advisory_xact_lock("
                        "hashtextextended('reelio.extraction_job.admission', 0))"
                    )
                )
                submitted_at = await self._current_time(connection)
                await self._cleanup_expired(connection, submitted_at)
                replay = await connection.execute(
                    select(_EXTRACTION_JOB_TABLE).where(
                        _EXTRACTION_JOB_TABLE.c.owner_digest == owner_digest,
                        _EXTRACTION_JOB_TABLE.c.idempotency_key == idempotency_key,
                    )
                )
                replay_row = replay.mappings().one_or_none()
                if replay_row is not None:
                    return _to_admitted_extraction_job(replay_row)

                active_job_count = (
                    await connection.execute(
                        select(func.count())
                        .select_from(_EXTRACTION_JOB_TABLE)
                        .where(
                            _EXTRACTION_JOB_TABLE.c.status.in_(
                                (
                                    ExtractionJobStatus.QUEUED.value,
                                    ExtractionJobStatus.RUNNING.value,
                                )
                            )
                        )
                    )
                ).scalar_one()
                if active_job_count >= self._active_job_cap:
                    raise ExtractionJobCapacityExceededError(
                        "Extraction Job capacity is temporarily full"
                    )

                inserted = await connection.execute(
                    postgresql.insert(_EXTRACTION_JOB_TABLE)
                    .values(
                        job_id=uuid4(),
                        source_url=source_url,
                        transcript=transcript,
                        market=market,
                        owner_digest=owner_digest,
                        idempotency_key=idempotency_key,
                        status=ExtractionJobStatus.QUEUED.value,
                        submitted_at=submitted_at,
                        updated_at=submitted_at,
                        attempt_count=0,
                        eligible_at=submitted_at,
                    )
                    .on_conflict_do_nothing(
                        index_elements=(
                            _EXTRACTION_JOB_TABLE.c.owner_digest,
                            _EXTRACTION_JOB_TABLE.c.idempotency_key,
                        )
                    )
                    .returning(*_EXTRACTION_JOB_TABLE.c)
                )
                row = inserted.mappings().one_or_none()
                if row is None:
                    replay = await connection.execute(
                        select(_EXTRACTION_JOB_TABLE).where(
                            _EXTRACTION_JOB_TABLE.c.owner_digest == owner_digest,
                            _EXTRACTION_JOB_TABLE.c.idempotency_key == idempotency_key,
                        )
                    )
                    row = replay.mappings().one()
        except SQLAlchemyError as exc:
            raise ExtractionJobStoreUnavailableError(
                "Extraction Job storage is temporarily unavailable"
            ) from exc
        return _to_admitted_extraction_job(row)

    async def get_for_owner(
        self,
        job_id: UUID,
        owner_digest: bytes,
    ) -> ExtractionJob | None:
        """Return one current Extraction Job snapshot for its owner."""
        try:
            async with self._engine.connect() as connection:
                now = await self._current_time(connection)
                result = await connection.execute(
                    select(_EXTRACTION_JOB_TABLE).where(
                        _EXTRACTION_JOB_TABLE.c.job_id == job_id,
                        _EXTRACTION_JOB_TABLE.c.owner_digest == owner_digest,
                        or_(
                            _EXTRACTION_JOB_TABLE.c.expires_at.is_(None),
                            _EXTRACTION_JOB_TABLE.c.expires_at > now,
                        ),
                    )
                )
                row = result.mappings().one_or_none()
        except SQLAlchemyError as exc:
            raise ExtractionJobStoreUnavailableError(
                "Extraction Job storage is temporarily unavailable"
            ) from exc
        return _to_extraction_job(row) if row is not None else None

    async def claim_next(self) -> RunningExtractionJob | None:
        """Atomically claim the oldest queued or expired Extraction Job.

        Returns:
            The committed running snapshot, or None when no job is eligible to run.

        Raises:
            ExtractionJobStoreUnavailableError: If PostgreSQL cannot complete the claim.
        """
        try:
            async with self._engine.begin() as connection:
                now = await self._current_time(connection)
                await self._cleanup_expired(connection, now)
                await connection.execute(
                    update(_EXTRACTION_JOB_TABLE)
                    .where(
                        _EXTRACTION_JOB_TABLE.c.attempt_count == 3,
                        or_(
                            _EXTRACTION_JOB_TABLE.c.status == ExtractionJobStatus.QUEUED.value,
                            and_(
                                _EXTRACTION_JOB_TABLE.c.status == ExtractionJobStatus.RUNNING.value,
                                _EXTRACTION_JOB_TABLE.c.lease_expires_at <= now,
                            ),
                        ),
                    )
                    .values(
                        status=ExtractionJobStatus.FAILED.value,
                        source_url=None,
                        transcript=None,
                        market=None,
                        updated_at=now,
                        finished_at=now,
                        expires_at=now + _TERMINAL_RETENTION,
                        error_code=INTERNAL_ERROR_CODE,
                        error_message=INTERNAL_ERROR_MESSAGE,
                        eligible_at=None,
                        lease_token=None,
                        lease_expires_at=None,
                    )
                )

                selection = await connection.execute(
                    select(_EXTRACTION_JOB_TABLE)
                    .where(
                        or_(
                            and_(
                                _EXTRACTION_JOB_TABLE.c.status == ExtractionJobStatus.QUEUED.value,
                                _EXTRACTION_JOB_TABLE.c.eligible_at <= now,
                            ),
                            and_(
                                _EXTRACTION_JOB_TABLE.c.status == ExtractionJobStatus.RUNNING.value,
                                _EXTRACTION_JOB_TABLE.c.lease_expires_at <= now,
                            ),
                        ),
                        _EXTRACTION_JOB_TABLE.c.attempt_count < 3,
                    )
                    .order_by(
                        _EXTRACTION_JOB_TABLE.c.submitted_at,
                        _EXTRACTION_JOB_TABLE.c.job_id,
                    )
                    .with_for_update(skip_locked=True)
                    .limit(1)
                )
                claimed_row = selection.mappings().one_or_none()
                if claimed_row is None:
                    return None

                result = await connection.execute(
                    update(_EXTRACTION_JOB_TABLE)
                    .where(
                        _EXTRACTION_JOB_TABLE.c.job_id == claimed_row["job_id"],
                        or_(
                            and_(
                                _EXTRACTION_JOB_TABLE.c.status == ExtractionJobStatus.QUEUED.value,
                                _EXTRACTION_JOB_TABLE.c.eligible_at <= now,
                            ),
                            and_(
                                _EXTRACTION_JOB_TABLE.c.status == ExtractionJobStatus.RUNNING.value,
                                _EXTRACTION_JOB_TABLE.c.lease_expires_at <= now,
                            ),
                        ),
                        _EXTRACTION_JOB_TABLE.c.attempt_count < 3,
                    )
                    .values(
                        status=ExtractionJobStatus.RUNNING.value,
                        updated_at=now,
                        attempt_count=_EXTRACTION_JOB_TABLE.c.attempt_count + 1,
                        eligible_at=None,
                        started_at=now,
                        lease_token=uuid4(),
                        lease_expires_at=now + self._lease_lifetime,
                    )
                    .returning(*_EXTRACTION_JOB_TABLE.c)
                )
                row = result.mappings().one_or_none()
        except SQLAlchemyError as exc:
            raise ExtractionJobStoreUnavailableError(
                "Extraction Job storage is temporarily unavailable"
            ) from exc
        if row is None:
            return None
        job = _to_extraction_job(row)
        if not isinstance(job, RunningSourceJob | RunningTranscriptJob):
            raise ExtractionJobStateError("Extraction Job claim did not return a running job")
        return job

    async def renew_attempt(self, job_id: UUID, lease_token: UUID) -> bool:
        """Renew one currently owned running Extraction Job attempt."""
        try:
            async with self._engine.begin() as connection:
                now = await self._current_time(connection)
                renewed = await connection.execute(
                    update(_EXTRACTION_JOB_TABLE)
                    .where(self._owned_attempt_predicate(job_id, lease_token, now))
                    .values(
                        updated_at=now,
                        lease_expires_at=now + self._lease_lifetime,
                    )
                    .returning(_EXTRACTION_JOB_TABLE.c.job_id)
                )
                return renewed.scalar_one_or_none() is not None
        except SQLAlchemyError as exc:
            raise ExtractionJobStoreUnavailableError(
                "Extraction Job storage is temporarily unavailable"
            ) from exc

    async def complete_success(
        self,
        job_id: UUID,
        lease_token: UUID,
        result: ExtractResponse | TranscriptExtractResponse,
    ) -> SucceededExtractionJob:
        """Commit one mapped response for a currently owned Extraction Job attempt."""
        if isinstance(result, ExtractResponse):
            result_version = EXTRACTION_RESPONSE_VERSION
            active_input_predicate = _EXTRACTION_JOB_TABLE.c.source_url.is_not(None)
        else:
            result_version = TRANSCRIPT_EXTRACTION_RESPONSE_VERSION
            active_input_predicate = _EXTRACTION_JOB_TABLE.c.transcript.is_not(None)

        try:
            async with self._engine.begin() as connection:
                finished_at = await self._current_time(connection)
                update_result = await connection.execute(
                    update(_EXTRACTION_JOB_TABLE)
                    .where(
                        self._owned_attempt_predicate(
                            job_id,
                            lease_token,
                            finished_at,
                        ),
                        active_input_predicate,
                    )
                    .values(
                        status=ExtractionJobStatus.SUCCEEDED.value,
                        source_url=None,
                        transcript=None,
                        market=None,
                        updated_at=finished_at,
                        finished_at=finished_at,
                        expires_at=finished_at + _TERMINAL_RETENTION,
                        result_version=result_version,
                        result=result.model_dump(mode="json"),
                        eligible_at=None,
                        lease_token=None,
                        lease_expires_at=None,
                    )
                    .returning(*_EXTRACTION_JOB_TABLE.c)
                )
                row = update_result.mappings().one_or_none()
        except SQLAlchemyError as exc:
            raise ExtractionJobStoreUnavailableError(
                "Extraction Job storage is temporarily unavailable"
            ) from exc
        if row is None:
            raise ExtractionJobStateError(
                "Extraction Job attempt must be owned before it can succeed"
            )
        job = _to_extraction_job(row)
        if not isinstance(job, SucceededExtractionJob):
            raise ExtractionJobStateError(
                "Extraction Job completion did not return a succeeded job"
            )
        return job

    async def complete_failure(
        self,
        job_id: UUID,
        lease_token: UUID,
        error_code: str,
        error_message: str,
    ) -> FailedExtractionJob:
        """Commit one failure only for a currently owned Extraction Job attempt."""
        try:
            async with self._engine.begin() as connection:
                finished_at = await self._current_time(connection)
                update_result = await connection.execute(
                    update(_EXTRACTION_JOB_TABLE)
                    .where(self._owned_attempt_predicate(job_id, lease_token, finished_at))
                    .values(
                        status=ExtractionJobStatus.FAILED.value,
                        source_url=None,
                        transcript=None,
                        market=None,
                        updated_at=finished_at,
                        finished_at=finished_at,
                        expires_at=finished_at + _TERMINAL_RETENTION,
                        error_code=error_code,
                        error_message=error_message,
                        eligible_at=None,
                        lease_token=None,
                        lease_expires_at=None,
                    )
                    .returning(*_EXTRACTION_JOB_TABLE.c)
                )
                row = update_result.mappings().one_or_none()
        except SQLAlchemyError as exc:
            raise ExtractionJobStoreUnavailableError(
                "Extraction Job storage is temporarily unavailable"
            ) from exc
        if row is None:
            raise ExtractionJobStateError("Extraction Job attempt must be owned before it can fail")
        job = _to_extraction_job(row)
        if not isinstance(job, FailedExtractionJob):
            raise ExtractionJobStateError("Extraction Job completion did not return a failed job")
        return job

    async def retry_attempt(
        self,
        job_id: UUID,
        lease_token: UUID,
        retry_delay: timedelta,
    ) -> bool:
        """Reschedule one currently owned Extraction Job attempt after a positive delay.

        Raises:
            ValueError: If retry_delay is not positive.
        """
        if retry_delay <= timedelta():
            raise ValueError("retry_delay must be positive")

        try:
            async with self._engine.begin() as connection:
                now = await self._current_time(connection)
                rescheduled = await connection.execute(
                    update(_EXTRACTION_JOB_TABLE)
                    .where(self._owned_attempt_predicate(job_id, lease_token, now))
                    .values(
                        status=ExtractionJobStatus.QUEUED.value,
                        updated_at=now,
                        started_at=None,
                        eligible_at=now + retry_delay,
                        lease_token=None,
                        lease_expires_at=None,
                    )
                    .returning(_EXTRACTION_JOB_TABLE.c.job_id)
                )
                return rescheduled.scalar_one_or_none() is not None
        except SQLAlchemyError as exc:
            raise ExtractionJobStoreUnavailableError(
                "Extraction Job storage is temporarily unavailable"
            ) from exc

    async def requeue_attempt(self, job_id: UUID, lease_token: UUID) -> bool:
        """Return one currently owned Extraction Job attempt to the immediate queue."""
        try:
            async with self._engine.begin() as connection:
                now = await self._current_time(connection)
                requeued = await connection.execute(
                    update(_EXTRACTION_JOB_TABLE)
                    .where(self._owned_attempt_predicate(job_id, lease_token, now))
                    .values(
                        status=ExtractionJobStatus.QUEUED.value,
                        updated_at=now,
                        started_at=None,
                        eligible_at=now,
                        lease_token=None,
                        lease_expires_at=None,
                    )
                    .returning(_EXTRACTION_JOB_TABLE.c.job_id)
                )
                return requeued.scalar_one_or_none() is not None
        except SQLAlchemyError as exc:
            raise ExtractionJobStoreUnavailableError(
                "Extraction Job storage is temporarily unavailable"
            ) from exc

    async def _cleanup_expired(self, connection: AsyncConnection, now: datetime) -> None:
        """Delete one bounded ordered batch of still-expired terminal jobs."""
        expired_job_ids = (
            select(_EXTRACTION_JOB_TABLE.c.job_id)
            .where(
                _EXTRACTION_JOB_TABLE.c.status.in_(
                    (
                        ExtractionJobStatus.SUCCEEDED.value,
                        ExtractionJobStatus.FAILED.value,
                    )
                ),
                _EXTRACTION_JOB_TABLE.c.expires_at <= now,
            )
            .order_by(
                _EXTRACTION_JOB_TABLE.c.expires_at,
                _EXTRACTION_JOB_TABLE.c.job_id,
            )
            .limit(_EXPIRATION_CLEANUP_BATCH_SIZE)
            .subquery()
        )
        await connection.execute(
            delete(_EXTRACTION_JOB_TABLE).where(
                _EXTRACTION_JOB_TABLE.c.job_id.in_(select(expired_job_ids.c.job_id)),
                _EXTRACTION_JOB_TABLE.c.status.in_(
                    (
                        ExtractionJobStatus.SUCCEEDED.value,
                        ExtractionJobStatus.FAILED.value,
                    )
                ),
                _EXTRACTION_JOB_TABLE.c.expires_at <= now,
            )
        )

    async def _current_time(self, connection: AsyncConnection) -> datetime:
        """Read PostgreSQL's transaction authority time."""
        return cast(datetime, await connection.scalar(select(func.now())))

    def _owned_attempt_predicate(
        self,
        job_id: UUID,
        lease_token: UUID,
        now: datetime,
    ) -> ColumnElement[bool]:
        """Build the durable predicate that fences all owned attempt writes."""
        return and_(
            _EXTRACTION_JOB_TABLE.c.job_id == job_id,
            _EXTRACTION_JOB_TABLE.c.status == ExtractionJobStatus.RUNNING.value,
            _EXTRACTION_JOB_TABLE.c.lease_token == lease_token,
            _EXTRACTION_JOB_TABLE.c.lease_expires_at > now,
        )

    async def aclose(self) -> None:
        """Dispose the database engine owned by this job store."""
        await self._engine.dispose()

    async def _verify_ready(self) -> None:
        """Verify writable PostgreSQL access at the application schema revision.

        Raises:
            ExtractionJobStoreUnavailableError: If PostgreSQL is unavailable or its
                schema revision does not match this application.
        """
        try:
            async with self._engine.begin() as connection:
                await connection.execute(
                    text(
                        "CREATE TEMPORARY TABLE _reelio_extraction_job_write_probe "
                        "(id integer) ON COMMIT DROP"
                    )
                )
                await connection.execute(
                    text("INSERT INTO _reelio_extraction_job_write_probe (id) VALUES (1)")
                )
                revisions = (
                    await connection.scalars(text("SELECT version_num FROM alembic_version"))
                ).all()
                if revisions != [CURRENT_SCHEMA_REVISION]:
                    raise ExtractionJobStoreUnavailableError(
                        "Extraction Job schema revision is unavailable"
                    )
        except SQLAlchemyError as exc:
            raise ExtractionJobStoreUnavailableError(
                "Extraction Job storage is temporarily unavailable"
            ) from exc


async def create_production_extraction_job_store() -> PostgresExtractionJobStore:
    """Create one verified production Extraction Job store.

    Returns:
        A verified PostgreSQL-backed Extraction Job store.

    Raises:
        ExtractionJobStoreUnavailableError: If PostgreSQL cannot provide the required
            writable schema.
    """
    database_settings = DatabaseConfig()  # type: ignore[call-arg]
    job_settings = ExtractionJobConfig()
    engine = create_async_engine(
        database_settings.database_url.get_secret_value(),
        hide_parameters=True,
        pool_pre_ping=True,
    )
    store = PostgresExtractionJobStore(
        engine,
        active_job_cap=job_settings.active_job_cap,
        lease_lifetime=timedelta(seconds=job_settings.lease_lifetime_seconds),
    )
    try:
        await store._verify_ready()
    except BaseException:
        await engine.dispose()
        raise
    return store


def _to_admitted_extraction_job(row: RowMapping) -> AdmittedExtractionJob:
    """Project one stored admission to its opaque public job identity."""
    return AdmittedExtractionJob(job_id=cast(UUID, row["job_id"]))


def _to_extraction_job(row: RowMapping) -> ExtractionJob:
    """Convert one durable database row into an application-owned job snapshot.

    Raises:
        ExtractionJobStateError: If the stored row violates lifecycle invariants.
    """
    status = ExtractionJobStatus(cast(str, row["status"]))
    job_id = cast(UUID, row["job_id"])
    submitted_at = cast(datetime, row["submitted_at"])
    updated_at = cast(datetime, row["updated_at"])
    attempt_count = cast(int, row["attempt_count"])
    source_url = row["source_url"]
    transcript = row["transcript"]
    market_value = row["market"]
    if status is ExtractionJobStatus.QUEUED or status is ExtractionJobStatus.RUNNING:
        has_source = isinstance(source_url, str)
        has_transcript = isinstance(transcript, str)
        if has_source == has_transcript:
            raise ExtractionJobStateError("Extraction Job has unsupported active input")
        if market_value is not None and not isinstance(market_value, str):
            raise ExtractionJobStateError("Extraction Job has an invalid stored market")
        market = SpotifyMarket(market_value) if market_value is not None else None

        if status is ExtractionJobStatus.QUEUED:
            if has_source:
                return QueuedSourceJob(
                    job_id=job_id,
                    source_url=source_url,
                    market=market,
                    submitted_at=submitted_at,
                    updated_at=updated_at,
                    attempt_count=attempt_count,
                    eligible_at=cast(datetime, row["eligible_at"]),
                )
            return QueuedTranscriptJob(
                job_id=job_id,
                transcript=transcript,
                market=market,
                submitted_at=submitted_at,
                updated_at=updated_at,
                attempt_count=attempt_count,
                eligible_at=cast(datetime, row["eligible_at"]),
            )

        if has_source:
            return RunningSourceJob(
                job_id=job_id,
                source_url=source_url,
                market=market,
                submitted_at=submitted_at,
                updated_at=updated_at,
                attempt_count=attempt_count,
                started_at=cast(datetime, row["started_at"]),
                lease_token=cast(UUID, row["lease_token"]),
                lease_expires_at=cast(datetime, row["lease_expires_at"]),
            )
        return RunningTranscriptJob(
            job_id=job_id,
            transcript=transcript,
            market=market,
            submitted_at=submitted_at,
            updated_at=updated_at,
            attempt_count=attempt_count,
            started_at=cast(datetime, row["started_at"]),
            lease_token=cast(UUID, row["lease_token"]),
            lease_expires_at=cast(datetime, row["lease_expires_at"]),
        )

    if source_url is not None or transcript is not None or market_value is not None:
        raise ExtractionJobStateError("Terminal Extraction Job retained active input")
    if status is ExtractionJobStatus.SUCCEEDED:
        result_version = cast(str, row["result_version"])
        return SucceededExtractionJob(
            job_id=job_id,
            submitted_at=submitted_at,
            updated_at=updated_at,
            attempt_count=attempt_count,
            started_at=cast(datetime, row["started_at"]),
            finished_at=cast(datetime, row["finished_at"]),
            expires_at=cast(datetime, row["expires_at"]),
            result_version=result_version,
            result=decode_stored_extraction_response(result_version, row["result"]),
        )
    if status is ExtractionJobStatus.FAILED:
        return FailedExtractionJob(
            job_id=job_id,
            submitted_at=submitted_at,
            updated_at=updated_at,
            attempt_count=attempt_count,
            started_at=cast(datetime | None, row["started_at"]),
            finished_at=cast(datetime, row["finished_at"]),
            expires_at=cast(datetime, row["expires_at"]),
            error_code=cast(str, row["error_code"]),
            error_message=cast(str, row["error_message"]),
        )
    raise ExtractionJobStateError("Extraction Job has an invalid stored status")
