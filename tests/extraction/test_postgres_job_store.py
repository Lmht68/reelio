"""PostgreSQL contracts for durable Extraction Job operational guarantees."""

import asyncio
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import cast
from uuid import UUID

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from reelio.extraction.jobs.postgres import PostgresExtractionJobStore
from reelio.extraction.jobs.state import (
    EXTRACTION_RESPONSE_VERSION,
    TRANSCRIPT_EXTRACTION_RESPONSE_VERSION,
    AdmittedExtractionJob,
    ExtractionJobCapacityExceededError,
    ExtractionJobStateError,
)
from reelio.extraction.market import SpotifyMarket
from reelio.extraction.schemas import ExtractResponse, TranscriptExtractResponse

_OWNER_A = bytes(range(32))
_OWNER_B = bytes(reversed(range(32)))
_SOURCE_URL = "https://example.invalid/source"
_TRANSCRIPT = "Synthetic submitted transcript."

_INSERT_EXTRACTION_JOB = text(
    "INSERT INTO extraction_job "
    "(job_id, source_url, transcript, market, status, submitted_at, updated_at, "
    "attempt_count, eligible_at, started_at, finished_at, expires_at, result_version, "
    "result, error_code, error_message, owner_digest, idempotency_key, lease_token, "
    "lease_expires_at) "
    "VALUES (:job_id, :source_url, :transcript, :market, :status, :submitted_at, "
    ":updated_at, :attempt_count, :eligible_at, :started_at, :finished_at, "
    ":expires_at, :result_version, CAST(:result AS jsonb), :error_code, "
    ":error_message, :owner_digest, :idempotency_key, :lease_token, "
    ":lease_expires_at)"
)


def _uuid(number: int) -> UUID:
    """Return one deterministic UUID4 for database assertions."""
    return UUID(f"00000000-0000-4000-8000-{number:012d}")


def _store(
    database_url: str,
    *,
    active_job_cap: int = 10,
) -> PostgresExtractionJobStore:
    """Build one store with an independently owned asynchronous engine."""
    return PostgresExtractionJobStore(
        create_async_engine(database_url),
        active_job_cap=active_job_cap,
    )


def _queued_values(job_number: int, submitted_at: datetime) -> dict[str, object]:
    """Build one valid eligible queued Source Job for direct PostgreSQL setup."""
    return {
        "job_id": _uuid(job_number),
        "source_url": _SOURCE_URL,
        "transcript": None,
        "market": "JP",
        "status": "queued",
        "submitted_at": submitted_at,
        "updated_at": submitted_at,
        "attempt_count": 0,
        "eligible_at": submitted_at,
        "started_at": None,
        "finished_at": None,
        "expires_at": None,
        "result_version": None,
        "result": None,
        "error_code": None,
        "error_message": None,
        "owner_digest": _OWNER_A,
        "idempotency_key": _uuid(job_number + 10_000),
        "lease_token": None,
        "lease_expires_at": None,
    }


def _succeeded_values(
    job_number: int,
    *,
    finished_at: datetime,
    expires_at: datetime,
) -> dict[str, object]:
    """Build one valid terminal row for direct PostgreSQL setup."""
    started_at = finished_at - timedelta(seconds=1)
    return {
        "job_id": _uuid(job_number),
        "source_url": None,
        "transcript": None,
        "market": None,
        "status": "succeeded",
        "submitted_at": started_at - timedelta(seconds=1),
        "updated_at": finished_at,
        "attempt_count": 1,
        "eligible_at": None,
        "started_at": started_at,
        "finished_at": finished_at,
        "expires_at": expires_at,
        "result_version": EXTRACTION_RESPONSE_VERSION,
        "result": "{}",
        "error_code": None,
        "error_message": None,
        "owner_digest": _OWNER_A,
        "idempotency_key": _uuid(job_number + 10_000),
        "lease_token": None,
        "lease_expires_at": None,
    }


async def _insert_jobs(engine: AsyncEngine, values: Sequence[dict[str, object]]) -> None:
    """Commit direct setup rows through one isolated PostgreSQL transaction."""
    async with engine.begin() as connection:
        await connection.execute(_INSERT_EXTRACTION_JOB, values)


async def _database_time(engine: AsyncEngine) -> datetime:
    """Read PostgreSQL's authority time for constraint-valid setup state."""
    async with engine.connect() as connection:
        database_time = await connection.scalar(text("SELECT now()"))
    assert isinstance(database_time, datetime)
    return database_time


async def _job_row(engine: AsyncEngine, job_id: UUID) -> dict[str, object]:
    """Read one committed job from a connection independent of its store."""
    async with engine.connect() as connection:
        row = (
            (
                await connection.execute(
                    text(
                        "SELECT job_id, source_url, transcript, market, status, submitted_at, "
                        "updated_at, attempt_count, eligible_at, started_at, finished_at, expires_at, "
                        "result_version, result, error_code, error_message, owner_digest, "
                        "idempotency_key, lease_token, lease_expires_at "
                        "FROM extraction_job WHERE job_id = :job_id"
                    ),
                    {"job_id": job_id},
                )
            )
            .mappings()
            .one()
        )
    return {column: cast(object, row[column]) for column in row.keys()}


async def _active_job_count(engine: AsyncEngine) -> int:
    """Count currently capacity-consuming queued and running jobs."""
    async with engine.connect() as connection:
        count = await connection.scalar(
            text("SELECT count(*) FROM extraction_job WHERE status IN ('queued', 'running')")
        )
    assert isinstance(count, int)
    return count


async def _owner_key_row_count(
    engine: AsyncEngine,
    owner_digest: bytes,
    idempotency_key: UUID,
) -> int:
    """Count one owner-scoped admission identity without exposing stored input."""
    async with engine.connect() as connection:
        count = await connection.scalar(
            text(
                "SELECT count(*) FROM extraction_job "
                "WHERE owner_digest = :owner_digest AND idempotency_key = :idempotency_key"
            ),
            {"owner_digest": owner_digest, "idempotency_key": idempotency_key},
        )
    assert isinstance(count, int)
    return count


async def _expired_terminal_ids(engine: AsyncEngine) -> list[UUID]:
    """Return remaining expired terminal identities in cleanup order."""
    async with engine.connect() as connection:
        job_ids = (
            await connection.scalars(
                text(
                    "SELECT job_id FROM extraction_job "
                    "WHERE status IN ('succeeded', 'failed') AND expires_at <= now() "
                    "ORDER BY expires_at, job_id"
                )
            )
        ).all()
    return [cast(UUID, job_id) for job_id in job_ids]


async def _job_exists(engine: AsyncEngine, job_id: UUID) -> bool:
    """Return whether a direct setup row remains in PostgreSQL."""
    async with engine.connect() as connection:
        exists = await connection.scalar(
            text("SELECT EXISTS (SELECT 1 FROM extraction_job WHERE job_id = :job_id)"),
            {"job_id": job_id},
        )
    assert isinstance(exists, bool)
    return exists


def _source_result() -> ExtractResponse:
    """Build one synthetic Source Extraction result for terminal storage tests."""
    return ExtractResponse.model_validate(
        {
            "market": "JP",
            "source": {
                "platform": "youtube",
                "video_id": "synthetic-video",
                "url": _SOURCE_URL,
                "title": "Synthetic source",
                "description": "Synthetic description.",
                "channel": "Synthetic channel",
                "duration_seconds": 1,
            },
            "transcript": {
                "text": "Synthetic result transcript.",
                "language": "en",
                "method": "youtube_captions",
            },
            "statistics": {
                "movies": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
                "tv_series": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
                "tracks": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
                "music_releases": {
                    "n_mentions": 0,
                    "n_resolved": 0,
                    "n_unresolved": 0,
                },
                "books": {"n_mentions": 0, "n_resolved": 0, "n_unresolved": 0},
            },
            "results": {
                "movies": [],
                "tv_series": [],
                "tracks": [],
                "music_releases": [],
                "books": [],
            },
        }
    )


def _transcript_result() -> TranscriptExtractResponse:
    """Build one synthetic Transcript Submission result for terminal storage tests."""
    response_data = _source_result().model_dump(mode="json")
    del response_data["source"]
    response_data["transcript"]["method"] = "text_submission"
    return TranscriptExtractResponse.model_validate(response_data)


async def test_concurrent_admission_commits_exactly_the_active_cap_and_replays_full_jobs(
    migrated_coordination_database: str,
) -> None:
    """Serialize independent admission engines at capacity without consuming replay keys."""
    active_job_cap = 3
    stores = [
        _store(migrated_coordination_database, active_job_cap=active_job_cap)
        for _ in range(active_job_cap + 4)
    ]
    inspection_engine = create_async_engine(migrated_coordination_database)
    admissions = [
        (store, bytes([number]) * 32, _uuid(number)) for number, store in enumerate(stores, start=1)
    ]
    try:
        outcomes = await asyncio.gather(
            *(
                store.admit_source(_SOURCE_URL, SpotifyMarket("JP"), owner_digest, idempotency_key)
                for store, owner_digest, idempotency_key in admissions
            ),
            return_exceptions=True,
        )

        admitted = [outcome for outcome in outcomes if isinstance(outcome, AdmittedExtractionJob)]
        rejected = [outcome for outcome in outcomes if isinstance(outcome, BaseException)]
        assert len(admitted) == active_job_cap
        assert len(rejected) == len(admissions) - active_job_cap
        assert all(isinstance(error, ExtractionJobCapacityExceededError) for error in rejected)
        assert await _active_job_count(inspection_engine) == active_job_cap

        admitted_index = next(
            index
            for index, outcome in enumerate(outcomes)
            if isinstance(outcome, AdmittedExtractionJob)
        )
        replay_store, replay_owner, replay_key = admissions[admitted_index]
        replay = await replay_store.admit_source(
            _SOURCE_URL,
            SpotifyMarket("JP"),
            replay_owner,
            replay_key,
        )
        original_admission = outcomes[admitted_index]
        assert isinstance(original_admission, AdmittedExtractionJob)
        assert replay.job_id == original_admission.job_id
        assert await _active_job_count(inspection_engine) == active_job_cap
    finally:
        for store in stores:
            await store.aclose()
        await inspection_engine.dispose()


async def test_concurrent_same_owner_replay_is_unique_and_cross_owner_reads_are_hidden(
    migrated_coordination_database: str,
) -> None:
    """Scope PostgreSQL replay identities and read visibility to the anonymous owner."""
    stores = [_store(migrated_coordination_database) for _ in range(8)]
    inspection_engine = create_async_engine(migrated_coordination_database)
    idempotency_key = _uuid(100)
    try:
        concurrent_admissions = await asyncio.gather(
            *(
                store.admit_source(_SOURCE_URL, SpotifyMarket("JP"), _OWNER_A, idempotency_key)
                for store in stores
            )
        )
        job_ids = {admission.job_id for admission in concurrent_admissions}
        assert len(job_ids) == 1
        source_job_id = next(iter(job_ids))
        assert await _owner_key_row_count(inspection_engine, _OWNER_A, idempotency_key) == 1

        other_owner_job = await stores[0].admit_source(
            _SOURCE_URL,
            SpotifyMarket("JP"),
            _OWNER_B,
            idempotency_key,
        )
        assert other_owner_job.job_id != source_job_id
        assert await stores[1].get_for_owner(source_job_id, _OWNER_B) is None
        assert await stores[1].get_for_owner(other_owner_job.job_id, _OWNER_A) is None
    finally:
        for store in stores:
            await store.aclose()
        await inspection_engine.dispose()


async def test_concurrent_claimers_are_unique_and_follow_submission_order(
    migrated_coordination_database: str,
) -> None:
    """Atomically claim one eligible row per independent worker engine."""
    inspection_engine = create_async_engine(migrated_coordination_database)
    stores = [_store(migrated_coordination_database) for _ in range(4)]
    try:
        now = await _database_time(inspection_engine)
        await _insert_jobs(
            inspection_engine,
            [
                _queued_values(201, now - timedelta(seconds=4)),
                _queued_values(202, now - timedelta(seconds=3)),
                _queued_values(203, now - timedelta(seconds=3)),
                _queued_values(204, now - timedelta(seconds=2)),
            ],
        )

        first = await stores[0].claim_next()
        second = await stores[1].claim_next()
        concurrent = await asyncio.gather(
            stores[2].claim_next(),
            stores[3].claim_next(),
        )
        assert first is not None
        assert second is not None
        assert all(claim is not None for claim in concurrent)
        assert first.job_id == _uuid(201)
        assert second.job_id == _uuid(202)

        claimed = [first, second, *(claim for claim in concurrent if claim is not None)]
        assert {claim.job_id for claim in claimed} == {
            _uuid(201),
            _uuid(202),
            _uuid(203),
            _uuid(204),
        }
        assert len({claim.lease_token for claim in claimed}) == len(claimed)
        for claim in claimed:
            row = await _job_row(inspection_engine, claim.job_id)
            assert row["status"] == "running"
            assert row["attempt_count"] == 1
            assert row["lease_token"] == claim.lease_token
    finally:
        for store in stores:
            await store.aclose()
        await inspection_engine.dispose()


async def test_claim_next_skips_a_held_oldest_row_then_claims_it_after_release(
    migrated_coordination_database: str,
) -> None:
    """Use PostgreSQL skip-locked selection instead of blocking behind an older row."""
    inspection_engine = create_async_engine(migrated_coordination_database)
    lock_engine = create_async_engine(migrated_coordination_database)
    store = _store(migrated_coordination_database)
    try:
        now = await _database_time(inspection_engine)
        await _insert_jobs(
            inspection_engine,
            [
                _queued_values(301, now - timedelta(seconds=2)),
                _queued_values(302, now - timedelta(seconds=1)),
            ],
        )

        async with lock_engine.connect() as lock_connection:
            async with lock_connection.begin():
                await lock_connection.execute(
                    text("SELECT job_id FROM extraction_job WHERE job_id = :job_id FOR UPDATE"),
                    {"job_id": _uuid(301)},
                )
                skipped_claim = await store.claim_next()

        released_claim = await store.claim_next()
        assert skipped_claim is not None
        assert released_claim is not None
        assert skipped_claim.job_id == _uuid(302)
        assert released_claim.job_id == _uuid(301)
    finally:
        await store.aclose()
        await lock_engine.dispose()
        await inspection_engine.dispose()


async def test_reclaimed_attempt_fences_stale_writes_and_survives_cleanup(
    migrated_coordination_database: str,
) -> None:
    """Persist restart recovery while rejecting every operation from a replaced lease."""
    initial_store = _store(migrated_coordination_database)
    replacement_store = _store(migrated_coordination_database)
    inspection_engine = create_async_engine(migrated_coordination_database)
    try:
        admitted = await initial_store.admit_source(
            _SOURCE_URL,
            SpotifyMarket("JP"),
            _OWNER_A,
            _uuid(401),
        )
        initial_attempt = await initial_store.claim_next()
        assert initial_attempt is not None
        assert initial_attempt.job_id == admitted.job_id
        await initial_store.aclose()

        async with inspection_engine.begin() as connection:
            await connection.execute(
                text(
                    "UPDATE extraction_job SET started_at = submitted_at, "
                    "updated_at = submitted_at, "
                    "lease_expires_at = submitted_at + INTERVAL '1 microsecond' "
                    "WHERE job_id = :job_id"
                ),
                {"job_id": admitted.job_id},
            )

        reclaimed_attempt = await replacement_store.claim_next()
        assert reclaimed_attempt is not None
        assert reclaimed_attempt.job_id == admitted.job_id
        assert reclaimed_attempt.attempt_count == 2
        assert reclaimed_attempt.lease_token != initial_attempt.lease_token

        assert not await replacement_store.renew_attempt(
            admitted.job_id,
            initial_attempt.lease_token,
        )
        assert not await replacement_store.retry_attempt(
            admitted.job_id,
            initial_attempt.lease_token,
            timedelta(seconds=1),
        )
        assert not await replacement_store.requeue_attempt(
            admitted.job_id,
            initial_attempt.lease_token,
        )
        with pytest.raises(ExtractionJobStateError):
            await replacement_store.complete_success(
                admitted.job_id,
                initial_attempt.lease_token,
                _source_result(),
            )
        with pytest.raises(ExtractionJobStateError):
            await replacement_store.complete_failure(
                admitted.job_id,
                initial_attempt.lease_token,
                "internal_error",
                "A safe error occurred.",
            )

        now = await _database_time(inspection_engine)
        await _insert_jobs(
            inspection_engine,
            [
                _succeeded_values(
                    402,
                    finished_at=now - timedelta(days=8),
                    expires_at=now - timedelta(days=1),
                )
            ],
        )
        await replacement_store.admit_transcript(
            _TRANSCRIPT,
            None,
            _OWNER_B,
            _uuid(403),
        )
        stored_reclaimed_attempt = await _job_row(inspection_engine, admitted.job_id)
        assert stored_reclaimed_attempt["status"] == "running"
        assert stored_reclaimed_attempt["attempt_count"] == 2
        assert stored_reclaimed_attempt["lease_token"] == reclaimed_attempt.lease_token
    finally:
        await initial_store.aclose()
        await replacement_store.aclose()
        await inspection_engine.dispose()


@pytest.mark.parametrize(
    ("input_variant", "terminal_status"),
    [
        ("source", "succeeded"),
        ("source", "failed"),
        ("transcript", "succeeded"),
        ("transcript", "failed"),
    ],
)
async def test_terminal_completion_clears_active_input_with_retained_terminal_state(
    migrated_coordination_database: str,
    input_variant: str,
    terminal_status: str,
) -> None:
    """Commit terminal retention and input redaction atomically for both input variants."""
    store = _store(migrated_coordination_database)
    inspection_engine = create_async_engine(migrated_coordination_database)
    try:
        if input_variant == "source":
            admitted = await store.admit_source(
                _SOURCE_URL,
                SpotifyMarket("JP"),
                _OWNER_A,
                _uuid(500),
            )
        else:
            admitted = await store.admit_transcript(
                _TRANSCRIPT,
                SpotifyMarket("JP"),
                _OWNER_A,
                _uuid(500),
            )
        queued = await _job_row(inspection_engine, admitted.job_id)
        assert queued["status"] == "queued"

        claimed = await store.claim_next()
        assert claimed is not None
        assert claimed.job_id == admitted.job_id
        running = await _job_row(inspection_engine, admitted.job_id)
        assert running["status"] == "running"

        if terminal_status == "succeeded":
            result = _source_result() if input_variant == "source" else _transcript_result()
            await store.complete_success(admitted.job_id, claimed.lease_token, result)
        else:
            await store.complete_failure(
                admitted.job_id,
                claimed.lease_token,
                "internal_error",
                "A safe error occurred.",
            )

        terminal = await _job_row(inspection_engine, admitted.job_id)
        assert terminal["status"] == terminal_status
        assert terminal["source_url"] is None
        assert terminal["transcript"] is None
        assert terminal["market"] is None
        finished_at = terminal["finished_at"]
        assert isinstance(finished_at, datetime)
        assert terminal["expires_at"] == finished_at + timedelta(days=7)
        if terminal_status == "succeeded":
            expected_version = (
                EXTRACTION_RESPONSE_VERSION
                if input_variant == "source"
                else TRANSCRIPT_EXTRACTION_RESPONSE_VERSION
            )
            assert terminal["result_version"] == expected_version
            assert isinstance(terminal["result"], dict)
            assert terminal["error_code"] is None
            assert terminal["error_message"] is None
        else:
            assert terminal["result_version"] is None
            assert terminal["result"] is None
            assert terminal["error_code"] == "internal_error"
            assert terminal["error_message"] == "A safe error occurred."
    finally:
        await store.aclose()
        await inspection_engine.dispose()


async def test_cleanup_removes_only_one_ordered_batch_of_expired_terminal_jobs(
    migrated_coordination_database: str,
) -> None:
    """Bound expiration cleanup to the oldest hundred terminal rows per operation."""
    store = _store(migrated_coordination_database)
    inspection_engine = create_async_engine(migrated_coordination_database)
    try:
        now = await _database_time(inspection_engine)
        expired_job_numbers = list(range(600, 701))
        expired_rows = [
            _succeeded_values(
                number,
                finished_at=now - timedelta(days=7, seconds=102 - index),
                expires_at=now - timedelta(seconds=102 - index),
            )
            for index, number in enumerate(expired_job_numbers)
        ]
        unexpired_job_number = 701
        queued_job_number = 702
        await _insert_jobs(
            inspection_engine,
            [
                *expired_rows,
                _succeeded_values(
                    unexpired_job_number,
                    finished_at=now - timedelta(days=1),
                    expires_at=now + timedelta(days=6),
                ),
                _queued_values(queued_job_number, now),
            ],
        )

        await store.admit_source(
            _SOURCE_URL,
            SpotifyMarket("JP"),
            _OWNER_B,
            _uuid(703),
        )
        assert await _expired_terminal_ids(inspection_engine) == [_uuid(expired_job_numbers[-1])]
        assert await _job_exists(inspection_engine, _uuid(unexpired_job_number))
        assert await _job_exists(inspection_engine, _uuid(queued_job_number))

        await store.admit_transcript(
            _TRANSCRIPT,
            None,
            _OWNER_B,
            _uuid(704),
        )
        assert await _expired_terminal_ids(inspection_engine) == []
        assert await _job_exists(inspection_engine, _uuid(unexpired_job_number))
        assert await _job_exists(inspection_engine, _uuid(queued_job_number))
    finally:
        await store.aclose()
        await inspection_engine.dispose()
