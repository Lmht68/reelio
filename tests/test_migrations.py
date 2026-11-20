"""PostgreSQL migration contracts for durable Textify coordination."""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid1, uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from reelio.database import CURRENT_SCHEMA_REVISION

_REVISION = CURRENT_SCHEMA_REVISION
_COORDINATION_TABLE_NAME = "textify_coordination"
_EXTRACTION_JOB_TABLE_NAME = "extraction_job"
_EXPIRATION_INDEX = "textify_coordination_expires_at_id_idx"
_QUEUED_INDEX = "extraction_job_queued_eligible_at_submitted_at_job_id_idx"
_OWNER_DIGEST_LENGTH_CONSTRAINT = "extraction_job_owner_digest_length_check"
_OWNER_IDEMPOTENCY_UNIQUE = "extraction_job_owner_idempotency_key_key"
_CAPABILITY_PATH_PREFIX = "/api/v1/transcription-jobs/"
_LEASE_TOKEN_CONSTRAINT = "extraction_job_lease_token_uuid4_check"
_RUNNING_LEASE_INDEX = "extraction_job_running_lease_expires_at_idx"
_EXTRACTION_EXPIRATION_INDEX = "extraction_job_expires_at_job_id_idx"
_INPUT_STATE_CONSTRAINT = "extraction_job_input_state_check"
_JOB_SUBMITTED_AT = datetime(2026, 10, 15, tzinfo=UTC)
_JOB_STARTED_AT = _JOB_SUBMITTED_AT + timedelta(seconds=1)
_JOB_FINISHED_AT = _JOB_STARTED_AT + timedelta(seconds=1)
_JOB_LEASE_EXPIRES_AT = _JOB_STARTED_AT + timedelta(seconds=60)


def _alembic_config() -> Config:
    """Create Alembic configuration rooted at this repository."""
    return Config(str(Path(__file__).parents[1] / "alembic.ini"))


def _upgrade_head() -> None:
    """Apply the coordination migration chain through its current head."""
    command.upgrade(_alembic_config(), "head")


def _downgrade_base() -> None:
    """Revert every coordination migration."""
    command.downgrade(_alembic_config(), "base")


def _coordination_values(
    *,
    url_identity: bytes | None = None,
    idempotency_key: UUID | None = None,
    capability_link: str | None = None,
    created_at: datetime | None = None,
    updated_at: datetime | None = None,
    expires_at: datetime | None = None,
) -> dict[str, object]:
    """Build valid pending-state values with optional lifecycle overrides."""
    creation_time = created_at or datetime.now(UTC)
    update_time = updated_at or creation_time
    expiration_time = expires_at or creation_time + timedelta(days=1)
    return {
        "url_identity": url_identity or uuid4().bytes + uuid4().bytes,
        "idempotency_key": idempotency_key or uuid4(),
        "capability_link": capability_link,
        "created_at": creation_time,
        "updated_at": update_time,
        "expires_at": expiration_time,
    }


async def _insert(engine: AsyncEngine, values: dict[str, object]) -> None:
    """Insert one coordination row in its own committed transaction."""
    async with engine.begin() as connection:
        await connection.execute(
            text(
                "INSERT INTO textify_coordination "
                "(url_identity, idempotency_key, capability_link, created_at, "
                "updated_at, expires_at) "
                "VALUES (:url_identity, :idempotency_key, :capability_link, "
                ":created_at, :updated_at, :expires_at)"
            ),
            values,
        )


async def _assert_rejected(engine: AsyncEngine, values: dict[str, object]) -> None:
    """Assert PostgreSQL rejects one invalid coordination record."""
    with pytest.raises(IntegrityError):
        await _insert(engine, values)


def _extraction_job_values(
    status: str,
    **overrides: object,
) -> dict[str, object]:
    """Build one accepted head-schema Extraction Job state."""
    values: dict[str, object] = {
        "job_id": uuid4(),
        "source_url": "https://example.invalid/source",
        "transcript": None,
        "market": "JP",
        "status": status,
        "submitted_at": _JOB_SUBMITTED_AT,
        "updated_at": _JOB_SUBMITTED_AT,
        "attempt_count": 0,
        "eligible_at": _JOB_SUBMITTED_AT,
        "started_at": None,
        "finished_at": None,
        "expires_at": None,
        "result_version": None,
        "result": None,
        "error_code": None,
        "error_message": None,
        "owner_digest": bytes(range(32)),
        "idempotency_key": uuid4(),
        "lease_token": None,
        "lease_expires_at": None,
    }
    if status == "running":
        values.update(
            attempt_count=1,
            eligible_at=None,
            started_at=_JOB_STARTED_AT,
            updated_at=_JOB_STARTED_AT,
            lease_token=uuid4(),
            lease_expires_at=_JOB_LEASE_EXPIRES_AT,
        )
    elif status == "succeeded":
        values.update(
            source_url=None,
            market=None,
            attempt_count=1,
            eligible_at=None,
            started_at=_JOB_STARTED_AT,
            finished_at=_JOB_FINISHED_AT,
            expires_at=_JOB_FINISHED_AT + timedelta(days=7),
            updated_at=_JOB_FINISHED_AT,
            result_version="extraction-response-v1",
            result='{"result":"ok"}',
        )
    elif status == "failed":
        values.update(
            source_url=None,
            market=None,
            attempt_count=1,
            eligible_at=None,
            started_at=_JOB_STARTED_AT,
            finished_at=_JOB_FINISHED_AT,
            expires_at=_JOB_FINISHED_AT + timedelta(days=7),
            updated_at=_JOB_FINISHED_AT,
            error_code="internal_error",
            error_message="A safe error occurred.",
        )
    values.update(overrides)
    return values


async def _insert_extraction_job(engine: AsyncEngine, values: dict[str, object]) -> None:
    """Insert one Extraction Job row in its own committed transaction."""
    async with engine.begin() as connection:
        await connection.execute(
            text(
                "INSERT INTO extraction_job "
                "(job_id, source_url, transcript, market, status, submitted_at, updated_at, "
                "attempt_count, eligible_at, started_at, finished_at, expires_at, "
                "result_version, result, error_code, error_message, owner_digest, "
                "idempotency_key, lease_token, lease_expires_at) "
                "VALUES (:job_id, :source_url, :transcript, :market, :status, "
                ":submitted_at, :updated_at, :attempt_count, :eligible_at, :started_at, "
                ":finished_at, :expires_at, :result_version, CAST(:result AS jsonb), "
                ":error_code, :error_message, :owner_digest, :idempotency_key, "
                ":lease_token, :lease_expires_at)"
            ),
            values,
        )


async def _assert_extraction_job_rejected(
    engine: AsyncEngine,
    values: dict[str, object],
) -> None:
    """Assert PostgreSQL rejects one invalid Extraction Job transaction."""
    with pytest.raises(IntegrityError):
        await _insert_extraction_job(engine, values)


def _capability_link() -> str:
    """Return one valid bearer Capability Link for migration coverage."""
    return f"{_CAPABILITY_PATH_PREFIX}{uuid4()}"


async def test_coordination_migration_upgrades_downgrades_and_reupgrades(
    coordination_database: str,
) -> None:
    """Create exactly the durable schema, remove it, then restore its revision."""
    await asyncio.to_thread(_upgrade_head)
    engine = create_async_engine(coordination_database)
    try:
        async with engine.connect() as connection:
            revision = await connection.scalar(text("SELECT version_num FROM alembic_version"))
            columns = await connection.execute(
                text(
                    "SELECT column_name, data_type, is_nullable, identity_generation "
                    "FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND table_name = :table_name "
                    "ORDER BY ordinal_position"
                ),
                {"table_name": _COORDINATION_TABLE_NAME},
            )
            constraint_names = await connection.scalars(
                text(
                    "SELECT conname "
                    "FROM pg_constraint "
                    "WHERE conrelid = 'public.textify_coordination'::regclass "
                    "AND contype IN ('p', 'u', 'c')"
                )
            )
            expiration_index = await connection.scalar(
                text(f"SELECT to_regclass('public.{_EXPIRATION_INDEX}')")
            )
            extraction_job_columns = await connection.execute(
                text(
                    "SELECT column_name, data_type, is_nullable, identity_generation "
                    "FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND table_name = :table_name "
                    "ORDER BY ordinal_position"
                ),
                {"table_name": _EXTRACTION_JOB_TABLE_NAME},
            )
            extraction_job_constraint_names = await connection.scalars(
                text(
                    "SELECT conname "
                    "FROM pg_constraint "
                    "WHERE conrelid = 'public.extraction_job'::regclass "
                    "AND contype IN ('p', 'u', 'c')"
                )
            )
            queued_index = await connection.scalar(
                text(f"SELECT to_regclass('public.{_QUEUED_INDEX}')")
            )
            running_lease_index = await connection.scalar(
                text(f"SELECT to_regclass('public.{_RUNNING_LEASE_INDEX}')")
            )
            running_lease_index_definition = await connection.scalar(
                text(
                    "SELECT indexdef FROM pg_indexes "
                    "WHERE schemaname = 'public' AND indexname = :index_name"
                ),
                {"index_name": _RUNNING_LEASE_INDEX},
            )
        assert revision == _REVISION
        assert expiration_index == _EXPIRATION_INDEX
        assert queued_index == _QUEUED_INDEX
        assert running_lease_index == _RUNNING_LEASE_INDEX
        assert running_lease_index_definition is not None
        assert "WHERE (status = 'running'::text)" in running_lease_index_definition
        assert columns.all() == [
            ("id", "bigint", "NO", "ALWAYS"),
            ("url_identity", "bytea", "NO", None),
            ("idempotency_key", "uuid", "NO", None),
            ("capability_link", "text", "YES", None),
            ("created_at", "timestamp with time zone", "NO", None),
            ("updated_at", "timestamp with time zone", "NO", None),
            ("expires_at", "timestamp with time zone", "NO", None),
        ]
        assert extraction_job_columns.all() == [
            ("job_id", "uuid", "NO", None),
            ("source_url", "text", "YES", None),
            ("market", "character varying", "YES", None),
            ("status", "text", "NO", None),
            ("submitted_at", "timestamp with time zone", "NO", None),
            ("updated_at", "timestamp with time zone", "NO", None),
            ("attempt_count", "integer", "NO", None),
            ("eligible_at", "timestamp with time zone", "YES", None),
            ("started_at", "timestamp with time zone", "YES", None),
            ("finished_at", "timestamp with time zone", "YES", None),
            ("result_version", "text", "YES", None),
            ("result", "jsonb", "YES", None),
            ("error_code", "text", "YES", None),
            ("error_message", "text", "YES", None),
            ("owner_digest", "bytea", "NO", None),
            ("idempotency_key", "uuid", "NO", None),
            ("lease_token", "uuid", "YES", None),
            ("lease_expires_at", "timestamp with time zone", "YES", None),
            ("transcript", "text", "YES", None),
            ("expires_at", "timestamp with time zone", "YES", None),
        ]
        assert set(extraction_job_constraint_names.all()) == {
            "extraction_job_pkey",
            "extraction_job_job_id_uuid4_check",
            "extraction_job_source_url_length_check",
            "extraction_job_market_check",
            "extraction_job_status_check",
            "extraction_job_timestamp_order_check",
            "extraction_job_result_object_check",
            "extraction_job_terminal_text_check",
            "extraction_job_lifecycle_state_check",
            _INPUT_STATE_CONSTRAINT,
            _OWNER_DIGEST_LENGTH_CONSTRAINT,
            _OWNER_IDEMPOTENCY_UNIQUE,
            _LEASE_TOKEN_CONSTRAINT,
        }
        assert set(constraint_names.all()) == {
            "textify_coordination_pkey",
            "textify_coordination_url_identity_key",
            "textify_coordination_idempotency_key_key",
            "textify_coordination_url_identity_length_check",
            "textify_coordination_idempotency_key_uuid4_check",
            "textify_coordination_capability_state_check",
            "textify_coordination_timestamp_order_check",
        }

        await asyncio.to_thread(_downgrade_base)

        async with engine.connect() as connection:
            table = await connection.scalar(
                text("SELECT to_regclass('public.textify_coordination')")
            )
            revision = await connection.scalar(text("SELECT version_num FROM alembic_version"))
            expiration_index = await connection.scalar(
                text(f"SELECT to_regclass('public.{_EXPIRATION_INDEX}')")
            )
            extraction_job_table = await connection.scalar(
                text("SELECT to_regclass('public.extraction_job')")
            )
            queued_index = await connection.scalar(
                text(f"SELECT to_regclass('public.{_QUEUED_INDEX}')")
            )
            running_lease_index = await connection.scalar(
                text(f"SELECT to_regclass('public.{_RUNNING_LEASE_INDEX}')")
            )

        assert table is None
        assert revision is None
        assert expiration_index is None
        assert extraction_job_table is None
        assert queued_index is None
        assert running_lease_index is None

        await asyncio.to_thread(_upgrade_head)

        async with engine.connect() as connection:
            revision = await connection.scalar(text("SELECT version_num FROM alembic_version"))
            table = await connection.scalar(
                text("SELECT to_regclass('public.textify_coordination')")
            )
            expiration_index = await connection.scalar(
                text(f"SELECT to_regclass('public.{_EXPIRATION_INDEX}')")
            )
            extraction_job_table = await connection.scalar(
                text("SELECT to_regclass('public.extraction_job')")
            )
            queued_index = await connection.scalar(
                text(f"SELECT to_regclass('public.{_QUEUED_INDEX}')")
            )
            running_lease_index = await connection.scalar(
                text(f"SELECT to_regclass('public.{_RUNNING_LEASE_INDEX}')")
            )

        assert revision == _REVISION
        assert table == _COORDINATION_TABLE_NAME
        assert expiration_index == _EXPIRATION_INDEX
        assert extraction_job_table == _EXTRACTION_JOB_TABLE_NAME
        assert queued_index == _QUEUED_INDEX
        assert running_lease_index == _RUNNING_LEASE_INDEX
    finally:
        await engine.dispose()


async def test_coordination_migration_enforces_persisted_invariants(
    coordination_database: str,
) -> None:
    """Reject duplicate, malformed, and unordered coordination state in PostgreSQL."""
    await asyncio.to_thread(_upgrade_head)
    engine = create_async_engine(coordination_database)
    created_at = datetime(2026, 10, 14, tzinfo=UTC)
    try:
        pending = _coordination_values(created_at=created_at)
        await _insert(engine, pending)

        assert isinstance(pending["url_identity"], bytes)
        assert len(pending["url_identity"]) == 32
        assert isinstance(pending["idempotency_key"], UUID)
        assert pending["idempotency_key"].version == 4

        await _assert_rejected(
            engine,
            _coordination_values(
                url_identity=pending["url_identity"],
                created_at=created_at + timedelta(seconds=1),
            ),
        )
        await _assert_rejected(
            engine,
            _coordination_values(
                idempotency_key=pending["idempotency_key"],
                created_at=created_at + timedelta(seconds=2),
            ),
        )
        await _assert_rejected(
            engine,
            _coordination_values(
                url_identity=b"not-32-bytes",
                created_at=created_at + timedelta(seconds=3),
            ),
        )
        await _assert_rejected(
            engine,
            _coordination_values(
                idempotency_key=uuid1(),
                created_at=created_at + timedelta(seconds=4),
            ),
        )
        await _assert_rejected(
            engine,
            _coordination_values(
                created_at=created_at,
                updated_at=created_at + timedelta(seconds=1),
            ),
        )

        accepted_created_at = created_at + timedelta(seconds=5)
        accepted_updated_at = accepted_created_at + timedelta(seconds=1)
        accepted_link = _capability_link()
        await _insert(
            engine,
            _coordination_values(
                capability_link=accepted_link,
                created_at=accepted_created_at,
                updated_at=accepted_updated_at,
                expires_at=accepted_updated_at + timedelta(days=1),
            ),
        )

        for malformed_link in (
            "https://textify.example/api/v1/transcription-jobs/"
            "00000000-0000-4000-8000-000000000000",
            "/api/v1/transcription-jobs/00000000-0000-3000-8000-000000000000",
            "/api/v1/transcription-jobs/00000000-0000-4000-7000-000000000000",
            "/api/v1/transcription-jobs/00000000-0000-4000-8000-000000000000/extra",
        ):
            await _assert_rejected(
                engine,
                _coordination_values(
                    capability_link=malformed_link,
                    created_at=accepted_created_at,
                    updated_at=accepted_updated_at,
                    expires_at=accepted_updated_at + timedelta(days=1),
                ),
            )

        await _assert_rejected(
            engine,
            _coordination_values(
                capability_link=_capability_link(),
                created_at=accepted_created_at + timedelta(seconds=2),
                updated_at=accepted_created_at + timedelta(seconds=1),
                expires_at=accepted_created_at + timedelta(seconds=3),
            ),
        )
        await _assert_rejected(
            engine,
            _coordination_values(
                capability_link=_capability_link(),
                created_at=accepted_created_at,
                updated_at=accepted_updated_at,
                expires_at=accepted_updated_at,
            ),
        )
    finally:
        await engine.dispose()


async def test_anonymous_job_ownership_migration_backfills_and_scopes_idempotency(
    coordination_database: str,
) -> None:
    """Backfill unclaimable owners and enforce owner-scoped replay identities."""
    await asyncio.to_thread(command.upgrade, _alembic_config(), "0003_extraction_job")
    engine = create_async_engine(coordination_database)
    submitted_at = datetime(2026, 10, 15, tzinfo=UTC)
    legacy_job_id = uuid4()
    try:
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO extraction_job "
                    "(job_id, source_url, status, submitted_at, updated_at) "
                    "VALUES (:job_id, :source_url, 'queued', :submitted_at, :updated_at)"
                ),
                {
                    "job_id": legacy_job_id,
                    "source_url": "https://www.youtube.com/watch?v=legacy",
                    "submitted_at": submitted_at,
                    "updated_at": submitted_at,
                },
            )

        await asyncio.to_thread(_upgrade_head)

        async with engine.connect() as connection:
            legacy_owner_digest, legacy_idempotency_key = (
                await connection.execute(
                    text(
                        "SELECT owner_digest, idempotency_key FROM extraction_job "
                        "WHERE job_id = :job_id"
                    ),
                    {"job_id": legacy_job_id},
                )
            ).one()

        assert isinstance(legacy_owner_digest, bytes)
        assert len(legacy_owner_digest) == 32
        assert isinstance(legacy_idempotency_key, UUID)
        assert legacy_idempotency_key.version == 4

        async def insert_job(owner_digest: bytes, idempotency_key: UUID) -> None:
            """Insert one minimally valid owner-bound queued job."""
            async with engine.begin() as connection:
                await connection.execute(
                    text(
                        "INSERT INTO extraction_job "
                        "(job_id, source_url, status, submitted_at, updated_at, "
                        "owner_digest, idempotency_key) "
                        "VALUES (:job_id, :source_url, 'queued', :submitted_at, "
                        ":updated_at, :owner_digest, :idempotency_key)"
                    ),
                    {
                        "job_id": uuid4(),
                        "source_url": "https://www.youtube.com/watch?v=owner-bound",
                        "submitted_at": submitted_at,
                        "updated_at": submitted_at,
                        "owner_digest": owner_digest,
                        "idempotency_key": idempotency_key,
                    },
                )

        owner_a = b"a" * 32
        owner_b = b"b" * 32
        idempotency_key = uuid4()
        await insert_job(owner_a, idempotency_key)
        await insert_job(owner_b, idempotency_key)

        with pytest.raises(IntegrityError):
            await insert_job(owner_a, idempotency_key)
        with pytest.raises(IntegrityError):
            await insert_job(b"short-owner-digest", uuid4())
    finally:
        await engine.dispose()


async def test_extraction_job_lease_migration_normalizes_active_work_for_rollback(
    coordination_database: str,
) -> None:
    """Recover legacy running work and make downgrade active work reclaimable."""
    await asyncio.to_thread(command.upgrade, _alembic_config(), "0004_anonymous_job_ownership")
    engine = create_async_engine(coordination_database)
    submitted_at = datetime(2026, 10, 15, tzinfo=UTC)
    started_at = submitted_at + timedelta(seconds=5)
    legacy_job_id = uuid4()
    owner_digest = bytes(range(32))
    idempotency_key = uuid4()
    try:
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO extraction_job "
                    "(job_id, source_url, status, submitted_at, updated_at, started_at, "
                    "owner_digest, idempotency_key) "
                    "VALUES (:job_id, :source_url, 'running', :submitted_at, "
                    ":updated_at, :started_at, :owner_digest, :idempotency_key)"
                ),
                {
                    "job_id": legacy_job_id,
                    "source_url": "https://www.youtube.com/watch?v=legacy-running",
                    "submitted_at": submitted_at,
                    "updated_at": started_at,
                    "started_at": started_at,
                    "owner_digest": owner_digest,
                    "idempotency_key": idempotency_key,
                },
            )

        await asyncio.to_thread(_upgrade_head)

        async with engine.connect() as connection:
            upgraded = (
                await connection.execute(
                    text(
                        "SELECT status, started_at, updated_at, lease_token, lease_expires_at "
                        "FROM extraction_job WHERE job_id = :job_id"
                    ),
                    {"job_id": legacy_job_id},
                )
            ).one()

        assert upgraded == ("queued", None, started_at, None, None)

        await asyncio.to_thread(
            command.downgrade,
            _alembic_config(),
            "0004_anonymous_job_ownership",
        )

        async with engine.connect() as connection:
            downgraded = (
                await connection.execute(
                    text(
                        "SELECT status, started_at, updated_at FROM extraction_job "
                        "WHERE job_id = :job_id"
                    ),
                    {"job_id": legacy_job_id},
                )
            ).one()

        assert downgraded == ("queued", None, submitted_at)

        await asyncio.to_thread(_upgrade_head)

        async with engine.connect() as connection:
            reupgraded = (
                await connection.execute(
                    text(
                        "SELECT status, started_at, updated_at, lease_token, lease_expires_at "
                        "FROM extraction_job WHERE job_id = :job_id"
                    ),
                    {"job_id": legacy_job_id},
                )
            ).one()

        assert reupgraded == ("queued", None, submitted_at, None, None)
    finally:
        await engine.dispose()


async def test_extraction_job_retry_migration_backfills_enforces_and_reupgrades(
    coordination_database: str,
) -> None:
    """Persist valid retry state while rejecting invalid attempt and eligibility combinations."""
    await asyncio.to_thread(command.upgrade, _alembic_config(), "0005_extraction_job_leases")
    engine = create_async_engine(coordination_database)
    submitted_at = datetime(2026, 10, 15, tzinfo=UTC)
    started_at = submitted_at + timedelta(seconds=1)
    lease_expires_at = started_at + timedelta(seconds=60)
    queued_job_id = uuid4()
    running_job_id = uuid4()
    owner_digest = bytes(range(32))
    try:
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO extraction_job "
                    "(job_id, source_url, status, submitted_at, updated_at, owner_digest, "
                    "idempotency_key) "
                    "VALUES (:job_id, :source_url, 'queued', :submitted_at, :updated_at, "
                    ":owner_digest, :idempotency_key)"
                ),
                {
                    "job_id": queued_job_id,
                    "source_url": "https://www.youtube.com/watch?v=queued",
                    "submitted_at": submitted_at,
                    "updated_at": submitted_at,
                    "owner_digest": owner_digest,
                    "idempotency_key": uuid4(),
                },
            )
            await connection.execute(
                text(
                    "INSERT INTO extraction_job "
                    "(job_id, source_url, status, submitted_at, updated_at, started_at, "
                    "owner_digest, idempotency_key, lease_token, lease_expires_at) "
                    "VALUES (:job_id, :source_url, 'running', :submitted_at, :updated_at, "
                    ":started_at, :owner_digest, :idempotency_key, :lease_token, "
                    ":lease_expires_at)"
                ),
                {
                    "job_id": running_job_id,
                    "source_url": "https://www.youtube.com/watch?v=running",
                    "submitted_at": submitted_at,
                    "updated_at": started_at,
                    "started_at": started_at,
                    "owner_digest": owner_digest,
                    "idempotency_key": uuid4(),
                    "lease_token": uuid4(),
                    "lease_expires_at": lease_expires_at,
                },
            )

        await asyncio.to_thread(_upgrade_head)

        async with engine.connect() as connection:
            queued_state = (
                await connection.execute(
                    text(
                        "SELECT attempt_count, eligible_at FROM extraction_job "
                        "WHERE job_id = :job_id"
                    ),
                    {"job_id": queued_job_id},
                )
            ).one()
            running_state = (
                await connection.execute(
                    text(
                        "SELECT attempt_count, eligible_at FROM extraction_job "
                        "WHERE job_id = :job_id"
                    ),
                    {"job_id": running_job_id},
                )
            ).one()
            queued_index = await connection.scalar(
                text(f"SELECT to_regclass('public.{_QUEUED_INDEX}')")
            )

        assert queued_state == (0, submitted_at)
        assert running_state == (1, None)
        assert queued_index == _QUEUED_INDEX

        with pytest.raises(IntegrityError):
            async with engine.begin() as connection:
                await connection.execute(
                    text(
                        "INSERT INTO extraction_job "
                        "(job_id, source_url, status, submitted_at, updated_at, owner_digest, "
                        "idempotency_key, attempt_count) "
                        "VALUES (:job_id, :source_url, 'queued', :submitted_at, :updated_at, "
                        ":owner_digest, :idempotency_key, 0)"
                    ),
                    {
                        "job_id": uuid4(),
                        "source_url": "https://www.youtube.com/watch?v=missing-eligibility",
                        "submitted_at": submitted_at,
                        "updated_at": submitted_at,
                        "owner_digest": owner_digest,
                        "idempotency_key": uuid4(),
                    },
                )

        with pytest.raises(IntegrityError):
            async with engine.begin() as connection:
                await connection.execute(
                    text(
                        "INSERT INTO extraction_job "
                        "(job_id, source_url, status, submitted_at, updated_at, owner_digest, "
                        "idempotency_key, attempt_count, eligible_at) "
                        "VALUES (:job_id, :source_url, 'queued', :submitted_at, :updated_at, "
                        ":owner_digest, :idempotency_key, 4, :eligible_at)"
                    ),
                    {
                        "job_id": uuid4(),
                        "source_url": "https://www.youtube.com/watch?v=invalid-attempt",
                        "submitted_at": submitted_at,
                        "updated_at": submitted_at,
                        "owner_digest": owner_digest,
                        "idempotency_key": uuid4(),
                        "eligible_at": submitted_at,
                    },
                )

        await asyncio.to_thread(
            command.downgrade,
            _alembic_config(),
            "0005_extraction_job_leases",
        )

        async with engine.connect() as connection:
            retry_columns = await connection.scalar(
                text(
                    "SELECT count(*) FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND table_name = 'extraction_job' "
                    "AND column_name IN ('attempt_count', 'eligible_at')"
                )
            )

        assert retry_columns == 0

        await asyncio.to_thread(_upgrade_head)

        async with engine.connect() as connection:
            reupgraded_queued_state = (
                await connection.execute(
                    text(
                        "SELECT attempt_count, eligible_at FROM extraction_job "
                        "WHERE job_id = :job_id"
                    ),
                    {"job_id": queued_job_id},
                )
            ).one()

        assert reupgraded_queued_state == (0, submitted_at)
    finally:
        await engine.dispose()


async def test_extraction_job_expiration_migration_backfills_enforces_and_reupgrades(
    coordination_database: str,
) -> None:
    """Retain every valid lifecycle state through the expiration migration round trip."""
    await asyncio.to_thread(command.upgrade, _alembic_config(), "0006_extraction_job_retries")
    engine = create_async_engine(coordination_database)
    submitted_at = _JOB_SUBMITTED_AT
    started_at = _JOB_STARTED_AT
    succeeded_at = _JOB_FINISHED_AT
    failed_at = succeeded_at + timedelta(seconds=1)
    owner_digest = bytes(range(32))
    queued_job_id = uuid4()
    running_job_id = uuid4()
    succeeded_job_id = uuid4()
    failed_job_id = uuid4()
    try:
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO extraction_job "
                    "(job_id, source_url, market, status, submitted_at, updated_at, "
                    "attempt_count, eligible_at, started_at, finished_at, result_version, result, "
                    "error_code, error_message, owner_digest, idempotency_key, lease_token, "
                    "lease_expires_at) "
                    "VALUES (:job_id, :source_url, 'JP', :status, :submitted_at, :updated_at, "
                    ":attempt_count, :eligible_at, :started_at, :finished_at, :result_version, "
                    "CAST(:result AS jsonb), :error_code, :error_message, :owner_digest, "
                    ":idempotency_key, :lease_token, :lease_expires_at)"
                ),
                [
                    {
                        "job_id": queued_job_id,
                        "source_url": "https://example.invalid/queued",
                        "status": "queued",
                        "submitted_at": submitted_at,
                        "updated_at": submitted_at,
                        "attempt_count": 0,
                        "eligible_at": submitted_at,
                        "started_at": None,
                        "finished_at": None,
                        "result_version": None,
                        "result": None,
                        "error_code": None,
                        "error_message": None,
                        "owner_digest": owner_digest,
                        "idempotency_key": uuid4(),
                        "lease_token": None,
                        "lease_expires_at": None,
                    },
                    {
                        "job_id": running_job_id,
                        "source_url": "https://example.invalid/running",
                        "status": "running",
                        "submitted_at": submitted_at,
                        "updated_at": started_at,
                        "attempt_count": 1,
                        "eligible_at": None,
                        "started_at": started_at,
                        "finished_at": None,
                        "result_version": None,
                        "result": None,
                        "error_code": None,
                        "error_message": None,
                        "owner_digest": owner_digest,
                        "idempotency_key": uuid4(),
                        "lease_token": uuid4(),
                        "lease_expires_at": _JOB_LEASE_EXPIRES_AT,
                    },
                    {
                        "job_id": succeeded_job_id,
                        "source_url": "https://example.invalid/succeeded",
                        "status": "succeeded",
                        "submitted_at": submitted_at,
                        "updated_at": succeeded_at,
                        "attempt_count": 1,
                        "eligible_at": None,
                        "started_at": started_at,
                        "finished_at": succeeded_at,
                        "result_version": "extraction-response-v1",
                        "result": "{}",
                        "error_code": None,
                        "error_message": None,
                        "owner_digest": owner_digest,
                        "idempotency_key": uuid4(),
                        "lease_token": None,
                        "lease_expires_at": None,
                    },
                    {
                        "job_id": failed_job_id,
                        "source_url": "https://example.invalid/failed",
                        "status": "failed",
                        "submitted_at": submitted_at,
                        "updated_at": failed_at,
                        "attempt_count": 1,
                        "eligible_at": None,
                        "started_at": started_at,
                        "finished_at": failed_at,
                        "result_version": None,
                        "result": None,
                        "error_code": "internal_error",
                        "error_message": "A safe error occurred.",
                        "owner_digest": owner_digest,
                        "idempotency_key": uuid4(),
                        "lease_token": None,
                        "lease_expires_at": None,
                    },
                ],
            )

        await asyncio.to_thread(_upgrade_head)

        async with engine.connect() as connection:
            revision = await connection.scalar(text("SELECT version_num FROM alembic_version"))
            upgraded_rows = (
                await connection.execute(
                    text(
                        "SELECT job_id, status, source_url, transcript, market, expires_at "
                        "FROM extraction_job ORDER BY job_id"
                    )
                )
            ).all()
            expiration_index = await connection.scalar(
                text(f"SELECT to_regclass('public.{_EXTRACTION_EXPIRATION_INDEX}')")
            )

        upgraded = {row[0]: row[1:] for row in upgraded_rows}
        assert revision == "0007_extraction_job_expiration"
        assert upgraded[queued_job_id] == (
            "queued",
            "https://example.invalid/queued",
            None,
            "JP",
            None,
        )
        assert upgraded[running_job_id] == (
            "running",
            "https://example.invalid/running",
            None,
            "JP",
            None,
        )
        assert upgraded[succeeded_job_id] == (
            "succeeded",
            None,
            None,
            None,
            succeeded_at + timedelta(days=7),
        )
        assert upgraded[failed_job_id] == (
            "failed",
            None,
            None,
            None,
            failed_at + timedelta(days=7),
        )
        assert expiration_index == _EXTRACTION_EXPIRATION_INDEX

        await asyncio.to_thread(
            command.downgrade,
            _alembic_config(),
            "0006_extraction_job_retries",
        )

        async with engine.connect() as connection:
            downgraded_rows = (
                await connection.execute(
                    text(
                        "SELECT job_id, status, source_url, market "
                        "FROM extraction_job ORDER BY job_id"
                    )
                )
            ).all()
            expiration_columns = await connection.scalar(
                text(
                    "SELECT count(*) FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND table_name = 'extraction_job' "
                    "AND column_name IN ('transcript', 'expires_at')"
                )
            )

        downgraded = {row[0]: row[1:] for row in downgraded_rows}
        assert downgraded[queued_job_id] == (
            "queued",
            "https://example.invalid/queued",
            "JP",
        )
        assert downgraded[running_job_id] == (
            "running",
            "https://example.invalid/running",
            "JP",
        )
        assert downgraded[succeeded_job_id] == ("succeeded", "redacted", None)
        assert downgraded[failed_job_id] == ("failed", "redacted", None)
        assert expiration_columns == 0

        await asyncio.to_thread(_upgrade_head)

        async with engine.connect() as connection:
            revision = await connection.scalar(text("SELECT version_num FROM alembic_version"))
            reupgraded_rows = (
                await connection.execute(
                    text(
                        "SELECT job_id, status, source_url, transcript, market, expires_at "
                        "FROM extraction_job ORDER BY job_id"
                    )
                )
            ).all()

        reupgraded = {row[0]: row[1:] for row in reupgraded_rows}
        assert revision == "0007_extraction_job_expiration"
        assert reupgraded == upgraded
    finally:
        await engine.dispose()


async def test_extraction_job_current_head_accepts_every_lifecycle_baseline(
    migrated_coordination_database: str,
) -> None:
    """Accept one fully valid row for each durable Extraction Job lifecycle state."""
    engine = create_async_engine(migrated_coordination_database)
    try:
        for status in ("queued", "running", "succeeded", "failed"):
            await _insert_extraction_job(engine, _extraction_job_values(status))
    finally:
        await engine.dispose()


async def test_extraction_job_current_head_enforces_global_invariants(
    migrated_coordination_database: str,
) -> None:
    """Reject malformed global identities, metadata, timestamps, and terminal text."""
    engine = create_async_engine(migrated_coordination_database)
    try:
        admitted = _extraction_job_values("queued")
        await _insert_extraction_job(engine, admitted)

        duplicate_owner_key = _extraction_job_values(
            "queued",
            owner_digest=admitted["owner_digest"],
            idempotency_key=admitted["idempotency_key"],
        )
        invalid_rows = (
            _extraction_job_values("queued", job_id=uuid1()),
            _extraction_job_values("running", lease_token=uuid1()),
            _extraction_job_values("queued", owner_digest=b"short-owner-digest"),
            duplicate_owner_key,
            _extraction_job_values("queued", source_url=""),
            _extraction_job_values("queued", source_url="x" * 2049),
            _extraction_job_values("queued", market="jp"),
            _extraction_job_values("unknown"),
            _extraction_job_values(
                "queued",
                updated_at=_JOB_SUBMITTED_AT - timedelta(microseconds=1),
            ),
            _extraction_job_values("succeeded", result="[]"),
            _extraction_job_values("succeeded", result_version=" "),
            _extraction_job_values("failed", error_code=" "),
            _extraction_job_values("failed", error_message=" "),
        )
        for invalid_row in invalid_rows:
            await _assert_extraction_job_rejected(engine, invalid_row)
    finally:
        await engine.dispose()


@pytest.mark.parametrize(
    ("status", "field", "invalid_value"),
    [
        ("queued", "source_url", None),
        ("queued", "transcript", "Submitted transcript."),
        ("queued", "started_at", _JOB_STARTED_AT),
        ("queued", "finished_at", _JOB_FINISHED_AT),
        ("queued", "result_version", "extraction-response-v1"),
        ("queued", "result", "{}"),
        ("queued", "error_code", "internal_error"),
        ("queued", "error_message", "A safe error occurred."),
        ("queued", "expires_at", _JOB_FINISHED_AT + timedelta(days=7)),
        ("queued", "lease_token", uuid4()),
        ("queued", "lease_expires_at", _JOB_LEASE_EXPIRES_AT),
        ("queued", "eligible_at", None),
        ("queued", "attempt_count", -1),
        ("queued", "attempt_count", 4),
        ("running", "source_url", None),
        ("running", "transcript", "Submitted transcript."),
        ("running", "attempt_count", 0),
        ("running", "attempt_count", 4),
        ("running", "started_at", None),
        ("running", "lease_token", None),
        ("running", "lease_expires_at", None),
        ("running", "finished_at", _JOB_FINISHED_AT),
        ("running", "result_version", "extraction-response-v1"),
        ("running", "result", "{}"),
        ("running", "error_code", "internal_error"),
        ("running", "error_message", "A safe error occurred."),
        ("running", "eligible_at", _JOB_SUBMITTED_AT),
        ("running", "expires_at", _JOB_FINISHED_AT + timedelta(days=7)),
        ("running", "updated_at", _JOB_STARTED_AT - timedelta(microseconds=1)),
        ("running", "updated_at", _JOB_LEASE_EXPIRES_AT),
        ("succeeded", "source_url", "https://example.invalid/retained"),
        ("succeeded", "transcript", "Retained transcript."),
        ("succeeded", "market", "JP"),
        ("succeeded", "attempt_count", 0),
        ("succeeded", "attempt_count", 4),
        ("succeeded", "started_at", None),
        ("succeeded", "finished_at", None),
        ("succeeded", "result_version", None),
        ("succeeded", "result", None),
        ("succeeded", "expires_at", _JOB_FINISHED_AT + timedelta(days=7, microseconds=1)),
        ("succeeded", "updated_at", _JOB_FINISHED_AT + timedelta(microseconds=1)),
        ("succeeded", "error_code", "internal_error"),
        ("succeeded", "error_message", "A safe error occurred."),
        ("succeeded", "eligible_at", _JOB_SUBMITTED_AT),
        ("succeeded", "lease_token", uuid4()),
        ("succeeded", "lease_expires_at", _JOB_LEASE_EXPIRES_AT),
        ("succeeded", "result", "[]"),
        ("failed", "source_url", "https://example.invalid/retained"),
        ("failed", "transcript", "Retained transcript."),
        ("failed", "market", "JP"),
        ("failed", "attempt_count", 0),
        ("failed", "attempt_count", 4),
        ("failed", "finished_at", None),
        ("failed", "error_code", None),
        ("failed", "error_message", None),
        ("failed", "expires_at", _JOB_FINISHED_AT + timedelta(days=7, microseconds=1)),
        ("failed", "updated_at", _JOB_FINISHED_AT + timedelta(microseconds=1)),
        ("failed", "result_version", "extraction-response-v1"),
        ("failed", "result", "{}"),
        ("failed", "eligible_at", _JOB_SUBMITTED_AT),
        ("failed", "lease_token", uuid4()),
        ("failed", "lease_expires_at", _JOB_LEASE_EXPIRES_AT),
    ],
)
async def test_extraction_job_current_head_rejects_invalid_lifecycle_fields(
    migrated_coordination_database: str,
    status: str,
    field: str,
    invalid_value: object,
) -> None:
    """Reject every state-specific field combination outside the lifecycle matrix."""
    engine = create_async_engine(migrated_coordination_database)
    try:
        invalid_row = _extraction_job_values(status)
        invalid_row[field] = invalid_value
        await _assert_extraction_job_rejected(engine, invalid_row)
    finally:
        await engine.dispose()
