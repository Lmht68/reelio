"""Opt-in two-job smoke coverage for an isolated live provider deployment."""

import asyncio
import hashlib
import json
import logging
import math
import os
import secrets
import subprocess
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast
from uuid import UUID, uuid4

import httpx
import pytest
from pydantic import TypeAdapter, ValidationError

from reelio.extraction.jobs.anonymous_owner import ANONYMOUS_OWNER_COOKIE_NAME
from reelio.extraction.jobs.schemas import (
    AcceptedExtractionJob,
    ExtractionJobStatusResponse,
    FailedExtractionJob,
    QueuedExtractionJob,
    RunningExtractionJob,
    SucceededExtractionJob,
)
from reelio.extraction.provider_observability import ProviderName
from reelio.extraction.schemas import ExtractResponse
from tests.live_provider_harness import (
    ProviderEvidence,
    ProviderRequestTiming,
    parse_compose_provider_evidence,
)

logger = logging.getLogger(__name__)

_REELIO_REPOSITORY_ROOT = Path(__file__).parents[1]
_TEXTIFY_PROJECT_NAME = "textify"
_REELIO_PROJECT_NAME = "reelio"
_REQUIRED_LIVE_SETTINGS = (
    "REELIO_LIVE_BASE_URL",
    "REELIO_LIVE_TEXTIFY_BASE_URL",
    "REELIO_LIVE_TEXTIFY_PROJECT_DIRECTORY",
    "REELIO_LIVE_SOURCE_URL_1",
    "REELIO_LIVE_SOURCE_URL_2",
)
_LIVE_SETTING_VALUES = {name: os.environ.get(name) for name in _REQUIRED_LIVE_SETTINGS}
_LIVE_SMOKE_ENABLED = os.environ.get("REELIO_LIVE_PROVIDER_SMOKE") == "1"
_LIVE_SETTINGS_CONFIGURED = all(
    value is not None and value.strip() for value in _LIVE_SETTING_VALUES.values()
)
_JOB_STATUS_ADAPTER: TypeAdapter[ExtractionJobStatusResponse] = TypeAdapter(
    ExtractionJobStatusResponse
)
_POLL_TIMEOUT_SECONDS = 900.0

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not (_LIVE_SMOKE_ENABLED and _LIVE_SETTINGS_CONFIGURED),
        reason=(
            "REELIO_LIVE_PROVIDER_SMOKE=1 and all six required live smoke settings "
            "must be configured."
        ),
    ),
]


@dataclass(frozen=True, slots=True)
class _LiveJob:
    """Contain one public job resource admitted by the smoke harness."""

    ordinal: int
    job_id: UUID
    location: str


@dataclass(frozen=True, slots=True)
class _WorkerRuntime:
    """Contain one safe Docker worker container identity and restart count."""

    container_id: str
    restart_count: int


def _required_live_setting(name: str) -> str:
    """Return one nonblank explicitly configured live setting.

    Args:
        name: Required live smoke environment variable name.

    Returns:
        Configured value, retained only for the active live test process.
    """
    value = _LIVE_SETTING_VALUES[name]
    if value is None or not value.strip():
        pytest.fail(f"{name} must be configured for live smoke checks")
    return value


def _textify_project_directory() -> Path:
    """Return the configured dedicated Textify Compose project directory."""
    return Path(_required_live_setting("REELIO_LIVE_TEXTIFY_PROJECT_DIRECTORY"))


def _compose(
    project_directory: Path,
    project_name: str,
    *arguments: str,
) -> subprocess.CompletedProcess[str]:
    """Run one Compose command while retaining its output only in process memory."""
    return subprocess.run(
        [
            "docker",
            "compose",
            "--project-directory",
            str(project_directory),
            "--project-name",
            project_name,
            *arguments,
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=project_directory,
    )


def _require_command_success(
    completed: subprocess.CompletedProcess[str],
    operation: str,
) -> None:
    """Fail safely when one captured subprocess operation exits unsuccessfully."""
    if completed.returncode != 0:
        pytest.fail(f"{operation} failed with exit code {completed.returncode}")


def _reelio_compose(*arguments: str) -> subprocess.CompletedProcess[str]:
    """Run Compose against the isolated Reelio project."""
    return _compose(_REELIO_REPOSITORY_ROOT, _REELIO_PROJECT_NAME, *arguments)


def _textify_compose(*arguments: str) -> subprocess.CompletedProcess[str]:
    """Run Compose against the configured isolated Textify project."""
    return _compose(_textify_project_directory(), _TEXTIFY_PROJECT_NAME, *arguments)


def _compose_service_records() -> dict[str, dict[str, object]]:
    """Return safe Reelio service lifecycle records keyed by service name."""
    completed = _reelio_compose("ps", "-a", "--format", "json")
    _require_command_success(completed, "Inspecting Reelio Compose services")
    try:
        records_value = json.loads(completed.stdout)
    except json.JSONDecodeError:
        pytest.fail("Reelio Compose service inspection did not return JSON")
    if not isinstance(records_value, list):
        pytest.fail("Reelio Compose service inspection returned an invalid shape")
    service_records: dict[str, dict[str, object]] = {}
    for record in records_value:
        if not isinstance(record, dict):
            pytest.fail("Reelio Compose service inspection returned an invalid record")
        service_name = record.get("Service")
        if not isinstance(service_name, str):
            pytest.fail("Reelio Compose service inspection omitted a service name")
        service_records[service_name] = record
    return service_records


def _assert_service_state(
    service_record: Mapping[str, object],
    expected_state: str,
    expected_health: str | None = None,
) -> None:
    """Require one safe Compose lifecycle state and optional health state."""
    if service_record.get("State") != expected_state:
        pytest.fail("Reelio service state does not meet the live smoke precondition")
    if expected_health is not None and service_record.get("Health") != expected_health:
        pytest.fail("Reelio service health does not meet the live smoke precondition")


def _count_rows(
    compose_command: Callable[..., subprocess.CompletedProcess[str]],
    query: str,
    operation: str,
) -> int:
    """Run one count-only PostgreSQL query without returning row data.

    Args:
        compose_command: Isolated deployment Compose command wrapper.
        query: Count-only SQL query with no Source or provider payload fields.
        operation: Safe operation name for failure reporting.

    Returns:
        Parsed nonnegative count.
    """
    completed = compose_command(
        "exec",
        "-T",
        "postgres",
        "sh",
        "-c",
        'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -tAc "$1"',
        "postgres",
        query,
    )
    _require_command_success(completed, operation)
    count_text = completed.stdout.strip()
    if not count_text.isdecimal():
        pytest.fail(f"{operation} returned an invalid count")
    return int(count_text)


def _reelio_job_count(*, active_only: bool) -> int:
    """Return a count of active or all Reelio Extraction Job rows."""
    predicate = " WHERE status IN ('queued', 'running')" if active_only else ""
    return _count_rows(
        _reelio_compose,
        f"SELECT count(*) FROM extraction_job{predicate}",
        "Counting Reelio Extraction Jobs",
    )


def _reelio_coordination_count(*, attached_only: bool) -> int:
    """Return a count of Reelio Textify coordination rows without row data."""
    predicate = " WHERE capability_link IS NOT NULL" if attached_only else ""
    return _count_rows(
        _reelio_compose,
        f"SELECT count(*) FROM textify_coordination{predicate}",
        "Counting Reelio Textify coordination rows",
    )


def _textify_job_count(*, active_only: bool) -> int:
    """Return a count of Textify jobs without identifiers or source values."""
    predicate = " WHERE status IN ('queued', 'processing')" if active_only else ""
    return _count_rows(
        _textify_compose,
        f"SELECT count(*) FROM transcription_job{predicate}",
        "Counting Textify jobs",
    )


def _delete_exact_reelio_jobs(job_ids: Collection[UUID]) -> int:
    """Delete only the tracked smoke job rows and return the deleted-row count."""
    if not job_ids:
        return 0
    values = ", ".join(f"'{job_id}'::uuid" for job_id in job_ids)
    return _count_rows(
        _reelio_compose,
        (
            "SELECT count(*) FROM ("
            f"DELETE FROM extraction_job WHERE job_id IN ({values}) RETURNING 1"
            ") AS deleted"
        ),
        "Deleting exact Reelio smoke jobs",
    )


def _worker_attempt_count(job_ids: Collection[UUID]) -> int:
    """Return the count of exact smoke jobs reclaimed for a second worker attempt."""
    values = ", ".join(f"'{job_id}'::uuid" for job_id in job_ids)
    return _count_rows(
        _reelio_compose,
        f"SELECT count(*) FROM extraction_job WHERE attempt_count >= 2 AND job_id IN ({values})",
        "Counting reclaimed Reelio smoke jobs",
    )


def _worker_runtime() -> _WorkerRuntime:
    """Return one safe worker container identity and Docker-managed restart count."""
    service_id = _reelio_compose("ps", "-q", "worker")
    _require_command_success(service_id, "Inspecting Reelio worker container")
    container_id = service_id.stdout.strip()
    if not container_id or "\n" in container_id:
        pytest.fail("Reelio worker container identity is unavailable")
    completed = subprocess.run(
        ["docker", "inspect", "--format", "{{.Id}} {{.RestartCount}}", container_id],
        check=False,
        capture_output=True,
        text=True,
        cwd=_REELIO_REPOSITORY_ROOT,
    )
    _require_command_success(completed, "Inspecting Reelio worker restart count")
    values = completed.stdout.strip().split()
    if len(values) != 2 or not values[1].isdecimal():
        pytest.fail("Reelio worker restart count is unavailable")
    return _WorkerRuntime(container_id=values[0], restart_count=int(values[1]))


def _worker_environment_value(name: str) -> str:
    """Read one whitelisted worker setting without rendering its value."""
    completed = _reelio_compose(
        "exec",
        "-T",
        "worker",
        "sh",
        "-c",
        f'printf "%s" "${name}"',
    )
    _require_command_success(completed, "Reading whitelisted worker setting")
    return completed.stdout.strip()


def _selected_llm_provider() -> Literal["openai", "deepseek"]:
    """Return the selected safe LLM provider literal from the worker process."""
    configured_provider = _worker_environment_value("REELIO_LLM_PROVIDER")
    if configured_provider not in {"openai", "deepseek"}:
        pytest.fail("Worker LLM provider is not one of the supported live smoke providers")
    return cast(Literal["openai", "deepseek"], configured_provider)


def _open_library_requests_per_second() -> float:
    """Return the validated Open Library aggregate request rate from the worker."""
    configured_rate = _worker_environment_value("REELIO_OPEN_LIBRARY_REQUESTS_PER_SECOND")
    try:
        requests_per_second = float(configured_rate)
    except ValueError:
        pytest.fail("Worker Open Library request rate is invalid")
    if not math.isfinite(requests_per_second) or requests_per_second <= 0:
        pytest.fail("Worker Open Library request rate is invalid")
    return requests_per_second


def _live_api_client() -> httpx.AsyncClient:
    """Create one cookie-preserving API client without rendering the configured origin."""
    try:
        return httpx.AsyncClient(
            base_url=_required_live_setting("REELIO_LIVE_BASE_URL"),
            timeout=httpx.Timeout(_POLL_TIMEOUT_SECONDS, connect=10.0),
        )
    except ValueError:
        pytest.fail("Reelio live API origin is invalid")


async def _health_payload(base_url: str) -> object:
    """Fetch one deployed health response without emitting its body."""
    try:
        async with httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(5.0, connect=5.0),
        ) as client:
            response = await client.get("/health")
    except (httpx.HTTPError, ValueError):
        pytest.fail("Deployed health endpoint is unavailable")
    if response.status_code != 200:
        pytest.fail("Deployed health endpoint returned an unexpected status")
    try:
        return response.json()
    except json.JSONDecodeError:
        pytest.fail("Deployed health endpoint did not return JSON")


async def _is_reelio_healthy() -> bool:
    """Return whether the Reelio API presently satisfies its liveness contract."""
    try:
        async with httpx.AsyncClient(
            base_url=_required_live_setting("REELIO_LIVE_BASE_URL"),
            timeout=httpx.Timeout(5.0, connect=5.0),
        ) as client:
            response = await client.get("/health")
        return response.status_code == 200 and response.json() == {"status": "ok"}
    except (httpx.HTTPError, ValueError, json.JSONDecodeError):
        return False


async def _wait_for_reelio_health() -> None:
    """Wait for a restarted Reelio API to regain its liveness contract."""
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        if await _is_reelio_healthy():
            return
        await asyncio.sleep(1.0)
    pytest.fail("Reelio API did not regain health after restart")


async def _wait_for_worker_health() -> None:
    """Wait until the worker service reports its configured Compose health state."""
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        service_records = await asyncio.to_thread(_compose_service_records)
        worker = service_records.get("worker")
        if isinstance(worker, Mapping):
            if worker.get("State") == "running" and worker.get("Health") == "healthy":
                return
        await asyncio.sleep(1.0)
    pytest.fail("Reelio worker did not regain health after restart")


async def _wait_for_worker_restart(previous_runtime: _WorkerRuntime) -> _WorkerRuntime:
    """Wait for the same worker container to restart and become healthy."""
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        runtime = await asyncio.to_thread(_worker_runtime)
        if runtime.container_id != previous_runtime.container_id:
            pytest.fail("Reelio worker container identity changed during hard restart")
        if runtime.restart_count > previous_runtime.restart_count:
            await _wait_for_worker_health()
            return runtime
        await asyncio.sleep(1.0)
    pytest.fail("Reelio worker did not restart after PID 1 termination")


def _assert_no_textify_private_fields(payload: object) -> None:
    """Reject Textify coordination and Capability Link fields from public API payloads."""
    forbidden_field_names = {
        "capability_link",
        "cancel",
        "job",
        "job_id",
        "lifecycle",
        "links",
        "self",
    }
    if isinstance(payload, Mapping):
        for field_name, field_value in payload.items():
            if field_name in forbidden_field_names:
                pytest.fail("Public extraction payload exposed a Textify private field")
            _assert_no_textify_private_fields(field_value)
    elif isinstance(payload, list):
        for item in payload:
            _assert_no_textify_private_fields(item)


def _payload_digest(value: object) -> str:
    """Hash one private in-memory result for equality without emitting its content."""
    serialized = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


async def _assert_deployment_topology() -> None:
    """Assert the dedicated Reelio and Textify topology before live admission."""
    service_records = await asyncio.to_thread(_compose_service_records)
    if set(service_records) != {"api", "migrate", "postgres", "redis", "worker"}:
        pytest.fail("Reelio deployment topology does not match the live smoke contract")
    _assert_service_state(service_records["api"], "running", "healthy")
    _assert_service_state(service_records["postgres"], "running", "healthy")
    _assert_service_state(service_records["redis"], "running", "healthy")
    _assert_service_state(service_records["worker"], "running", "healthy")
    _assert_service_state(service_records["migrate"], "exited")
    if service_records["migrate"].get("ExitCode") not in {0, "0"}:
        pytest.fail("Reelio migration service did not complete successfully")

    if await _health_payload(_required_live_setting("REELIO_LIVE_BASE_URL")) != {"status": "ok"}:
        pytest.fail("Reelio health response did not meet the live smoke contract")
    if await _health_payload(_required_live_setting("REELIO_LIVE_TEXTIFY_BASE_URL")) != {
        "status": "ok"
    }:
        pytest.fail("Textify health response did not meet the live smoke contract")

    connectivity_check = await asyncio.to_thread(
        _reelio_compose,
        "exec",
        "-T",
        "worker",
        "python",
        "-c",
        (
            "import sys, urllib.request; "
            "response = urllib.request.urlopen('http://textify:8182/openapi.json', timeout=5); "
            "sys.exit(0 if response.status == 200 else 1)"
        ),
    )
    _require_command_success(
        connectivity_check,
        "Checking private worker-to-Textify connectivity",
    )


async def _recreate_disposable_redis() -> None:
    """Recreate only the isolated Redis service before fresh provider work."""
    recreated_redis = await asyncio.to_thread(
        _reelio_compose,
        "up",
        "-d",
        "--force-recreate",
        "--wait",
        "redis",
    )
    _require_command_success(recreated_redis, "Recreating disposable Reelio Redis")
    await _wait_for_worker_health()


async def _admit_job(
    client: httpx.AsyncClient,
    source_url: str,
    ordinal: int,
    admitted_job_ids: list[UUID],
) -> _LiveJob:
    """Admit one approved Source through the public Extraction Job API."""
    try:
        response = await client.post(
            "/api/extraction-jobs",
            json={"url": source_url},
            headers={"Idempotency-Key": str(uuid4())},
        )
    except httpx.HTTPError:
        pytest.fail(f"Public admission for smoke source {ordinal} did not complete")
    if response.status_code != 202:
        pytest.fail(f"Public admission for smoke source {ordinal} was not accepted")
    if response.headers.get("Cache-Control") != "no-store":
        pytest.fail("Accepted Extraction Job response did not disable caching")
    if response.headers.get("Retry-After") != "1":
        pytest.fail("Accepted Extraction Job response did not provide the poll interval")
    location = response.headers.get("Location")
    if location is None:
        pytest.fail("Accepted Extraction Job response omitted its status location")
    try:
        payload = response.json()
    except json.JSONDecodeError:
        pytest.fail("Accepted Extraction Job response did not return JSON")
    if not isinstance(payload, dict):
        pytest.fail("Accepted Extraction Job response did not return an object")
    try:
        accepted = AcceptedExtractionJob.model_validate(payload)
    except ValidationError:
        pytest.fail("Accepted Extraction Job response did not match its public schema")
    admitted_job_ids.append(accepted.job_id)
    expected_location = f"/api/extraction-jobs/{accepted.job_id}"
    if location != expected_location:
        pytest.fail("Accepted Extraction Job response returned an invalid status location")
    return _LiveJob(ordinal=ordinal, job_id=accepted.job_id, location=location)


async def _admit_pair(
    client: httpx.AsyncClient,
    source_urls: tuple[str, str],
    admitted_job_ids: list[UUID],
) -> tuple[_LiveJob, _LiveJob]:
    """Admit both approved sources concurrently through the public API."""
    first_job, second_job = await asyncio.gather(
        _admit_job(client, source_urls[0], 1, admitted_job_ids),
        _admit_job(client, source_urls[1], 2, admitted_job_ids),
    )
    return first_job, second_job


async def _read_job_status(
    client: httpx.AsyncClient,
    job: _LiveJob,
) -> tuple[ExtractionJobStatusResponse, int | None]:
    """Fetch and validate one owner-scoped public Extraction Job status resource."""
    try:
        response = await client.get(job.location)
    except httpx.HTTPError:
        pytest.fail(f"Public status for smoke job {job.ordinal} did not complete")
    if response.status_code != 200:
        pytest.fail(f"Public status for smoke job {job.ordinal} was not responsive")
    if response.headers.get("Cache-Control") != "no-store":
        pytest.fail("Extraction Job status response did not disable caching")
    try:
        payload = response.json()
    except json.JSONDecodeError:
        pytest.fail("Extraction Job status response did not return JSON")
    if not isinstance(payload, dict):
        pytest.fail("Extraction Job status response did not return an object")
    try:
        status = _JOB_STATUS_ADAPTER.validate_python(payload)
    except ValidationError:
        pytest.fail("Extraction Job status response did not match its public schema")
    if status.job_id != job.job_id:
        pytest.fail("Extraction Job status response returned a mismatched job identity")
    if isinstance(status, QueuedExtractionJob | RunningExtractionJob):
        if response.headers.get("Retry-After") != "1":
            pytest.fail("Active Extraction Job status did not provide the poll interval")
        return status, 1
    if response.headers.get("Retry-After") is not None:
        pytest.fail("Terminal Extraction Job status unexpectedly provided a poll interval")
    return status, None


async def _wait_until_both_running(
    client: httpx.AsyncClient,
    jobs: tuple[_LiveJob, _LiveJob],
) -> None:
    """Wait for both jobs to occupy worker slots before either becomes terminal."""
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        statuses = await asyncio.gather(*(_read_job_status(client, job) for job in jobs))
        if all(isinstance(status, RunningExtractionJob) for status, _ in statuses):
            return
        if any(
            isinstance(status, SucceededExtractionJob | FailedExtractionJob)
            for status, _ in statuses
        ):
            pytest.fail("A configured smoke source became terminal before the restart window")
        await asyncio.sleep(1.0)
    pytest.fail("Configured smoke sources did not run concurrently before restart")


async def _assert_running_resources_responsive(
    client: httpx.AsyncClient,
    fresh_jobs: tuple[_LiveJob, _LiveJob],
    queue_probe: _LiveJob,
) -> None:
    """Require API health, two running jobs, and one queued job concurrently."""
    health_task = asyncio.create_task(
        _health_payload(_required_live_setting("REELIO_LIVE_BASE_URL"))
    )
    status_tasks = tuple(
        asyncio.create_task(_read_job_status(client, job)) for job in (*fresh_jobs, queue_probe)
    )
    health = await health_task
    first_status, second_status, queue_probe_status = await asyncio.gather(*status_tasks)
    if health != {"status": "ok"}:
        pytest.fail("Reelio API health was not responsive while worker slots were occupied")
    if not all(
        isinstance(job_status, RunningExtractionJob)
        for job_status in (first_status[0], second_status[0])
    ):
        pytest.fail("Fresh public Extraction Job status was not running while slots were occupied")
    if not isinstance(queue_probe_status[0], QueuedExtractionJob):
        pytest.fail("Queue-probe Extraction Job did not remain queued while slots were occupied")


async def _assert_repeat_profiles_are_isolated(
    first_client: httpx.AsyncClient,
    first_job: _LiveJob,
    second_client: httpx.AsyncClient,
    second_job: _LiveJob,
) -> None:
    """Require owner-isolated repeat jobs to match the nonexistent-job response."""
    nonexistent_location = f"/api/extraction-jobs/{uuid4()}"
    try:
        (
            first_missing_response,
            first_other_response,
            second_missing_response,
            second_other_response,
        ) = await asyncio.gather(
            first_client.get(nonexistent_location),
            first_client.get(second_job.location),
            second_client.get(nonexistent_location),
            second_client.get(first_job.location),
        )
    except httpx.HTTPError:
        pytest.fail("Owner-isolation status requests did not complete")

    for other_response, missing_response in (
        (first_other_response, first_missing_response),
        (second_other_response, second_missing_response),
    ):
        if other_response.status_code != 404 or missing_response.status_code != 404:
            pytest.fail("Owner-isolation status response did not match nonexistent-job status")
        try:
            matches_nonexistent_body = other_response.json() == missing_response.json()
        except json.JSONDecodeError:
            pytest.fail("Owner-isolation status response did not return JSON")
        if not matches_nonexistent_body:
            pytest.fail("Owner-isolation status response did not match nonexistent-job body")


async def _wait_for_two_attached_textify_jobs(
    client: httpx.AsyncClient,
    jobs: tuple[_LiveJob, _LiveJob],
    baseline_textify_jobs: int,
    baseline_attached_coordinations: int,
) -> None:
    """Wait for exactly two durable Textify admissions while both Reelio jobs run."""
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        statuses = await asyncio.gather(*(_read_job_status(client, job) for job in jobs))
        if any(
            isinstance(status, SucceededExtractionJob | FailedExtractionJob)
            for status, _ in statuses
        ):
            pytest.fail("A configured smoke source became terminal before Textify restart evidence")
        textify_jobs, attached_coordinations = await asyncio.gather(
            asyncio.to_thread(_textify_job_count, active_only=False),
            asyncio.to_thread(_reelio_coordination_count, attached_only=True),
        )
        if (
            textify_jobs > baseline_textify_jobs + 2
            or attached_coordinations > baseline_attached_coordinations + 2
        ):
            pytest.fail("Live smoke admission created an unexpected number of Textify jobs")
        if (
            textify_jobs == baseline_textify_jobs + 2
            and attached_coordinations == baseline_attached_coordinations + 2
        ):
            return
        await asyncio.sleep(1.0)
    pytest.fail("Did not observe two attached Textify jobs before restart")


async def _wait_for_terminal_success(
    client: httpx.AsyncClient,
    job: _LiveJob,
) -> ExtractResponse:
    """Poll one public job according to Retry-After until it succeeds."""
    deadline = time.monotonic() + _POLL_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        status, retry_after_seconds = await _read_job_status(client, job)
        if isinstance(status, SucceededExtractionJob):
            if not isinstance(status.result, ExtractResponse):
                pytest.fail(f"Smoke job {job.ordinal} completed without a Source Extraction result")
            result = status.result
            _assert_no_textify_private_fields(result.model_dump(mode="json"))
            return result
        if isinstance(status, FailedExtractionJob):
            pytest.fail(f"Smoke job {job.ordinal} reached a terminal failure")
        assert retry_after_seconds is not None
        await asyncio.sleep(retry_after_seconds)
    pytest.fail(f"Smoke job {job.ordinal} did not complete before the poll deadline")


async def _wait_for_pair_success(
    client: httpx.AsyncClient,
    jobs: tuple[_LiveJob, _LiveJob],
) -> tuple[ExtractResponse, ExtractResponse]:
    """Poll both public job resources to successful validated Source results."""
    first_result, second_result = await asyncio.gather(
        *(_wait_for_terminal_success(client, job) for job in jobs)
    )
    return first_result, second_result


async def _wait_for_coordination_cleanup(baseline_coordination_count: int) -> None:
    """Wait for successful Textify coordination cleanup back to its exact baseline."""
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        coordination_count = await asyncio.to_thread(
            _reelio_coordination_count,
            attached_only=False,
        )
        if coordination_count == baseline_coordination_count:
            return
        await asyncio.sleep(1.0)
    pytest.fail("Reelio did not clean up successful Textify coordination rows")


def _assert_required_distinct_mentions(
    first_result: ExtractResponse,
    second_result: ExtractResponse,
) -> None:
    """Require each source to contain distinct Screen Work, Music, and Book mentions."""
    categories = (
        ("Screen Work", _screen_work_mentions),
        ("Music", _music_mentions),
        ("Book Work", _book_work_mentions),
    )
    for category, mention_values in categories:
        first_mentions = mention_values(first_result)
        second_mentions = mention_values(second_result)
        if not first_mentions:
            pytest.fail(f"Smoke source 1 has no {category} mention")
        if not second_mentions:
            pytest.fail(f"Smoke source 2 has no {category} mention")
        if not first_mentions.isdisjoint(second_mentions):
            pytest.fail(f"Smoke sources do not use distinct {category} mentions")


def _screen_work_mentions(result: ExtractResponse) -> set[str]:
    """Return in-memory Screen Work mention identities without rendering them."""
    return {
        f"movie:{item.movie_mention.title}:{item.movie_mention.year}"
        for item in result.results.movies
    } | {
        f"tv:{item.tv_series_mention.title}:{item.tv_series_mention.year}"
        for item in result.results.tv_series
    }


def _music_mentions(result: ExtractResponse) -> set[str]:
    """Return in-memory Music mention identities without rendering them."""
    return {
        f"track:{item.track_mention.track_title}:{'|'.join(item.track_mention.artists)}"
        for item in result.results.tracks
    } | {
        "release:"
        f"{item.music_release_mention.release_title}:"
        f"{'|'.join(item.music_release_mention.artists)}"
        for item in result.results.music_releases
    }


def _book_work_mentions(result: ExtractResponse) -> set[str]:
    """Return in-memory Book Work mention identities without rendering them."""
    return {
        f"{item.book_mention.title}:{'|'.join(item.book_mention.authors)}"
        for item in result.results.books
    }


def _worker_provider_evidence(job_ids: Collection[UUID]) -> ProviderEvidence:
    """Capture worker logs and discard raw output after typed evidence parsing."""
    completed = _reelio_compose("logs", "--no-color", "worker")
    _require_command_success(completed, "Capturing Reelio worker provider evidence")
    return parse_compose_provider_evidence(completed.stdout, job_ids)


def _assert_fresh_provider_evidence(
    evidence: ProviderEvidence,
    fresh_jobs: tuple[_LiveJob, _LiveJob],
    llm_provider: Literal["openai", "deepseek"],
) -> None:
    """Require fresh work from Textify, selected LLM, and each catalog provider."""
    for job in fresh_jobs:
        for provider in ("textify", llm_provider, "tmdb", "spotify", "open_library"):
            if evidence.dispatch_count(job.job_id, provider) < 1:
                pytest.fail(f"Fresh smoke job {job.ordinal} has no observed {provider} dispatch")


def _assert_open_library_schedule(
    evidence: ProviderEvidence,
    fresh_jobs: tuple[_LiveJob, _LiveJob],
    requests_per_second: float,
) -> None:
    """Require one cross-job rate-spaced Open Library client schedule."""
    minimum_gap_seconds = (1.0 / requests_per_second) - 0.01
    gaps_by_client = evidence.dispatch_gaps_by_client(
        "open_library",
        {job.job_id for job in fresh_jobs},
    )
    for gaps in gaps_by_client.values():
        if any(gap < minimum_gap_seconds for gap in gaps):
            pytest.fail("Open Library dispatches violated the configured aggregate rate")
    fresh_job_ids = {job.job_id for job in fresh_jobs}
    if not any(
        job_ids >= fresh_job_ids
        for job_ids in evidence.client_job_ids(
            "open_library",
            fresh_job_ids,
        ).values()
    ):
        pytest.fail("No Open Library client segment served both smoke jobs")


def _assert_cache_reuse_evidence(
    evidence: ProviderEvidence,
    fresh_jobs: tuple[_LiveJob, _LiveJob],
    repeat_jobs: tuple[_LiveJob, _LiveJob],
    llm_provider: Literal["openai", "deepseek"],
) -> None:
    """Require repeat jobs to reuse exact-source work without new core provider calls."""
    for delta in evidence.cache_reuse_dispatch_deltas(
        tuple(job.job_id for job in fresh_jobs),
        tuple(job.job_id for job in repeat_jobs),
    ):
        if delta.provider in {"textify", llm_provider} and delta.repeat_dispatch_count:
            pytest.fail("Exact-source repeat unexpectedly dispatched Textify or the selected LLM")
        if (
            delta.provider in {"tmdb", "spotify", "open_library"}
            and delta.repeat_dispatch_count > delta.first_dispatch_count
        ):
            pytest.fail("Exact-source repeat increased catalog-provider dispatches")


def _max_overlapping_requests(
    timings: Sequence[ProviderRequestTiming],
    provider: ProviderName,
) -> int:
    """Return the maximum overlap among paired provider request intervals."""
    interval_markers = [
        (timestamp, delta)
        for timing in timings
        if timing.provider == provider
        for timestamp, delta in (
            (timing.dispatched_at_ns, 1),
            (timing.responded_at_ns, -1),
        )
    ]
    concurrent_requests = 0
    maximum = 0
    for _, delta in sorted(interval_markers, key=lambda marker: (marker[0], marker[1])):
        concurrent_requests += delta
        maximum = max(maximum, concurrent_requests)
    return maximum


def _safe_status_summary(status_counts: Mapping[int, int]) -> str:
    """Serialize safe numeric response status buckets without provider payload data."""
    return ",".join(
        f"{status_code}:{count}" for status_code, count in sorted(status_counts.items())
    )


def _log_safe_provider_summary(
    evidence: ProviderEvidence,
    fresh_jobs: tuple[_LiveJob, _LiveJob],
    llm_provider: Literal["openai", "deepseek"],
) -> None:
    """Log count, status, and timing aggregates without Source or provider payloads."""
    fresh_job_ids = {job.job_id for job in fresh_jobs}
    timings = evidence.paired_timings(fresh_job_ids)
    duration_ms = [timing.duration_ms for timing in timings]
    open_library_gaps = tuple(
        gap
        for gaps in evidence.dispatch_gaps_by_client(
            "open_library",
            fresh_job_ids,
        ).values()
        for gap in gaps
    )
    spotify_retries = [
        timing.retry_after_seconds
        for timing in timings
        if timing.provider == "spotify"
        and timing.status_code == 429
        and timing.retry_after_seconds is not None
    ]
    logger.info(
        "live_provider_smoke_summary",
        extra={
            "stage": "live_provider_smoke",
            "textify_dispatch_count": sum(
                evidence.dispatch_count(job.job_id, "textify") for job in fresh_jobs
            ),
            "llm_dispatch_count": sum(
                evidence.dispatch_count(job.job_id, llm_provider) for job in fresh_jobs
            ),
            "tmdb_max_dispatches_per_second": evidence.max_dispatches_in_one_second(
                "tmdb",
                fresh_job_ids,
            ),
            "textify_capacity_rejections": sum(
                job_id in fresh_job_ids for job_id in evidence.capacity_rejections
            ),
            "llm_max_overlap": _max_overlapping_requests(timings, llm_provider),
            "llm_statuses": _safe_status_summary(
                evidence.response_status_counts(llm_provider, fresh_job_ids)
            ),
            "spotify_statuses": _safe_status_summary(
                evidence.response_status_counts("spotify", fresh_job_ids)
            ),
            "spotify_429_retry_count": len(spotify_retries),
            "spotify_429_retry_min_seconds": min(spotify_retries, default=0),
            "open_library_dispatch_gaps_seconds": ",".join(
                f"{gap:.3f}" for gap in sorted(open_library_gaps)
            ),
            "provider_timing_count": len(timings),
            "provider_max_duration_ms": max(duration_ms, default=0.0),
        },
    )


def _log_safe_result_summary(
    first_result: ExtractResponse,
    second_result: ExtractResponse,
) -> None:
    """Log aggregate result counts without rendering any Source or mention values."""
    logger.info(
        "live_provider_smoke_results",
        extra={
            "stage": "live_provider_smoke",
            "source_1_screen_work_mentions": len(_screen_work_mentions(first_result)),
            "source_2_screen_work_mentions": len(_screen_work_mentions(second_result)),
            "source_1_music_mentions": len(_music_mentions(first_result)),
            "source_2_music_mentions": len(_music_mentions(second_result)),
            "source_1_book_work_mentions": len(_book_work_mentions(first_result)),
            "source_2_book_work_mentions": len(_book_work_mentions(second_result)),
        },
    )


@pytest.mark.asyncio
async def test_live_provider_smoke_recovers_two_public_jobs_and_reuses_cache() -> None:
    """Exercise queueing, recovery, cache reuse, and owner isolation in one deployment."""
    source_urls = (
        _required_live_setting("REELIO_LIVE_SOURCE_URL_1"),
        _required_live_setting("REELIO_LIVE_SOURCE_URL_2"),
    )
    admitted_job_ids: list[UUID] = []
    baseline_coordination_count: int | None = None

    try:
        await _assert_deployment_topology()
        if await asyncio.to_thread(_reelio_job_count, active_only=True):
            pytest.fail("Reelio has queued or running jobs before live smoke admission")
        if await asyncio.to_thread(_textify_job_count, active_only=True):
            pytest.fail("Textify has active jobs before live smoke admission")

        await _recreate_disposable_redis()
        if await asyncio.to_thread(_reelio_job_count, active_only=True):
            pytest.fail("Reelio has queued or running jobs after Redis recreation")

        (
            baseline_textify_jobs,
            baseline_attached_coordinations,
            baseline_coordination_count,
        ) = await asyncio.gather(
            asyncio.to_thread(_textify_job_count, active_only=False),
            asyncio.to_thread(_reelio_coordination_count, attached_only=True),
            asyncio.to_thread(_reelio_coordination_count, attached_only=False),
        )
        llm_provider = await asyncio.to_thread(_selected_llm_provider)
        open_library_requests_per_second = await asyncio.to_thread(
            _open_library_requests_per_second
        )
        worker_before_api_restart = await asyncio.to_thread(_worker_runtime)

        async with _live_api_client() as client:
            client.cookies.set(
                ANONYMOUS_OWNER_COOKIE_NAME,
                secrets.token_urlsafe(32),
            )
            fresh_jobs = await _admit_pair(client, source_urls, admitted_job_ids)
            await _wait_until_both_running(client, fresh_jobs)
            queue_probe = await _admit_job(client, source_urls[0], 3, admitted_job_ids)
            await _assert_running_resources_responsive(client, fresh_jobs, queue_probe)
            await _wait_for_two_attached_textify_jobs(
                client,
                fresh_jobs,
                baseline_textify_jobs,
                baseline_attached_coordinations,
            )

            restarted_api = await asyncio.to_thread(_reelio_compose, "restart", "api")
            _require_command_success(restarted_api, "Restarting Reelio API")
            await _wait_for_reelio_health()
            worker_after_api_restart = await asyncio.to_thread(_worker_runtime)
            if worker_after_api_restart != worker_before_api_restart:
                pytest.fail("Reelio API restart changed the worker container runtime")
            await asyncio.gather(
                *(_read_job_status(client, job) for job in (*fresh_jobs, queue_probe))
            )

            await asyncio.to_thread(
                _reelio_compose,
                "exec",
                "-T",
                "worker",
                "sh",
                "-c",
                "kill -KILL 1",
            )
            await _wait_for_worker_restart(worker_after_api_restart)

            fresh_results, _queue_probe_result = await asyncio.gather(
                _wait_for_pair_success(client, fresh_jobs),
                _wait_for_terminal_success(client, queue_probe),
            )
            if (
                await asyncio.to_thread(
                    _worker_attempt_count,
                    {job.job_id for job in fresh_jobs},
                )
                != 2
            ):
                pytest.fail("Both fresh smoke jobs were not reclaimed after worker restart")
            if (
                await asyncio.to_thread(_textify_job_count, active_only=False)
                != baseline_textify_jobs + 2
            ):
                pytest.fail("Worker recovery submitted replacement Textify jobs")

            _assert_required_distinct_mentions(*fresh_results)
            _log_safe_result_summary(*fresh_results)

            async with (
                _live_api_client() as first_repeat_client,
                _live_api_client() as second_repeat_client,
            ):
                first_repeat_job, second_repeat_job = await asyncio.gather(
                    _admit_job(first_repeat_client, source_urls[0], 4, admitted_job_ids),
                    _admit_job(second_repeat_client, source_urls[1], 5, admitted_job_ids),
                )
                repeat_jobs = (first_repeat_job, second_repeat_job)
                await _assert_repeat_profiles_are_isolated(
                    first_repeat_client,
                    first_repeat_job,
                    second_repeat_client,
                    second_repeat_job,
                )
                repeat_results = await asyncio.gather(
                    _wait_for_terminal_success(first_repeat_client, first_repeat_job),
                    _wait_for_terminal_success(second_repeat_client, second_repeat_job),
                )
            if _payload_digest(fresh_results[0].model_dump(mode="json")) != _payload_digest(
                repeat_results[0].model_dump(mode="json")
            ):
                pytest.fail("Exact-source repeat result did not match smoke source 1")
            if _payload_digest(fresh_results[1].model_dump(mode="json")) != _payload_digest(
                repeat_results[1].model_dump(mode="json")
            ):
                pytest.fail("Exact-source repeat result did not match smoke source 2")

        evidence = await asyncio.to_thread(
            _worker_provider_evidence,
            frozenset(admitted_job_ids),
        )
        _assert_fresh_provider_evidence(evidence, fresh_jobs, llm_provider)
        _assert_open_library_schedule(
            evidence,
            fresh_jobs,
            open_library_requests_per_second,
        )
        _assert_cache_reuse_evidence(evidence, fresh_jobs, repeat_jobs, llm_provider)
        _log_safe_provider_summary(evidence, fresh_jobs, llm_provider)
    finally:
        if admitted_job_ids:
            deleted_job_count = await asyncio.to_thread(
                _delete_exact_reelio_jobs,
                frozenset(admitted_job_ids),
            )
            if deleted_job_count != len(admitted_job_ids):
                pytest.fail("Live smoke cleanup did not delete every admitted Reelio job")
        if baseline_coordination_count is not None:
            await _wait_for_coordination_cleanup(baseline_coordination_count)
