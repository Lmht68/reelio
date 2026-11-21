"""Privacy-safe provider request observation contract tests."""

import asyncio
import logging
from typing import Any
from uuid import UUID

import httpx
import pytest

from reelio.extraction.provider_observability import (
    ProviderRequestObserver,
    extraction_job_provider_context,
    provider_job_log_fields,
)
from reelio.logging import _KeyValueFormatter

_PRIVATE_URL = "https://private.example/source/SENTINEL_SOURCE_URL?key=SENTINEL_CREDENTIAL"
_PRIVATE_HEADER = "SENTINEL_AUTHORIZATION_HEADER"
_PRIVATE_REQUEST_BODY = "SENTINEL_PROVIDER_REQUEST_BODY"
_PRIVATE_RESPONSE_BODY = "SENTINEL_PROVIDER_RESPONSE_BODY"
_PRIVATE_TRANSCRIPT = "SENTINEL_TRANSCRIPT_TEXT"
_PRIVATE_CAPABILITY_LINK = "SENTINEL_CAPABILITY_LINK"
_JOB_ID = UUID("00000000-0000-4000-8000-000000000001")


def _provider_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """Return only provider observation records captured by the test logger."""
    return [record for record in caplog.records if record.getMessage() == "provider_request_event"]


def _record_field(record: logging.LogRecord, name: str) -> Any:
    """Read one structured provider observation field from a captured LogRecord."""
    return getattr(record, name)


async def test_observer_pairs_requests_and_redacts_private_provider_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Emit allowlisted dispatch and response fields without provider request data."""
    caplog.set_level(logging.INFO, logger="reelio.extraction.provider_observability")
    observer = ProviderRequestObserver("tmdb")

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url == httpx.URL(_PRIVATE_URL)
        assert request.headers["X-Private"] == _PRIVATE_HEADER
        assert request.content == _PRIVATE_REQUEST_BODY.encode()
        assert request.extensions["reelio_provider_request_sequence"] == 1
        assert isinstance(request.extensions["reelio_provider_dispatched_at_ns"], int)
        return httpx.Response(
            429,
            headers={"Retry-After": "17"},
            content=_PRIVATE_RESPONSE_BODY,
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle),
        event_hooks=observer.event_hooks,
    ) as client:
        with extraction_job_provider_context(_JOB_ID):
            response = await client.post(
                _PRIVATE_URL,
                headers={"X-Private": _PRIVATE_HEADER},
                content=_PRIVATE_REQUEST_BODY,
            )

    assert response.status_code == 429
    records = _provider_records(caplog)
    assert len(records) == 2
    dispatch, completed = records
    assert _record_field(dispatch, "provider") == "tmdb"
    assert _record_field(dispatch, "provider_event") == "dispatch"
    assert _record_field(dispatch, "provider_client_id") == _record_field(
        completed,
        "provider_client_id",
    )
    assert (
        _record_field(dispatch, "request_sequence")
        == _record_field(
            completed,
            "request_sequence",
        )
        == 1
    )
    assert _record_field(dispatch, "job_id") == _record_field(completed, "job_id") == str(_JOB_ID)
    assert isinstance(_record_field(dispatch, "dispatched_at_ns"), int)
    assert _record_field(completed, "status_code") == 429
    assert _record_field(completed, "retry_after_seconds") == 17
    assert isinstance(_record_field(completed, "responded_at_ns"), int)
    assert _record_field(completed, "duration_ms") >= 0

    formatter = _KeyValueFormatter("%(message)s")
    rendered_records = "\n".join(formatter.format(record) for record in records)
    for private_value in (
        _PRIVATE_URL,
        _PRIVATE_HEADER,
        _PRIVATE_REQUEST_BODY,
        _PRIVATE_RESPONSE_BODY,
        _PRIVATE_TRANSCRIPT,
        _PRIVATE_CAPABILITY_LINK,
    ):
        assert private_value not in rendered_records


async def test_observer_assigns_per_client_sequences_and_ignores_invalid_retry_after(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Segment clients and keep only nonnegative integer Retry-After values."""
    caplog.set_level(logging.INFO, logger="reelio.extraction.provider_observability")
    first_observer = ProviderRequestObserver("spotify")
    second_observer = ProviderRequestObserver("spotify")

    def handle(request: httpx.Request) -> httpx.Response:
        retry_after = "-1" if request.url.path == "/first" else "not-a-number"
        return httpx.Response(503, headers={"Retry-After": retry_after})

    transport = httpx.MockTransport(handle)
    async with (
        httpx.AsyncClient(transport=transport, event_hooks=first_observer.event_hooks) as first,
        httpx.AsyncClient(transport=transport, event_hooks=second_observer.event_hooks) as second,
    ):
        await first.get("https://provider.test/first")
        await first.get("https://provider.test/second")
        await second.get("https://provider.test/third")

    dispatches = [
        record
        for record in _provider_records(caplog)
        if _record_field(record, "provider_event") == "dispatch"
    ]
    responses = [
        record
        for record in _provider_records(caplog)
        if _record_field(record, "provider_event") == "response"
    ]
    assert [_record_field(record, "request_sequence") for record in dispatches] == [1, 2, 1]
    assert [_record_field(record, "request_sequence") for record in responses] == [1, 2, 1]
    assert _record_field(dispatches[0], "provider_client_id") == _record_field(
        dispatches[1],
        "provider_client_id",
    )
    assert _record_field(dispatches[0], "provider_client_id") != _record_field(
        dispatches[2],
        "provider_client_id",
    )
    assert all(not hasattr(record, "retry_after_seconds") for record in responses)


async def test_provider_job_context_inherits_child_tasks_and_resets_every_exit() -> None:
    """Scope one safe job identity to work spawned under one pipeline attempt."""
    inherited_job_id = UUID("00000000-0000-4000-8000-000000000002")
    failed_job_id = UUID("00000000-0000-4000-8000-000000000003")
    cancelled_job_id = UUID("00000000-0000-4000-8000-000000000004")

    async def read_context() -> dict[str, str]:
        return provider_job_log_fields()

    with extraction_job_provider_context(inherited_job_id):
        assert provider_job_log_fields() == {"job_id": str(inherited_job_id)}
        assert await asyncio.create_task(read_context()) == {"job_id": str(inherited_job_id)}
    assert provider_job_log_fields() == {}

    with pytest.raises(RuntimeError, match="provider failure"):
        with extraction_job_provider_context(failed_job_id):
            raise RuntimeError("provider failure")
    assert provider_job_log_fields() == {}

    release = asyncio.Event()

    async def cancelled_work() -> dict[str, str]:
        try:
            with extraction_job_provider_context(cancelled_job_id):
                await release.wait()
        except asyncio.CancelledError:
            return provider_job_log_fields()
        raise AssertionError("cancelled work unexpectedly completed")

    task = asyncio.create_task(cancelled_work())
    await asyncio.sleep(0)
    task.cancel()
    assert await task == {}
    assert provider_job_log_fields() == {}
