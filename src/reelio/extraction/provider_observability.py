"""Privacy-safe request observation for external Extraction providers."""

import logging
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal
from uuid import UUID, uuid4

import httpx

ProviderName = Literal[
    "textify",
    "openai",
    "deepseek",
    "tmdb",
    "spotify",
    "open_library",
]

logger = logging.getLogger(__name__)

_PROVIDER_JOB_ID: ContextVar[UUID | None] = ContextVar(
    "reelio_provider_job_id",
    default=None,
)
_REQUEST_SEQUENCE_EXTENSION = "reelio_provider_request_sequence"
_DISPATCHED_AT_NS_EXTENSION = "reelio_provider_dispatched_at_ns"


@contextmanager
def extraction_job_provider_context(job_id: UUID) -> Iterator[None]:
    """Bind one durable Extraction Job to inherited provider request observations.

    Args:
        job_id: Safe opaque identifier of the durable Extraction Job currently running.

    Yields:
        None: The caller executes provider-bound work within the job context.
    """
    token = _PROVIDER_JOB_ID.set(job_id)
    try:
        yield
    finally:
        _PROVIDER_JOB_ID.reset(token)


def provider_job_log_fields() -> dict[str, str]:
    """Return the safe current Extraction Job field for structured logging.

    Returns:
        A fresh field mapping containing only the current durable job identifier, or an
        empty mapping outside an Extraction Job provider context.
    """
    job_id = _PROVIDER_JOB_ID.get()
    return {} if job_id is None else {"job_id": str(job_id)}


class ProviderRequestObserver:
    """Observe one lifespan-owned provider client's HTTP requests without payload data.

    Args:
        provider: Stable provider identity for the client being observed.
    """

    def __init__(self, provider: ProviderName) -> None:
        """Initialize one client-scoped request sequence and random safe identity.

        Args:
            provider: Stable provider identity for the client being observed.
        """
        self._provider = provider
        self._provider_client_id = uuid4().hex
        self._next_request_sequence = 1

    @property
    def event_hooks(self) -> dict[str, list[Callable[..., Awaitable[None]]]]:
        """Return request and response hooks for one owned HTTPX client.

        Returns:
            HTTPX event hooks that record only allowlisted request timing and status
            fields.
        """
        return {"request": [self._on_request], "response": [self._on_response]}

    async def _on_request(self, request: httpx.Request) -> None:
        """Emit one safe dispatch record and retain only response-pairing metadata."""
        request_sequence = self._next_request_sequence
        self._next_request_sequence += 1
        dispatched_at_ns = time.monotonic_ns()
        request.extensions[_REQUEST_SEQUENCE_EXTENSION] = request_sequence
        request.extensions[_DISPATCHED_AT_NS_EXTENSION] = dispatched_at_ns
        logger.info(
            "provider_request_event",
            extra={
                "provider": self._provider,
                "provider_event": "dispatch",
                "provider_client_id": self._provider_client_id,
                "request_sequence": request_sequence,
                "dispatched_at_ns": dispatched_at_ns,
                **provider_job_log_fields(),
            },
        )

    async def _on_response(self, response: httpx.Response) -> None:
        """Emit one paired safe response record when the request was observed."""
        request_sequence = response.request.extensions.get(_REQUEST_SEQUENCE_EXTENSION)
        dispatched_at_ns = response.request.extensions.get(_DISPATCHED_AT_NS_EXTENSION)
        if not isinstance(request_sequence, int) or not isinstance(dispatched_at_ns, int):
            return

        responded_at_ns = time.monotonic_ns()
        extra: dict[str, object] = {
            "provider": self._provider,
            "provider_event": "response",
            "provider_client_id": self._provider_client_id,
            "request_sequence": request_sequence,
            "responded_at_ns": responded_at_ns,
            "status_code": response.status_code,
            "duration_ms": (responded_at_ns - dispatched_at_ns) / 1_000_000,
            **provider_job_log_fields(),
        }
        retry_after_seconds = _retry_after_seconds(response)
        if retry_after_seconds is not None:
            extra["retry_after_seconds"] = retry_after_seconds
        logger.info("provider_request_event", extra=extra)


def _retry_after_seconds(response: httpx.Response) -> int | None:
    """Parse a nonnegative integer Retry-After header without retaining its value."""
    retry_after = response.headers.get("Retry-After")
    if retry_after is None:
        return None
    try:
        retry_after_seconds = int(retry_after)
    except ValueError:
        return None
    return retry_after_seconds if retry_after_seconds >= 0 else None
