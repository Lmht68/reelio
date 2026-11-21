"""Typed, privacy-safe aggregation for live provider request observations."""

import math
import re
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, cast
from uuid import UUID

from reelio.extraction.provider_observability import ProviderName

ProviderEventKind = Literal["dispatch", "response"]

_PROVIDERS: tuple[ProviderName, ...] = (
    "textify",
    "openai",
    "deepseek",
    "tmdb",
    "spotify",
    "open_library",
)
_PROVIDER_NAMES = frozenset(_PROVIDERS)
_CLIENT_ID_PATTERN = re.compile(r"[0-9a-f]{32}")
_PROVIDER_REQUEST_FIELDS = frozenset(
    {
        "provider",
        "provider_event",
        "provider_client_id",
        "request_sequence",
        "job_id",
        "dispatched_at_ns",
        "responded_at_ns",
        "status_code",
        "duration_ms",
        "retry_after_seconds",
    }
)
_TEXTIFY_CAPACITY_FIELDS = frozenset({"operation", "stage", "reason", "code", "job_id"})


@dataclass(frozen=True, slots=True)
class ProviderRequestEvent:
    """Contain one allowlisted provider dispatch or response observation."""

    provider: ProviderName
    provider_event: ProviderEventKind
    provider_client_id: str
    request_sequence: int
    job_id: UUID
    dispatched_at_ns: int | None
    responded_at_ns: int | None
    status_code: int | None
    duration_ms: float | None
    retry_after_seconds: int | None


@dataclass(frozen=True, slots=True)
class ProviderRequestTiming:
    """Contain one safely paired provider dispatch and response observation."""

    provider: ProviderName
    provider_client_id: str
    request_sequence: int
    job_id: UUID
    dispatched_at_ns: int
    responded_at_ns: int
    status_code: int
    duration_ms: float
    retry_after_seconds: int | None


@dataclass(frozen=True, slots=True)
class CacheReuseDispatchDelta:
    """Compare first-run and repeat-run provider dispatch counts for one job pair."""

    first_job_id: UUID
    repeat_job_id: UUID
    provider: ProviderName
    first_dispatch_count: int
    repeat_dispatch_count: int


@dataclass(frozen=True, slots=True)
class ProviderEvidence:
    """Retain only typed safe provider evidence selected for tracked jobs."""

    provider_events: tuple[ProviderRequestEvent, ...]
    capacity_rejections: tuple[UUID, ...]

    def paired_timings(
        self,
        job_ids: Collection[UUID] | None = None,
    ) -> tuple[ProviderRequestTiming, ...]:
        """Return dispatch and response observations paired by client sequence.

        Args:
            job_ids: Optional tracked jobs whose timing records should be returned.

        Returns:
            Safely typed paired request timing records in Compose-log order.
        """
        selected_job_ids = None if job_ids is None else frozenset(job_ids)
        dispatches: dict[tuple[ProviderName, str, int, UUID], ProviderRequestEvent] = {}
        timings: list[ProviderRequestTiming] = []
        for event in self.provider_events:
            if selected_job_ids is not None and event.job_id not in selected_job_ids:
                continue
            key = (
                event.provider,
                event.provider_client_id,
                event.request_sequence,
                event.job_id,
            )
            if event.provider_event == "dispatch":
                dispatches[key] = event
                continue
            dispatch = dispatches.get(key)
            if (
                dispatch is None
                or dispatch.dispatched_at_ns is None
                or event.responded_at_ns is None
                or event.status_code is None
                or event.duration_ms is None
            ):
                continue
            timings.append(
                ProviderRequestTiming(
                    provider=event.provider,
                    provider_client_id=event.provider_client_id,
                    request_sequence=event.request_sequence,
                    job_id=event.job_id,
                    dispatched_at_ns=dispatch.dispatched_at_ns,
                    responded_at_ns=event.responded_at_ns,
                    status_code=event.status_code,
                    duration_ms=event.duration_ms,
                    retry_after_seconds=event.retry_after_seconds,
                )
            )
        return tuple(timings)

    def dispatch_count(self, job_id: UUID, provider: ProviderName) -> int:
        """Return one job's observed provider dispatch count.

        Args:
            job_id: Tracked Extraction Job identifier.
            provider: Provider whose dispatches are counted.

        Returns:
            Number of matching allowlisted dispatch observations.
        """
        return sum(
            event.job_id == job_id
            and event.provider == provider
            and event.provider_event == "dispatch"
            for event in self.provider_events
        )

    def response_status_counts(
        self,
        provider: ProviderName,
        job_ids: Collection[UUID] | None = None,
    ) -> dict[int, int]:
        """Return observed response status buckets for one provider.

        Args:
            provider: Provider whose responses are grouped.
            job_ids: Optional tracked jobs whose response statuses are counted.

        Returns:
            Mapping of HTTP response status to its observed count.
        """
        selected_job_ids = None if job_ids is None else frozenset(job_ids)
        status_counts: dict[int, int] = {}
        for event in self.provider_events:
            if (
                event.provider != provider
                or event.provider_event != "response"
                or event.status_code is None
                or (selected_job_ids is not None and event.job_id not in selected_job_ids)
            ):
                continue
            status_counts[event.status_code] = status_counts.get(event.status_code, 0) + 1
        return status_counts

    def max_dispatches_in_one_second(
        self,
        provider: ProviderName,
        job_ids: Collection[UUID] | None = None,
    ) -> int:
        """Return the maximum dispatch count observed in any half-open one-second window.

        Args:
            provider: Provider whose dispatch cadence is measured.
            job_ids: Optional tracked jobs whose dispatches are included.

        Returns:
            Maximum number of dispatches in a monotonic one-second window.
        """
        timestamps = sorted(
            event.dispatched_at_ns
            for event in self._dispatch_events(provider, job_ids)
            if event.dispatched_at_ns is not None
        )
        window_start = 0
        maximum = 0
        for window_end, timestamp in enumerate(timestamps):
            while timestamp - timestamps[window_start] >= 1_000_000_000:
                window_start += 1
            maximum = max(maximum, window_end - window_start + 1)
        return maximum

    def dispatch_gaps_by_client(
        self,
        provider: ProviderName,
        job_ids: Collection[UUID] | None = None,
    ) -> dict[str, tuple[float, ...]]:
        """Return monotonic dispatch gaps in seconds for each provider client segment.

        Args:
            provider: Provider whose client segments are measured.
            job_ids: Optional tracked jobs whose dispatches are included.

        Returns:
            Mapping of provider client identity to sorted adjacent dispatch gaps.
        """
        timestamps_by_client: dict[str, list[int]] = {}
        for event in self._dispatch_events(provider, job_ids):
            if event.dispatched_at_ns is not None:
                timestamps_by_client.setdefault(event.provider_client_id, []).append(
                    event.dispatched_at_ns
                )
        return {
            client_id: tuple(
                (current - previous) / 1_000_000_000
                for previous, current in zip(
                    sorted(timestamps),
                    sorted(timestamps)[1:],
                    strict=False,
                )
            )
            for client_id, timestamps in timestamps_by_client.items()
        }

    def client_job_ids(
        self,
        provider: ProviderName,
        job_ids: Collection[UUID] | None = None,
    ) -> dict[str, set[UUID]]:
        """Return the jobs sharing each observed provider client dispatch segment.

        Args:
            provider: Provider whose client segments are inspected.
            job_ids: Optional tracked jobs whose dispatches are included.

        Returns:
            Mapping of provider client identity to dispatched Extraction Job identifiers.
        """
        jobs_by_client: dict[str, set[UUID]] = {}
        for event in self._dispatch_events(provider, job_ids):
            jobs_by_client.setdefault(event.provider_client_id, set()).add(event.job_id)
        return jobs_by_client

    def cache_reuse_dispatch_deltas(
        self,
        first_job_ids: Sequence[UUID],
        repeat_job_ids: Sequence[UUID],
    ) -> tuple[CacheReuseDispatchDelta, ...]:
        """Compare all provider dispatch counts between corresponding public job pairs.

        Args:
            first_job_ids: Fresh-work Extraction Job identifiers in pair order.
            repeat_job_ids: Exact-source repeat Extraction Job identifiers in pair order.

        Returns:
            One safe count-only comparison for every provider and job pair.

        Raises:
            ValueError: If the supplied job sequences cannot be compared pairwise.
        """
        if len(first_job_ids) != len(repeat_job_ids):
            raise ValueError("fresh and repeat job counts must match")
        return tuple(
            CacheReuseDispatchDelta(
                first_job_id=first_job_id,
                repeat_job_id=repeat_job_id,
                provider=provider,
                first_dispatch_count=self.dispatch_count(first_job_id, provider),
                repeat_dispatch_count=self.dispatch_count(repeat_job_id, provider),
            )
            for first_job_id, repeat_job_id in zip(
                first_job_ids,
                repeat_job_ids,
                strict=True,
            )
            for provider in _PROVIDERS
        )

    def _dispatch_events(
        self,
        provider: ProviderName,
        job_ids: Collection[UUID] | None,
    ) -> Iterator[ProviderRequestEvent]:
        """Yield selected dispatch observations without retaining source log records."""
        selected_job_ids = None if job_ids is None else frozenset(job_ids)
        yield from (
            event
            for event in self.provider_events
            if event.provider == provider
            and event.provider_event == "dispatch"
            and (selected_job_ids is None or event.job_id in selected_job_ids)
        )


def parse_compose_provider_evidence(
    compose_output: str,
    job_ids: Collection[UUID],
) -> ProviderEvidence:
    """Parse selected Compose logs into typed allowlisted provider evidence.

    Args:
        compose_output: Untrusted raw Compose output retained only for this parsing call.
        job_ids: Durable Extraction Job identifiers whose attributable events are retained.

    Returns:
        Typed provider events and capacity rejections with no raw log content.
    """
    tracked_job_ids = frozenset(job_ids)
    provider_events: list[ProviderRequestEvent] = []
    capacity_rejections: list[UUID] = []
    for line in compose_output.splitlines():
        provider_event = _parse_provider_request_event(line, tracked_job_ids)
        if provider_event is not None:
            provider_events.append(provider_event)
            continue
        capacity_rejection = _parse_textify_capacity_rejection(line, tracked_job_ids)
        if capacity_rejection is not None:
            capacity_rejections.append(capacity_rejection)
    return ProviderEvidence(tuple(provider_events), tuple(capacity_rejections))


def _parse_provider_request_event(
    line: str,
    tracked_job_ids: frozenset[UUID],
) -> ProviderRequestEvent | None:
    """Parse one strict allowlisted provider event or discard the raw log line."""
    fields = _log_fields(line, "provider_request_event", _PROVIDER_REQUEST_FIELDS)
    if fields is None:
        return None
    provider_value = fields.get("provider")
    event_value = fields.get("provider_event")
    job_id = _tracked_job_id(fields.get("job_id"), tracked_job_ids)
    client_id = fields.get("provider_client_id")
    request_sequence = _positive_integer(fields.get("request_sequence"))
    if (
        provider_value not in _PROVIDER_NAMES
        or event_value not in {"dispatch", "response"}
        or job_id is None
        or client_id is None
        or _CLIENT_ID_PATTERN.fullmatch(client_id) is None
        or request_sequence is None
    ):
        return None
    provider = provider_value
    provider_event = cast(ProviderEventKind, event_value)
    if provider_event == "dispatch":
        if set(fields) != {
            "provider",
            "provider_event",
            "provider_client_id",
            "request_sequence",
            "job_id",
            "dispatched_at_ns",
        }:
            return None
        dispatched_at_ns = _nonnegative_integer(fields.get("dispatched_at_ns"))
        if dispatched_at_ns is None:
            return None
        return ProviderRequestEvent(
            provider=provider,
            provider_event=provider_event,
            provider_client_id=client_id,
            request_sequence=request_sequence,
            job_id=job_id,
            dispatched_at_ns=dispatched_at_ns,
            responded_at_ns=None,
            status_code=None,
            duration_ms=None,
            retry_after_seconds=None,
        )

    response_fields = {
        "provider",
        "provider_event",
        "provider_client_id",
        "request_sequence",
        "job_id",
        "responded_at_ns",
        "status_code",
        "duration_ms",
    }
    if set(fields) not in (response_fields, response_fields | {"retry_after_seconds"}):
        return None
    responded_at_ns = _nonnegative_integer(fields.get("responded_at_ns"))
    status_code = _http_status_code(fields.get("status_code"))
    duration_ms = _nonnegative_finite_float(fields.get("duration_ms"))
    retry_after_seconds = _nonnegative_integer(fields.get("retry_after_seconds"))
    if (
        responded_at_ns is None
        or status_code is None
        or duration_ms is None
        or ("retry_after_seconds" in fields and retry_after_seconds is None)
    ):
        return None
    return ProviderRequestEvent(
        provider=provider,
        provider_event=provider_event,
        provider_client_id=client_id,
        request_sequence=request_sequence,
        job_id=job_id,
        dispatched_at_ns=None,
        responded_at_ns=responded_at_ns,
        status_code=status_code,
        duration_ms=duration_ms,
        retry_after_seconds=retry_after_seconds,
    )


def _parse_textify_capacity_rejection(
    line: str,
    tracked_job_ids: frozenset[UUID],
) -> UUID | None:
    """Parse one attributed Textify capacity rejection without retaining log values."""
    fields = _log_fields(line, "textify_adapter_event", _TEXTIFY_CAPACITY_FIELDS)
    if (
        fields is None
        or set(fields) != _TEXTIFY_CAPACITY_FIELDS
        or fields.get("operation") != "textify_adapter"
        or fields.get("stage") != "transcription"
        or fields.get("code") != "transcription_capacity_exceeded"
    ):
        return None
    return _tracked_job_id(fields.get("job_id"), tracked_job_ids)


def _log_fields(
    line: str,
    message: str,
    allowed_fields: frozenset[str],
) -> dict[str, str] | None:
    """Extract only allowlisted key-value fields after one structured log message."""
    tokens = line.split()
    try:
        message_index = tokens.index(message)
    except ValueError:
        return None
    fields: dict[str, str] = {}
    for token in tokens[message_index + 1 :]:
        field_name, separator, field_value = token.partition("=")
        if (
            not separator
            or field_name not in allowed_fields
            or not field_value
            or field_name in fields
        ):
            return None
        fields[field_name] = field_value
    return fields


def _tracked_job_id(
    value: str | None,
    tracked_job_ids: frozenset[UUID],
) -> UUID | None:
    """Return one known tracked UUID without retaining malformed log input."""
    if value is None:
        return None
    try:
        job_id = UUID(value)
    except ValueError:
        return None
    return job_id if job_id in tracked_job_ids else None


def _positive_integer(value: str | None) -> int | None:
    """Parse one strictly positive ASCII integer without retaining its source text."""
    parsed = _nonnegative_integer(value)
    return parsed if parsed is not None and parsed > 0 else None


def _nonnegative_integer(value: str | None) -> int | None:
    """Parse one nonnegative ASCII integer without retaining its source text."""
    if value is None or not value.isascii() or not value.isdecimal():
        return None
    return int(value)


def _http_status_code(value: str | None) -> int | None:
    """Parse one syntactically valid HTTP response status code."""
    status_code = _nonnegative_integer(value)
    if status_code is None or not 100 <= status_code <= 599:
        return None
    return status_code


def _nonnegative_finite_float(value: str | None) -> float | None:
    """Parse one finite nonnegative floating-point duration without retaining text."""
    if value is None:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) and parsed >= 0 else None
