"""Deterministic privacy-safe live-provider evidence harness tests."""

from uuid import UUID

from tests.live_provider_harness import parse_compose_provider_evidence

_FIRST_JOB = UUID("00000000-0000-4000-8000-000000000001")
_SECOND_JOB = UUID("00000000-0000-4000-8000-000000000002")
_REPEAT_FIRST_JOB = UUID("00000000-0000-4000-8000-000000000003")
_REPEAT_SECOND_JOB = UUID("00000000-0000-4000-8000-000000000004")
_PRIVATE_SENTINELS = (
    "https://private.example/SENTINEL_SOURCE_URL?credential=SENTINEL_CREDENTIAL",
    "SENTINEL_TRANSCRIPT_TEXT",
    "SENTINEL_CAPABILITY_LINK",
    "SENTINEL_REQUEST_BODY",
    "SENTINEL_RESPONSE_BODY",
)


def _provider_line(
    *,
    provider: str,
    event: str,
    client_id: str,
    sequence: int,
    job_id: UUID,
    timestamp_ns: int,
    status_code: int | None = None,
    duration_ms: float | None = None,
    retry_after_seconds: int | None = None,
) -> str:
    """Build one synthetic structured provider request log line."""
    fields = [
        f"job_id={job_id}",
        f"provider={provider}",
        f"provider_client_id={client_id}",
        f"provider_event={event}",
        f"request_sequence={sequence}",
    ]
    if event == "dispatch":
        fields.append(f"dispatched_at_ns={timestamp_ns}")
    else:
        assert status_code is not None
        assert duration_ms is not None
        fields.extend(
            (
                f"duration_ms={duration_ms}",
                f"responded_at_ns={timestamp_ns}",
                f"status_code={status_code}",
            )
        )
        if retry_after_seconds is not None:
            fields.append(f"retry_after_seconds={retry_after_seconds}")
    return "worker | INFO: [reelio.extraction] provider_request_event " + " ".join(fields)


def test_parser_discards_raw_lines_and_retains_only_safe_paired_evidence() -> None:
    """Parse selected jobs while rejecting malformed and private Compose log content."""
    private_values = " ".join(_PRIVATE_SENTINELS)
    raw_logs = "\n".join(
        (
            f"worker | unrelated output {private_values}",
            _provider_line(
                provider="textify",
                event="dispatch",
                client_id="a" * 32,
                sequence=1,
                job_id=_FIRST_JOB,
                timestamp_ns=1_000_000_000,
            ),
            _provider_line(
                provider="textify",
                event="response",
                client_id="a" * 32,
                sequence=1,
                job_id=_FIRST_JOB,
                timestamp_ns=1_120_000_000,
                status_code=202,
                duration_ms=120.0,
                retry_after_seconds=2,
            ),
            (
                "worker | provider_request_event "
                f"job_id={_FIRST_JOB} provider=tmdb provider_event=dispatch "
                "provider_client_id=not-a-client-id request_sequence=not-a-number "
                "dispatched_at_ns=10"
            ),
            (
                "worker | textify_adapter_event "
                f"code=transcription_capacity_exceeded job_id={_SECOND_JOB} "
                "operation=textify_adapter reason=admission_rejected stage=transcription"
            ),
            (
                "worker | textify_adapter_event "
                f"code=SENTINEL_CAPABILITY_LINK job_id={_FIRST_JOB} "
                "operation=textify_adapter reason=admission_rejected stage=transcription"
            ),
        )
    )

    evidence = parse_compose_provider_evidence(raw_logs, {_FIRST_JOB, _SECOND_JOB})

    assert len(evidence.provider_events) == 2
    timing = evidence.paired_timings()
    assert len(timing) == 1
    assert timing[0].job_id == _FIRST_JOB
    assert timing[0].provider == "textify"
    assert timing[0].duration_ms == 120.0
    assert timing[0].retry_after_seconds == 2
    assert evidence.capacity_rejections == (_SECOND_JOB,)
    rendered_evidence = repr(evidence)
    for private_value in _PRIVATE_SENTINELS:
        assert private_value not in rendered_evidence


def test_parser_aggregates_provider_timing_status_rate_and_cache_evidence() -> None:
    """Aggregate only observed status, timing, and dispatch-count telemetry."""
    raw_logs = "\n".join(
        (
            _provider_line(
                provider="tmdb",
                event="dispatch",
                client_id="b" * 32,
                sequence=1,
                job_id=_FIRST_JOB,
                timestamp_ns=0,
            ),
            _provider_line(
                provider="tmdb",
                event="dispatch",
                client_id="b" * 32,
                sequence=2,
                job_id=_FIRST_JOB,
                timestamp_ns=200_000_000,
            ),
            _provider_line(
                provider="tmdb",
                event="dispatch",
                client_id="b" * 32,
                sequence=3,
                job_id=_SECOND_JOB,
                timestamp_ns=900_000_000,
            ),
            _provider_line(
                provider="tmdb",
                event="dispatch",
                client_id="b" * 32,
                sequence=4,
                job_id=_SECOND_JOB,
                timestamp_ns=1_100_000_000,
            ),
            _provider_line(
                provider="spotify",
                event="dispatch",
                client_id="c" * 32,
                sequence=1,
                job_id=_FIRST_JOB,
                timestamp_ns=2_000_000_000,
            ),
            _provider_line(
                provider="spotify",
                event="response",
                client_id="c" * 32,
                sequence=1,
                job_id=_FIRST_JOB,
                timestamp_ns=2_500_000_000,
                status_code=429,
                duration_ms=500.0,
                retry_after_seconds=1,
            ),
            _provider_line(
                provider="openai",
                event="dispatch",
                client_id="d" * 32,
                sequence=1,
                job_id=_SECOND_JOB,
                timestamp_ns=3_000_000_000,
            ),
            _provider_line(
                provider="openai",
                event="response",
                client_id="d" * 32,
                sequence=1,
                job_id=_SECOND_JOB,
                timestamp_ns=3_300_000_000,
                status_code=503,
                duration_ms=300.0,
            ),
            _provider_line(
                provider="open_library",
                event="dispatch",
                client_id="e" * 32,
                sequence=1,
                job_id=_FIRST_JOB,
                timestamp_ns=4_000_000_000,
            ),
            _provider_line(
                provider="open_library",
                event="dispatch",
                client_id="e" * 32,
                sequence=2,
                job_id=_SECOND_JOB,
                timestamp_ns=4_500_000_000,
            ),
            _provider_line(
                provider="open_library",
                event="dispatch",
                client_id="e" * 32,
                sequence=3,
                job_id=_FIRST_JOB,
                timestamp_ns=6_000_000_000,
            ),
            _provider_line(
                provider="textify",
                event="dispatch",
                client_id="f" * 32,
                sequence=1,
                job_id=_FIRST_JOB,
                timestamp_ns=7_000_000_000,
            ),
            _provider_line(
                provider="deepseek",
                event="dispatch",
                client_id="g" * 32,
                sequence=1,
                job_id=_SECOND_JOB,
                timestamp_ns=7_100_000_000,
            ),
            _provider_line(
                provider="tmdb",
                event="dispatch",
                client_id="a" * 32,
                sequence=1,
                job_id=_REPEAT_FIRST_JOB,
                timestamp_ns=8_000_000_000,
            ),
            _provider_line(
                provider="tmdb",
                event="dispatch",
                client_id="b" * 32,
                sequence=1,
                job_id=_REPEAT_SECOND_JOB,
                timestamp_ns=8_100_000_000,
            ),
        )
    )

    evidence = parse_compose_provider_evidence(
        raw_logs,
        {_FIRST_JOB, _SECOND_JOB, _REPEAT_FIRST_JOB, _REPEAT_SECOND_JOB},
    )

    assert evidence.max_dispatches_in_one_second("tmdb") == 3
    assert evidence.response_status_counts("spotify") == {429: 1}
    assert evidence.response_status_counts("openai") == {503: 1}
    assert evidence.dispatch_gaps_by_client("open_library") == {"e" * 32: (0.5, 1.5)}
    assert evidence.client_job_ids("open_library") == {"e" * 32: {_FIRST_JOB, _SECOND_JOB}}

    deltas = evidence.cache_reuse_dispatch_deltas(
        (_FIRST_JOB, _SECOND_JOB),
        (_REPEAT_FIRST_JOB, _REPEAT_SECOND_JOB),
    )
    first_repeat_tmdb = next(
        delta for delta in deltas if delta.first_job_id == _FIRST_JOB and delta.provider == "tmdb"
    )
    second_repeat_textify = next(
        delta
        for delta in deltas
        if delta.first_job_id == _SECOND_JOB and delta.provider == "textify"
    )
    assert (first_repeat_tmdb.first_dispatch_count, first_repeat_tmdb.repeat_dispatch_count) == (
        2,
        1,
    )
    assert (
        second_repeat_textify.first_dispatch_count,
        second_repeat_textify.repeat_dispatch_count,
    ) == (
        0,
        0,
    )
