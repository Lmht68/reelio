"""Credential-free contract coverage for the local Compose deployment."""

import json
import os
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import pytest

_REPOSITORY_ROOT = Path(__file__).parents[1]
_COMPOSE_FILE = _REPOSITORY_ROOT / "compose.yaml"
_REQUIRED_ENVIRONMENT = {
    "REELIO_POSTGRES_DB": "reelio",
    "REELIO_POSTGRES_USER": "reelio",
    "REELIO_POSTGRES_PASSWORD": "url-safe-postgres-password",
    "REELIO_COORDINATION_HMAC_SECRET": "coordination-hmac-secret",
    "REELIO_ANONYMOUS_OWNER_HMAC_SECRET": "anonymous-owner-hmac-secret",
    "REELIO_CACHE_KEY_SECRET": "cache-key-secret",
    "REELIO_LLM_PROVIDER": "deepseek",
    "REELIO_TMDB_API_KEY": "tmdb-api-key",
    "REELIO_SPOTIFY_CLIENT_ID": "spotify-client-id",
    "REELIO_SPOTIFY_CLIENT_SECRET": "spotify-client-secret",
    "REELIO_OPEN_LIBRARY_CONTACT_EMAIL": "operator@example.invalid",
}

_MIGRATE_ENVIRONMENT = {"REELIO_COORDINATION_DATABASE_URL"}
_API_ENVIRONMENT = {
    "REELIO_COORDINATION_DATABASE_URL",
    "REELIO_ENVIRONMENT",
    "REELIO_LOG_LEVEL",
    "REELIO_ANONYMOUS_OWNER_HMAC_SECRET",
    "REELIO_EXTRACTION_ACTIVE_JOB_CAP",
    "REELIO_COMPATIBILITY_CALLER_ALLOWLIST",
}
_WORKER_ENVIRONMENT = {
    "REELIO_COORDINATION_DATABASE_URL",
    "REELIO_ENVIRONMENT",
    "REELIO_LOG_LEVEL",
    "REELIO_EXTRACTION_ACTIVE_JOB_CAP",
    "REELIO_COORDINATION_HMAC_SECRET",
    "REELIO_COORDINATION_RETENTION_SECONDS",
    "REELIO_CACHE_ENABLED",
    "REELIO_CACHE_REDIS_URL",
    "REELIO_CACHE_KEY_SECRET",
    "REELIO_TEXTIFY_ORIGIN",
    "REELIO_TEXTIFY_REQUEST_TIMEOUT_SECONDS",
    "REELIO_TEXTIFY_ADMISSION_CAPACITY_RETRY_BUDGET_SECONDS",
    "REELIO_TEXTIFY_TRANSPORT_RETRY_BUDGET_SECONDS",
    "REELIO_TEXTIFY_RESULT_RETENTION_SECONDS",
    "REELIO_LLM_PROVIDER",
    "REELIO_MAX_SOURCE_TITLE_CHARS",
    "REELIO_MAX_DESCRIPTION_CHARS",
    "REELIO_MAX_TRANSCRIPT_LANGUAGE_CHARS",
    "REELIO_MAX_TRANSCRIPT_CHARS",
    "REELIO_OPENAI_API_KEY",
    "REELIO_OPENAI_MODEL",
    "REELIO_OPENAI_REASONING_EFFORT",
    "REELIO_OPENAI_REQUEST_TIMEOUT_SECONDS",
    "REELIO_OPENAI_MAX_OUTPUT_TOKENS",
    "REELIO_OPENAI_MAX_RETRIES",
    "REELIO_DEEPSEEK_API_KEY",
    "REELIO_DEEPSEEK_BASE_URL",
    "REELIO_DEEPSEEK_MODEL",
    "REELIO_DEEPSEEK_REQUEST_TIMEOUT_SECONDS",
    "REELIO_DEEPSEEK_TEMPERATURE",
    "REELIO_DEEPSEEK_MAX_OUTPUT_TOKENS",
    "REELIO_DEEPSEEK_MAX_RETRIES",
    "REELIO_TMDB_API_KEY",
    "REELIO_TMDB_BASE_URL",
    "REELIO_TMDB_IMAGE_BASE_URL",
    "REELIO_TMDB_REQUEST_TIMEOUT_SECONDS",
    "REELIO_SPOTIFY_CLIENT_ID",
    "REELIO_SPOTIFY_CLIENT_SECRET",
    "REELIO_SPOTIFY_DEFAULT_MARKET",
    "REELIO_SPOTIFY_BASE_URL",
    "REELIO_SPOTIFY_TOKEN_URL",
    "REELIO_SPOTIFY_REQUEST_TIMEOUT_SECONDS",
    "REELIO_SPOTIFY_TOKEN_EXPIRY_SKEW_SECONDS",
    "REELIO_OPEN_LIBRARY_CONTACT_EMAIL",
    "REELIO_OPEN_LIBRARY_BASE_URL",
    "REELIO_OPEN_LIBRARY_REQUEST_TIMEOUT_SECONDS",
    "REELIO_OPEN_LIBRARY_REQUESTS_PER_SECOND",
    "REELIO_EXTRACTION_WORKER_CONCURRENCY",
    "REELIO_EXTRACTION_LEASE_LIFETIME_SECONDS",
    "REELIO_EXTRACTION_HEARTBEAT_INTERVAL_SECONDS",
    "REELIO_EXTRACTION_WORKER_POLL_INTERVAL_SECONDS",
}
_WORKER_ONLY_ENVIRONMENT = _WORKER_ENVIRONMENT - {
    "REELIO_COORDINATION_DATABASE_URL",
    "REELIO_ENVIRONMENT",
    "REELIO_LOG_LEVEL",
    "REELIO_EXTRACTION_ACTIVE_JOB_CAP",
}


def _compose_is_available() -> bool:
    """Return whether the local Docker Compose CLI can render configurations."""
    if shutil.which("docker") is None:
        return False

    completed = subprocess.run(
        ["docker", "compose", "version"],
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0


_COMPOSE_IS_AVAILABLE = _compose_is_available()
pytestmark = [
    pytest.mark.compose,
    pytest.mark.skipif(
        not _COMPOSE_IS_AVAILABLE,
        reason="Docker Compose CLI is unavailable",
    ),
]


def _render_compose(overrides: Mapping[str, str] | None = None) -> dict[str, object]:
    """Render Compose JSON with sentinel inputs isolated from host credentials."""
    environment_values = dict(_REQUIRED_ENVIRONMENT)
    if overrides is not None:
        environment_values.update(overrides)

    process_environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("REELIO_") and name not in {"COMPOSE_FILE", "COMPOSE_ENV_FILES"}
    }
    with TemporaryDirectory() as directory:
        environment_file = Path(directory) / ".env"
        environment_file.write_text(
            "".join(f"{name}={value}\n" for name, value in environment_values.items()),
            encoding="utf-8",
        )
        completed = subprocess.run(
            [
                "docker",
                "compose",
                "--project-directory",
                str(_REPOSITORY_ROOT),
                "--env-file",
                str(environment_file),
                "-f",
                str(_COMPOSE_FILE),
                "config",
                "--format",
                "json",
            ],
            check=False,
            capture_output=True,
            text=True,
            cwd=_REPOSITORY_ROOT,
            env=process_environment,
        )

    if completed.returncode != 0:
        pytest.fail(f"docker compose config failed: {completed.stderr}")

    rendered = cast(object, json.loads(completed.stdout))
    assert isinstance(rendered, dict)
    return cast(dict[str, object], rendered)


def _compose_config(
    environment_values: Mapping[str, str],
) -> subprocess.CompletedProcess[str]:
    """Run Compose configuration with selected sentinel variables omitted."""
    process_environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("REELIO_") and name not in {"COMPOSE_FILE", "COMPOSE_ENV_FILES"}
    }
    with TemporaryDirectory() as directory:
        environment_file = Path(directory) / ".env"
        environment_file.write_text(
            "".join(f"{name}={value}\n" for name, value in environment_values.items()),
            encoding="utf-8",
        )
        return subprocess.run(
            [
                "docker",
                "compose",
                "--project-directory",
                str(_REPOSITORY_ROOT),
                "--env-file",
                str(environment_file),
                "-f",
                str(_COMPOSE_FILE),
                "config",
                "--format",
                "json",
            ],
            check=False,
            capture_output=True,
            text=True,
            cwd=_REPOSITORY_ROOT,
            env=process_environment,
        )


def _service(rendered: Mapping[str, object], service_name: str) -> dict[str, object]:
    """Return one rendered service after verifying the Compose document shape."""
    services = rendered["services"]
    assert isinstance(services, dict)
    service = services[service_name]
    assert isinstance(service, dict)
    return cast(dict[str, object], service)


def _healthcheck(service: Mapping[str, object]) -> dict[str, object]:
    """Return a service healthcheck after verifying its rendered shape."""
    healthcheck = service["healthcheck"]
    assert isinstance(healthcheck, dict)
    return cast(dict[str, object], healthcheck)


def _depends_on(service: Mapping[str, object], dependency: str, condition: str) -> None:
    """Require one health or completion gate in rendered Compose dependencies."""
    dependencies = service["depends_on"]
    assert isinstance(dependencies, dict)
    dependency_config = dependencies[dependency]
    assert isinstance(dependency_config, dict)
    assert dependency_config["condition"] == condition


def _assert_loopback_api_port(service: Mapping[str, object], published_port: int) -> None:
    """Require the sole API publication to target loopback and container port 8181."""
    ports = service["ports"]
    assert isinstance(ports, list)
    assert len(ports) == 1
    port = ports[0]
    if isinstance(port, str):
        assert port == f"127.0.0.1:{published_port}:8181"
        return

    assert isinstance(port, dict)
    assert port["host_ip"] == "127.0.0.1"
    assert port["published"] == str(published_port)
    assert port["target"] == 8181


def _assert_postgres_data_mount(service: Mapping[str, object]) -> None:
    """Require PostgreSQL's explicit named-volume data mount."""
    volumes = service["volumes"]
    assert isinstance(volumes, list)
    assert len(volumes) == 1
    volume = volumes[0]
    if isinstance(volume, str):
        assert volume == "postgres-data:/var/lib/postgresql/data"
        return

    assert isinstance(volume, dict)
    assert volume["source"] == "postgres-data"
    assert volume["target"] == "/var/lib/postgresql/data"
    assert volume["type"] == "volume"


def test_compose_renders_local_deployment_contract() -> None:
    """Render the complete private local deployment without real credentials."""
    rendered = _render_compose()

    services = rendered["services"]
    assert isinstance(services, dict)
    assert set(services) == {"api", "migrate", "postgres", "redis", "worker"}

    api = _service(rendered, "api")
    migrate = _service(rendered, "migrate")
    postgres = _service(rendered, "postgres")
    redis = _service(rendered, "redis")
    worker = _service(rendered, "worker")

    for service in (api, migrate, worker):
        build = service["build"]
        assert isinstance(build, dict)
        assert Path(cast(str, build["context"])).resolve() == _REPOSITORY_ROOT
        assert service["image"] == "reelio:local"

    assert migrate["command"] == ["alembic", "upgrade", "head"]
    assert migrate["restart"] == "no"
    _depends_on(migrate, "postgres", "service_healthy")
    migrate_environment = migrate["environment"]
    assert isinstance(migrate_environment, dict)
    assert set(migrate_environment) == _MIGRATE_ENVIRONMENT
    assert migrate_environment["REELIO_COORDINATION_DATABASE_URL"] == (
        "postgresql+asyncpg://reelio:url-safe-postgres-password@postgres:5432/reelio"
    )

    assert api["restart"] == "unless-stopped"
    assert api["command"] is None
    assert "healthcheck" not in api
    _depends_on(api, "postgres", "service_healthy")
    _depends_on(api, "migrate", "service_completed_successfully")
    api_dependencies = api["depends_on"]
    assert isinstance(api_dependencies, dict)
    assert "redis" not in api_dependencies
    _assert_loopback_api_port(api, 8181)
    api_networks = api["networks"]
    assert isinstance(api_networks, dict)
    assert set(api_networks) == {"default"}
    api_environment = api["environment"]
    assert isinstance(api_environment, dict)
    assert set(api_environment) == _API_ENVIRONMENT
    assert not set(api_environment) & _WORKER_ONLY_ENVIRONMENT
    assert api_environment["REELIO_COORDINATION_DATABASE_URL"] == (
        "postgresql+asyncpg://reelio:url-safe-postgres-password@postgres:5432/reelio"
    )
    assert api_environment["REELIO_ENVIRONMENT"] == "local"
    assert api_environment["REELIO_LOG_LEVEL"] == "INFO"
    assert api_environment["REELIO_ANONYMOUS_OWNER_HMAC_SECRET"] == ("anonymous-owner-hmac-secret")
    assert api_environment["REELIO_EXTRACTION_ACTIVE_JOB_CAP"] == "10"
    assert api_environment["REELIO_COMPATIBILITY_CALLER_ALLOWLIST"] == "[]"

    assert worker["command"] == ["reelio-worker"]
    assert worker["restart"] == "unless-stopped"
    assert "deploy" not in worker
    _depends_on(worker, "postgres", "service_healthy")
    _depends_on(worker, "migrate", "service_completed_successfully")
    worker_dependencies = worker["depends_on"]
    assert isinstance(worker_dependencies, dict)
    assert "redis" not in worker_dependencies
    worker_networks = worker["networks"]
    assert isinstance(worker_networks, dict)
    assert set(worker_networks) == {"default", "reelio-textify"}
    assert not worker.get("ports")
    worker_environment = worker["environment"]
    assert isinstance(worker_environment, dict)
    assert set(worker_environment) == _WORKER_ENVIRONMENT
    assert "REELIO_ANONYMOUS_OWNER_HMAC_SECRET" not in worker_environment
    assert worker_environment["REELIO_COORDINATION_DATABASE_URL"] == (
        "postgresql+asyncpg://reelio:url-safe-postgres-password@postgres:5432/reelio"
    )
    assert worker_environment["REELIO_COORDINATION_HMAC_SECRET"] == ("coordination-hmac-secret")
    assert worker_environment["REELIO_CACHE_REDIS_URL"] == "redis://redis:6379/0"
    assert worker_environment["REELIO_TEXTIFY_ORIGIN"] == "http://textify:8182"
    assert worker_environment["REELIO_EXTRACTION_WORKER_CONCURRENCY"] == "2"
    worker_healthcheck = _healthcheck(worker)
    worker_healthcheck_test = worker_healthcheck["test"]
    assert isinstance(worker_healthcheck_test, list)
    assert all(isinstance(argument, str) for argument in worker_healthcheck_test)
    worker_healthcheck_command = cast(list[str], worker_healthcheck_test)
    assert worker_healthcheck_command[0:2] == ["CMD", "python"]
    assert any("reelio-worker" in argument for argument in worker_healthcheck_command)

    assert (
        postgres["image"]
        == "postgres@sha256:d74eeac9a635390a49bc21bd49fccd973de707e2a53a76ac49b552b8712ec46f"
    )
    assert postgres["restart"] == "unless-stopped"
    assert not postgres.get("ports")
    _assert_postgres_data_mount(postgres)
    postgres_healthcheck = _healthcheck(postgres)
    assert postgres_healthcheck["test"] == [
        "CMD-SHELL",
        "pg_isready -U $${POSTGRES_USER} -d $${POSTGRES_DB}",
    ]
    assert postgres_healthcheck["interval"] == "10s"
    assert postgres_healthcheck["timeout"] == "5s"
    assert postgres_healthcheck["retries"] == 5
    assert postgres_healthcheck["start_period"] == "30s"

    assert redis["restart"] == "unless-stopped"
    assert not redis.get("ports")
    assert not redis.get("volumes")
    assert "mem_limit" not in redis
    assert redis["command"] == [
        "redis-server",
        "--maxmemory",
        "512mb",
        "--maxmemory-policy",
        "allkeys-lfu",
        "--save",
        "",
        "--appendonly",
        "no",
    ]
    redis_healthcheck = _healthcheck(redis)
    assert redis_healthcheck["test"] == ["CMD", "redis-cli", "ping"]
    assert redis_healthcheck["interval"] == "10s"
    assert redis_healthcheck["timeout"] == "5s"
    assert redis_healthcheck["retries"] == 5
    assert redis_healthcheck["start_period"] == "5s"
    for private_service in (postgres, redis, migrate):
        private_networks = private_service.get("networks", {})
        assert isinstance(private_networks, dict)
        assert "reelio-textify" not in private_networks
    for service in (migrate, postgres, redis, worker):
        assert not service.get("ports")
    for service in (api, migrate, redis, worker):
        assert not service.get("volumes")

    networks = rendered["networks"]
    assert isinstance(networks, dict)
    textify_network = networks["reelio-textify"]
    assert isinstance(textify_network, dict)
    assert textify_network["external"] is True
    assert textify_network["name"] == "reelio-textify"

    volumes = rendered["volumes"]
    assert isinstance(volumes, dict)
    postgres_data = volumes["postgres-data"]
    assert isinstance(postgres_data, dict)
    assert postgres_data["name"] == "reelio-postgres-data"


def test_compose_renders_api_host_port_and_image_tag_overrides() -> None:
    """Render loopback publication and a retained image tag selected for rollback."""
    rendered = _render_compose(
        {
            "REELIO_API_HOST_PORT": "18181",
            "REELIO_IMAGE_TAG": "previous-release",
        }
    )

    _assert_loopback_api_port(_service(rendered, "api"), 18181)
    assert _service(rendered, "api")["image"] == "reelio:previous-release"
    assert _service(rendered, "migrate")["image"] == "reelio:previous-release"
    assert _service(rendered, "worker")["image"] == "reelio:previous-release"


@pytest.mark.parametrize("missing_name", _REQUIRED_ENVIRONMENT)
def test_compose_rejects_each_unconditional_required_variable(
    missing_name: str,
) -> None:
    """Reject Compose rendering when one unconditional variable is absent."""
    environment_values = {
        name: value for name, value in _REQUIRED_ENVIRONMENT.items() if name != missing_name
    }

    completed = _compose_config(environment_values)

    assert completed.returncode != 0
    assert missing_name in completed.stderr
