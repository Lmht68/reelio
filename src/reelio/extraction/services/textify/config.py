"""Textify configuration."""

from urllib.parse import urlparse

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class TextifyConfig(BaseSettings):
    """Validate private Textify HTTP and bounded retry settings."""

    model_config = SettingsConfigDict(
        env_prefix="REELIO_TEXTIFY_",
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
        validate_default=True,
    )

    origin: str = "http://textify:8182"
    request_timeout_seconds: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    admission_capacity_retry_budget_seconds: float = Field(
        default=10.0,
        gt=0,
        allow_inf_nan=False,
    )
    transport_retry_budget_seconds: float = Field(
        default=30.0,
        gt=0,
        allow_inf_nan=False,
    )
    result_retention_seconds: int = Field(default=2_592_000, ge=1)

    @field_validator("origin")
    @classmethod
    def _validate_origin(cls, origin: str) -> str:
        """Require one credential-free HTTP origin with no path or suffix.

        Args:
            origin: Configured Textify endpoint.

        Returns:
            The unmodified valid origin.

        Raises:
            ValueError: If the endpoint is not an absolute HTTP(S) origin.
        """
        endpoint = urlparse(origin)
        if (
            endpoint.scheme not in {"http", "https"}
            or endpoint.hostname is None
            or endpoint.username is not None
            or endpoint.password is not None
            or endpoint.path not in {"", "/"}
            or endpoint.params
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError(
                "Textify origin must be an absolute credential-free http or https origin"
            )
        try:
            port = endpoint.port
        except ValueError as exc:
            raise ValueError("Textify origin must contain a valid port") from exc
        if port is not None and not 1 <= port <= 65_535:
            raise ValueError("Textify origin must contain a valid port")
        return origin
