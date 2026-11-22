"""Allowlisted telemetry for the temporary synchronous extraction endpoint."""

import re

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_CALLER_LABEL_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_UNIDENTIFIED_CALLER = "unidentified"


class CompatibilityTelemetryConfig(BaseSettings):
    """Validate and classify safe synchronous compatibility caller labels."""

    model_config = SettingsConfigDict(
        env_prefix="REELIO_COMPATIBILITY_",
        env_file=".env",
        extra="ignore",
    )

    caller_allowlist: frozenset[str] = Field(default_factory=frozenset)

    @field_validator("caller_allowlist")
    @classmethod
    def _validate_caller_allowlist(cls, caller_allowlist: frozenset[str]) -> frozenset[str]:
        """Require bounded, non-sensitive operational caller labels.

        Args:
            caller_allowlist: Configured compatibility caller labels.

        Returns:
            The validated set of caller labels.

        Raises:
            ValueError: If any caller label is not a bounded operational identifier.
        """
        if any(_CALLER_LABEL_PATTERN.fullmatch(label) is None for label in caller_allowlist):
            raise ValueError("caller labels must match ^[a-z0-9][a-z0-9_-]{0,63}$")
        return caller_allowlist

    def classify_caller(self, submitted_label: str | None) -> str:
        """Return only an allowlisted label or the safe unidentified bucket.

        Args:
            submitted_label: Optional raw request-header label.

        Returns:
            The exact allowlisted label or ``unidentified``.
        """
        if submitted_label in self.caller_allowlist:
            return submitted_label
        return _UNIDENTIFIED_CALLER
