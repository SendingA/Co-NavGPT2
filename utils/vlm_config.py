"""Small, dependency-free configuration layer for the shared VLM client.

Only explicitly allowlisted settings are loaded. The local file is data, not
a shell script; there is no variable expansion or command execution.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import re
import shlex
from typing import Optional
from urllib.parse import urlsplit, urlunsplit


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_KEYS = frozenset({
    "OPENAI_API_KEY", "OPENAI_BASE_URL", "CONAV_VLM_MODEL",
    "CONAV_VLM_TIMEOUT_SECONDS",
    "CONAV_VLM_API", "CONAV_VLM_REASONING_EFFORT", "CONAV_VLM_MAX_OUTPUT_TOKENS",
})


class VLMConfigurationError(ValueError):
    """A local configuration error; messages must not contain credentials."""


@dataclass(frozen=True)
class VLMSettings:
    api_key: str = field(repr=False)
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o"
    timeout_seconds: float = 60.0
    api_mode: str = "chat_completions"
    reasoning_effort: Optional[str] = None
    max_output_tokens: int = 300


def load_vlm_environment(env_file=None, environ=None):
    """Load missing allowlisted values from the project-local credential file.

    Explicit process environment values, including empty values, take priority.
    An absent default file is fine for non-GPT runs; an explicitly requested
    file must exist. No file is loaded automatically on module import.
    """
    environ = os.environ if environ is None else environ
    selected = env_file if env_file is not None else environ.get("CONAV_VLM_ENV_FILE")
    path = Path(selected).expanduser() if selected else PROJECT_ROOT / ".env.vlm"
    if not path.is_file():
        if selected:
            raise VLMConfigurationError("The explicitly selected VLM configuration file does not exist")
        return path
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        raise VLMConfigurationError("Cannot read the VLM configuration file") from None
    values = {}
    for number, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        name, separator, raw = line.partition("=")
        name = name.strip()
        if name not in CONFIG_KEYS or name in environ:
            continue
        if not separator:
            raise VLMConfigurationError(f"Invalid VLM setting on line {number}")
        try:
            parts = shlex.split(raw, comments=True, posix=True)
        except ValueError:
            raise VLMConfigurationError(f"Invalid VLM setting on line {number}") from None
        if len(parts) > 1:
            raise VLMConfigurationError(f"Quote whitespace in the VLM setting on line {number}")
        values[name] = parts[0] if parts else ""
    for name, value in values.items():
        environ.setdefault(name, value)
    return path


def _normalise_base_url(value):
    try:
        parsed = urlsplit(value.strip())
        port = parsed.port
        del port
    except ValueError:
        raise VLMConfigurationError("OPENAI_BASE_URL is not a valid endpoint URL") from None
    local_http = parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1", "::1")
    if (not parsed.hostname or (parsed.scheme != "https" and not local_http)
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment):
        raise VLMConfigurationError("OPENAI_BASE_URL requires HTTPS without credentials, query or fragment (local HTTP is allowed)")
    path = parsed.path.rstrip("/") or "/v1"
    if path.endswith("/chat/completions"):
        raise VLMConfigurationError("OPENAI_BASE_URL must be an API root, not a chat/completions URL")
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def get_vlm_settings(env_file=None, environ=None, require_api_key=True):
    environ = os.environ if environ is None else environ
    load_vlm_environment(env_file, environ)
    key = environ.get("OPENAI_API_KEY", "").strip()
    if require_api_key and not key:
        raise VLMConfigurationError("Set OPENAI_API_KEY in the environment or the ignored project .env.vlm file")
    model = environ.get("CONAV_VLM_MODEL", "gpt-4o").strip()
    if not model:
        raise VLMConfigurationError("CONAV_VLM_MODEL must not be empty")
    try:
        timeout = float(environ.get("CONAV_VLM_TIMEOUT_SECONDS", "60"))
    except ValueError:
        raise VLMConfigurationError("CONAV_VLM_TIMEOUT_SECONDS must be a finite positive number") from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise VLMConfigurationError("CONAV_VLM_TIMEOUT_SECONDS must be a finite positive number")
    api_mode = environ.get("CONAV_VLM_API", "chat_completions").strip()
    if api_mode not in ("chat_completions", "responses"):
        raise VLMConfigurationError("CONAV_VLM_API must be chat_completions or responses")
    effort = environ.get("CONAV_VLM_REASONING_EFFORT", "").strip() or None
    if effort not in (None, "none", "low", "medium", "high", "xhigh", "max"):
        raise VLMConfigurationError("CONAV_VLM_REASONING_EFFORT is not supported")
    if model == "gpt-6.1-sol" and effort == "none":
        raise VLMConfigurationError("gpt-6.1-sol requires reasoning; use low instead of none")
    try:
        output_tokens = int(environ.get("CONAV_VLM_MAX_OUTPUT_TOKENS", "300"))
    except ValueError:
        raise VLMConfigurationError("CONAV_VLM_MAX_OUTPUT_TOKENS must be a positive integer") from None
    if output_tokens <= 0:
        raise VLMConfigurationError("CONAV_VLM_MAX_OUTPUT_TOKENS must be a positive integer")
    return VLMSettings(
        api_key=key,
        base_url=_normalise_base_url(environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")),
        model=model,
        timeout_seconds=timeout,
        api_mode=api_mode,
        reasoning_effort=effort,
        max_output_tokens=output_tokens,
    )


def redact_vlm_secrets(value, environ=None):
    """Scrub credentials if an upstream error echoes an Authorization value."""
    environ = os.environ if environ is None else environ
    if isinstance(value, str):
        key = environ.get("OPENAI_API_KEY", "")
        for candidate in (key, key.strip()):
            if candidate:
                value = value.replace(candidate, "[REDACTED]")
        return re.sub(r"sk-[A-Za-z0-9_-]{12,}", "[REDACTED]", value)
    if isinstance(value, dict):
        return {key: redact_vlm_secrets(item, environ) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_vlm_secrets(item, environ) for item in value]
    return value
