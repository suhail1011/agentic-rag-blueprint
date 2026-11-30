"""Optional tracing with Pydantic Logfire (OpenTelemetry). A no-op unless logfire is installed and configured."""

from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)


def setup_tracing(service_name: str = "agentic-rag") -> bool:
    """Instrument Pydantic AI (and httpx) when ``LOGFIRE_TOKEN`` is set. Returns True if tracing is on."""
    if not os.getenv("LOGFIRE_TOKEN"):
        return False
    try:
        import logfire
    except ImportError:
        log.warning(
            "LOGFIRE_TOKEN is set but logfire is not installed: pip install 'agentic-rag-blueprint[observability]'"
        )
        return False
    logfire.configure(service_name=service_name, send_to_logfire="if-token-present")
    logfire.instrument_pydantic_ai()
    logfire.instrument_httpx()
    return True
