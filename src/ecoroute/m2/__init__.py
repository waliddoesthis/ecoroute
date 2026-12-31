"""Milestone 2 "Proof": the pre-registered comparison (docs/m2-protocol.md, configs/m2.yaml)."""

from ecoroute.m2.schema import (
    OUTCOMES,
    PREREGISTERED,
    PREREGISTERED_SHA256,
    CallRecord,
    ConfigError,
    RecordError,
    ScoreRecord,
    Usage,
    endpoint_verdict,
    load_config,
    overall_verdict,
    require_run_ready,
    run_blockers,
    select_reference,
    verdict,
)

__all__ = [
    "OUTCOMES",
    "PREREGISTERED",
    "PREREGISTERED_SHA256",
    "CallRecord",
    "ConfigError",
    "RecordError",
    "ScoreRecord",
    "Usage",
    "endpoint_verdict",
    "load_config",
    "overall_verdict",
    "require_run_ready",
    "run_blockers",
    "select_reference",
    "verdict",
]
