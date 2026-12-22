"""WP3: Deterministic, procedurally generated verifiable environments and strict verifiers."""

from cogcore.envs.protocol_strict import (
    StrictParsedAction,
    escape_evidence_text,
    format_safe_evidence,
    normalize_query_tokens,
    parse_strict_action,
)
from cogcore.envs.unified_env import UnifiedEnvRunner, UnifiedEpisodeItem, build_unified_suite
from cogcore.envs.verifier import RewardBreakdown, RewardConfig, grade_episode, stable_digest

__all__ = [
    "RewardBreakdown",
    "RewardConfig",
    "StrictParsedAction",
    "UnifiedEnvRunner",
    "UnifiedEpisodeItem",
    "build_unified_suite",
    "escape_evidence_text",
    "format_safe_evidence",
    "grade_episode",
    "normalize_query_tokens",
    "parse_strict_action",
    "stable_digest",
]
