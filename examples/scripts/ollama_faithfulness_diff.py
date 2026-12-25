#!/usr/bin/env python3
"""Thin wrapper for `cogcore diff` — side-by-side strict-RAG faithfulness diff.

Install once and run `cogcore diff` from anywhere without cloning the repo:
  pip install git+https://github.com/cogcore-org/cognitive-core.git
  cogcore diff
"""

from __future__ import annotations

import sys

from cogcore.runtime.diff import (
    DEFAULT_CASES,
    STRICT_RAG_SYSTEM_PROMPT,
    format_diff_table,
    main,
    run_diff_cli,
    score_case,
    strip_think_blocks,
)

__all__ = [
    "DEFAULT_CASES",
    "STRICT_RAG_SYSTEM_PROMPT",
    "format_diff_table",
    "main",
    "run_diff_cli",
    "score_case",
    "strip_think_blocks",
]

if __name__ == "__main__":
    sys.exit(main())
