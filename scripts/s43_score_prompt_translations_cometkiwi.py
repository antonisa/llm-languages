#!/usr/bin/env python3
"""Active entry point for the rebuttal's COMETKiwi prompt-QE scoring.

The original scoring implementation and prompt-level outputs were retained
during repository cleanup under ``_archived_``. This wrapper exposes that
implementation from the active script surface and updates its defaults to the
current repository layout. Run it on an allocated GPU node.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = ROOT / "_archived_" / "scripts" / "score_template_translations_cometkiwi.py"


def main() -> int:
    spec = importlib.util.spec_from_file_location("rebuttal_cometkiwi_impl", IMPLEMENTATION)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load COMETKiwi implementation: {IMPLEMENTATION}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    module.DEFAULT_LEGACY_TEMPLATES = (
        ROOT / "_archived_" / "prompts" / "archive" / "templates_nllb600m_legacy_20260323.yaml"
    )
    module.DEFAULT_CURRENT_TEMPLATES = ROOT / "prompts" / "templates.yaml"
    module.DEFAULT_OUT_DIR = ROOT / "results" / "analysis" / "template_translation_qe"
    return int(module.main())


if __name__ == "__main__":
    raise SystemExit(main())
