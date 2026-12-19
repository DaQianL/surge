"""SurgeString v2 — "拟人弦 v2" (humanlike string) product integration package.

This package is the product-side glue for two independently trained/validated modules:

  * ``fast_recall.py`` (fast-scale-v2): F1d/F2a/hybrid recall over dialogue history →
    a bounded ``【记忆】...`` text block (facts) inserted into the humanlike prompt.
    Fast = content only; pure CPU at runtime; never drives tone / FiLM.
  * ``tone_film.py`` (slow-scale): slow black-box state (run6 768-d h / c) → slow+FiLM
    v3a adapter (L12+L16, beta=0.25, 942,464 params) attached as forward hooks on the
    caller's already-loaded frozen Qwen during generation only.

Product engine (this package): static behavior3-style Chinese system prompt +
optional ``【记忆】`` block + recent 2–4 turns raw dialogue + current message; single
frozen Qwen runtime (no second Qwen, no LoRA, no training, no backward); existing
deterministic product safety guards reused unchanged; fallback to base generation if
fast/tone assets are missing or disabled.

The legacy ``surge_string`` package (exp17 fast+slow+behavior soft-prefix / ``--string``)
is NOT touched by this package.
"""
__version__ = "humanlike.v2.product.2026-12-19"

from .config import HumanlikeConfig, build_system_prompt, PROFILE_NAMES, DEFAULT_SYSTEM_PROMPT  # noqa: F401
