"""SurgeString: unified "string-as-context" mechanism core (exp17).

A small, drop-in package that wires the complete mechanism loop:

    user message -> [fast context string + slow L3 black-box string + behaviour head]
                 -> continuous readout (soft-prefix slots) -> frozen Qwen reply
                 -> write user+assistant back into fast/slow states
                 -> persist / restart -> next turn
    with deterministic crisis-safety guard, runtime no-grad guard and parameter ledger.

Status (2026-12-18): complete *mechanism skeleton + interfaces + mock-verified loop*.
The fast readout can load exp13/exp15 MS-Ctx checkpoints (trained); the slow L3 and
behaviour head ship with explicitly-marked untrained/rule placeholders and adapters for
exp19/exp18 checkpoints.  No Qwen weights are trained; runtime is forward-only.
"""
__version__ = "exp17.string_core.v1"

from .config import StringConfig, SYS_PROMPT, DEFAULT_FAST_CKPT  # noqa: E402,F401
from .engine import StringEngine  # noqa: E402,F401
