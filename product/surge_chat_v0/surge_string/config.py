"""Configuration + shared constants for the exp17 StringCore prototype."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
import json

PACKAGE_DIR = Path(__file__).resolve().parent
EXP_ROOT = PACKAGE_DIR.parent
PROJECT_ROOT = EXP_ROOT.parent.parent
PRODUCT_ROOT = PROJECT_ROOT / "product" / "surge_chat_v0"
QWEN_MODEL_PATH = r"D:\models\qwen3.5-2b-official"

# Short neutral harness prompt shared by ALL evaluation conditions (A/C/D/...), so that
# comparisons isolate the context channel (same choice as exp13 / exp15).
SYS_PROMPT = (
    "你是一个真诚、自然的中文对话伙伴。请直接、简洁地回答用户；"
    "如果对话历史或上下文状态里提供了相关信息，请依据它回答，不要编造。"
)

DEFAULT_FAST_CKPT = str(EXP_ROOT / "checkpoints" / "msctx_d_exp13.pt")

# Budget contract copied from product/surge_chat_v0/surge_chat/param_budget.py.
TOTAL_LIMIT = 3_000_000_000
QWEN_OFFICIAL_PARAMS = 2_274_069_824
QWEN_RUNTIME_TEXT_EXPECTED = 1_881_825_088
QWEN_HEADROOM_PARAMS = TOTAL_LIMIT - QWEN_OFFICIAL_PARAMS  # 725,930,176


@dataclass
class StringConfig:
    # conversation / state
    hidden_size: int = 2048
    state_root: str = str(EXP_ROOT / "results" / "state")
    log_root: str = str(EXP_ROOT / "logs" / "sessions")
    conversation_id: str = "main"
    backend: str = "mock"                # mock | qwen
    mode: str = "string"                 # string (D) | history (A) | none (C)
    # readout / fusion
    n_slots: int = 16                    # 16 = 6 fast + 6 slow + 4 behaviour
    readout_mode: str = "full"           # full | fast_only | slow_only | behavior_only | no_behavior | none
    fast_enabled: bool = True
    slow_enabled: bool = True
    behavior_enabled: bool = True
    # checkpoints (None -> explicitly-marked untrained placeholder / rule driver)
    fast_checkpoint: str | None = DEFAULT_FAST_CKPT
    slow_checkpoint: str | None = None
    behavior_checkpoint: str | None = None
    behavior_mode: str = "rule"          # rule (placeholder driver) | ckpt (exp18) | off
    behavior_impl: str | None = None     # path to exp18 behavior_head.py (optional; vendored copy preferred)
    slow_impl: str | None = None         # path to exp19 slow_l3.py (optional; vendored copy preferred)
    slow_untrained_prefix: str = "zero"  # zero (default; gated until trained) | raw (diagnostic only)
    max_mem_tokens: int | None = None    # None -> use fast-checkpoint config (192 exp13 / 256 exp15)
    # prompt / generation
    system_prompt: str = SYS_PROMPT
    max_new_tokens: int = 128
    max_context_tokens: int = 8192
    seed: int = 20261218
    do_sample: bool = False
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    sentence_stop: bool = False
    # safety / guards
    safety_enabled: bool = True
    crisis_allow_state_writeback: bool = True
    runtime_guard: bool = True
    verify_param_hash: bool = True
    store_prompt: bool = True
    # state validation
    strict_state_fingerprint: bool = True
    # slow L3 placeholder sizes
    slow_dim: int = 48
    slow_scales: int = 8
    slow_tau_init: tuple = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
    # behaviour fusion projector (learnable offline, zero-init at runtime => no untrained noise)
    behavior_slots: int = 4
    behavior_feature_dim: int = 16
    behavior_hidden: int = 32
    behavior_slot_ckpt: str | None = None  # optional offline-trained BehaviorSlotProjector (16-slot full mode)
    # eval / logging
    tag: str = ""
    verbose: bool = True

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def copy(self, **updates) -> "StringConfig":
        d = self.as_dict()
        d.update(updates)
        return StringConfig(**d)

    @classmethod
    def from_json(cls, path: str | Path) -> "StringConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def to_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
