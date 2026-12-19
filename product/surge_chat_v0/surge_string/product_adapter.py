"""Drop-in adapter helpers for merging StringCore into product/surge_chat_v0.

Nothing here modifies the product; root can copy `surge_string/` into
`product/surge_chat_v0/surge_string/` and wire the four touchpoints described in
PRODUCT_INTEGRATION.md.  The helpers keep the product's existing record/state
shapes working (CLI, APP, history.jsonl, budget) while the string engine owns the
context channel.
"""
from __future__ import annotations

from pathlib import Path

from . import config as C
from .backends import MockStringBackend, ProductQwenBackend
from .engine import StringEngine
from .slow_l3 import default_slow_checkpoints
from .behavior_head import default_behavior_checkpoint


def _resolve(root: str | Path, p: str | None) -> str | None:
    if not p:
        return None
    pp = Path(p)
    return str(pp if pp.is_absolute() else (Path(root) / pp))


def build_string_config(product_cfg: dict, *, state_dir: str, conversation_id: str,
                        mock: bool = False, root: str | Path | None = None,
                        backend: str | None = None) -> C.StringConfig:
    """Map a product config (with a ``string_core`` block) to StringConfig.

    Product state for the string lives at ``<state_dir>/<conversation_id>/string_core/``
    (StringStateStore root = state_dir/conversation_id, conversation id = "string_core"),
    so legacy field state and the raw archive in ``<conv>/history.jsonl`` stay untouched.
    """
    root = Path(root or C.PRODUCT_ROOT)
    sc = dict(product_cfg.get("string_core") or {})
    slow = _resolve(root, sc.get("slow_checkpoint"))
    if not slow:
        slow_list = default_slow_checkpoints()
        slow = slow_list[0] if slow_list else None
    beh_mode = str(sc.get("behavior_mode", "rule"))
    beh_ckpt = _resolve(root, sc.get("behavior_checkpoint"))
    if beh_mode == "ckpt" and not beh_ckpt:
        beh_ckpt = default_behavior_checkpoint()
    fast_ckpt = _resolve(root, sc.get("fast_checkpoint"))
    if not fast_ckpt:
        fast_ckpt = str(C.DEFAULT_FAST_CKPT)
    sys_prompt = sc.get("system_prompt") or product_cfg.get("system_prompt") or C.SYS_PROMPT
    return C.StringConfig(
        backend=("mock" if mock else "qwen") if backend is None else backend,
        mode=str(sc.get("mode", "string")),
        readout_mode=str(sc.get("readout_mode", "full")),
        n_slots=int(sc.get("n_slots", 16)),
        behavior_mode=beh_mode, behavior_checkpoint=beh_ckpt,
        behavior_slot_ckpt=_resolve(root, sc.get("behavior_slot_ckpt")),
        fast_checkpoint=fast_ckpt, slow_checkpoint=slow,
        slow_untrained_prefix=str(sc.get("slow_untrained_prefix", "zero")),
        state_root=str(state_dir), conversation_id="string_core",
        log_root=str(Path(str(product_cfg.get("_logs_dir", C.EXP_ROOT / "logs"))) / "string_core"),
        max_mem_tokens=sc.get("max_mem_tokens"),
        system_prompt=sys_prompt,
        max_new_tokens=int(sc.get("max_new_tokens", product_cfg.get("model", {}).get("max_new_tokens", 128))),
        max_context_tokens=int(sc.get("max_context_tokens", product_cfg.get("context", {}).get("max_context_tokens", 8192))),
        seed=int(product_cfg.get("model", {}).get("seed", 20261218)),
        do_sample=bool(sc.get("do_sample", product_cfg.get("model", {}).get("do_sample", True))),
        temperature=float(sc.get("temperature", product_cfg.get("model", {}).get("temperature", 0.7))),
        top_p=float(sc.get("top_p", product_cfg.get("model", {}).get("top_p", 0.9))),
        repetition_penalty=float(sc.get("repetition_penalty", product_cfg.get("model", {}).get("repetition_penalty", 1.05))),
        sentence_stop=bool(sc.get("sentence_stop", product_cfg.get("model", {}).get("sentence_stop", True))),
        safety_enabled=bool(sc.get("safety_enabled", product_cfg.get("safety", {}).get("enabled", True))),
        crisis_allow_state_writeback=bool(sc.get("crisis_allow_state_writeback", True)),
        store_prompt=bool(sc.get("store_prompt", True)),
        # product ChatEngine already verifies frozen-Qwen param hashes before/after;
        # avoid a second full hash pass (external module hashes are still recorded).
        verify_param_hash=bool(sc.get("verify_param_hash", False)),
        runtime_guard=bool(sc.get("runtime_guard", True)),
        verbose=bool(sc.get("verbose", False)),
    )


def create_product_string_engine(product_cfg: dict, *, runtime=None, state_dir: str,
                                 conversation_id: str, mock: bool = False,
                                 root: str | Path | None = None, fresh: bool = False,
                                 log: bool = True) -> StringEngine:
    """Create a StringEngine wired to the product's existing frozen runtime.

    * real Qwen: wraps product ``runtime`` (no second Qwen load; backend.close() does
      not close the shared runtime, product ChatEngine still owns its lifecycle/hash);
    * mock: uses the deterministic MockStringBackend (no Qwen weights);
    * state: ``<state_dir>/<conversation_id>/string_core/``.
    """
    cfg = build_string_config(product_cfg, state_dir=state_dir, conversation_id=conversation_id,
                              mock=mock, root=root)
    if mock or runtime is None:
        backend = MockStringBackend(seed=cfg.seed) if (mock or runtime is None) else None
    else:
        backend = ProductQwenBackend(runtime=runtime, do_sample=cfg.do_sample,
                                     temperature=cfg.temperature, top_p=cfg.top_p,
                                     repetition_penalty=cfg.repetition_penalty,
                                     sentence_stop=cfg.sentence_stop, close_runtime=False)
    return StringEngine(cfg, backend=backend, fresh=fresh, log=log)


def map_turn_record(rec: dict, product_cfg: dict | None = None) -> dict:
    """Map a StringEngine turn record to the product ChatEngine record shape.

    Keeps the keys consumed by product CLI/APP/history/budget (`field`, `readout`,
    `context`, `timing`, `tendencies`, `safety`, `vram`, ...) and embeds the full
    string record under `string_core`.
    """
    t = rec.get("timing_ms", {})
    ro = rec.get("readout", {}) or {}
    b = rec.get("behavior", {}) or {}
    pr = rec.get("prompt", {}) or {}
    gen = rec.get("generation", {}) or {}
    st = rec.get("state", {}) or {}
    product_cfg = product_cfg or {}
    ctx_cfg = product_cfg.get("context", {}) or {}
    prompt_tokens = pr.get("prompt_tokens", gen.get("prompt_tokens"))
    gen_tokens = gen.get("gen_tokens")
    total_tokens = (
        (int(prompt_tokens) if prompt_tokens is not None else None)
        + (int(gen_tokens) if gen_tokens is not None else None)
        if (prompt_tokens is not None or gen_tokens is not None) else None
    )
    limit = pr.get("max_context_tokens", ctx_cfg.get("max_context_tokens"))
    out = {
        "turn": rec.get("turn"), "conversation_id": rec.get("conversation_id"), "ts": rec.get("ts"),
        "user": rec.get("user"), "assistant": rec.get("assistant"),
        "empty_generation": rec.get("empty_generation", False),
        "mock": rec.get("mock", False),
        "backend": "string_core",
        "mode": rec.get("mode"), "condition": rec.get("condition"),
        "field": {
            "name": "string_core", "kind": "fast+slow+behavior",
            "t_after": int(st.get("after", {}).get("turns_completed", 0)),
            "top": [], "matched": [], "note": "string-as-context: continuous state, no top-k field tokens",
            "state_sha256": st.get("state_sha256_after"),
            "fast": st.get("after", {}).get("fast"), "slow": st.get("after", {}).get("slow"),
        },
        "tendencies": {
            "policy": b.get("policy"), "policy_label_zh": b.get("policy_label_zh"),
            "tendencies": b.get("tendencies"), "source": b.get("source"),
            "trained": b.get("trained"), "prefix_gain": b.get("prefix_gain"),
            "directive_text": b.get("directive_text"),
            "safety_suspect": b.get("safety_suspect"),
            "note": "functional weak-label-inspired behaviour; not emotion truth",
        },
        "safety": rec.get("safety", {}),
        "readout": {
            "mode": ro.get("mode"), "k": ro.get("prefix_len", 0), "prefix_len": ro.get("prefix_len", 0),
            "n_slots": ro.get("n_slots", ro.get("prefix_len", 0)),
            "prefix_ids": [], "prefix_tokens": [],
            "prefix_sha256": ro.get("prefix_sha256"),
            "prefix_norm": ro.get("prefix_norm"), "slot_norms": ro.get("slot_norms"),
            "sources": ro.get("sources"), "slot_sources": ro.get("slot_sources"),
            "requested_n_slots": ro.get("requested_n_slots"), "head_used": False,
            "fast_gain": ro.get("fast_gain"), "delta_norm": 0.0, "text_hint": None,
            "behavior_policy": ro.get("behavior_policy"), "behavior_source": ro.get("behavior_source"),
            "skipped_zero_sources": ro.get("skipped_zero_sources", []),
            "notes": {"note": "continuous soft-prefix slots (fast/slow/behaviour); no token-id selection",
                      "layout": ro.get("requested_n_slots"),
                      "readout_notes": ro.get("notes", [])},
        },
        "context": {
            "prompt_tokens": prompt_tokens,
            "text_tokens": pr.get("text_tokens_actual", pr.get("text_tokens")),
            "gen_tokens": gen_tokens,
            "total_tokens": total_tokens,
            "prefix_len": pr.get("prefix_len", 0),
            "kept_history_turns": pr.get("history_turns_in_prompt", 0),
            "dropped_history_turns": pr.get("dropped_history_turns", 0),
            "history_turns_available": pr.get("history_turns_available", 0),
            "user_truncated": False, "history_in_prompt": pr.get("history_in_prompt", False),
            "leak_check": pr.get("leak_check"),
            "max_context_tokens": pr.get("max_context_tokens"),
            "limit": limit,
            "reserve_output_tokens": ctx_cfg.get("reserve_output_tokens"),
            "max_new_tokens_allowed": pr.get("max_new_tokens"),
            "prompt_tokens_planned": pr.get("prompt_tokens_planned"),
            "within_limit": (bool(total_tokens <= int(limit)) if (total_tokens is not None and limit is not None) else True),
            "text_truncated": False,
            "system_prompt_sha256": pr.get("system_prompt_sha256"),
        },
        "timing": {
            "field_ms": round(float(t.get("fast_readout", 0.0)) + float(t.get("slow_user", 0.0))
                              + float(t.get("slow_readout", 0.0)) + float(t.get("behavior", 0.0)), 2),
            "prompt_build_ms": t.get("prompt"), "first_token_s": gen.get("first_token_s"),
            "gen_s": gen.get("gen_s"), "gen_wall_ms": t.get("generate"),
            "tok_per_s": gen.get("tok_per_s"), "total_s": round(float(t.get("total", 0.0)) / 1000.0, 4),
            "string_timing_ms": t,
        },
        "vram": rec.get("vram", {}),
        "generation": gen,
        "runtime": {
            "mock": rec.get("mock", False), "engine": "surge_string.StringEngine",
            "mode": rec.get("mode"), "prefix_len": ro.get("prefix_len", 0),
        },
        "string_core": rec,
    }
    return out


def app_status(engine_state: dict) -> dict:
    """Compact, display-ready status for the APP panel (modules / trained flags / budget)."""
    b = engine_state.get("budget", {}) or {}
    ours = b.get("ours", {}) or {}
    mods = []
    for key, label in (("fast", "快弦 MS-Ctx"), ("slow", "慢弦 L3"), ("behavior", "行为/本能头")):
        info = engine_state.get(key, {}) or {}
        ck = info.get("checkpoint")
        if isinstance(ck, dict):
            ck_path = ck.get("path")
            ck_sha = ck.get("sha256") or info.get("checkpoint_sha256")
            ck_trained = ck.get("trained")
        elif isinstance(ck, str):
            ck_path, ck_sha, ck_trained = ck, info.get("checkpoint_sha256"), info.get("trained")
        else:
            ck_path, ck_sha, ck_trained = None, info.get("checkpoint_sha256"), info.get("trained")
        mods.append({
            "id": key, "label": label, "kind": info.get("kind"),
            "trained": bool(info.get("trained", False)),
            "param_count": int(info.get("param_count", 0) or 0),
            "note": (info.get("notes") or [None])[0],
            "checkpoint": ck_path,
            "checkpoint_sha256": ck_sha,
            "checkpoint_trained": ck_trained,
        })
    ro = engine_state.get("readout", {}) or {}
    return {
        "enabled": True,
        "mode": engine_state.get("mode"), "mock": engine_state.get("mock"),
        "turns_completed": engine_state.get("turns_completed"),
        "state_sha256": engine_state.get("state_sha256"),
        "state_dir": engine_state.get("state_dir"),
        "modules": mods,
        "readout": {"layout_full": ro.get("layout_full"), "trained": ro.get("trained"),
                    "note": "fast 6 + slow 6 + behaviour 4 = 16-slot budget; zero/untrained sources are skipped, not injected"},
        "budget": {
            "ours_params": ours.get("total_params"), "ours_modules": ours.get("modules"),
            "trained_flags": ours.get("trained_flags"),
            "qwen_official_frozen_params": b.get("qwen", {}).get("checkpoint_params"),
            "qwen_runtime_loaded_params": b.get("qwen", {}).get("runtime_loaded_params"),
            "conservative_total_params": b.get("conservative_total_params"),
            "within_3b": b.get("within_budget"),
        },
        "guard_ok": (engine_state.get("guard") or {}).get("ok"),
        "paths": engine_state.get("paths"),
        "safety": {"levels": ["crisis", "third_party", "caution", "none"],
                   "prefix_disabled_in_safety_mode": True,
                   "logic_sha256": (engine_state.get("safety") or {}).get("logic_sha256")},
        "disclaimer": "untrained or zero-output modules are labelled trained=false and gated/skipped (slow prefix gated 0 / "
                      "behavior 4-slot projector zero-init unless trained weights are supplied); behaviour policy is a functional "
                      "weak-label strategy model, not emotion truth; rule mode is an explicit 0-param placeholder; "
                      "this is a mechanism prototype, not a claim of real emotion or trained efficacy",
    }
