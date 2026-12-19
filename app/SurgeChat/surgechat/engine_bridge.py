"""Thin bridge between the Tkinter shell and the verified `surge_chat` engine.

Nothing here re-implements the model, the field, the readout, the guard or the
state store: it locates *product/surge_chat_v0*, imports its package, rebuilds
the same config precedence as the CLI (default -> profile -> --config file),
layers the app's own saved knob overrides, and constructs `ChatEngine`.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import traceback
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import config_store as cs
from .config_store import DEFAULT_PROFILE, KNOBS, PROFILE_LABELS

APP_ROOT = cs.APP_ROOT
DEFAULT_PRODUCT_ROOT = APP_ROOT.parent.parent / "product" / "surge_chat_v0"
ENV_PRODUCT_ROOT = "SURGECHAT_PRODUCT_ROOT"
MODE_LABELS = {
    "humanlike": "拟人弦 v2（拟人模式）",
    "string": "旧弦实验模式",
    "classic": "经典模式（history+field）",
}


class ConfigError(RuntimeError):
    """User-fixable configuration problem (shown as a friendly Chinese dialog)."""


class EngineUnavailable(RuntimeError):
    """The product engine package could not be located or imported."""


def _d(v: Any) -> dict:
    return v if isinstance(v, dict) else {}


def _ts_num(v: Any) -> Any:
    """Normalize a timestamp (epoch number, ISO string, HH:MM:SS...) to epoch seconds when possible."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if not s:
        return None
    try:
        ss = s[:-1] + "+00:00" if s.endswith("Z") else s
        return datetime.fromisoformat(ss).timestamp()
    except Exception:
        return v


def _deep_merge(dst: dict, src: dict) -> dict:
    # Deep-copy assigned containers: callers merge engine/state/config/meta dicts
    # into a readable snapshot, and shared references would let a later merge
    # mutate the source (e.g. polluting meta["realtime"] with live state fields).
    for k, v in (src or {}).items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        elif isinstance(v, (dict, list)):
            dst[k] = copy.deepcopy(v)
        else:
            dst[k] = v
    return dst


def _hl_flag_from(obj: Any) -> bool | None:
    """Return an explicit humanlike-enabled flag from one state/record/cfg object."""
    if not isinstance(obj, dict):
        return None
    hl = obj.get("humanlike")
    if isinstance(hl, dict) and hl.get("enabled") is not None:
        return bool(hl.get("enabled"))
    if obj.get("mode") == "humanlike" or obj.get("backend") == "humanlike":
        return True
    return None


def humanlike_enabled(*objs: Any) -> bool:
    """True if any engine-returned object (state/startup/record/cfg) says humanlike is active."""
    for obj in objs:
        flag = _hl_flag_from(obj)
        if flag is not None:
            return flag
    return False


def extract_humanlike(*, state: Any = None, startup: Any = None, record: Any = None,
                      cfg: Any = None, meta: Any = None) -> dict:
    """Merge humanlike status from state/startup/record/cfg/meta with tolerant keys.

    Per-turn details (facts, film_applied, fallback, timings) prefer the latest
    record, then state/startup; `enabled` prefers the engine's own state/startup
    over config/meta (so an engine that silently ignored --humanlike is not
    mistaken for active).  Field names follow product-integrator's contract plus
    a few aliases (f_n_facts, film_active, ...).
    """
    state, startup, record, cfg, meta = (_d(x) for x in (state, startup, record, cfg, meta))
    out: dict = {
        "enabled": False, "mode": "humanlike", "mode_label": "拟人弦 v2",
        "prompt_style": "behavior3", "recent_turns": None,
        "fallback": False, "fallback_reason": None,
        "fast": {}, "slow_film": {}, "generation": {},
    }
    for src in (cfg.get("humanlike"), meta.get("humanlike"), startup.get("humanlike"),
                state.get("humanlike"), record.get("humanlike")):
        if isinstance(src, dict):
            _deep_merge(out, src)
            gp = src.get("generation_params")
            if isinstance(gp, dict):
                _deep_merge(out["generation"], gp)
    # explicit flag: state > startup > record > cfg > meta
    flag = None
    for src in (state, startup, record, cfg, meta):
        flag = _hl_flag_from(src)
        if flag is not None:
            break
    out["enabled"] = bool(flag) if flag is not None else False
    out.pop("enabled_guess", None)
    out["mode_label"] = out.get("mode_label") or "拟人弦 v2"
    out["mode"] = out.get("mode") or "humanlike"
    out["fast"] = _d(out.get("fast"))
    out["slow_film"] = _d(out.get("slow_film"))
    out["generation"] = _d(out.get("generation"))
    # a few tolerant aliases for display
    fast = out["fast"]
    if fast:
        if "n_facts" not in fast and isinstance(fast.get("facts"), list):
            fast["n_facts"] = len(fast["facts"])
        if "used" not in fast:
            fast["used"] = bool(fast.get("facts")) or bool(fast.get("block_present"))
    sf = out["slow_film"]
    if sf:
        if "film_applied" not in sf and "film_active" in sf:
            sf["film_applied"] = sf.get("film_active")
        if "film_applied" not in sf and "active" in sf:
            sf["film_applied"] = bool(sf.get("active")) and bool(sf.get("loaded", sf.get("available", True)))
    if fast and "block_present" not in fast:
        if "memory_block_present" in out:
            fast["block_present"] = bool(out.get("memory_block_present"))
    # timing aliases: product keeps timing_ms in the per-turn record and top-level timing
    timing = _d(out.get("timing_ms")) or _d(out.get("timing")) or _d(record.get("timing"))
    if timing:
        out["timing_ms"] = timing
        if out.get("elapsed_ms") is None:
            if timing.get("total_ms") is not None:
                out["elapsed_ms"] = timing.get("total_ms")
            elif timing.get("total_s") is not None:
                try:
                    out["elapsed_ms"] = round(float(timing["total_s"]) * 1000.0, 1)
                except Exception:
                    pass
        if fast and fast.get("elapsed_ms") is None and timing.get("fast_recall_ms") is not None:
            fast["elapsed_ms"] = timing.get("fast_recall_ms")
        if sf and sf.get("elapsed_ms") is None and timing.get("tone_prepare_ms") is not None:
            sf["elapsed_ms"] = timing.get("tone_prepare_ms")
        out["tone_prepare_ms"] = timing.get("tone_prepare_ms")
        out["gen_wall_ms"] = timing.get("gen_wall_ms")
    # slow_film.elapsed_ms in real records includes the whole turn (prepare -> gen end);
    # the actual FiLM prepare cost is slow_film.prepare_ms / timing_ms.tone_prepare_ms.
    if sf:
        prep = sf.get("prepare_ms")
        if prep is None:
            prep = out.get("tone_prepare_ms")
        if prep is not None:
            sf["prepare_ms"] = prep
    if out.get("fallback") is None:
        out["fallback"] = False
    if out.get("fallback_reason") is None:
        out["fallback_reason"] = fast.get("reason") or sf.get("reason")
    return out


def mode_kind(*, state: Any = None, startup: Any = None, record: Any = None,
              cfg: Any = None, meta: Any = None) -> str:
    """'humanlike' | 'string' | 'classic' from engine-returned objects + meta."""
    if humanlike_enabled(state, startup, record) or bool(_d(_d(cfg).get("humanlike")).get("enabled")):
        return "humanlike"
    for src in (state, startup, cfg, meta):
        sc = _d(_d(src).get("string_core"))
        if sc.get("enabled"):
            return "string"
    return "classic"


def extract_realtime(*, state: Any = None, startup: Any = None, record: Any = None,
                     cfg: Any = None, meta: Any = None) -> dict:
    """Tolerant reader for the realtime pure-string (拟人弦·实时) status block.

    Engine fields follow product-integrator's contract:
      humanlike.realtime = {enabled, active, fallback, fallback_reason,
        raw_history_in_prompt:false, recent_turns_used:0, context_mode:"pure_string",
        tick_interval_ms, ticks{total,cue,quiet,med,idle_total,last_mode,last_n,last_at},
        fast{energy, amplitude_mean, amplitude_std, trigger, p_speak, swaps, field_t, ticks, top_tokens},
        slow{norm, slow_mod[6], slow_mod_named{gain_a,noise_amp,med_I,attention_temp,swap_rate,trigger_bias}, c, z},
        gate{used, passed, selected_facts, facts, block_present, reason, top_k, field_weight},
        coupled{loaded, loaded_from_disk, persisted, state_path, ...}, tick{...}}
    Also tolerates a top-level ``realtime`` dict and missing fields.
    """
    state, startup, record, cfg, meta = (_d(x) for x in (state, startup, record, cfg, meta))
    out: dict = {
        "enabled": False, "active": None, "fallback": False, "fallback_reason": None,
        "raw_history_in_prompt": None, "recent_turns_used": None, "context_mode": None,
        "variant": None, "present_in_engine": False,
        "ticks": {}, "fast": {}, "slow": {}, "gate": {}, "coupled": {}, "tick": {},
    }
    # NOTE: the per-turn record is a snapshot from the last turn; the live engine
    # state() is newer (background ticks advance ticks/fast/slow after the turn),
    # so merge record/startup first and let state win for live realtime fields.
    for src in (record, startup, state):
        rt = _d(_d(src.get("humanlike")).get("realtime")) or _d(src.get("realtime"))
        if rt:
            out["present_in_engine"] = True
            _deep_merge(out, rt)
        hl = _d(src.get("humanlike"))
        for k in ("variant", "context_mode", "raw_history_in_prompt", "recent_turns_used"):
            if hl.get(k) is not None:
                out[k] = hl.get(k)
        ctx = _d(src.get("context"))
        if out.get("raw_history_in_prompt") is None and "raw_history_in_prompt" in ctx:
            out["raw_history_in_prompt"] = ctx.get("raw_history_in_prompt")
    # config / meta only fill missing details (lowest priority)
    for src in (cfg, meta):
        rt = _d(_d(src.get("humanlike")).get("realtime")) or _d(src.get("realtime"))
        if rt:
            _deep_merge(out, rt)
    for k in ("ticks", "fast", "slow", "gate", "coupled", "tick"):
        out[k] = _d(out.get(k))
    flag = None
    for src in (state, startup, record):
        rt = _d(_d(src.get("humanlike")).get("realtime")) or _d(src.get("realtime"))
        if rt:
            if "enabled" in rt:
                flag = bool(rt.get("enabled"))
                break
            if "active" in rt:
                flag = bool(rt.get("active"))
                break
    if flag is None:
        for src in (cfg, meta):
            rt = _d(_d(src.get("humanlike")).get("realtime")) or _d(src.get("realtime"))
            if "enabled" in rt:
                flag = bool(rt.get("enabled"))
                break
    out["enabled"] = bool(flag)
    if out.get("raw_history_in_prompt") is None:
        for src in (state, startup, record):
            hl = _d(src.get("humanlike"))
            if hl.get("raw_history_in_prompt") is not None:
                out["raw_history_in_prompt"] = hl.get("raw_history_in_prompt")
                break
    if out.get("context_mode") is None:
        for src in (state, startup, record):
            hl = _d(src.get("humanlike"))
            if hl.get("context_mode") is not None:
                out["context_mode"] = hl.get("context_mode")
                break
    return out


def realtime_enabled(*, state: Any = None, startup: Any = None, record: Any = None,
                     cfg: Any = None, meta: Any = None) -> bool:
    return bool(extract_realtime(state=state, startup=startup, record=record, cfg=cfg, meta=meta).get("enabled"))


def extract_loop(rt: Any = None) -> dict:
    """Tolerant reader for the closed-loop / writeback fields inside realtime status.

    Product may put them under ``realtime.loop`` / ``realtime.slow`` / top-level or
    name the effective tone gain ``slow_tone_gain`` / ``beta_eff`` / ``tone_gain``.
    Missing fields stay None and the UI prints "引擎未提供" instead of inventing values.
    """
    rt = _d(rt)
    loop = _d(rt.get("loop"))
    fb = _d(rt.get("feedback"))
    slow = _d(rt.get("slow"))
    s2f = _d(loop.get("slow_to_fast")) or _d(fb.get("slow_to_fast"))
    f2s = _d(loop.get("fast_to_slow")) or _d(fb.get("fast_to_slow"))
    wb = _d(loop.get("writeback")) or _d(rt.get("writeback")) or _d(rt.get("writebacks"))

    def pick(*keys: str) -> Any:
        for src in (loop, fb, f2s, s2f, wb, rt, slow):
            if not isinstance(src, dict):
                continue
            for k in keys:
                if src.get(k) is not None:
                    return src.get(k)
        return None

    raw_s2f_mod = s2f.get("slow_mod") if isinstance(s2f, dict) else None
    s2f_mod = _d(raw_s2f_mod) if isinstance(raw_s2f_mod, dict) else (raw_s2f_mod if isinstance(raw_s2f_mod, list) else None)
    return {
        "raw": loop,
        "feedback_raw": fb,
        "writeback_raw": wb,
        "closed_loop": pick("closed_loop", "loop_ok"),
        "user_msgs": pick("user_msgs"),
        "assistant_msgs": pick("assistant_msgs"),
        "user_msgs_fed": pick("user_msgs_fed", "user_fed", "user_writebacks", "user_turns_fed"),
        "assistant_msgs_fed": pick("assistant_msgs_fed", "assistant_fed", "assistant_writebacks", "assistant_turns_fed"),
        "turns_fed": pick("turns_fed"),
        "feedback_events": pick("feedback_events"),
        "f2s_applied": pick("f2s_applied"),
        "s2f_applied": pick("s2f_applied"),
        "last_trigger": pick("last_trigger", "trigger"),
        "last_trigger_eff": pick("last_trigger_eff", "trigger_eff"),
        "last_swaps": pick("last_swaps", "swaps"),
        "swaps_delta": pick("swaps_delta"),
        "slow_delta": pick("slow_delta"),
        "last_role": pick("last_role"),
        "self_msgs_fed": pick("self_msgs_fed", "self_msgs", "self_talk_count"),
        "self_talk_proactive": pick("self_talk_proactive", "proactive_count", "chat_count"),
        "self_talk_inner": pick("self_talk_inner", "inner_count"),
        "last_mod": pick("last_mod"),
        "ticks_since_last_msg": pick("ticks_since_last_msg"),
        "n_ticks": pick("n_ticks"),
        "slow_tone_gain": pick("slow_tone_gain", "tone_gain", "beta_eff", "beta_effective"),
        "slow_tone_signal": pick("slow_tone_signal", "tone_signal"),
        "beta_eff": pick("beta_eff", "beta_effective"),
        "beta_base": pick("beta_base", "beta"),
        "beta": pick("beta"),
        "slow_mod_6": s2f_mod,
        "slow_to_fast": {
            "status": s2f.get("status") if s2f else (fb.get("slow_to_fast") or {}).get("status"),
            "slow_mod_scale": s2f.get("slow_mod_scale", loop.get("slow_mod_scale")),
            "mod": _d(s2f.get("mod")),
            "applied_every_tick": s2f.get("applied_every_tick"),
            "applied_count": s2f.get("applied_count"),
        },
        "fast_to_slow": {
            "status": f2s.get("status") if f2s else (fb.get("fast_to_slow") or {}).get("status"),
            "events": f2s.get("events", loop.get("feedback_events")),
            "trigger": f2s.get("trigger", loop.get("last_trigger")),
            "trigger_eff": f2s.get("trigger_eff", loop.get("last_trigger_eff")),
            "swaps": f2s.get("swaps", loop.get("last_swaps")),
            "swaps_delta": f2s.get("swaps_delta", loop.get("swaps_delta")),
            "slow_delta": f2s.get("slow_delta", loop.get("slow_delta")),
            "applied_count": f2s.get("applied_count", loop.get("f2s_applied")),
            "last_role": f2s.get("last_role", loop.get("last_role")),
            "last": f2s.get("last"),
        },
        "last_writeback_at": wb.get("last_writeback_at") or loop.get("last_writeback_at"),
        "writeback_saved": wb.get("saved", loop.get("saved")),
        "writeback_path": wb.get("state_path", loop.get("state_path")),
        "last_save_at": wb.get("last_save_at"),
    }


def extract_self_talk(*, state: Any = None, startup: Any = None, record: Any = None,
                      cfg: Any = None, meta: Any = None, tick: Any = None) -> dict:
    """Tolerant reader for 弦·独白 / proactive self-talk state and tick trigger.

    Product may expose it as ``humanlike.realtime.self_talk``, a top-level
    ``self_talk`` block, or old ``idle_self_talk``; ``autonomous_tick`` may return
    ``self_talk.due/events``; ``generate_self_talk`` returns text/record.
    Missing fields stay None/false; the UI prints what the engine reports and
    never invents a monologue.
    """
    state, startup, record, cfg, meta, tick = (_d(x) for x in (state, startup, record, cfg, meta, tick))
    out: dict = {
        "enabled": None, "mode": None, "p_speak_raw": None, "p_speak_eff": None,
        "candidates": None, "triggers": None, "due": None, "events": None,
        "cooldown_s": None, "next_allowed_at": None, "min_interval_s": None,
        "proactive_prob": None, "self_msgs_fed": None, "proactive_count": None,
        "inner_count": None, "total_count": None, "mock": None, "active": None,
        "reason": None, "recent": [],
    }
    sources: list[dict] = []
    for src in (cfg, meta):
        hl = _d(src.get("humanlike"))
        rt = _d(hl.get("realtime"))
        for cand in (_d(rt.get("self_talk")), _d(hl.get("self_talk")), _d(src.get("self_talk"))):
            if cand:
                sources.append(cand)
    for src in (record, startup, state):
        hl = _d(src.get("humanlike"))
        rt = _d(hl.get("realtime"))
        for cand in (_d(rt.get("self_talk")), _d(hl.get("self_talk")), _d(src.get("self_talk")),
                     _d(src.get("idle_self_talk"))):
            if cand:
                sources.append(cand)
    raw_tick_st = _d(tick.get("self_talk")) if tick else {}
    # loop fallbacks for writeback counters (lowest priority)
    for src in (state, startup, record, tick):
        rt = _d(_d(src.get("humanlike")).get("realtime"))
        loop = _d(rt.get("loop"))
        if loop:
            for k in ("self_msgs_fed", "self_msgs", "self_talk_count", "self_talk_proactive", "self_talk_inner"):
                if loop.get(k) is not None and out.get(k) is None:
                    out[k] = loop.get(k)
    for s in sources:
        _deep_merge(out, s)
    if raw_tick_st:
        _deep_merge(out, raw_tick_st)
    # tick-level due/event fields (highest priority for the trigger of this tick)
    for k in ("due", "should_speak", "trigger", "events", "candidates", "candidate", "last_candidate",
              "p_speak", "p_speak_raw", "p_speak_eff", "p_speak_candidate", "p_speak_eff_candidate"):
        if raw_tick_st.get(k) is not None:
            out[k] = raw_tick_st.get(k)
    if tick:
        for k in ("self_talk_due",):
            if tick.get(k) is not None:
                out[k] = tick.get(k)

    def first(*keys: str) -> Any:
        for k in keys:
            if out.get(k) is not None:
                return out.get(k)
        return None

    raw_mode = str(first("mode", "self_talk_mode") or "both").lower()
    enabled = out.get("enabled")
    if enabled is None:
        enabled = raw_mode != "off"
    if raw_mode == "off":
        enabled = False
    out["enabled"] = bool(enabled)
    out["mode"] = raw_mode
    praw = first("p_speak_raw", "raw_p_speak", "p_speak", "candidate_p_speak", "p_speak_candidate")
    peff = first("p_speak_eff", "eff_p_speak", "p_eff", "p_speak")
    out["p_speak_raw"] = praw
    out["p_speak_eff"] = peff if peff is not None else praw
    out["proactive_prob"] = first("proactive_prob", "proactive_probability", "chat_prob", "p_proactive")
    out["min_interval_s"] = first("min_interval_s", "min_interval", "min_interval_sec")
    out["cooldown_s"] = first("cooldown_s", "cooldown", "cooldown_remaining_s", "cooldown_remaining")
    out["next_allowed_at"] = first("next_allowed_at", "next_allowed", "next_allowed_ts")
    out["self_msgs_fed"] = first("self_msgs_fed", "self_msgs", "self_talk_count", "total_count", "generated_count", "count")
    out["proactive_count"] = first("proactive_count", "chat_count", "self_talk_proactive", "chat_msgs")
    out["inner_count"] = first("inner_count", "self_talk_inner", "inner_msgs")
    out["total_count"] = first("total_count", "generated_count", "self_talk_count", "self_msgs_fed", "count")
    # candidate / trigger / event counts (tolerate list / int / bool / dict)
    cand = out.get("candidates")
    if cand is None:
        cand = out.get("candidate_count", out.get("n_candidates"))
    out["candidates"] = cand
    trig = out.get("triggers")
    if trig is None:
        trig = out.get("trigger_count", out.get("n_triggers"))
    out["triggers"] = trig
    ev = out.get("events")
    out["events"] = ev
    due = out.get("due")
    if due is None:
        due = out.get("should_speak")
    if due is None:
        trig_v = out.get("trigger")
        if isinstance(trig_v, dict):
            due = bool(trig_v.get("due", trig_v.get("triggered", False)))
    out["due"] = bool(due) if due is not None else False

    # recent monologue items (tolerant of list/dict/single)
    recent: list[dict] = []
    for key in ("recent", "items", "monologues", "history", "recent_self_talk", "recent_items"):
        v = out.get(key)
        if isinstance(v, list):
            recent = [x for x in v if isinstance(x, dict)]
            break
        if isinstance(v, dict) and v:
            recent = [v]
            break
    if not recent:
        lt = out.get("last_text")
        if lt and str(lt).strip():
            lr = _d(out.get("last_record"))
            lr_mode = str(lr.get("mode") or out.get("mode") or "").lower()
            cand_v = out.get("last_candidate") or out.get("candidate")
            if isinstance(cand_v, dict):
                cand_v = cand_v.get("tick", cand_v.get("candidate_id", cand_v.get("id")))
            recent = [{
                "text": str(lt),
                "ts": _ts_num(out.get("last_at") or out.get("last_ts") or lr.get("ts")),
                "mode": lr_mode or ("chat" if lr.get("proactive") else "inner"),
                "proactive": bool(lr.get("proactive", lr.get("chat", lr_mode == "chat"))) if lr else (lr_mode == "chat"),
                "mock": bool(out.get("mock") if out.get("mock") is not None else lr.get("mock", False)),
                "p_speak_raw": out.get("p_speak_raw"), "p_speak_eff": out.get("p_speak_eff"),
                "candidate": cand_v,
                "history_written": bool(lr),
            }]
    if not recent:
        for key in ("last_self_talk", "last", "last_monologue"):
            v = out.get(key)
            if isinstance(v, dict) and v:
                recent = [v]
                break
            if isinstance(v, list) and v and isinstance(v[-1], dict):
                recent = v
                break
    norm_recent: list[dict] = []
    for it in recent:
        text = it.get("text") or it.get("assistant") or it.get("content") or it.get("monologue") or it.get("message") or ""
        if not str(text).strip():
            continue
        mode_i = it.get("mode") or it.get("channel") or it.get("kind")
        proactive = it.get("proactive")
        if proactive is None:
            proactive = it.get("chat", it.get("to_chat", (str(mode_i).lower() == "chat") if mode_i else False))
        cand_i = it.get("candidate", it.get("candidate_id"))
        if isinstance(cand_i, dict):
            cand_i = cand_i.get("tick", cand_i.get("candidate_id", cand_i.get("id")))
        norm_recent.append({
            "text": str(text),
            "ts": _ts_num(it.get("ts") or it.get("time") or it.get("at") or it.get("created_at")),
            "mode": mode_i,
            "proactive": bool(proactive),
            "mock": bool(it.get("mock", False)),
            "p_speak_raw": it.get("p_speak_raw", it.get("p_speak")),
            "p_speak_eff": it.get("p_speak_eff", it.get("p_speak")),
            "candidate": cand_i,
            "history_written": it.get("history_written"),
            "raw": it,
        })
    out["recent"] = norm_recent
    out["last"] = norm_recent[-1] if norm_recent else None
    return out


@dataclass
class EngineEnv:
    product_root: Path
    engine_cls: Any
    cli: Any
    version: str
    validate_conversation_id: Callable[[str], str]


def resolve_product_root(cli_value: str | None = None) -> Path:
    """Find product/surge_chat_v0 (CLI flag > env var > default next to the app)."""
    import os

    candidates: list[Path] = []
    if cli_value:
        candidates.append(Path(cli_value).expanduser())
    elif os.environ.get(ENV_PRODUCT_ROOT):
        candidates.append(Path(os.environ[ENV_PRODUCT_ROOT]).expanduser())
    else:
        candidates.append(DEFAULT_PRODUCT_ROOT)
    for cand in candidates:
        root = cand.resolve()
        if (root / "surge_chat" / "__init__.py").is_file() and (root / "config" / "default.json").is_file():
            return root
    raise EngineUnavailable(
        "找不到涌澜之心引擎（product/surge_chat_v0/surge_chat）。"
        f"请确认 product 目录在默认位置（{DEFAULT_PRODUCT_ROOT}），"
        f"或用 --product-root 指定，或设置环境变量 {ENV_PRODUCT_ROOT}。"
    )


def import_engine_env(product_root: Path, progress: Callable[[str], None] | None = None) -> EngineEnv:
    """Import the product package from the exact product root (no rewriting)."""
    say = progress or (lambda _m: None)
    root = Path(product_root).resolve()
    if not (root / "surge_chat" / "__init__.py").is_file():
        raise EngineUnavailable(f"引擎目录不完整：{root} 下缺少 surge_chat/__init__.py。")
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    existing = sys.modules.get("surge_chat")
    if existing is not None:
        loc = getattr(existing, "__file__", None)
        if loc:
            existing_root = Path(loc).resolve().parent.parent
            if existing_root != root:
                raise EngineUnavailable(
                    f"已加载了另一份 surge_chat（{existing_root}），与期望的 {root} 不一致；请重启应用后再试。"
                )
    try:
        say("载入本地引擎包 surge_chat（只导入，不重写模型/场）…")
        import surge_chat  # type: ignore
        from surge_chat import cli as cli_mod  # type: ignore
        from surge_chat.engine import ChatEngine  # type: ignore
        from surge_chat.state_store import validate_conversation_id  # type: ignore
    except Exception as exc:
        raise EngineUnavailable(f"无法导入引擎包：{type(exc).__name__}: {exc}") from exc
    got_root = Path(surge_chat.__file__).resolve().parent.parent
    if got_root != root:
        raise EngineUnavailable(f"surge_chat 实际来自 {got_root}，不是期望的 {root}。")
    return EngineEnv(
        product_root=root,
        engine_cls=ChatEngine,
        cli=cli_mod,
        version=str(getattr(surge_chat, "__version__", "?")),
        validate_conversation_id=validate_conversation_id,
    )


def _resolve_custom_config(config_path: str | None) -> tuple[dict, Path | None]:
    """Read a --config JSON to discover its profile before calling cli.make_config."""
    if not config_path:
        return {}, None
    p = Path(config_path).expanduser()
    if not p.is_absolute():
        p = Path.cwd() / p
    p = p.resolve()
    if not p.is_file():
        raise ConfigError(f"自定义配置 --config 不存在：{p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ConfigError(f"自定义配置无法解析为 JSON：{p}\n{exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"自定义配置顶层必须是 JSON 对象：{p}")
    return raw, p


def _ns(**kw) -> argparse.Namespace:
    """argparse.Namespace with every attribute cli.make_config may read."""
    base = dict(
        config=None, profile=None, conversation=None, new=False, backend=None,
        readout=None, top_k=None, mock=False, device=None, no_verify_hash=False,
        no_stats=False, show_tendencies=False, max_new_tokens=None,
        max_context_tokens=None, field_data=None, exp6_checkpoint=None,
        readout_head=None,
        # product v0.3 string-core / autonomous tick args (default: disabled stable path)
        string=False, string_mode=None, fast_ckpt=None, slow_ckpt=None,
        behavior_ckpt=None, behavior_mode=None, no_autonomous=False,
        tick_seconds=None,
        humanlike=False, classic=False,
        humanlike_profile=None, humanlike_beta=None, humanlike_recent_turns=None,
        humanlike_temperature=None, humanlike_max_new_tokens=None,
        humanlike_realtime=False, humanlike_hybrid=False,
        realtime_tick_ms=None, realtime_top_k=None, realtime_field_weight=None,
        realtime_slow_mod_scale=None, realtime_slow_tone_gain=None,
        self_talk_mode=None, self_talk_min_interval=None, self_talk_proactive_prob=None,
        self_talk_trigger_boost=None, self_talk_max_per_minute=None,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def build_config(env: EngineEnv, args: argparse.Namespace, settings: dict,
                 conversation_id: str, profile_override: str | None = None,
                 product_root: Path | None = None) -> tuple[dict, dict]:
    """Build the effective engine config, mirroring the CLI's precedence.

    Order (later wins):
        default.json -> profiles[profile].overrides -> --config JSON
        -> GUI saved knob overrides (app/SurgeChat/config/gui_overrides.json)
        -> app runtime isolation flags (--mock / --state-dir / --logs-dir ...).

    Profile choice:
        profile_override (settings save / new session / reload)
        or --profile flag or custom config's "profile" or saved GUI profile or product.
    """
    root = Path(product_root or env.product_root).resolve()
    if not cs.valid_conversation_id(conversation_id):
        raise ConfigError(
            "会话 id 不合法：只能使用字母、数字、下划线、点和短横线（1–80 个字符），例如 gui_main。"
            f"当前值：{conversation_id!r}"
        )
    custom_raw, custom_path = _resolve_custom_config(getattr(args, "config", None))

    # ---- mode flags: --humanlike / --humanlike-realtime / --humanlike-hybrid vs old --string
    want_humanlike = bool(getattr(args, "humanlike", False))
    want_string = bool(getattr(args, "string", False))
    want_classic = bool(getattr(args, "classic", False))
    want_realtime = bool(getattr(args, "humanlike_realtime", False))
    want_hybrid = bool(getattr(args, "humanlike_hybrid", False))
    if want_realtime and want_hybrid:
        raise ConfigError("--humanlike-realtime（实时纯弦）与 --humanlike-hybrid（旧 hybrid）不能同时使用，请二选一。")
    if want_realtime:
        want_humanlike = True  # realtime implies humanlike
    if want_hybrid:
        want_humanlike = True
    if want_classic and want_realtime:
        raise ConfigError("--classic 与 --humanlike-realtime 不能同时使用：前者是旧 history+field 经典模式，后者是实时纯弦模式。请二选一（旧档用 start_surgemind_classic.bat）。")
    if want_realtime and want_string:
        raise ConfigError("--humanlike-realtime（实时纯弦）与 --string（旧弦实验模式）互斥，不能同时启用。请二选一：默认入口 = 拟人弦·实时；旧弦用 start_surgemind_string.bat。")
    if want_classic and want_humanlike:
        raise ConfigError("--classic 与 --humanlike 不能同时使用：前者是旧 history+field 经典模式，后者是拟人弦 v2。请二选一（旧档用 start_surgemind_classic.bat）。")
    if want_humanlike and want_string:
        raise ConfigError("--humanlike（拟人弦 v2）与 --string（旧弦实验模式）互斥，不能同时启用。请二选一：默认入口 = 拟人弦 v2；旧弦用 start_surgemind_string.bat。")

    if profile_override is not None:
        chosen_profile = profile_override
    elif getattr(args, "profile", None):
        chosen_profile = args.profile
    elif isinstance(custom_raw.get("profile"), str):
        chosen_profile = custom_raw["profile"]
    else:
        chosen_profile = settings.get("profile") or DEFAULT_PROFILE
    if chosen_profile not in PROFILE_LABELS:
        raise ConfigError(
            f"未知档位 profile={chosen_profile!r}；可选：{', '.join(PROFILE_LABELS)}"
        )

    ns = _ns(config=str(custom_path) if custom_path else None,
             profile=chosen_profile,
             conversation=None,
             new=False,
             mock=bool(getattr(args, "mock", False)),
             string=bool(getattr(args, "string", False)),
             string_mode=getattr(args, "string_mode", None),
             fast_ckpt=getattr(args, "fast_ckpt", None),
             slow_ckpt=getattr(args, "slow_ckpt", None),
             behavior_ckpt=getattr(args, "behavior_ckpt", None),
             behavior_mode=getattr(args, "behavior_mode", None),
             no_autonomous=False,
             tick_seconds=None,
             humanlike=want_humanlike,
             classic=False,
             humanlike_profile=getattr(args, "humanlike_profile", None),
             humanlike_beta=getattr(args, "humanlike_beta", None),
             humanlike_recent_turns=getattr(args, "humanlike_recent_turns", None),
             humanlike_temperature=getattr(args, "humanlike_temperature", None),
             humanlike_max_new_tokens=getattr(args, "humanlike_max_new_tokens", None),
             humanlike_realtime=want_realtime,
             humanlike_hybrid=want_hybrid,
             realtime_tick_ms=getattr(args, "realtime_tick_ms", None),
             realtime_top_k=getattr(args, "realtime_top_k", None),
             realtime_field_weight=getattr(args, "realtime_field_weight", None),
             realtime_slow_mod_scale=getattr(args, "realtime_slow_mod_scale", None),
             realtime_slow_tone_gain=getattr(args, "realtime_slow_tone_gain", None),
             self_talk_mode=getattr(args, "self_talk_mode", None),
             self_talk_min_interval=getattr(args, "self_talk_min_interval", None),
             self_talk_proactive_prob=getattr(args, "self_talk_proactive_prob", None),
             self_talk_trigger_boost=getattr(args, "self_talk_trigger_boost", None),
             self_talk_max_per_minute=getattr(args, "self_talk_max_per_minute", None))
    try:
        cfg = env.cli.make_config(ns)
    except SystemExit as exc:  # make_config raises SystemExit for user errors
        msg = str(exc.code) if exc.code is not None else "配置无效"
        raise ConfigError(msg) from None
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(f"构建配置失败：{type(exc).__name__}: {exc}") from exc

    hl_cfg = _d(cfg.get("humanlike"))
    sc_cfg = _d(cfg.get("string_core"))
    hl_enabled = bool(hl_cfg.get("enabled", False))
    sc_enabled = bool(sc_cfg.get("enabled", False))
    if hl_enabled and sc_enabled:
        raise ConfigError(
            "配置冲突：humanlike.enabled=true 与 string_core.enabled=true 不能同时生效"
            "（拟人弦 v2 与旧弦实验模式互斥）。请检查 --config 或自定义 profile；"
            "默认入口不要同时带 --humanlike/--string。"
        )
    if want_humanlike and not hl_enabled:
        # Transitional compatibility: product make_config may not yet consume
        # ns.humanlike.  Enable the config key; the lifecycle worker verifies
        # that the engine actually reports humanlike state (else it closes and
        # raises a clear Chinese error instead of silently running the old path).
        hl_cfg = dict(hl_cfg)
        hl_cfg["enabled"] = True
        hl_cfg.setdefault("mode", "humanlike")
        cfg["humanlike"] = hl_cfg
        hl_enabled = True
    rt_cfg = _d(hl_cfg.get("realtime"))
    rt_enabled = bool(rt_cfg.get("enabled", False))
    if want_hybrid:
        # Force hybrid: enabled humanlike, realtime off (even if config turned it on).
        rt_cfg = dict(rt_cfg)
        rt_cfg["enabled"] = False
        hl_cfg = dict(hl_cfg)
        hl_cfg["realtime"] = rt_cfg
        cfg["humanlike"] = hl_cfg
        rt_enabled = False
    if want_realtime and not rt_enabled:
        # Transitional compatibility: enable cfg.humanlike.realtime.enabled; the
        # lifecycle worker verifies the engine really reports realtime state.
        rt_cfg = dict(rt_cfg)
        rt_cfg["enabled"] = True
        hl_cfg = dict(hl_cfg)
        hl_cfg["enabled"] = True
        hl_cfg["realtime"] = rt_cfg
        cfg["humanlike"] = hl_cfg
        rt_enabled = True
        hl_enabled = True
    if rt_enabled and not hl_enabled:
        hl_cfg = dict(hl_cfg)
        hl_cfg["enabled"] = True
        cfg["humanlike"] = hl_cfg
        hl_enabled = True
    if hl_enabled and sc_enabled:
        raise ConfigError("配置冲突：拟人弦 v2（humanlike）与旧弦实验模式（string_core）互斥，不能同时启用。")
    if want_string and hl_enabled:
        raise ConfigError("--string（旧弦实验模式）与拟人弦 v2（humanlike）互斥，请用 --classic/--humanlike-hybrid 或去掉 --string。")
    hl_source = "flag" if want_humanlike else ("config" if hl_enabled else "none")
    rt_source = "flag" if want_realtime else ("config" if rt_enabled else "none")

    def _num(v: Any, default: Any = None) -> Any:
        try:
            if v is None:
                return default
            return float(v) if isinstance(v, float) else int(v)
        except Exception:
            return default

    rt_tick_ms_raw = getattr(args, "realtime_tick_ms", None)
    if rt_tick_ms_raw is None:
        rt_tick_ms_raw = rt_cfg.get("tick_ms", rt_cfg.get("tick_interval_ms", hl_cfg.get("realtime_tick_ms")))
    try:
        rt_tick_ms = int(rt_tick_ms_raw) if rt_tick_ms_raw is not None else 500
    except Exception:
        rt_tick_ms = 500
    rt_tick_ms_sched = max(120, min(2000, rt_tick_ms))
    rt_meta = {
        "enabled": bool(rt_enabled),
        "requested": bool(want_realtime),
        "source": rt_source,
        "forced_hybrid": bool(want_hybrid),
        "mode": "realtime_pure_string" if rt_enabled else "hybrid_raw_turns",
        "context_mode": "pure_string" if rt_enabled else "raw_recent_turns",
        "raw_history_in_prompt": False if rt_enabled else None,
        "tick_ms": rt_tick_ms_sched,
        "tick_ms_configured": rt_tick_ms,
        "top_k": _num(getattr(args, "realtime_top_k", None) if getattr(args, "realtime_top_k", None) is not None else rt_cfg.get("top_k"), 2),
        "field_weight": _num(getattr(args, "realtime_field_weight", None) if getattr(args, "realtime_field_weight", None) is not None else rt_cfg.get("field_weight"), 3.0),
        "slow_mod_scale": _num(getattr(args, "realtime_slow_mod_scale", None) if getattr(args, "realtime_slow_mod_scale", None) is not None else rt_cfg.get("slow_mod_scale"), 1.0),
        "slow_tone_gain": _num(getattr(args, "realtime_slow_tone_gain", None) if getattr(args, "realtime_slow_tone_gain", None) is not None else rt_cfg.get("slow_tone_gain"), 0.2),
        "fallback_on_missing": True,
    }
    st_mode_req = getattr(args, "self_talk_mode", None)
    st_meta = {
        "enabled": (st_mode_req != "off") if st_mode_req is not None else None,
        "mode": st_mode_req or "default",
        "mode_effective": st_mode_req or "both",
        "requested": st_mode_req is not None or getattr(args, "self_talk_min_interval", None) is not None
                     or getattr(args, "self_talk_proactive_prob", None) is not None
                     or getattr(args, "self_talk_trigger_boost", None) is not None,
        "min_interval": getattr(args, "self_talk_min_interval", None),
        "proactive_prob": getattr(args, "self_talk_proactive_prob", None),
        "trigger_boost": getattr(args, "self_talk_trigger_boost", None),
        "max_per_minute": getattr(args, "self_talk_max_per_minute", None),
        "default_mode": "both",
    }

    # GUI's own saved knob overrides sit on top of --config (documented order).
    saved_knobs = settings.get("knobs") or {}
    effective_knobs = cs.knob_values_from_cfg(cfg)
    applied: dict[str, Any] = {}
    for key, val in saved_knobs.items():
        knob = cs.KNOB_BY_KEY.get(key)
        if knob is None:
            continue
        try:
            norm = knob.normalize(val)
        except ValueError as exc:
            raise ConfigError(f"gui_overrides.json 中的 {exc}") from exc
        cs.set_path(cfg, knob.path, norm)
        effective_knobs[key] = norm
        applied[key] = norm

    # Runtime overrides.
    rt = cfg.setdefault("runtime", {})
    if getattr(args, "mock", False):
        rt["mock"] = True
    for attr, key in (("state_dir", "state_dir"), ("logs_dir", "logs_dir"),
                      ("measured_runtime_file", "measured_runtime_file")):
        val = getattr(args, attr, None)
        if val:
            rt[key] = str(Path(val).expanduser().resolve())
    cfg["conversation_id"] = conversation_id
    cfg["active_profile"] = chosen_profile

    def _abs(p: Any, default: Path | None = None) -> str:
        if not p:
            return str(default) if default is not None else ""
        pp = Path(p)
        return str(pp if pp.is_absolute() else (root / pp).resolve())

    meta = {
        "product_root": str(root),
        "app_root": str(APP_ROOT),
        "profile": chosen_profile,
        "profile_label": PROFILE_LABELS.get(chosen_profile, chosen_profile),
        "mock": bool(rt.get("mock", False)),
        "conversation_id": conversation_id,
        "custom_config": str(custom_path) if custom_path else None,
        "knob_overrides": applied,
        "knobs": effective_knobs,
        "state_dir": _abs(rt.get("state_dir"), root / "state"),
        "logs_dir": _abs(rt.get("logs_dir"), root / "logs"),
        "measured_runtime_file": _abs(rt.get("measured_runtime_file")),
        "engine_version": env.version,
        "model_path": (cfg.get("model") or {}).get("path"),
        "device": (cfg.get("model") or {}).get("device"),
        "field_backend": (cfg.get("field") or {}).get("backend"),
        "string_core": {
            "enabled": bool((cfg.get("string_core") or {}).get("enabled", False)),
            "mode": (cfg.get("string_core") or {}).get("mode", "string"),
        },
        "mode": "humanlike" if hl_enabled else ("string" if sc_enabled else "classic"),
        "mode_label": ("拟人弦·实时（纯弦上下文）" if (hl_enabled and rt_enabled) else MODE_LABELS["humanlike"]) if hl_enabled else (MODE_LABELS["string"] if sc_enabled else MODE_LABELS["classic"]),
        "realtime": rt_meta,
        "self_talk": st_meta,
        "humanlike": {
            "enabled": bool(hl_enabled),
            "requested": bool(want_humanlike),
            "source": hl_source,
            "mode": "humanlike",
            "mode_label": "拟人弦·实时（纯弦上下文）" if rt_enabled else "拟人弦 v2",
            "variant": "realtime_pure_string" if rt_enabled else "hybrid_raw_turns",
            "context_mode": "pure_string" if rt_enabled else "raw_recent_turns",
            "raw_history_in_prompt": False if rt_enabled else None,
            "realtime": rt_meta,
            "self_talk": st_meta,
            "prompt_style": hl_cfg.get("prompt_style") or hl_cfg.get("prompt") or "behavior3",
            "profile": hl_cfg.get("profile") or "balanced",
            "recent_turns": hl_cfg.get("recent_turns") or hl_cfg.get("recent_history_turns"),
            "beta": _d(hl_cfg.get("tone")).get("beta", _d(hl_cfg.get("slow_film")).get("beta", hl_cfg.get("beta"))),
        },
    }
    return cfg, meta


def describe_error(exc: BaseException, stage: str = "startup", meta: dict | None = None) -> dict:
    """Map an exception to a friendly Chinese title / message / hint (+ raw text)."""
    meta = meta or {}
    raw = f"{type(exc).__name__}: {exc}"
    text = raw.lower()
    title = "出了点问题"
    message = str(exc) or raw
    hint = ""

    if any(k in text for k in ("out of memory", "cuda oom", "outofmemory", "allocation on device", "cublas")):
        title = "显存不足"
        message = "加载或生成时显存不够了。"
        hint = ("请关闭占用 GPU 的程序后重试；或先用 --mock 离线体验（不加载 Qwen，回复是占位文本）；"
                "也可通过 --config 降低 max_context_tokens。")
    elif ("mismatched size" in text or "parameter" in text and "budget" in text) or "parameter budget exceeded" in text:
        title = "参数预算超限"
        message = "当前配置的总参数量超过了 <3B 的硬预算，引擎拒绝启动。"
        hint = "请检查 custom 配置里的外挂模块/读出头/适配器；默认配置为 Qwen 2.274B + 本产品 0 参数。"
    elif "runtimeguarderror" in text or "forbids backward" in text or "forbids torch.autograd.grad" in text or "forbids optimizer.step" in text or "must run with grad disabled" in text:
        title = "无梯度守卫拦截"
        message = "运行时守卫拦截了一次被禁止的训练/反传调用，本轮已中止。"
        hint = "涌澜之心运行时只做推理：不允许 backward / autograd.grad / optimizer.step。请保留日志以便排查。"
    elif "hash verification failed" in text or "param_hash_match" in text:
        title = "参数哈希校验不一致"
        message = "冻结权重的参数哈希在启动前后不一致，关闭校验失败。"
        hint = "正式运行请勿跳过参数哈希（--no-verify-hash 仅调试）。请检查磁盘/权重文件是否有其他程序改动。"
    elif any(k in text for k in ("humanlike", "拟人弦", "string_core", "弦实验", "string-mode", "--string", "互斥",
                                 "realtime", "实时纯弦", "humanlike_hybrid", "humanlike-hybrid", "pure_string")):
        title = "运行模式未就绪 / 参数冲突"
        message = str(exc) or raw
        hint = ("实时纯弦需要 product 引擎支持 --humanlike-realtime；旧 hybrid 用 start_surgemind_hybrid.bat，"
                "经典用 start_surgemind_classic.bat，旧弦用 start_surgemind_string.bat。"
                "--humanlike-realtime、--humanlike-hybrid、--string、--classic 不能互相冲突。")
    elif any(k in text for k in ("custom config", "自定义配置", "jsondecodeerror", "gui_overrides", "unknown profile", "未知档位", "未知场后端", "no such file")):
        title = "配置或文件路径有问题"
        message = str(exc) or raw
        hint = "请检查 --config / --profile / --conversation 参数，以及 gui_overrides.json 是否合法。"
    elif any(k in text for k in ("does not appear to have a file named", "not a local folder", "checkpoint", "safetensors", "model.path", "tokenizer", "repo id")):
        title = "模型或数据文件找不到 / 无法加载"
        message = str(exc) or raw
        hint = (f"当前 model.path = {meta.get('model_path', '见配置')}。请确认权重目录在本机存在，"
                "或在自定义 --config 中设置 model.path；默认官方路径为 D:\\models\\qwen3.5-2b-official。")
    elif any(k in text for k in ("cuda", "nvidia", "gpu", "torch not compiled")):
        title = "GPU / CUDA 不可用"
        message = str(exc) or raw
        hint = "请检查显卡驱动与 CUDA 版 PyTorch；也可先用 --mock。强制 model.device=cpu 会很慢。"
    elif "conversation id" in text:
        title = "会话 id 不合法"
        message = "会话 id 只能包含字母、数字、下划线、点和短横线（1–80 字符）。"
        hint = "例如 gui_main 或 gui-20261218-1905。"
    elif "permission" in text or "access is denied" in text or "拒绝访问" in text:
        title = "没有文件写入权限"
        message = str(exc) or raw
        hint = "请检查 state / logs / data 目录的写权限；日志里记录了完整错误。"
    elif "no module named" in text or "modulenotfounderror" in text or "importerror" in text:
        title = "运行环境缺少依赖"
        message = str(exc) or raw
        hint = "请使用产品自带的 .venv（D:\\SurgeMind\\.venv\\Scripts\\python.exe）；不要用系统 Python 启动。"
    elif stage == "send":
        title = "本轮回复失败"
        message = str(exc) or raw
        hint = "本轮未写入对话档案；可重试。若提示显存不足，请关闭占用 GPU 的程序，或先用 --mock。"
    elif stage == "close":
        title = "保存 / 退出校验失败"
        message = str(exc) or raw
        hint = "对话历史通常已保存；请查看日志确认参数哈希与守卫状态。"
    else:
        title = "引擎启动失败"
        hint = "请查看下方错误信息与日志；可先尝试 --mock 判断是否为模型/显存问题。"

    message = message if len(message) <= 800 else message[:800] + "…"
    return {"title": title, "message": message, "hint": hint, "raw": raw, "stage": stage}


def format_exception(exc: BaseException) -> str:
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
