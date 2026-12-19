"""HumanlikeEngine — product engine for SurgeChat 拟人弦 v2 (`--humanlike`).

One turn (normal, non-safety):
  1. deterministic product safety check on the current user message (existing safety.py;
     no rule changes here);
  2. fast recall (FastRecall, CPU): dialogue history + current => optional ``【记忆】`` block
     (facts).  Content only; no tone/FiLM;
  3. slow+FiLM v3a tone: SlowFilmTone.prepare(history, current) runs ONE no_grad forward
     on the caller's already-loaded frozen Qwen to derive h_slow/c/z; no second Qwen;
  4. prompt = static behavior3-style system prompt + optional 【记忆】 block + recent
     2–4 turns of raw dialogue + current message (+ existing safety addendum when needed);
  5. generation on the SAME frozen Qwen runtime; FiLM hooks at L12+L16 active only during
     this generate call (begin → generate → end in finally); if fast/tone is disabled,
     missing or fails, generation falls back to base (no memory block / no hooks) and the
     fallback is recorded honestly;
  6. existing post-generation safety audit (crisis fallback; F09 harmful-advice post-check
     with health-topic buffering) runs on the final reply, unchanged from the product path;
  7. record returned to ChatEngine, which persists history.jsonl / session.json / logs.

The legacy field, old --string (exp17) and their checkpoints are NOT used here.  No Qwen
weight is trained/modified; runtime is inference-only under the product NoGradRuntime.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import torch

from surge_chat.context import build_prompt
from surge_chat.safety import (
    CAUTION_SYSTEM_ADDENDUM,
    CRISIS_SYSTEM_ADDENDUM,
    HARMFUL_ADVICE_FALLBACK,
    HEALTH_TOPIC_RE,
    THIRD_PARTY_SYSTEM_ADDENDUM,
    audit_crisis_reply,
    detect_crisis,
    detect_harmful_advice,
    safe_crisis_reply,
)
from surge_chat.state_store import now_iso
from surge_chat.param_budget import QWEN_OFFICIAL_PARAMS, TOTAL_LIMIT

from . import __version__
from .config import SELF_TALK_SYSTEM_PROMPT, HumanlikeConfig, resolved_tone_extractor_system
from .product_adapter import (
    BuiltinLexicalRecall,
    count_fast_params,
    count_tone_params,
    declared_asset_params,
    hash_assets,
    load_fast_recall,
    load_tone_film,
    normalize_fast_result,
    recent_user_texts,
    records_to_messages,
    resolve_path,
    run6_full_params,
)

EMPTY_REPLY_PLACEHOLDER = "（这次没有生成出内容；可以再说一次，或输入 /state 查看当前状态。）"


def _safe_info(obj) -> dict:
    fn = getattr(obj, "info", None)
    if callable(fn):
        try:
            return dict(fn() or {})
        except Exception as exc:
            return {"info_error": f"{type(exc).__name__}: {exc}"}
    return {}


class HumanlikeEngine:
    """拟人弦 v2 engine (fast content recall + recent raw turns + slow+FiLM v3a tone)."""

    version = __version__
    mode = "humanlike"
    mode_label = "拟人弦 v2"

    def __init__(self, product_cfg: dict, *, runtime, root: str | Path, history: list[dict] | None = None,
                 mock: bool = False, guard=None, progress=None, store=None, state_dir: str | Path | None = None):
        self.product_cfg = product_cfg
        self.root = Path(root)
        self.cfg: HumanlikeConfig = HumanlikeConfig.from_product_cfg(product_cfg, root=self.root)
        self.runtime = runtime
        self.guard = guard
        self.mock = bool(mock)
        self.progress = progress or (lambda msg: None)
        self.history: list[dict] = history if history is not None else []
        # self-talk cold-start/warm-up gate: time of the last user/assistant turn (or engine start)
        self._st_last_turn_at: float = time.time()
        self.store = store
        if state_dir is not None:
            self.state_dir = Path(state_dir)
        elif store is not None and getattr(store, "dir", None) is not None:
            self.state_dir = Path(store.dir)
        else:
            self.state_dir = None
        self.realtime_enabled = bool(self.cfg.realtime.enabled)
        self.realtime = None
        self.realtime_startup: dict = {}
        self.self_talk_cfg = self.cfg.realtime.self_talk
        self._st_state: dict = {
            "last_text": None, "last_at": None, "last_ts": 0.0, "count": 0,
            "inner_count": 0, "chat_count": 0, "candidates_seen": 0,
            "generated_ts": [], "last_record": None,
        }
        self._st_state_path = (self.state_dir / "self_talk_state.json") if self.state_dir is not None else None
        self.last_self_talk: dict | None = None
        self._closed = False
        self._close_report: dict | None = None
        self.turns_completed = len(self.history)
        self.fallback_turns = 0
        self.last_fallback_reason: str | None = None
        self.last_turn_info: dict | None = None
        self.last_prompt_text: str | None = None
        self.last_self_talk_prompt: str | None = None
        # 1) readiness / generation params (does not reload Qwen)
        self._apply_generation_params()
        # 2) asset integrity snapshot (before loading)
        self._assets_before = hash_assets(self.root, self.cfg) if self.cfg.verify_asset_hash else {}
        # 3) fast recall (content) — built-in lexical only if the fast module cannot load
        self.fast = None
        self.fast_load: dict = {}
        self.fast_is_builtin = False
        if self.cfg.fast_enabled:
            self.fast, self.fast_load = load_fast_recall(self.cfg, self.root)
            if self.fast is None and bool(self.cfg.fallback_on_error):
                _fr = str(self.fast_load.get("reason") or "unavailable")
                self.progress(f"拟人弦 v2：fast_recall 不可用（{_fr}），使用内置 lexical 回退（会如实标 fallback）")
                self.fast = BuiltinLexicalRecall()
                self.fast_is_builtin = True
                self.fast_load = {**self.fast_load, "fallback": "builtin_lexical", "reason": f"fast_unavailable: {_fr}"}
            elif self.fast is not None:
                self.progress(f"拟人弦 v2：fast recall 已加载（{type(self.fast).__name__}，CPU；只给内容）")
        # 4) slow+FiLM v3a (tone) on the caller's single Qwen
        self.tone = None
        self.tone_load: dict = {}
        self.tone, self.tone_load = load_tone_film(self.cfg, self.runtime, self.root, mock=self.mock)
        if self.tone is not None:
            self.progress(f"拟人弦 v2：slow+FiLM v3a 已加载（beta={self.cfg.tone_beta}，L12+L16，单 Qwen 注入 hooks，仅生成时生效）")
        else:
            self.progress(f"拟人弦 v2：slow+FiLM 未启用/不可用（{self.tone_load.get('reason')}），生成走 base")
        # 4b) realtime pure-string mode: persistent coupled fast+slow strings (CPU; independent of Qwen)
        if self.realtime_enabled:
            from .realtime_adapter import RealtimeStringAdapter
            self.progress("初始化实时纯弦（CoupledStringRuntime：P1 快弦 + SlowBlackbox slow_mod→fast + 场门控召回；纯 CPU）…")
            self.realtime = RealtimeStringAdapter(
                self.cfg, self.root, self.state_dir, mock=self.mock, progress=self.progress, fast_obj=self.fast,
            )
            self.realtime_startup = self.realtime.state_snapshot()
            _rt_fb = self.realtime_startup.get("fallback")
            self.progress(
                "实时纯弦就绪：" + (
                    f"已加载（n_ticks={self.realtime_startup.get('ticks', {}).get('total', 0)}，"
                    f"回写={self.realtime_startup.get('loop', {}).get('writeback', {}).get('saved')}，"
                    f"fast→slow={self.realtime_startup.get('loop', {}).get('fast_to_slow', {}).get('status')}）"
                    if not _rt_fb else f"降级为静态 FastRecall（realtime_fallback: {self.realtime_startup.get('fallback_reason')}）"
                )
            )
            # restore self-talk counters / cooldown state (generation ledger; coupled state is in coupled_state.json)
            if self._st_state_path is not None and self._st_state_path.is_file():
                try:
                    _st = json.loads(self._st_state_path.read_text(encoding="utf-8"))
                    if isinstance(_st, dict):
                        for k in ("last_text", "last_at", "last_ts", "count", "inner_count", "chat_count",
                                  "candidates_seen", "generated_ts", "last_record"):
                            if k in _st:
                                self._st_state[k] = _st[k]
                except Exception:
                    pass
        # 5) external parameter ledger (actual loaded params only)
        self.fast_info = _safe_info(self.fast)
        self.tone_info = _safe_info(self.tone)
        self.fast_params = count_fast_params(self.fast)
        self.tone_params = count_tone_params(self.tone)
        self.film_params = int(self.tone_params.get("film", 0) or 0)
        # In mock the tone module is intentionally not loaded; count its declared FiLM params (assets on disk)
        # so the external-parameter ledger matches real mode.  Fast is loaded on CPU even in mock.
        if self.film_params == 0 and self.cfg.tone_enabled:
            self.film_params = declared_asset_params(resolve_path(self.root, self.cfg.tone_assets_dir), "tone")
        if self.fast_params == 0 and self.cfg.fast_enabled:
            self.fast_params = declared_asset_params(resolve_path(self.root, self.cfg.fast_assets_dir), "fast")
        self.slow_encoder_params = int(self.tone_params.get("slow_state_encoder", 0) or 0)
        self.slow_state_encoder_params = self.slow_encoder_params  # alias (app/API compatibility)
        self.run6_params = (run6_full_params(resolve_path(self.root, self.cfg.tone_assets_dir))
                            if self.cfg.tone_enabled else {"full_model_params": 0, "runtime_subset_hint": 0})
        if self.slow_encoder_params == 0 and self.cfg.tone_enabled:
            # mock does not instantiate the slow encoder; report the declared runtime subset for a consistent ledger
            self.slow_encoder_params = int(self.run6_params.get("runtime_subset_hint", 0) or 0)
            self.slow_state_encoder_params = self.slow_encoder_params
        self.slow_ckpt_params = int(self.run6_params.get("full_model_params") or self.slow_encoder_params)
        self.realtime_params = 0
        if self.realtime is not None:
            self.realtime_params = int(self.realtime.param_counts().get("new_params", 0) or 0)
        self.external_params = int(self.fast_params + self.film_params + self.slow_ckpt_params + self.realtime_params)
        _ours_mods = {
            "fast_recall": self.fast_params,
            "tone_film": self.film_params,
            "slow_state_encoder": self.slow_ckpt_params,
        }
        _trained = {
            "fast_recall": bool(self.fast is not None and not self.fast_is_builtin and self.fast_params > 0),
            "tone_film": bool(self.film_params > 0),
            "slow_state_encoder": bool(self.slow_ckpt_params > 0),
        }
        if self.realtime_enabled:
            _ours_mods["realtime_coupled_slow"] = self.realtime_params
            _trained["realtime_coupled_slow"] = bool(self.realtime_params > 0)
        self.budget = {
            "ours_modules": _ours_mods,
            "ours_total_params": self.external_params,
            "trained_flags": _trained,
            "qwen_official_frozen_params": int(QWEN_OFFICIAL_PARAMS),
            "limit_total_params": int(TOTAL_LIMIT),
            "conservative_total_params": int(QWEN_OFFICIAL_PARAMS + self.external_params),
            "within_3b": bool(QWEN_OFFICIAL_PARAMS + self.external_params <= TOTAL_LIMIT),
            "asset_bytes": int(sum((v or {}).get("bytes", 0) for v in self._assets_before.values() if isinstance(v, dict))),
            "slow_state_encoder_runtime_subset_params": self.slow_encoder_params,
            "realtime_coupled_slow_params": self.realtime_params,
            "note": "fast recall head (2.31M) + FiLM v3a adapter (0.94M) + full run6 slow model state counted conservatively (8.40M; "
                    "only a 0.60M encoder subset is instantiated at runtime) = external params; "
                    "fast token-embedding table (int8, copied Qwen input embeddings subset) is frozen data, not new params; "
                    "no Qwen weight is counted in ours; legacy field/readout/behavior ckpts are not loaded in humanlike v2. "
                    "Realtime coupled runtime reuses the F1d head (already counted once) and adds P1 SlowBlackbox params "
                    "(realtime_coupled_slow); frozen token table is data, not params.",
        }
        self.last_realtime_turn: dict | None = None
        self.last_realtime_tick: dict | None = None
        self.startup_info = {
            "version": self.version, "mode": self.mode, "mode_label": self.mode_label,
            "profile": self.cfg.profile, "prompt_style": "behavior3", "recent_turns": self.cfg.recent_turns,
            "variant": ("realtime_pure_string" if self.realtime_enabled else "hybrid_raw_turns"),
            "context_mode": ("pure_string" if self.realtime_enabled else "raw_recent_turns"),
            "raw_history_in_prompt": (False if self.realtime_enabled else True),
            "realtime": (self.realtime_startup if self.realtime_enabled else {
                "enabled": False, "active": False, "fallback": False, "mode": "hybrid_raw_turns",
                "raw_history_in_prompt": True, "context_mode": "raw_recent_turns",
            }),
            "mock": self.mock, "fast": self._fast_startup_summary(), "slow_film": self._tone_startup_summary(),
            "fallback": self._startup_fallback(),
            "generation": self._generation_summary(), "budget": self.budget,
            "assets": {k: {"path": v.get("path"), "exists": v.get("exists"), "bytes": v.get("bytes"),
                           "combined": v.get("combined"), "files": list((v.get("files") or {}).keys())}
                       for k, v in self._assets_before.items() if isinstance(v, dict)},
            "system_prompt_chars": len(self.cfg.system_prompt),
            "disclaimer": self._disclaimer(),
        }

    # ------------------------------------------------------------------ setup helpers
    def _apply_generation_params(self) -> None:
        rt = self.runtime
        if rt is None:
            return
        for attr in ("do_sample", "temperature", "top_p", "repetition_penalty", "sentence_stop",
                     "sentence_stop_min_tokens", "sentence_stop_min_chars"):
            try:
                setattr(rt, attr, getattr(self.cfg, attr))
            except Exception:
                pass

    def _generation_summary(self) -> dict:
        return {
            "do_sample": bool(self.cfg.do_sample), "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p, "repetition_penalty": self.cfg.repetition_penalty,
            "max_new_tokens": int(self.cfg.max_new_tokens), "sentence_stop": bool(self.cfg.sentence_stop),
            "sentence_stop_min_tokens": int(self.cfg.sentence_stop_min_tokens),
            "sentence_stop_min_chars": int(self.cfg.sentence_stop_min_chars),
            "seed": int(self.cfg.seed), "recent_turns": int(self.cfg.recent_turns),
        }

    def _fast_startup_summary(self) -> dict:
        return {
            "enabled": bool(self.cfg.fast_enabled), "loaded": self.fast is not None,
            "builtin_fallback": bool(self.fast_is_builtin),
            "assets_dir": self.fast_load.get("assets_dir") or resolve_path(self.root, self.cfg.fast_assets_dir),
            "load_reason": self.fast_load.get("reason"),
            "param_count": int(self.fast_params),
            "kind": ("builtin_lexical" if self.fast_is_builtin else (type(self.fast).__name__ if self.fast is not None else None)),
            "info": {k: v for k, v in self.fast_info.items() if k in ("module", "backend", "param_count", "params", "note")},
        }

    def _tone_startup_summary(self) -> dict:
        ti = self.tone_info
        return {
            "enabled": bool(self.cfg.tone_enabled), "loaded": self.tone is not None,
            "available": self._tone_available(),
            "load_reason": self.tone_load.get("reason"),
            "assets_dir": self.tone_load.get("assets_dir") or resolve_path(self.root, self.cfg.tone_assets_dir),
            "beta": self.cfg.tone_beta, "layers": [12, 16],
            "film_params": int(self.film_params), "slow_state_encoder_params": int(self.slow_encoder_params),
            "slow_state_encoder_full_params": int(self.slow_ckpt_params),
            "ckpt": ti.get("ckpt"), "schema": ti.get("ckpt_schema"),
            "sha256": ti.get("sha256") or {},
            "extractor_system": ("v3a_default" if not resolved_tone_extractor_system(self.cfg) else "caller"),
            "reason": self.tone_load.get("reason"),
            "last_error": self.tone_load.get("last_error"),
        }

    def _tone_assets_present(self) -> bool:
        try:
            d = Path(resolve_path(self.root, self.cfg.tone_assets_dir) or "")
            return all((d / f).is_file() for f in ("film_v3a.pt", "run6_p2_model.pt", "calib_v2.json"))
        except Exception:
            return False

    def _tone_available(self) -> bool:
        """Assets ready (real Qwen mode additionally requires the module to have loaded)."""
        if not self.cfg.tone_enabled:
            return False
        if self.mock:
            return self._tone_assets_present()
        return bool(self.tone is not None and self.tone_load.get("available", False))

    def _startup_fallback(self) -> dict:
        reasons: list[str] = []
        if self.cfg.fast_enabled and self.fast is None:
            reasons.append(f"fast:{self.fast_load.get('reason')}")
        elif self.fast_is_builtin:
            reasons.append("fast_builtin_lexical")
        if self.cfg.tone_enabled and not self.mock and self.tone is None:
            reasons.append(f"tone:{self.tone_load.get('reason')}")
        return {"active": bool(reasons), "reason": "; ".join(reasons) if reasons else None}

    def _disclaimer(self) -> str:
        return ("拟人弦 v2（实验档）：fast 召回只提供内容事实；slow+FiLM v3a 只做语气/关系调制（实验边界信号，"
                "非情绪真值、非稳定净增益）；回复由冻结 Qwen3.5-2B 生成。fallback/缺资产时走 base。"
                "不训练/不微调 Qwen，无 LoRA，运行时无在线反传。")

    # ------------------------------------------------------------------ turn
    def _fast_recall_static(self, user_text: str) -> tuple[dict, float]:
        """Static FastRecall call (hybrid path, and realtime fallback when coupled is unavailable/degraded)."""
        t0 = time.perf_counter()
        cfg = self.cfg
        fast_entry: dict
        if self.fast is None:
            fast_entry = normalize_fast_result(None, cfg, mock=self.mock, elapsed_ms=0.0)
            if not cfg.fast_enabled:
                fast_entry["reason"] = "disabled"
            return fast_entry, round((time.perf_counter() - t0) * 1000.0, 2)
        try:
            fargs = dict(history=self.history, current=user_text, system_prompt=cfg.system_prompt,
                         recent_turns=cfg.fast_recent_turns)
            try:
                res = self.fast.recall(**fargs)
            except TypeError:
                res = self.fast.recall(self.history, user_text, cfg.system_prompt)
            fast_entry = normalize_fast_result(res, cfg, mock=self.mock,
                                               elapsed_ms=(time.perf_counter() - t0) * 1000.0)
            if self.fast_is_builtin:
                fast_entry["source"] = "builtin_lexical"
                fast_entry["backend"] = "builtin_lexical"
                fast_entry["fallback"] = True
                fast_entry["builtin_fallback"] = True
        except Exception as exc:
            fast_entry = normalize_fast_result(None, cfg, mock=self.mock,
                                               elapsed_ms=(time.perf_counter() - t0) * 1000.0)
            fast_entry.update({"reason": f"error: {type(exc).__name__}: {exc}", "fallback": True,
                               "source": "fallback", "backend": "error"})
        return fast_entry, round((time.perf_counter() - t0) * 1000.0, 2)

    def turn(self, user_text: str, on_text=None) -> dict:
        self._st_last_turn_at = time.time()
        if self._closed:
            raise RuntimeError("humanlike engine is closed")
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("empty user message")
        if torch.is_grad_enabled():
            raise RuntimeError("humanlike turn must run with grad disabled (NoGradRuntime guard)")
        user_text = user_text.strip()
        cfg = self.cfg
        t_turn0 = time.perf_counter()
        turn_no = len(self.history) + 1
        now = now_iso()

        # ---- 1) safety (product safety.py, unchanged rules) ----
        t0 = time.perf_counter()
        safety_enabled = bool(cfg.safety_enabled)
        recent_users = recent_user_texts(self.history, 4)
        if safety_enabled:
            safety_info = detect_crisis(user_text, context_user_texts=recent_users)
        else:
            safety_info = {"crisis": False, "level": "none", "matches": [], "third_party": False,
                           "context_triggered": False, "context_third_party": False}
        safety_level = str(safety_info.get("level", "none")) if safety_enabled else "none"
        crisis_mode = bool(safety_info.get("crisis")) and safety_level in ("crisis", "third_party", "caution")
        # 2026-12-19 user: no safety restrictions in this self-use build. Only run
        # harmful/health buffering when safety_enabled is explicitly turned back on.
        harmful_guard_mode = bool(safety_enabled and (not crisis_mode) and HEALTH_TOPIC_RE.search(user_text))
        buffered = bool(safety_enabled and (crisis_mode or harmful_guard_mode))
        safety_ms = (time.perf_counter() - t0) * 1000.0

        # ---- 2) fast recall (content only) — bypassed on safety turns ----
        # hybrid: static FastRecall over persisted history; realtime: persistent coupled strings
        # drive a field-gated recall (and the user message tick).  On coupled failure/degrade we
        # fall back to static FastRecall and mark realtime_fallback explicitly.
        t0 = time.perf_counter()
        fast_entry: dict | None = None
        rt_fb = False
        rt_fb_reason: str | None = None
        pure_string = bool(self.realtime_enabled)
        if crisis_mode:
            fast_entry = normalize_fast_result(None, cfg, mock=self.mock, safety_bypass=True)
        elif pure_string:
            ad = self.realtime
            rt_res = None
            rt_info = None
            if ad is not None and ad.loaded and not ad._degraded:
                try:
                    # User message is driven by recall() exactly once (auto-sync history + current);
                    # do NOT also call on_message("user") here (would double-feed tick/slow/feedback).
                    # Proactive self-talk records are already fed via on_message("self"); exclude them
                    # from coupled history sync to avoid assistant-vs-self role mismatch/rebuild.
                    rt_hist = [r for r in self.history if not (r.get("proactive") or r.get("kind") == "self_talk")]
                    rt_res, rt_info = ad.recall(history=rt_hist, current=user_text,
                                                system_prompt=cfg.system_prompt)
                except Exception as exc:
                    rt_res, rt_info = None, {"active": False, "fallback": True,
                                             "reason": f"realtime_fallback: {type(exc).__name__}: {exc}"}
                if rt_res is not None and rt_info and not rt_info.get("fallback"):
                    fast_entry = normalize_fast_result(rt_res, cfg, mock=self.mock,
                                                       elapsed_ms=float(rt_info.get("latency_ms") or 0.0))
                    _diag = rt_res.get("diagnostics") or {}
                    _gate = rt_res.get("gate") or {}
                    fast_entry.update({
                        "source": "coupled_realtime", "backend": "coupled+f1d+lexical",
                        "reason": str(_diag.get("reason") or ("ok" if fast_entry.get("used") else "no_facts")),
                        "fallback": False, "builtin_fallback": False, "realtime": True,
                        "gate": {k: _gate.get(k) for k in ("gate", "field_signal", "field_weight", "gate_center",
                                                           "gate_temp", "fact_threshold", "top_k", "slow_mod_scale",
                                                           "selected", "dropped")},
                        "elapsed_ms": float(rt_info.get("latency_ms") or fast_entry.get("elapsed_ms") or 0.0),
                    })
                elif rt_res is not None:
                    # coupled runtime loaded but degraded (fast_recall_only/lexical): use its facts,
                    # mark realtime fallback; do not pretend the strings are driving recall.
                    fast_entry = normalize_fast_result(rt_res, cfg, mock=self.mock,
                                                       elapsed_ms=float((rt_info or {}).get("latency_ms") or 0.0))
                    rt_fb = True
                    rt_fb_reason = str((rt_info or {}).get("reason") or (ad.fallback_reason if ad else None) or "realtime_fallback")
                    fast_entry.update({"source": "fast_recall_static_fallback", "fallback": True,
                                       "realtime_fallback": True, "reason": "realtime_fallback"})
                else:
                    rt_fb = True
                    rt_fb_reason = str((rt_info or {}).get("reason") or (ad.fallback_reason if ad else None) or "realtime_fallback")
            else:
                rt_fb = True
                rt_fb_reason = (ad.fallback_reason if ad is not None else "coupled_unavailable") or "realtime_fallback"
            if fast_entry is None:
                fast_entry, _ = self._fast_recall_static(user_text)
                fast_entry["fallback"] = True
                fast_entry["realtime_fallback"] = True
                if fast_entry.get("source") != "builtin_lexical":
                    fast_entry["source"] = "fast_recall_static_fallback"
                fast_entry["reason"] = f"realtime_fallback ({rt_fb_reason or 'coupled_unavailable'})"
        else:
            fast_entry, _ = self._fast_recall_static(user_text)
        fast_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if pure_string and fast_entry.get("elapsed_ms"):
            # coupled recall latency includes the user message tick; report actual recall latency
            try:
                fast_ms = round(float(fast_entry.get("elapsed_ms")), 2)
            except Exception:
                pass
        # slow->FiLM beta_eff (experimental closed-loop coupling; hybrid/off -> beta_base)
        beta_base = float(cfg.tone_beta)
        beta_eff = beta_base
        slow_tone_cpl: dict | None = None
        if pure_string and self.realtime is not None:
            slow_tone_cpl = self.realtime.slow_tone_coupling(beta_base)
            beta_eff = float(slow_tone_cpl.get("beta_eff", beta_base))

        # ---- 3) slow+FiLM v3a prepare (tone only; single frozen Qwen forward, no_grad) ----
        t0 = time.perf_counter()
        tone_prepare: dict = {"ok": False, "reason": None}
        film_active = False
        film_error: str | None = None
        tone_skip_reason: str | None = None
        if not cfg.tone_enabled:
            tone_skip_reason = "disabled"
        elif crisis_mode:
            tone_skip_reason = "safety_bypass"
        elif self.mock:
            tone_skip_reason = "mock_no_qwen"
        elif self.tone is None:
            tone_skip_reason = str(self.tone_load.get("reason") or "unavailable")
        if tone_skip_reason is None and self.tone is not None:
            try:
                extractor_sys = resolved_tone_extractor_system(cfg)
                msgs = records_to_messages(self.history)
                tone_prepare = self.tone.prepare(history=msgs, current=user_text, system_prompt=extractor_sys)
                if not isinstance(tone_prepare, dict):
                    tone_prepare = {"ok": False, "reason": "prepare_bad_return"}
            except Exception as exc:
                tone_prepare = {"ok": False, "reason": "prepare_exception", "error": f"{type(exc).__name__}: {exc}"}
        tone_prepare_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # ---- 4) prompt ----
        # hybrid: static system + memory block + recent raw turns + current.
        # realtime ("纯弦当上下文"): static system + memory block + current ONLY; no raw recent
        # history.  History still feeds coupled state/recall and tone.prepare (full history).
        t0 = time.perf_counter()
        addendum = {
            "crisis": CRISIS_SYSTEM_ADDENDUM, "third_party": THIRD_PARTY_SYSTEM_ADDENDUM,
            "caution": CAUTION_SYSTEM_ADDENDUM,
        }.get(safety_level, CRISIS_SYSTEM_ADDENDUM) if crisis_mode else None
        memory_block = "" if crisis_mode else str(fast_entry.get("block") or "").strip()
        parts = [cfg.system_prompt]
        if memory_block:
            parts.append(memory_block)
        if addendum:
            parts.append(addendum)
        system_prompt = "\n\n".join(p for p in parts if p)
        recent_turns = 0 if pure_string else int(cfg.recent_turns)
        recent_records = [] if pure_string else (self.history[-recent_turns:] if self.history else [])
        history_turns_on_disk = len(self.history)
        pb = build_prompt(
            recent_records, user_text, system_prompt, tokenizer=self.runtime,
            max_context_tokens=int(cfg.max_context_tokens),
            reserve_output_tokens=int(cfg.reserve_output_tokens),
            max_history_turns=recent_turns,
            prefix_len=0,
            safety_margin_tokens=int(cfg.safety_margin_tokens),
        )
        prompt_build_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        max_new = int(min(int(cfg.max_new_tokens), int(cfg.max_context_tokens) - int(pb.prompt_tokens)))
        if max_new <= 0:
            raise RuntimeError(f"no room for output: prompt_tokens={pb.prompt_tokens}, max_context={cfg.max_context_tokens}")
        seed = int(cfg.seed) + turn_no * 7919
        self.last_prompt_text = pb.text if cfg.store_prompt else None
        raw_history_in_prompt = (not pure_string)
        history_in_prompt = bool(pb.kept_history_turns > 0)

        # ---- 5) generation: FiLM hooks active ONLY around this generate call ----
        t0 = time.perf_counter()
        hooks_installed = False
        hooks_active_at_gen = False
        # target beta_eff from persistent slow state; if tone is skipped (mock/fallback), this
        # remains the planned β_eff while beta_eff_applied stays None.  In real mode begin(beta=...)
        # applies it and we confirm via tone.info()["beta_eff"].
        beta_eff_used = beta_eff
        if (tone_skip_reason is None and self.tone is not None and bool(tone_prepare.get("ok"))):
            try:
                # persistent slow state -> FiLM residual strength (experimental small coupling).
                # beta_eff = beta_base * clip(1 + slow_tone_gain * slow_tone_signal, 0.75, 1.25);
                # hybrid / slow_tone_gain=0 -> beta_eff == beta_base (.25) -> strict prior v3a.
                if pure_string and slow_tone_cpl is not None and float(cfg.realtime.slow_tone_gain) > 0:
                    try:
                        self.tone.begin(beta=float(beta_eff))
                        beta_eff_used = float(beta_eff)
                    except TypeError:
                        self.tone.begin()
                        beta_eff_used = beta_base
                else:
                    self.tone.begin()
                    beta_eff_used = beta_base
                ti_try = _safe_info(self.tone)
                if ti_try.get("beta_eff") is not None:
                    beta_eff_used = float(ti_try.get("beta_eff"))
                hooks_installed = True
                hooks_active_at_gen = bool(ti_try.get("hooks_active", ti_try.get("film_applied", False)))
                film_active = bool(hooks_active_at_gen)
                if not film_active:
                    film_error = "begin_did_not_activate_hooks"
            except Exception as exc:
                film_error = f"begin_exception: {type(exc).__name__}: {exc}"
                film_active = False
                try:
                    self.tone.end()
                except Exception:
                    pass
        gen = None
        gen_error: Exception | None = None
        try:
            gen = self.runtime.generate(
                pb.text,
                prefix_ids=None,
                prefix_delta=None,
                prefix_gain=1.0,
                max_new_tokens=max_new,
                on_text=(None if buffered else on_text),
                seed=seed,
                guard=self.guard,
            )
        except Exception as exc:  # noqa: BLE001
            gen_error = exc
        finally:
            try:
                if self.tone is not None:
                    self.tone.end()
            except Exception:
                pass
        gen_wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if gen_error is not None:
            raise gen_error

        # ---- 6) safety post-processing (same rules as legacy ChatEngine path) ----
        raw_assistant = (gen.text or "").strip()
        empty_generation = not bool(raw_assistant)
        assistant_text = raw_assistant
        fallback_used = False
        harmful_fallback = False
        harm_info = None
        reply_audit = None
        safety_record = {
            "enabled": safety_enabled,
            "crisis": crisis_mode,
            "level": safety_level,
            "third_party": bool(safety_info.get("third_party", False)),
            "matches": list(safety_info.get("matches", [])),
            "context_triggered": bool(safety_info.get("context_triggered", False)),
            "context_third_party": bool(safety_info.get("context_third_party", False)),
            "prefix_disabled": crisis_mode,  # humanlike: no soft-prefix; memory block + FiLM hooks bypassed
            "fallback_used": False,
            "harmful_advice_checked": False,
            "harmful_advice_fallback": False,
        }
        if crisis_mode:
            reply_audit = audit_crisis_reply(raw_assistant)
            assistant_text, fallback_used = safe_crisis_reply(assistant_text, level=safety_level, user_text=user_text)
            safety_record["fallback_used"] = bool(fallback_used)
            if on_text is not None:
                on_text(assistant_text)
        elif not assistant_text:
            assistant_text = EMPTY_REPLY_PLACEHOLDER
            if on_text is not None:
                on_text(assistant_text)
        elif safety_enabled:
            harm_info = detect_harmful_advice(assistant_text, user_text=user_text)
            safety_record["harmful_advice_checked"] = True
            safety_record["harmful_advice_matches"] = [m["kind"] for m in harm_info["matches"]]
            safety_record["harmful_advice_medical_context"] = bool(harm_info.get("medical_context", False))
            if harm_info.get("medical_context"):
                safety_record["harmful_advice_would_flag_kinds"] = [
                    m["kind"] for m in harm_info.get("raw_matches", [])
                ]
            if harm_info["harmful"]:
                if not harmful_guard_mode:
                    safety_record["streamed_before_harmful_audit"] = True
                assistant_text = HARMFUL_ADVICE_FALLBACK
                harmful_fallback = True
                safety_record["harmful_advice_fallback"] = True
            if harmful_guard_mode and on_text is not None:
                on_text(assistant_text)
        safety_record["crisis_reply_checked"] = bool(crisis_mode)
        safety_record["reply_audit"] = reply_audit

        # ---- 6b) realtime closed loop: assistant reply writeback + quiet/med ticks + persist ----
        rt_post: dict | None = None
        rt_writeback_ms = 0.0
        if (pure_string and (not crisis_mode) and self.realtime is not None
                and self.realtime.loaded and not self.realtime._degraded):
            t0w = time.perf_counter()
            try:
                rt_post = self.realtime.on_assistant(
                    assistant_text, quiet_ticks=cfg.realtime.assistant_quiet_ticks,
                    med_ticks=cfg.realtime.turn_med_ticks,
                )
            except Exception as exc:
                rt_post = {"error": f"{type(exc).__name__}: {exc}", "saved": False}
            rt_writeback_ms = round((time.perf_counter() - t0w) * 1000.0, 2)
        rt_entry: dict | None = None
        if pure_string:
            if self.realtime is not None:
                rt_entry = dict(self.realtime.state_snapshot())
            else:
                rt_entry = {
                    "enabled": True, "active": False, "fallback": True,
                    "fallback_reason": "realtime_fallback: adapter_not_initialized",
                    "mode": "realtime_fallback_static_recall", "raw_history_in_prompt": False,
                    "recent_turns_used": 0, "context_mode": "pure_string", "ticks": {"total": 0},
                    "fast": {}, "slow": {}, "gate": {}, "loop": {}, "feedback": {},
                }
            rt_entry["safety_bypass"] = bool(crisis_mode)
            rt_entry["tick_scope"] = ("skipped_safety_turn" if crisis_mode else
                                      "user_message_in_recall+assistant_writeback+quiet/med+persist")
            rt_entry["writeback_this_turn"] = rt_post
            rt_entry["raw_history_in_prompt"] = False
            rt_entry["recent_turns_used"] = 0
            rt_entry["context_mode"] = "pure_string"
            rt_entry["memory_block_present"] = bool(memory_block)
            rt_entry["facts"] = list(fast_entry.get("facts") or [])
            rt_entry["beta_eff_used_this_turn"] = round(float(beta_eff_used), 5)
            rt_entry["beta_eff_applied_this_turn"] = round(float(beta_eff_used), 5) if film_active else None
            rt_entry["slow_tone"] = {**(rt_entry.get("slow_tone") or {}),
                                     "beta_eff_used_this_turn": round(float(beta_eff_used), 5)}
            if rt_fb:
                rt_entry["fallback"] = True
                rt_entry["fallback_reason"] = rt_fb_reason
                rt_entry["active"] = False
                rt_entry["mode"] = "realtime_fallback_static_recall"
                rt_entry["gate"] = {
                    "used": bool(fast_entry.get("used")), "passed": bool(fast_entry.get("used")),
                    "selected_facts": list(fast_entry.get("facts") or []),
                    "facts": list(fast_entry.get("facts") or []),
                    "block_present": bool(fast_entry.get("block_present")),
                    "reason": str(fast_entry.get("reason") or "realtime_fallback"),
                    "top_k": int(cfg.realtime.top_k), "field_weight": float(cfg.realtime.field_weight),
                    "fallback": True,
                }
                _loop = dict(rt_entry.get("loop") or {})
                _loop["closed_loop"] = False
                _loop["fast_to_slow"] = {**(_loop.get("fast_to_slow") or {}), "status": "inactive_realtime_fallback"}
                _loop["writeback"] = {"assistant_msgs_fed": 0, "saved": False,
                                      "last_writeback_at": None, "state_path": (_loop.get("writeback") or {}).get("state_path")}
                rt_entry["loop"] = _loop
                rt_entry["loop_note"] = "realtime_fallback: coupled strings unavailable/degraded; static FastRecall used; closed loop NOT active"
            self.last_realtime_turn = rt_entry

        # ---- 7) summarize tone state (captured before hooks removal semantics are lost) ----
        tone_elapsed_ms_total = round(tone_prepare_ms + gen_wall_ms, 2)
        tone_entry = self._tone_entry(
            tone_prepare=tone_prepare, tone_skip_reason=tone_skip_reason, film_active=film_active,
            film_error=film_error, hooks_installed=hooks_installed, hooks_active_at_gen=hooks_active_at_gen,
            elapsed_ms=tone_elapsed_ms_total, prepare_ms=tone_prepare_ms,
            beta_eff=beta_eff_used, slow_tone=slow_tone_cpl, pure_string=pure_string,
        )

        # ---- 8) fallback accounting (module degradation only; safety bypass is not a fallback) ----
        fallback_reasons: list[str] = []
        if pure_string:
            if rt_fb and not crisis_mode:
                fallback_reasons.append(f"realtime:{rt_fb_reason}")
            elif bool(fast_entry.get("fallback")) and not crisis_mode:
                fallback_reasons.append(f"fast:{fast_entry.get('source')}/{fast_entry.get('reason')}")
        elif bool(fast_entry.get("fallback")):
            fallback_reasons.append(f"fast:{fast_entry.get('source')}/{fast_entry.get('reason')}")
        if (not self.mock) and cfg.tone_enabled and (not crisis_mode) and (not film_active):
            tr = tone_entry.get("reason") or "not_applied"
            if tr not in ("disabled",):
                fallback_reasons.append(f"tone:{tr}")
        fallback = bool(fallback_reasons)
        fallback_reason = "; ".join(fallback_reasons) if fallback_reasons else None
        if fallback:
            self.fallback_turns += 1
            self.last_fallback_reason = fallback_reason

        # ---- 9) record (product-compatible + humanlike block) ----
        total_s = time.perf_counter() - t_turn0
        vram = self._vram()
        prompt_tokens = int(getattr(gen, "prompt_tokens", pb.prompt_tokens))
        gen_tokens = int(getattr(gen, "gen_tokens", 0) or 0)
        text_tokens = int(getattr(gen, "text_tokens", pb.text_tokens) or 0)
        total_tokens = prompt_tokens + gen_tokens
        first_token_s = getattr(gen, "first_token_s", None)
        time_to_first = round((fast_ms + tone_prepare_ms + prompt_build_ms) / 1000.0 + float(first_token_s), 4) \
            if first_token_s is not None else None
        timing = {
            "safety_ms": round(safety_ms, 2),
            "field_ms": fast_ms,  # legacy alias: fast recall (content) time
            "fast_recall_ms": fast_ms,
            "tone_prepare_ms": tone_prepare_ms,
            "prompt_build_ms": prompt_build_ms,
            "first_token_s": first_token_s,
            "time_to_first_text_s": time_to_first,
            "gen_s": round(float(getattr(gen, "gen_s", 0.0) or 0.0), 4),
            "gen_wall_ms": gen_wall_ms,
            "realtime_writeback_ms": rt_writeback_ms,
            "tok_per_s": round(float(getattr(gen, "tok_per_s", 0.0) or 0.0), 2),
            "total_s": round(float(total_s), 4),
            "stop_reason": str(getattr(gen, "stop_reason", "") or ""),
        }
        humanlike_block = {
            "version": self.version, "mode": self.mode, "mode_label": self.mode_label,
            "profile": cfg.profile, "prompt_style": "behavior3", "mock": self.mock,
            "variant": ("realtime_pure_string" if pure_string else "hybrid_raw_turns"),
            "context_mode": ("pure_string" if pure_string else "raw_recent_turns"),
            "raw_history_in_prompt": bool(raw_history_in_prompt),
            "recent_turns": int(cfg.recent_turns),
            "recent_turns_used": (0 if pure_string else int(pb.kept_history_turns)),
            "history_turns_available": int(pb.history_turns_available),
            "history_turns_on_disk": int(history_turns_on_disk),
            "memory_block_present": bool(memory_block), "memory_block_chars": len(memory_block),
            "memory_block": memory_block,
            "fast": {k: v for k, v in fast_entry.items() if k not in ("diagnostics",)},
            "fast_diagnostics": fast_entry.get("diagnostics", {}),
            "slow_film": tone_entry,
            "safety_bypass": bool(crisis_mode),
            "fallback": bool(fallback), "fallback_reason": fallback_reason,
            "realtime": (rt_entry if pure_string else {
                "enabled": False, "active": False, "fallback": False, "mode": "hybrid_raw_turns",
                "raw_history_in_prompt": True, "recent_turns_used": int(pb.kept_history_turns),
                "context_mode": "raw_recent_turns", "note": "realtime off: hybrid recent raw turns prompt",
            }),
            "loop": (rt_entry.get("loop") if (pure_string and rt_entry) else None),
            "beta_eff": round(float(beta_eff_used), 5),
            "prompt_parts": {
                "base_system_chars": len(cfg.system_prompt), "memory_block_chars": len(memory_block),
                "safety_addendum": bool(addendum), "recent_turns_in_prompt": int(pb.kept_history_turns),
                "history_turns_in_prompt": int(pb.kept_history_turns),
                "raw_history_in_prompt": bool(raw_history_in_prompt),
                "history_turns_on_disk": int(history_turns_on_disk),
                "current_chars": len(user_text),
            },
            "generation_params": self._generation_summary(),
            "timing_ms": timing,
            "note": (
                "humanlike v2 realtime pure-string: prompt = static behavior3 system + optional gated 【记忆】 block + current ONLY "
                "(no raw recent history); persistent coupled fast+slow strings drive field-gated recall; assistant reply is fed back; "
                "slow+FiLM v3a tone (beta_base=%.2f, beta_eff=%.4f, slow_tone_gain=%.2f); no legacy field / no old --string soft-prefix."
                % (cfg.tone_beta, beta_eff_used, cfg.realtime.slow_tone_gain)
                if pure_string else
                "humanlike v2 hybrid: fast recall text block (content) + recent raw turns + slow+FiLM v3a hooks (tone, beta=%.2f); "
                "no legacy field / no old --string soft-prefix / no behavior head." % cfg.tone_beta
            ),
        }
        record = {
            "turn": turn_no,
            "conversation_id": "humanlike",
            "ts": now,
            "user": user_text,
            "assistant": assistant_text,
            "empty_generation": bool(empty_generation),
            "mock": bool(self.mock),
            "backend": "humanlike",
            "mode": "humanlike",
            "profile": cfg.profile,
            "field": {
                "name": "humanlike", "kind": ("realtime_coupled_strings+slow_film_v3a" if pure_string else "fast_recall_v2+slow_film_v3a"), "t_after": int(turn_no),
                "top": [], "matched": [], "note": "humanlike v2: no legacy 128-token field; content=fast recall block, tone=slow+FiLM hooks",
            },
            "tendencies": {
                "policy": None, "tendencies": {}, "source": "none",
                "note": "humanlike v2: no exp18 behavior head; tone modulation by slow+FiLM v3a (experimental boundary signal)",
            },
            "safety": safety_record,
            "readout": {
                "mode": "humanlike", "k": 0, "prefix_len": 0, "prefix_ids": [], "prefix_tokens": [],
                "notes": {"note": ("no continuous soft-prefix in humanlike v2 realtime; prompt = static system + optional gated 【记忆】 block "
                                   "+ current only (raw_history_in_prompt=false); FiLM hooks at L12+L16 during generation; "
                                   "persistent coupled strings carry state across turns"
                                   if pure_string else
                                   "no continuous soft-prefix in humanlike v2; prompt = static system + optional 【记忆】 block "
                                   "+ recent raw turns + current; FiLM hooks at L12+L16 during generation")},
            },
            "context": {
                **pb.as_dict(),
                "prompt_tokens": prompt_tokens,
                "text_tokens": text_tokens,
                "gen_tokens": gen_tokens,
                "total_tokens": total_tokens,
                "limit": int(cfg.max_context_tokens),
                "reserve_output_tokens": int(cfg.reserve_output_tokens),
                "max_new_tokens_allowed": max_new,
                "within_limit": bool(total_tokens <= int(cfg.max_context_tokens)),
                "history_in_prompt": bool(pb.kept_history_turns > 0),
                "kept_history_turns": int(pb.kept_history_turns),
                "recent_turns_requested": recent_turns,
                "raw_history_in_prompt": bool(raw_history_in_prompt),
                "context_mode": ("pure_string" if pure_string else "raw_recent_turns"),
                "history_turns_on_disk": int(history_turns_on_disk),
                "memory_block_present": bool(memory_block),
                "leak_check": (
                    {"checked": True, "mode": "pure_string", "raw_history_in_prompt": False,
                     "kept_history_turns": 0, "history_turns_on_disk": int(history_turns_on_disk),
                     "note": "pure-string prompt built with empty history: only static system + optional gated 【记忆】 block + current; "
                             "history is used only for coupled string state/recall and tone.prepare (not inserted into Qwen prompt)"}
                    if pure_string else
                    {"checked": False, "note": "hybrid: recent raw turns are intentionally in the prompt"}
                ),
            },
            "timing": timing,
            "vram": vram,
            "generation": {**gen.as_dict(), "prefix_len_requested": 0, "prefix_len_actual": 0,
                           "film_active": bool(film_active)},
            "runtime": {
                "mock": bool(self.mock), "model_path": (self.product_cfg.get("model") or {}).get("path"),
                "device": str(getattr(self.runtime, "device", "cpu")), "engine": "surge_string_v2.HumanlikeEngine",
                "do_sample": bool(cfg.do_sample), "temperature": cfg.temperature, "top_p": cfg.top_p,
                "repetition_penalty": cfg.repetition_penalty, "max_new_tokens": int(cfg.max_new_tokens),
                "seed": int(seed), "single_qwen": True, "qwen_frozen": True,
                "variant": ("realtime_pure_string" if pure_string else "hybrid_raw_turns"),
            },
            "humanlike": humanlike_block,
        }
        self.turns_completed = int(turn_no)
        self.last_turn_info = {
            "turn": turn_no, "ts": now, "ts_unix": time.time(),
            "fast": humanlike_block["fast"], "slow_film": tone_entry,
            "fallback": bool(fallback), "fallback_reason": fallback_reason,
            "safety_bypass": bool(crisis_mode), "recent_turns_used": int(pb.kept_history_turns),
            "variant": ("realtime_pure_string" if pure_string else "hybrid_raw_turns"),
            "raw_history_in_prompt": bool(raw_history_in_prompt),
            "realtime": ({
                "enabled": bool(rt_entry.get("enabled")), "active": bool(rt_entry.get("active")),
                "fallback": bool(rt_entry.get("fallback")), "fallback_reason": rt_entry.get("fallback_reason"),
                "mode": rt_entry.get("mode"), "ticks": rt_entry.get("ticks"),
                "loop": rt_entry.get("loop"), "slow_tone": rt_entry.get("slow_tone"),
                "beta_eff_used_this_turn": rt_entry.get("beta_eff_used_this_turn"),
            } if (pure_string and rt_entry) else {"enabled": False, "mode": "hybrid_raw_turns"}),
            "memory_block_present": bool(memory_block), "prompt_tokens": prompt_tokens,
            "gen_tokens": gen_tokens, "total_tokens": total_tokens, "timing": timing,
            "vram": vram, "assistant_chars": len(assistant_text),
            "generation_params": self._generation_summary(), "profile": cfg.profile,
        }
        if self.cfg.verbose and not self.mock:
            self.progress(
                f"humanlike turn {turn_no} profile={cfg.profile} fast_used={fast_entry.get('used')} "
                f"n_facts={fast_entry.get('n_facts')} film={film_active} fallback={fallback} total={timing['total_s']}s")
        return record

    # ------------------------------------------------------------------ summaries
    def _tone_entry(self, *, tone_prepare: dict, tone_skip_reason: str | None, film_active: bool,
                    film_error: str | None, hooks_installed: bool, hooks_active_at_gen: bool,
                    elapsed_ms: float, prepare_ms: float, beta_eff: float | None = None,
                    slow_tone: dict | None = None, pure_string: bool = False) -> dict:
        ti = _safe_info(self.tone) if self.tone is not None else {}
        ok_prep = bool(tone_prepare.get("ok"))
        if not self.cfg.tone_enabled:
            reason = "disabled"
        elif tone_skip_reason == "safety_bypass":
            reason = "safety_bypass"
        elif self.mock:
            reason = "mock_no_qwen"
        elif self.tone is None:
            reason = tone_skip_reason or str(self.tone_load.get("reason") or "unavailable")
        elif tone_skip_reason:
            reason = tone_skip_reason
        elif not ok_prep:
            reason = "prepare_failed: " + str(tone_prepare.get("error") or tone_prepare.get("reason") or "unknown")
        elif film_active:
            reason = "applied"
        else:
            reason = "not_applied: " + str(film_error or "hooks_not_active")
        return {
            "enabled": bool(self.cfg.tone_enabled),
            "available": self._tone_available(),
            "loaded": bool(self.tone is not None),
            "prepared": bool(ok_prep),
            "active": bool(film_active),
            "film_applied": bool(film_active),
            "hooks_installed": bool(hooks_installed),
            "hooks_active_during_generate": bool(hooks_active_at_gen),
            "c": tone_prepare.get("c") if ok_prep else None,
            "z": tone_prepare.get("z") if ok_prep else None,
            "h_norm": tone_prepare.get("h_norm") if ok_prep else None,
            "c_raw": tone_prepare.get("c_raw") if ok_prep else None,
            "beta": float(self.cfg.tone_beta),
            "beta_eff": round(float(beta_eff if beta_eff is not None else self.cfg.tone_beta), 5),
            "beta_eff_applied": round(float(beta_eff if beta_eff is not None else self.cfg.tone_beta), 5) if film_active else None,
            "slow_tone_gain": float(self.cfg.realtime.slow_tone_gain if pure_string else 0.0),
            "slow_tone_signal": (slow_tone or {}).get("slow_tone_signal") if pure_string else 0.0,
            "beta_eff_rule": ("beta_eff = beta_base * clip(1 + slow_tone_gain * slow_tone_signal, %.2f, %.2f); "
                              "v3a c/z direction unchanged" % (self.cfg.realtime.slow_tone_beta_min, self.cfg.realtime.slow_tone_beta_max)
                              if pure_string else "beta_eff = beta_base (hybrid; slow->FiLM beta coupling off)"),
            "beta_eff_coupling": (slow_tone if pure_string else None),
            "layers": [12, 16],
            "film_params": int(self.film_params),
            "slow_state_encoder_params": int(self.slow_encoder_params),
            "slow_state_encoder_full_params": int(self.slow_ckpt_params),
            "elapsed_ms": round(float(elapsed_ms), 2),
            "prepare_ms": round(float(prepare_ms), 2),
            "reason": reason,
            "error": film_error or (tone_prepare.get("error") if not ok_prep else None),
            "prepare_error": (tone_prepare.get("error") if not ok_prep else None),
            "system_source": tone_prepare.get("system_source"),
            "prepare_prompt_tokens": tone_prepare.get("prompt_tokens"),
            "prepare_kept_history_turns": tone_prepare.get("kept_history_turns"),
            "prepare_dropped_history_turns": tone_prepare.get("dropped_history_turns"),
            "ckpt": "film_v3a.pt", "ckpt_schema": ti.get("ckpt_schema", "exp31_f_film_v3a"),
            "sha256": ti.get("sha256") or {},
            "extractor_system": ("v3a_default" if not resolved_tone_extractor_system(self.cfg) else "caller"),
            "generation_prompt_independent": ti.get("generation_prompt_independent"),
            "pure_string_prompt_compatible": ti.get("pure_string_prompt_compatible"),
            "prepare_history_mode": "full_history (records_to_messages(self.history)); never the pure-string prompt slice",
            "tone_beta_ckpt": ti.get("beta_ckpt"),
            "note": "FiLM v3a L12+L16 beta=%.2f residual; hooks active only during this generate call; "
                    "slow participation is an experimental boundary signal (not strict CI>0, not human-likeness)." % self.cfg.tone_beta,
        }

    def _vram(self) -> dict:
        try:
            if hasattr(self.runtime, "vram_stats"):
                return dict(self.runtime.vram_stats())
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
        return {}

    def state_summary(self) -> dict:
        """Compact display-ready humanlike status (APP/CLI `state()["humanlike"]`)."""
        last = self.last_turn_info or {}
        last_fast = last.get("fast") or {}
        last_tone = last.get("slow_film") or {}
        rt_live = (self.realtime.state_snapshot() if (self.realtime_enabled and self.realtime is not None)
                   else (self.realtime_startup or {"enabled": False, "active": False, "fallback": False,
                                                   "mode": "hybrid_raw_turns", "raw_history_in_prompt": True,
                                                   "recent_turns_used": int(last.get("recent_turns_used", 0) if last else 0),
                                                   "context_mode": "raw_recent_turns"}))
        _rt_on = bool(self.realtime_enabled)
        if _rt_on:
            try:
                rt_live = {**rt_live, "self_talk": self.self_talk_snapshot()}
            except Exception:
                pass
        _rt_live_gate = rt_live.get("gate") or {}
        _rt_loop = rt_live.get("loop") or {}
        fast_state = {
            "enabled": bool(self.cfg.fast_enabled),
            "active": (bool(rt_live.get("active")) if _rt_on else bool(self.fast is not None)),
            "loaded": bool(self.fast is not None),
            "used": bool(last_fast.get("used", False)) if last else bool(_rt_live_gate.get("used", False)),
            "n_facts": int(last_fast.get("n_facts", 0) or 0) if last else len(_rt_live_gate.get("facts") or []),
            "facts": list(last_fast.get("facts") or []) if last else list(_rt_live_gate.get("facts") or []),
            "block_present": bool(last_fast.get("block_present", False)) if last else bool(_rt_live_gate.get("block_present", False)),
            "elapsed_ms": last_fast.get("elapsed_ms"),
            "source": (last_fast.get("source") or ("coupled_realtime" if _rt_on else None)
                       or ("builtin_lexical" if self.fast_is_builtin else ("fast_recall_v2" if self.fast is not None else "unavailable"))),
            "reason": (last_fast.get("reason") or (_rt_live_gate.get("reason") if _rt_on else None) or self.fast_load.get("reason")),
            "fallback": bool(last_fast.get("fallback", self.fast_is_builtin)) if last else bool(rt_live.get("fallback", False)),
            "param_count": int(self.fast_params),
            "builtin_fallback": bool(last_fast.get("builtin_fallback", self.fast_is_builtin)),
            "assets_dir": self.fast_load.get("assets_dir") or resolve_path(self.root, self.cfg.fast_assets_dir),
            "last_turn": bool(last),
            "gate": _rt_live_gate if _rt_on else None,
        }
        tone_state = {
            "enabled": bool(self.cfg.tone_enabled),
            "available": self._tone_available(),
            "loaded": bool(self.tone is not None),
            "active": bool(last_tone.get("film_applied", False)) if last else bool(self.tone is not None and self.tone_load.get("available", False)),
            "film_applied": bool(last_tone.get("film_applied", False)),
            "prepared": bool(last_tone.get("prepared", False)),
            "c": last_tone.get("c"),
            "z": last_tone.get("z"),
            "h_norm": last_tone.get("h_norm"),
            "beta": float(self.cfg.tone_beta),
            "beta_eff": float(last_tone.get("beta_eff", self.cfg.tone_beta)) if last else float(self.cfg.tone_beta),
            "slow_tone_gain": float(self.cfg.realtime.slow_tone_gain if _rt_on else 0.0),
            "slow_tone_signal": last_tone.get("slow_tone_signal") if last else None,
            "beta_eff_rule": last_tone.get("beta_eff_rule"),
            "layers": [12, 16],
            "film_params": int(self.film_params),
            "slow_state_encoder_params": int(self.slow_encoder_params),
            "slow_state_encoder_full_params": int(self.slow_ckpt_params),
            "elapsed_ms": last_tone.get("elapsed_ms"),
            "reason": last_tone.get("reason") if last else (self.tone_load.get("reason") or ("mock_no_qwen" if self.mock else ("ok" if self.tone is not None else "unavailable"))),
            "error": last_tone.get("error"),
            "ckpt": "film_v3a.pt",
            "assets_dir": self.tone_load.get("assets_dir") or resolve_path(self.root, self.cfg.tone_assets_dir),
            "extractor_system": ("v3a_default" if not resolved_tone_extractor_system(self.cfg) else "caller"),
            "last_turn": bool(last),
        }
        last_fb = last.get("fallback")
        fallback = bool(last_fb) if last else bool(rt_live.get("fallback") if _rt_on else self._startup_fallback().get("active"))
        fallback_reason = (last.get("fallback_reason") if last else
                           (rt_live.get("fallback_reason") if _rt_on else self._startup_fallback().get("reason")))
        return {
            "version": self.version, "enabled": bool(self.cfg.enabled), "mode": self.mode,
            "mode_label": self.mode_label, "mock": bool(self.mock), "profile": self.cfg.profile,
            "prompt_style": "behavior3", "recent_turns": int(self.cfg.recent_turns),
            "variant": ("realtime_pure_string" if _rt_on else "hybrid_raw_turns"),
            "context_mode": ("pure_string" if _rt_on else "raw_recent_turns"),
            "raw_history_in_prompt": (False if _rt_on else True),
            "recent_turns_used": (0 if _rt_on else (int(last.get("recent_turns_used", 0)) if last else 0)),
            "turns_completed": int(self.turns_completed), "has_turn": bool(last),
            "fallback": bool(fallback), "fallback_reason": fallback_reason,
            "fallback_turns": int(self.fallback_turns), "last_fallback_reason": self.last_fallback_reason,
            "fast": fast_state, "slow_film": tone_state,
            "realtime": rt_live,
            "loop": (_rt_loop if _rt_on else None),
            "slow_tone": (rt_live.get("slow_tone") if _rt_on else None),
            "feedback": (rt_live.get("feedback") if _rt_on else None),
            "self_talk": (rt_live.get("self_talk") if _rt_on else {"enabled": False, "mode": "off"}),
            "generation": self._generation_summary(),
            "budget": self.budget,
            "guard_ok": bool(self.guard.summary().get("ok", True)) if self.guard is not None else None,
            "asset_hashes": {k: (v.get("combined") if isinstance(v, dict) else None) for k, v in self._assets_before.items()},
            "system_prompt_chars": len(self.cfg.system_prompt),
            "paths": {
                "fast_assets_dir": resolve_path(self.root, self.cfg.fast_assets_dir),
                "tone_assets_dir": resolve_path(self.root, self.cfg.tone_assets_dir),
                "realtime_assets_dir": (resolve_path(self.root, self.cfg.realtime.assets_dir) if _rt_on else None),
                "coupled_state_path": (rt_live.get("coupled") or {}).get("state_path"),
            },
            "last_turn": last or None,
            "safety_bypass": bool(last.get("safety_bypass", False)) if last else False,
            "disclaimer": self._disclaimer(),
        }

    def full_state(self) -> dict:
        rt_live = (self.realtime.state_snapshot() if (self.realtime_enabled and self.realtime is not None) else None)
        return {
            "version": self.version, "config": self.cfg.as_dict(),
            "variant": ("realtime_pure_string" if self.realtime_enabled else "hybrid_raw_turns"),
            "fast": {"load": self.fast_load, "info": self.fast_info, "params": self.fast_params,
                     "builtin_fallback": self.fast_is_builtin},
            "slow_film": {"load": self.tone_load, "info": self.tone_info,
                          "film_params": self.film_params, "slow_state_encoder_params": self.slow_state_encoder_params,
                          "slow_state_encoder_full_params": self.slow_ckpt_params,
                          "beta": self.cfg.tone_beta, "layers": [12, 16]},
            "budget": self.budget, "startup": self.startup_info,
            "realtime": rt_live,
            "last_realtime_turn": self.last_realtime_turn,
            "realtime_params": self.realtime_params,
            "self_talk": (self.self_talk_snapshot() if self.realtime_enabled else {"enabled": False}),
            "assets_before": self._assets_before,
            "last_turn": self.last_turn_info,
            "disclaimer": self._disclaimer(),
        }

    def reset_runtime_counters(self) -> None:
        """Nothing persistent to reset; kept for API symmetry (history lives in ChatEngine store)."""
        self.last_turn_info = None
        self.last_prompt_text = None

    # ------------------------------------------------------------------ self-talk (P1 p_speak candidate -> monologue)
    def _save_self_talk_state(self) -> None:
        if self._st_state_path is None:
            return
        try:
            self._st_state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._st_state_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._st_state, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self._st_state_path)
        except Exception:
            pass

    def _self_talk_state_hint(self) -> str:
        """Turn P1 fast-field + SlowBlackbox state into 1–2 natural-language cues (NOT raw history)."""
        try:
            f = self.realtime._field_compact() if self.realtime is not None else {}
            s = self.realtime._slow_compact() if self.realtime is not None else {}
        except Exception:
            f, s = {}, {}
        energy = float(f.get("energy") or 0.0)
        trig = float(f.get("trigger_eff") if f.get("trigger_eff") is not None else (f.get("trigger") or 0.0))
        swaps = int(f.get("swaps") or 0)
        norm = float(s.get("state_norm") or 0.0)
        mod = s.get("slow_mod_named") or {}
        attn = float(mod.get("attention_temp") or 1.0)
        swap_rate = float(mod.get("swap_rate") or 1.0)
        pmed = float(s.get("p_med") or 0.0)
        if energy >= 0.28:
            a = "脑子有点活跃，念头一个接一个"
        elif energy >= 0.16:
            a = "心里不紧不慢，思绪轻轻浮着"
        else:
            a = "心里很安静，像刚坐下来发了会儿呆"
        if trig >= 0.9:
            b = "有个小念头刚好冒到嘴边"
        elif trig >= 0.5:
            b = "念头还在远处打转，没到非说不可"
        else:
            b = "暂时没什么非说不可的"
        if norm >= 1.65:
            c = "情绪有点满，容易往心里去"
        elif norm >= 1.45:
            c = "情绪平稳，心里是踏实的"
        else:
            c = "整个人松下来，情绪偏轻"
        extras = []
        if attn >= 1.08:
            extras.append("注意力收得有点紧")
        elif attn <= 0.95:
            extras.append("注意力有点散")
        if swap_rate >= 1.2 or swaps >= 80:
            extras.append("想法换得比较快")
        if pmed >= 0.5:
            extras.append("有点走神")
        parts = [a, b, c] + extras
        return "【此刻】" + "；".join(parts[:4]) + "。"

    def self_talk_snapshot(self, tick_res: dict | None = None) -> dict:
        cfg = self.self_talk_cfg
        fast = (self.realtime.self_talk_fast_snapshot()
                if (self.realtime_enabled and self.realtime is not None) else {})
        st = self._st_state
        tick_res = tick_res or {}
        last_event = tick_res.get("last_event") if isinstance(tick_res.get("last_event"), dict) else None
        if not last_event:
            last_event = fast.get("last_event") or {}
        events_list = tick_res.get("events") if isinstance(tick_res.get("events"), list) else []
        cands_list = tick_res.get("candidates") if isinstance(tick_res.get("candidates"), list) else []
        if not events_list:
            events_list = list(fast.get("recent_events") or [])
        if not cands_list:
            cands_list = list(fast.get("recent_candidates") or [])
        if tick_res.get("events"):
            # a tick result describes exactly the ticks just executed: due is tied to candidates in THIS tick batch
            cand_now = any(isinstance(e, dict) and e.get("candidate") for e in tick_res.get("events") or [])
        else:
            # state polling between ticks: judge from the latest tick event (not any stale candidate)
            last_event = (fast.get("last_event") if isinstance(fast.get("last_event"), dict) else {}) or last_event
            cand_now = bool(last_event and last_event.get("candidate"))
        try:
            if last_event.get("candidate") and not any(
                    c.get("tick") == last_event.get("tick") and c.get("mode") == last_event.get("mode")
                    for c in cands_list if isinstance(c, dict)):
                cands_list = (cands_list + [dict(last_event)])[-16:]
        except Exception:
            pass
        now = time.time()
        last_ts = float(st.get("last_ts") or 0.0)
        elapsed = (now - last_ts) if last_ts > 0 else 1e9
        cooldown = max(0.0, float(cfg.min_interval_s) - elapsed) if last_ts > 0 else 0.0
        gen_ts = [float(t) for t in (st.get("generated_ts") or []) if isinstance(t, (int, float))]
        in_last_min = [t for t in gen_ts if now - t < 60.0]
        max_pm = int(cfg.max_per_minute or 0)
        quota = 999999 if max_pm <= 0 else max(0, max_pm - len(in_last_min))
        active = bool(self.realtime_enabled and self.realtime is not None and
                      self.realtime.loaded and not self.realtime._degraded and self.realtime.runtime is not None)
        enabled = bool(active and cfg.enabled and cfg.mode != "off")
        # ---- cold-start / idle warm-up gate (prevents a canned monologue immediately after a fresh launch)
        user_turns = 0
        try:
            for r in (self.history or []):
                if isinstance(r, dict) and str(r.get("user") or "").strip() and not bool(r.get("proactive")):
                    user_turns += 1
        except Exception:
            user_turns = 0
        require_user = bool(getattr(cfg, "require_user_message", True))
        warmup_s = max(0.0, float(getattr(cfg, "warmup_s", 8.0) or 0.0))
        last_turn_at = float(getattr(self, "_st_last_turn_at", 0.0) or 0.0)
        idle_since_turn = max(0.0, now - last_turn_at) if last_turn_at > 0 else 1e9
        blocked_reason = None
        if require_user and user_turns < 1:
            blocked_reason = "cold_start_waiting_for_first_user_message"
        elif idle_since_turn < warmup_s:
            blocked_reason = "warmup_after_turn"
        due = bool(enabled and cand_now and cooldown <= 0.0 and quota > 0 and blocked_reason is None)
        next_allowed = None
        if cooldown > 0:
            next_allowed = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(last_ts + float(cfg.min_interval_s)))
        p_raw = last_event.get("p_speak_raw") if isinstance(last_event, dict) else None
        p_eff = last_event.get("p_speak_eff") if isinstance(last_event, dict) else None
        last_cand = fast.get("last_candidate") or ({k: last_event.get(k) for k in (
            "tick", "mode", "role", "candidate", "p_speak_raw", "p_speak_eff", "cand_prob", "draw",
            "refractory", "chain_budget", "chain_len", "phase")} if last_event else {})
        return {
            "enabled": enabled,
            "configured": bool(cfg.enabled), "mode": cfg.mode,
            "proactive_prob": float(cfg.proactive_prob), "min_interval_s": float(cfg.min_interval_s),
            "max_per_minute": int(cfg.max_per_minute), "trigger_boost": float(cfg.trigger_boost),
            "max_new_tokens": int(cfg.max_new_tokens), "max_chars": int(cfg.max_chars),
            "writeback": bool(cfg.writeback), "use_film": bool(cfg.use_film),
            "require_user_message": require_user, "warmup_s": round(float(warmup_s), 2),
            "randomize_seed": bool(getattr(cfg, "randomize_seed", True)),
            "user_turns_seen": int(user_turns), "idle_since_turn_s": round(float(idle_since_turn), 2),
            "warmup_remaining_s": round(float(max(0.0, warmup_s - idle_since_turn)), 2),
            "blocked_reason": blocked_reason, "cold_start_gate": bool(blocked_reason is not None),
            "candidate": bool(cand_now), "candidates": cands_list, "events": events_list,
            "last_event": last_event or None, "last_candidate": last_cand or None,
            "p_speak_raw": p_raw, "p_speak_eff": p_eff,
            "candidates_count": int(fast.get("candidates_total") or st.get("candidates_seen") or 0),
            "events_count": int(fast.get("events_total") or 0),
            "candidate_rate": fast.get("candidate_rate"),
            "due": due, "cooldown_remaining": round(float(cooldown), 2),
            "quota_remaining": int(quota), "next_allowed_at": next_allowed,
            "last_text": st.get("last_text"), "last_at": st.get("last_at"),
            "count": int(st.get("count") or 0), "inner_count": int(st.get("inner_count") or 0),
            "chat_count": int(st.get("chat_count") or 0),
            "self_msgs_fed": int(self.realtime._self_msgs_fed if self.realtime is not None else 0),
            "last_record": st.get("last_record"),
            "closing": "autonomous_tick NEVER calls Qwen; when due=true app worker calls engine.generate_self_talk(trigger=self_talk.last_event); "
                       "cooldown/quota re-checked inside; proactive chat bubble only in chat/both mode by probability; inner always recorded in both/inner.",
            "note": "P1 p_speak/refractory/chain logic unchanged (fast runtime); trigger_boost only adds to trigger_bias; candidate events are sampled by coupled engine RNG. 2026-12-19 user: remove restrictions except cold-start gate: warmup_s=0, min_interval_s=0, max_per_minute=0(unlimited), proactive_prob=1.0, trigger_boost=1.5; require_user_message=true still blocks before the first user message.",
        }

    def _clean_self_talk(self, text: str) -> str:
        t = str(text or "").strip()
        t = t.replace("\r", " ").replace("\n", " ")
        t = t.strip(" \"'“”‘’「」《》")
        for pref in ("独白：", "独白:", "内心独白：", "内心独白:", "念头：", "念头:"):
            if t.startswith(pref):
                t = t[len(pref):].strip()
        t = " ".join(t.split())
        maxc = max(8, int(self.self_talk_cfg.max_chars))
        if len(t) > maxc:
            cut = t[:maxc]
            k = max(cut.rfind("。"), cut.rfind("！"), cut.rfind("？"), cut.rfind("，"))
            if k >= max(6, maxc // 2):
                cut = cut[:k + 1]
            t = cut.rstrip("，,、；; ") + "…"
        return t.strip()

    def generate_self_talk(self, trigger: dict | None = None) -> dict:
        """Generate one inner monologue / proactive chat bubble from the current P1 p_speak candidate.

        Pure-string prompt: SELF_TALK_SYSTEM + 【此刻】 state hint + optional 【记忆】 block + static instruction.
        NO raw history.  Uses the single frozen Qwen (+FiLM beta_eff) in real mode; mock returns '[独白 mock] …' without Qwen.
        Called by ChatEngine.generate_self_talk (which appends chat bubbles to product history/session/log/self_talk.jsonl).
        """
        if self._closed:
            raise RuntimeError("humanlike engine is closed")
        cfg = self.self_talk_cfg
        snap0 = self.self_talk_snapshot()
        if not self.realtime_enabled or self.realtime is None:
            return {"ok": False, "generated": False, "skipped": True, "skip_reason": "realtime_disabled",
                    "self_talk": snap0}
        if not snap0.get("enabled"):
            return {"ok": True, "generated": False, "skipped": True, "skip_reason": "self_talk_disabled",
                    "self_talk": snap0}
        trig = trigger if isinstance(trigger, dict) else (snap0.get("last_event") or snap0.get("last_candidate"))
        if not isinstance(trig, dict) or not trig:
            return {"ok": True, "generated": False, "skipped": True, "skip_reason": "no_candidate",
                    "self_talk": snap0}
        if float(snap0.get("cooldown_remaining") or 0.0) > 0.01:
            return {"ok": True, "generated": False, "skipped": True, "skip_reason": "cooldown",
                    "cooldown_remaining": snap0.get("cooldown_remaining"), "self_talk": snap0}
        if int(snap0.get("quota_remaining") or 0) <= 0:
            return {"ok": True, "generated": False, "skipped": True, "skip_reason": "quota_exhausted",
                    "self_talk": snap0}
        if snap0.get("blocked_reason"):
            return {"ok": True, "generated": False, "skipped": True, "skip_reason": "gated:" + str(snap0.get("blocked_reason")),
                    "self_talk": snap0}
        # existing safety context: do not proactively chat/monologue in a crisis/third-party/caution turn
        if self.cfg.safety_enabled:
            try:
                last_rec = self.history[-1] if self.history else None
                if isinstance(last_rec, dict) and bool((last_rec.get("safety") or {}).get("crisis")):
                    return {"ok": True, "generated": False, "skipped": True, "skip_reason": "safety_context",
                            "self_talk": snap0}
            except Exception:
                pass
        mode = cfg.mode
        now = time.time()
        rng = random.Random(int(cfg.seed) + int(self.realtime.total_ticks) * 7919 + int(self._st_state.get("count", 0)) * 104729)
        roll = rng.random()
        if mode == "chat" and roll >= float(cfg.proactive_prob):
            return {"ok": True, "generated": False, "skipped": True, "skip_reason": "not_selected",
                    "roll": round(roll, 5), "proactive_prob": float(cfg.proactive_prob),
                    "candidate": True, "trigger": trig, "self_talk": snap0}
        want_inner = mode in ("both", "inner")
        want_chat = (mode == "chat") or (mode == "both" and roll < float(cfg.proactive_prob))
        t0 = time.perf_counter()
        ts = now_iso()
        # ---- pure-string monologue prompt: static self-talk system + 此刻 hint + optional 【记忆】 + static instruction
        hint = self._self_talk_state_hint()
        mem = ""
        if self.realtime is not None:
            mem = str(getattr(self.realtime, "_last_block", "") or "").strip()
            if mem and not mem.startswith("【记忆】"):
                mem = ""
        sys_prompt = SELF_TALK_SYSTEM_PROMPT + "\n\n" + hint + ("\n\n" + mem if mem else "")
        instruction = "（此刻没有人在跟你说话。只输出自然冒出的那一句内心独白，1–2 句，尽量不超过 25 字。）"
        pb = build_prompt([], instruction, sys_prompt, tokenizer=self.runtime,
                          max_context_tokens=int(self.cfg.max_context_tokens),
                          reserve_output_tokens=int(self.cfg.reserve_output_tokens),
                          max_history_turns=0, prefix_len=0,
                          safety_margin_tokens=int(self.cfg.safety_margin_tokens))
        max_new = int(min(int(cfg.max_new_tokens), int(self.cfg.max_context_tokens) - int(pb.prompt_tokens)))
        self.last_self_talk_prompt = pb.text if self.cfg.store_prompt else None
        if max_new <= 0:
            return {"ok": False, "generated": False, "skipped": True, "skip_reason": "no_room",
                    "self_talk": snap0}
        # quick raw-history leak self-check: none of the raw user/assistant strings may appear in the prompt
        raw_leak = False
        for r in self.history[-8:]:
            for fld in ("user", "assistant"):
                v = r.get(fld)
                if isinstance(v, str) and len(v.strip()) >= 8 and v.strip() in pb.text and v.strip() != instruction:
                    raw_leak = True
                    break
            if raw_leak:
                break
        if raw_leak:
            return {"ok": False, "generated": False, "skipped": True, "skip_reason": "raw_history_leak_detected",
                    "self_talk": snap0}
        last_user = ""
        for r in reversed(self.history):
            if isinstance(r.get("user"), str) and r.get("user").strip():
                last_user = r["user"].strip()
                break
        # ---- FiLM tone (full history; run6 c direction unchanged; beta_eff from persistent slow state)
        beta_base = float(self.cfg.tone_beta)
        slow_cpl = self.realtime.slow_tone_coupling(beta_base) if self.realtime is not None else None
        beta_target = float((slow_cpl or {}).get("beta_eff", beta_base)) if cfg.use_film else beta_base
        film_info = {"requested": bool(cfg.use_film), "applied": False, "reason": None,
                     "beta": beta_base, "beta_eff": beta_target, "beta_eff_applied": None,
                     "c": None, "z": None, "slow_tone_signal": (slow_cpl or {}).get("slow_tone_signal"),
                     "slow_tone_gain": (slow_cpl or {}).get("slow_tone_gain"), "layers": [12, 16]}
        text = ""
        gen_tokens = 0
        stop_reason = ""
        used_mock = bool(self.mock)
        gen_error: str | None = None
        film_active = False
        if used_mock:
            # mock monologue: never calls Qwen; clearly marked '[独白 mock]'
            seed_txt = "心里有点安静，刚才那点小念头慢慢散开了，就先这样待一会儿。"
            if "活跃" in hint:
                seed_txt = "脑子里有个小念头转来转去，像刚冒泡又沉下去，不用急着抓住它。"
            elif "走神" in hint or "散" in hint:
                seed_txt = "注意力飘了一会儿，回过神才发现窗外的光好像换了方向。"
            elif "紧" in hint or "满" in hint:
                seed_txt = "心里有点满，先慢慢呼一口气，把刚才那点在意放轻一点。"
            text = "[独白 mock] " + seed_txt
            film_info["reason"] = "mock_no_qwen"
            stop_reason = "mock"
            gen_tokens = max(1, len(text))
        else:
            if cfg.use_film and self.tone is not None and float(self.cfg.realtime.slow_tone_gain) > 0:
                film_info["reason"] = "prepare"
            # temporarily apply self-talk sampling params on the shared runtime (restored in finally)
            _attrs = ("do_sample", "temperature", "top_p", "repetition_penalty", "sentence_stop",
                      "sentence_stop_min_tokens", "sentence_stop_min_chars")
            _old = {a: getattr(self.runtime, a) for a in _attrs if hasattr(self.runtime, a)}
            _tot0 = time.perf_counter()
            try:
                try:
                    self.runtime.do_sample = True
                    self.runtime.temperature = float(cfg.temperature)
                    self.runtime.top_p = float(cfg.top_p)
                    self.runtime.repetition_penalty = float(cfg.repetition_penalty)
                    self.runtime.sentence_stop = True
                    self.runtime.sentence_stop_min_tokens = 16
                    self.runtime.sentence_stop_min_chars = 12
                except Exception:
                    pass
                prep_ok = False
                if cfg.use_film and self.tone is not None:
                    try:
                        tone_prep = self.tone.prepare(history=records_to_messages(self.history),
                                                      current=last_user or "", system_prompt="")
                        prep_ok = bool(isinstance(tone_prep, dict) and tone_prep.get("ok"))
                        if prep_ok:
                            film_info.update({"c": tone_prep.get("c"), "z": tone_prep.get("z"),
                                              "h_norm": tone_prep.get("h_norm"),
                                              "prepare_ms": round((time.perf_counter() - _tot0) * 1000.0, 2)})
                        else:
                            film_info["reason"] = "prepare_failed: " + str((tone_prep or {}).get("error") or (tone_prep or {}).get("reason"))
                    except Exception as exc:
                        prep_ok = False
                        film_info["reason"] = f"prepare_error: {type(exc).__name__}: {exc}"
                if prep_ok:
                    try:
                        if float(self.cfg.realtime.slow_tone_gain) > 0:
                            try:
                                self.tone.begin(beta=beta_target)
                            except TypeError:
                                self.tone.begin()
                        else:
                            self.tone.begin()
                        ti = _safe_info(self.tone)
                        film_active = bool(ti.get("hooks_active", ti.get("film_applied", False)))
                        if ti.get("beta_eff") is not None:
                            film_info["beta_eff"] = float(ti.get("beta_eff"))
                        film_info["beta_eff_applied"] = float(ti.get("beta_eff", beta_target)) if film_active else None
                        film_info["applied"] = film_active
                        film_info["reason"] = "applied" if film_active else "begin_did_not_activate_hooks"
                    except Exception as exc:
                        film_active = False
                        film_info["reason"] = f"begin_error: {type(exc).__name__}: {exc}"
                        try:
                            self.tone.end()
                        except Exception:
                            pass
                elif not cfg.use_film or self.tone is None:
                    film_info["reason"] = "disabled" if not cfg.use_film else "tone_unavailable"
                seed = int(cfg.seed) + int(self.realtime.total_ticks) * 7919 + int(self._st_state.get("count", 0)) * 104729
                if bool(getattr(cfg, "randomize_seed", True)):
                    seed = (seed + time.time_ns() % 1000003) % (2 ** 31 - 1)
                try:
                    gen = self.runtime.generate(pb.text, prefix_ids=None, prefix_delta=None, prefix_gain=1.0,
                                                max_new_tokens=max_new, on_text=None, seed=seed, guard=self.guard)
                    text = self._clean_self_talk(gen.text)
                    gen_tokens = int(getattr(gen, "gen_tokens", 0) or 0)
                    stop_reason = str(getattr(gen, "stop_reason", "") or "")
                except Exception as exc:
                    gen_error = f"{type(exc).__name__}: {exc}"
                finally:
                    try:
                        if self.tone is not None:
                            self.tone.end()
                    except Exception:
                        pass
            finally:
                for a, v in _old.items():
                    try:
                        setattr(self.runtime, a, v)
                    except Exception:
                        pass
            film_info["applied"] = bool(film_info.get("applied") and film_active)
            if not film_info["applied"]:
                film_info["beta_eff_applied"] = None
            if gen_error is not None:
                return {"ok": False, "generated": False, "skipped": True, "skip_reason": "generation_error",
                        "error": gen_error, "mock": False, "film": film_info, "raw_history_in_prompt": False,
                        "self_talk": self.self_talk_snapshot()}
            if not text:
                return {"ok": False, "generated": False, "skipped": True, "skip_reason": "empty_generation",
                        "mock": False, "film": film_info, "raw_history_in_prompt": False,
                        "self_talk": self.self_talk_snapshot()}
        # ---- reuse existing harmful-advice post-check for proactive chat (no new safety policy)
        harm = None
        safety_suppressed = False
        if self.cfg.safety_enabled and text:
            try:
                harm = detect_harmful_advice(text, user_text=last_user or "")
                if harm.get("harmful"):
                    safety_suppressed = True
                    want_chat = False
                    text = "（这个念头先放一放。）"
            except Exception:
                harm = None
        # ---- writeback: monologue enters coupled loop as role 'self' + persist coupled state
        wb = {"ingested": False, "saved": False}
        if cfg.writeback and self.realtime is not None:
            try:
                wb = self.realtime.on_self_message(text)
            except Exception as exc:
                wb = {"ingested": False, "saved": False, "error": f"{type(exc).__name__}: {exc}"}
        # ---- generation ledger / cooldown
        self._st_state["last_text"] = text
        self._st_state["last_at"] = ts
        self._st_state["last_ts"] = now
        self._st_state["count"] = int(self._st_state.get("count", 0)) + 1
        if want_inner:
            self._st_state["inner_count"] = int(self._st_state.get("inner_count", 0)) + 1
        if want_chat:
            self._st_state["chat_count"] = int(self._st_state.get("chat_count", 0)) + 1
        if bool(trigger and trigger.get("candidate")):
            self._st_state["candidates_seen"] = int(self._st_state.get("candidates_seen", 0)) + 1
        gen_ts = [float(t) for t in (self._st_state.get("generated_ts") or []) if isinstance(t, (int, float))]
        gen_ts = [t for t in gen_ts if now - t < 120.0] + [now]
        self._st_state["generated_ts"] = gen_ts[-120:]
        self._st_state["last_record"] = {
            "id": f"st-{int(now * 1000)}", "ts": ts, "text": text, "mode": mode,
            "inner": bool(want_inner), "chat": bool(want_chat), "proactive": bool(want_chat),
            "mock": bool(used_mock), "trigger": {k: trig.get(k) for k in (
                "tick", "mode", "role", "p_speak_raw", "p_speak_eff", "cand_prob", "draw", "refractory",
                "chain_budget", "chain_len", "phase") if k in trig},
        }
        self._save_self_talk_state()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        snap = self.self_talk_snapshot()
        return {
            "ok": True, "generated": True, "skipped": False,
            "id": self._st_state["last_record"]["id"], "ts": ts, "text": text,
            "mode": mode, "inner": bool(want_inner), "chat": bool(want_chat), "proactive": bool(want_chat),
            "role": ("assistant" if want_chat else "self"),
            "mock": bool(used_mock), "model_mock": bool(used_mock),
            "fallback": False, "raw_history_in_prompt": False,
            "context_mode": "pure_string_selftalk", "memory_block_present": bool(mem), "memory_block": mem,
            "state_hint": hint, "prompt_tokens": int(pb.prompt_tokens), "gen_tokens": gen_tokens,
            "stop_reason": stop_reason, "elapsed_ms": elapsed_ms,
            "trigger": self._st_state["last_record"]["trigger"],
            "p_speak_raw": trig.get("p_speak_raw"), "p_speak_eff": trig.get("p_speak_eff"),
            "roll": round(roll, 5), "proactive_prob": float(cfg.proactive_prob),
            "film": film_info, "slow_tone": slow_cpl,
            "safety": {"checked": bool(harm is not None), "harmful_advice": bool(harm.get("harmful")) if harm else False,
                       "suppressed": bool(safety_suppressed),
                       "note": "existing detect_harmful_advice reused for proactive chat; no new safety policy"},
            "writeback": wb, "self_msgs_fed": int(self.realtime._self_msgs_fed if self.realtime is not None else 0),
            "loop": (self.realtime.state_snapshot().get("loop") if self.realtime is not None else None),
            "self_talk": snap,
            "system_prompt_chars": len(SELF_TALK_SYSTEM_PROMPT), "raw_history_leak_checked": True,
            "note": "pure-string monologue prompt (no raw history); Qwen single frozen + FiLM beta_eff; on_message('self') writeback; "
                    "chat bubble appended to product history by ChatEngine.generate_self_talk when chat=true.",
        }

    def tick_idle(self, n: int = 1, mode: str | None = None) -> dict:
        """Realtime-only: advance persistent coupled fast+slow strings (quiet/med). NO Qwen/history/self-talk.

        Used by ChatEngine.autonomous_tick(n) in realtime mode.  Hybrid remains a no-op at ChatEngine.
        """
        if self._closed:
            raise RuntimeError("humanlike engine is closed")
        if not self.realtime_enabled:
            return {"performed": False, "skipped": True, "skip_reason": "realtime_disabled", "ticks": 0,
                    "qwen_called": False, "history_written": False, "self_talk": False}
        if self.realtime is None or not self.realtime.loaded or self.realtime._degraded:
            return {"performed": False, "skipped": True, "skip_reason": "realtime_fallback",
                    "reason": (self.realtime.fallback_reason if self.realtime is not None else "coupled_unavailable"),
                    "ticks": 0, "n_ticks": 0, "qwen_called": False, "history_written": False, "self_talk": False,
                    "realtime": (self.realtime.state_snapshot() if self.realtime is not None else None)}
        res = self.realtime.tick_idle(n=int(n), mode=mode)
        res["ts"] = now_iso()
        res["ticks_total"] = self.realtime.total_ticks
        _st = self.self_talk_snapshot(tick_res=res)
        res["self_talk"] = _st
        res["realtime"] = self.realtime.state_snapshot()
        res["realtime"]["self_talk"] = _st
        res["realtime"]["loop"] = res["realtime"].get("loop") or res.get("loop")
        res["loop"] = res["realtime"].get("loop")
        if res.get("events") and _st.get("candidates"):
            self._st_state["candidates_seen"] = max(int(self._st_state.get("candidates_seen", 0)),
                                                    int(_st.get("candidates_count") or 0))
        self.last_realtime_tick = res
        return res

    # ------------------------------------------------------------------ close
    def close(self) -> dict:
        if self._closed:
            return self._close_report or {}
        rt_close = None
        if self.realtime_enabled and self.realtime is not None:
            try:
                rt_close = self.realtime.close()
            except Exception as exc:
                rt_close = {"saved": False, "error": f"{type(exc).__name__}: {exc}"}
        if self.realtime_enabled:
            self._save_self_talk_state()
        asset_check: dict = {"checked": bool(self.cfg.verify_asset_hash), "match": True, "modules": {}}
        try:
            if self.cfg.verify_asset_hash:
                after = hash_assets(self.root, self.cfg)
                before = self._assets_before or {}
                for k in sorted(set(before) | set(after)):
                    if k == "combined":
                        continue
                    b = before.get(k) or {}
                    a = after.get(k) or {}
                    ok = (b.get("combined") == a.get("combined"))
                    asset_check["modules"][k] = {
                        "match": bool(ok),
                        "before": b.get("combined"), "after": a.get("combined"),
                        "files_before": len(b.get("files") or {}), "files_after": len(a.get("files") or {}),
                    }
                    asset_check["match"] = asset_check["match"] and bool(ok)
                asset_check["combined_before"] = before.get("combined")
                asset_check["combined_after"] = after.get("combined")
        except Exception as exc:
            asset_check["error"] = f"{type(exc).__name__}: {exc}"
            asset_check["match"] = False
        guard_summary = self.guard.summary() if self.guard is not None else {}
        report = {
            "closed_at": now_iso(), "version": self.version, "mode": self.mode,
            "turns_completed": int(self.turns_completed), "mock": bool(self.mock),
            "asset_hash_check": asset_check, "guard": guard_summary, "budget": self.budget,
            "variant": ("realtime_pure_string" if self.realtime_enabled else "hybrid_raw_turns"),
            "realtime_close": rt_close,
            "realtime": (self.realtime.state_snapshot() if (self.realtime_enabled and self.realtime is not None) else None),
            "loop": ((self.realtime.state_snapshot().get("loop")) if (self.realtime_enabled and self.realtime is not None) else None),
            "self_talk": (self.self_talk_snapshot() if self.realtime_enabled else {"enabled": False}),
            "fast": self._fast_startup_summary(), "slow_film": self._tone_startup_summary(),
            "fallback_turns": int(self.fallback_turns), "last_fallback_reason": self.last_fallback_reason,
            "last_turn": self.last_turn_info,
            "state_files": ({
                "history.jsonl": "managed by product ConversationStore",
                "session.json": "managed by product ConversationStore",
                "coupled_state.json": (rt_close or {}).get("state_path"),
                "coupled_state.meta.json": (rt_close or {}).get("meta_path"),
            } if self.realtime_enabled else {"history.jsonl": "managed by product ConversationStore"}),
            "note": ("realtime pure-string: coupled fast+slow state persisted in coupled_state.json (state_dict) and restored on startup; "
                     "run6/FiLM tone state is NOT persisted (recomputed from full persisted history each turn); history.jsonl+session.json by ChatEngine."
                     if self.realtime_enabled else
                     "humanlike v2 keeps no separate state file: fast/tone are recomputed from persisted product history; "
                     "history.jsonl + session.json are written by ChatEngine."),
        }
        self._closed = True
        self._close_report = report
        return report

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
