"""ChatEngine: the end-to-end turn loop for SurgeChat v0.

One user turn =
  1. tokenize user text (Qwen tokenizer pieces) and drive the persistent real-token
     fluctuation field for drive_ticks + settle_ticks (state carries over; persisted);
  2. read the field's top-k tokens / behaviour tendencies (informational);
  3. build a soft-prefix readout plan (default: zero-training top-k Qwen embeddings);
  4. build history + 8k context-managed prompt with the official Qwen chat template;
  5. generate with frozen Qwen under no_grad, streaming;
  6. atomically persist field state + raw turn record + session; append run logs.

Design constraints enforced here (see README):
  * user messages always get a reply — p_speak NEVER gates answers; idle never
    auto-calls Qwen and there is no autonomous self-talk in v0;
  * runtime is inference-only: NoGradRuntime blocks backward/grad/optimizer and
    parameters are hashed before/after the session;
  * field state includes RNG, OU noise, association matrix C, ticks and swaps so a
    restarted process continues the same string;
  * full dialogue is archived in history.jsonl; 8k trimming only affects the
    prompt sent to Qwen on a given turn.
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import torch

from . import __version__
from .config import PRODUCT_ROOT, resolve_path
from .context import build_prompt
from .field_backends import create_field_backend, describe_backends
from .instinct import TendencyReader
from .param_budget import (
    QWEN_OFFICIAL_PARAMS,
    build_budget_report,
    validate_adapters,
    write_budget_report,
)
from .readout import Readout
from .runtime_guard import NoGradRuntime
from .safety import (
    CAUTION_SYSTEM_ADDENDUM,
    CRISIS_SYSTEM_ADDENDUM,
    HARMFUL_ADVICE_FALLBACK,
    HEALTH_TOPIC_RE,
    THIRD_PARTY_SYSTEM_ADDENDUM,
    detect_crisis,
    detect_harmful_advice,
    safe_crisis_reply,
)
from .state_store import (
    ConversationStore,
    RunLogger,
    atomic_write_json,
    now_iso,
    validate_conversation_id,
)
from .text_backends import create_runtime
from surge_string.product_adapter import (
    app_status,
    create_product_string_engine,
    map_turn_record,
)


def _compact_budget(budget: dict) -> dict:
    """Small subset stored in every session.json (full report lives in logs/measured files)."""
    return {
        "limit_total_params": budget.get("limit_total_params"),
        "qwen_checkpoint_params": budget.get("qwen", {}).get("checkpoint_params"),
        "qwen_runtime_loaded_params": budget.get("qwen", {}).get("runtime_loaded_params"),
        "ours_total_params": budget.get("ours", {}).get("total_params"),
        "conservative_total_params": budget.get("conservative_total_params"),
        "headroom_params": budget.get("headroom_params"),
        "within_budget": budget.get("within_budget"),
    }


def _compact_string_close(close: dict | None, error: str | None = None) -> dict | None:
    """Small summary of StringEngine.close() for session/report (full copy stays in report)."""
    if close is None:
        return {"error": error} if error else None
    hc = close.get("param_hash_check") or {}
    return {
        "state_sha256": close.get("state_sha256"),
        "turns_completed_in_state": close.get("turns_completed_in_state"),
        "param_hash_verified": close.get("param_hash_verified"),
        "param_hash_match": hc.get("match"),
        "modules": {
            k: {"match": v.get("match"), "before": v.get("before"), "after": v.get("after")}
            for k, v in (hc.get("modules") or {}).items()
        },
        "guard": close.get("guard"),
        "state_files": close.get("state_files"),
        "state_dir": close.get("state_dir"),
        "log_path": close.get("log_path"),
        "log_jsonl": close.get("log_jsonl"),
        "error": error,
    }


class ChatEngine:
    def __init__(self, cfg: dict, mock: bool | None = None, progress=None):
        self.cfg = cfg
        self.root = PRODUCT_ROOT
        self.progress = progress or (lambda msg: None)
        self._closed = False
        self._close_report = None
        self.mock = bool(cfg.get("runtime", {}).get("mock", False)) if mock is None else bool(mock)
        self.conv_id = validate_conversation_id(cfg.get("conversation_id", "main"))
        self.state_root = resolve_path(self.root, cfg["runtime"]["state_dir"])
        self.logs_root = resolve_path(self.root, cfg["runtime"]["logs_dir"])
        self.store = ConversationStore(self.state_root, self.conv_id)
        self.guard = NoGradRuntime(enabled=bool(cfg["runtime"].get("runtime_guard", True)))
        self.guard.__enter__()
        self.runtime = None
        self.logger = None
        # Optional string-core mode (default config: enabled=false -> old path untouched).
        self.string_engine = None
        self.string_mode = None
        # Optional 拟人弦 v2 mode (humanlike.enabled / --humanlike; default off).
        self.humanlike_engine = None
        self._humanlike_op_lock = threading.RLock()
        try:
            self._startup()
        except BaseException:
            if getattr(self, "humanlike_engine", None) is not None:
                try:
                    self.humanlike_engine.close()
                except Exception:
                    pass
            if getattr(self, "string_engine", None) is not None:
                try:
                    self.string_engine.close()
                except Exception:
                    pass
            if self.runtime is not None:
                try:
                    self.runtime.close()
                except Exception:
                    pass
            try:
                self.guard.__exit__(None, None, None)
            except Exception:
                pass
            raise

    # ------------------------------------------------------------------ startup
    def _field_t(self) -> int:
        f = self.field
        if hasattr(f, "field"):
            return int(f.field.t)
        if hasattr(f, "state") and isinstance(f.state, dict):
            return int(f.state.get("t", 0))
        return 0

    def _make_field(self):
        return create_field_backend(self.cfg, self.cfg["field"]["backend"], root=self.root)

    def _startup(self) -> None:
        cfg = self.cfg
        t0 = time.perf_counter()
        _hl_cfg = cfg.get("humanlike") or {}
        if _hl_cfg.get("enabled") and (cfg.get("string_core") or {}).get("enabled"):
            raise RuntimeError(
                "humanlike.enabled 与 string_core.enabled 不能同时为 true；--humanlike 与 --string 互斥，请只启用一个"
            )
        self.adapter_params = validate_adapters(cfg)  # v0 raises if adapters requested
        self.progress("初始化语言后端（不加载第二个大模型）…")
        self.runtime = create_runtime(cfg, mock=self.mock, progress=self.progress)
        self.tokenizer = self.runtime  # exposes apply_template / count_tokens / pieces

        # parameter hash before (full SHA-256 over all loaded Qwen params)
        self.hash_before = None
        if cfg["runtime"].get("verify_param_hash", True):
            self.progress("计算 Qwen 参数哈希（前）…")
            self.hash_before = self.runtime.hash_params(progress=self.progress)
            self.progress(f"参数哈希(前) {self.hash_before[:16]}…")

        # session + raw history
        session = self.store.load_session()
        history = self.store.load_history()
        self.resumed_session = session is not None
        self.history = history
        if session is None:
            session = {
                "schema_version": 1,
                "conversation_id": self.conv_id,
                "created_at": now_iso(),
                "turn_count": len(history),
            }
        session["turn_count"] = len(history)  # history.jsonl is authoritative
        self.session = session
        # autonomous field tick accounting: only ticks whose field state was actually
        # persisted count as saved (see autonomous_tick / chat_turn / close).
        self._autonomous_saved_ticks = int(
            self.session.get("autonomous_ticks_last_saved", self.session.get("autonomous_ticks", 0)) or 0
        )

        # field backend + restore exact state
        backend_name = cfg["field"]["backend"]
        self.backend_name = backend_name
        backend_meta = (cfg["field"].get("backends") or {}).get(backend_name, {})
        self.progress(f"初始化场后端 {backend_name}（{backend_meta.get('kind')}）…")
        self.field = self._make_field()
        self.field_restored = False
        self.field_state_sha256 = None
        saved = self.store.load_field_state(self.field.name)
        if saved is not None:
            arrays, meta = saved
            try:
                info = self.field.load_state(arrays, meta)
                self.field_restored = True
                self.field_state_sha256 = info["state_sha256"]
                self.progress(
                    f"已恢复场状态 {backend_name}: t={info['t']} swaps={info.get('swap_count')} "
                    f"sha={info['state_sha256'][:12]}…"
                )
            except Exception as exc:  # corrupt/mismatched state -> fresh string, never crash chat
                self.progress(f"场状态恢复失败，将使用全新场状态：{exc}")
                self.field = self._make_field()
                self.field_restored = False
                self.field_state_sha256 = None
        self.field_t_before = self._field_t()

        # readout (top-k soft prefix baseline or optional trained head)
        self.readout = Readout(
            cfg["readout"],
            n_tokens=self.field.n,
            hidden_size=self.runtime.hidden_size,
            root=self.root,
        )
        self.tendency = TendencyReader(cfg.get("instinct", {}))

        # optional 拟人弦 v2 (humanlike; default config enabled=false -> no-op).
        # fast recall (content block) + recent raw turns + slow+FiLM v3a hooks; single Qwen.
        self.humanlike_engine = None
        if _hl_cfg.get("enabled"):
            from surge_string_v2.engine import HumanlikeEngine

            self.progress("初始化拟人弦 v2（fast 召回 + slow+FiLM v3a；复用已加载的 Qwen，不二次加载）…")
            self.humanlike_engine = HumanlikeEngine(
                cfg, runtime=self.runtime, root=self.root, history=self.history,
                mock=self.mock, guard=self.guard, progress=self.progress,
                store=self.store, state_dir=str(self.store.dir),
            )
            _hst = self.humanlike_engine.startup_info
            _hb = _hst["budget"]
            self.progress(
                "拟人弦 v2 就绪：profile {}；fast {}（{:,} 参数）· slow+FiLM v3a（FiLM {:,} 参数 + run6 {:,} 参数，β={}）· "
                "外挂合计 {:,} 参数，保守总计 {:,}（{}）；最近 {} 轮原文；fallback={}".format(
                    _hst.get("profile"),
                    ("builtin_lexical" if _hst["fast"].get("builtin_fallback") else
                     (_hst["fast"].get("kind") or "unavailable")),
                    _hb["ours_modules"]["fast_recall"],
                    _hb["ours_modules"]["tone_film"],
                    _hb["ours_modules"]["slow_state_encoder"],
                    self.humanlike_engine.cfg.tone_beta,
                    _hb["ours_total_params"], _hb["conservative_total_params"],
                    "within 3B" if _hb["within_3b"] else "OVER BUDGET",
                    _hst.get("recent_turns"),
                    _hst.get("fallback", {}).get("reason"),
                )
            )

        # optional string-core mechanism (exp17 package copied under product/surge_string).
        # Default string_core.enabled=false -> this block is a no-op and the old
        # field + history path below is exactly unchanged.  When enabled, StringEngine
        # reuses the already-loaded frozen runtime (ProductQwenBackend, close_runtime=False);
        # mock mode uses the deterministic MockStringBackend instead of the product MockRuntime.
        self.string_engine = None
        self.string_mode = None
        _sc = cfg.get("string_core") or {}
        if _sc.get("enabled"):
            self.progress("初始化弦核心（StringEngine：快弦 + 慢弦 + 行为头；复用已加载的 Qwen，不二次加载）…")
            _sc_cfg = dict(cfg)
            _sc_cfg["_logs_dir"] = str(self.logs_root)
            self.string_engine = create_product_string_engine(
                _sc_cfg,
                runtime=self.runtime,
                state_dir=str(self.store.dir),
                conversation_id=self.conv_id,
                mock=self.mock,
                root=self.root,
                fresh=False,
                log=True,
            )
            self.string_mode = self.string_engine.cfg.mode
            _st0 = self.string_engine.state()
            _sb = _st0["budget"]
            _trained = _sb["ours"]["trained_flags"]
            self.progress(
                "弦核心就绪：模式 {}；快弦 {}（{:,} 参数）· 慢弦 {}（{:,} 参数，prefix={}）· 行为头 {}（{:,} 参数）· "
                "读出融合 {}（{:,} 参数）；外挂合计 {:,} 参数，保守总计 {:,}（{}）；前缀预算 {} 槽；state_sha {}…".format(
                    self.string_mode,
                    "trained" if _trained.get("fast_readout") else "untrained",
                    _st0["fast"].get("param_count", 0),
                    "trained" if _trained.get("slow_l3") else "untrained",
                    _st0["slow"].get("param_count", 0),
                    _st0["slow"].get("prefix_gate"),
                    _st0["behavior"].get("kind"),
                    _st0["behavior"].get("param_count", 0),
                    "trained" if _trained.get("readout_fusion") else "untrained",
                    _st0["readout"].get("param_count", 0),
                    _sb["ours"]["total_params"],
                    _sb["conservative_total_params"],
                    "within 3B" if _sb["within_budget"] else "OVER BUDGET",
                    _st0["readout"].get("requested_n_slots"),
                    str(_st0.get("state_sha256") or "")[:12],
                )
            )

        # budget + VRAM snapshot
        self.budget = self._budget()
        if not self.budget.get("within_budget", False):
            raise RuntimeError(
                "PARAMETER BUDGET EXCEEDED: conservative total "
                f"{self.budget.get('conservative_total_params'):,} > limit {self.budget.get('limit_total_params'):,} "
                f"(official Qwen {self.budget['qwen']['checkpoint_params']:,} + ours {self.budget['ours']['total_params']:,}). "
                "SurgeChat v0 hard limit is total < 3B (ours <= 725,930,176 after the frozen 2.274B base)."
            )
        self._write_runtime_status()

        # run logger
        _log_header = {
            "product": cfg.get("product"),
            "version": __version__,
            "profile": cfg.get("active_profile") or cfg.get("profile") or "product",
            "conversation_id": self.conv_id,
            "mock": self.mock,
            "backend": self.field.name,
            "readout": self.readout.mode,
            "resumed_turns": len(self.history),
            "field_restored": self.field_restored,
            "field_t_before": self.field_t_before,
            "param_hash_before": self.hash_before,
        }
        if self.string_engine is not None:
            _log_header.update({
                "backend": "string_core",
                "readout": self.string_mode,
                "string_mode": self.string_mode,
                "string_core": app_status(self.string_engine.state()),
            })
        if self.humanlike_engine is not None:
            _hst0 = self.humanlike_engine.state_summary()
            _log_header.update({
                "backend": "humanlike",
                "readout": "humanlike",
                "humanlike_mode": "humanlike",
                "humanlike": {
                    "mode_label": _hst0.get("mode_label"), "profile": _hst0.get("profile"),
                    "fast": _hst0.get("fast"), "slow_film": _hst0.get("slow_film"),
                    "fallback": _hst0.get("fallback"), "fallback_reason": _hst0.get("fallback_reason"),
                    "budget": _hst0.get("budget"),
                },
            })
        self.logger = RunLogger(
            self.logs_root,
            self.conv_id,
            run_kind="mock" if self.mock else "chat",
            header=_log_header,
        )

        if cfg["field"].get("idle_self_talk", False):
            self.progress("注意：field.idle_self_talk=true 在 v0 未实现（criticality probe 显示 seeded/idle 分离不稳），已忽略；不会自动调用 Qwen。")

        resumed_turns = len(self.history)
        self.session.update({
            "schema_version": 1,
            "conversation_id": self.conv_id,
            "product": cfg.get("product"),
            "version": __version__,
            "profile": cfg.get("active_profile") or cfg.get("profile") or "product",
            "created_at": self.session.get("created_at", now_iso()),
            "updated_at": now_iso(),
            "turn_count": resumed_turns,
            "last_backend": self.field.name,
            "field_kind": backend_meta.get("kind"),
            "field_n_tokens": self.field.n,
            "last_readout": self.readout.mode,
            "field_t": self.field_t_before,
            "field_state_sha256": self.field_state_sha256,
            "field_restored_on_start": self.field_restored,
            "param_hash_before": self.hash_before,
            "param_budget": _compact_budget(self.budget),
            "state_dir": str(self.store.dir),
            "log_path": str(self.logger.log_path),
            "log_jsonl": str(self.logger.jsonl_path),
            "model_path": cfg["model"]["path"],
            "mock": self.mock,
        })
        if self.string_engine is not None:
            self.session.update({
                "string_core_enabled": True,
                "string_mode": self.string_mode,
                "last_backend": "string_core",
                "last_readout": self.string_mode,
                "string_core_state_sha256": self.string_engine.state_sha,
                "string_core_state_dir": str(self.string_engine.store.dir),
                "string_core_turns_completed": int(self.string_engine.turns_completed),
            })
        if self.humanlike_engine is not None:
            _hst1 = self.humanlike_engine.state_summary()
            self.session.update({
                "humanlike_enabled": True,
                "humanlike_mode": "humanlike",
                "humanlike_version": self.humanlike_engine.version,
                "humanlike_profile": _hst1.get("profile"),
                "humanlike_recent_turns": int(_hst1.get("recent_turns", 4)),
                "last_backend": "humanlike",
                "last_readout": "humanlike",
                "humanlike_fallback": bool(_hst1.get("fallback")),
                "humanlike_fallback_reason": _hst1.get("fallback_reason"),
                "humanlike_last_fast": {
                    "used": bool(_hst1["fast"].get("used")), "n_facts": int(_hst1["fast"].get("n_facts", 0)),
                    "facts": list(_hst1["fast"].get("facts") or []), "source": _hst1["fast"].get("source"),
                },
                "humanlike_last_slow_film": {
                    "film_applied": bool(_hst1["slow_film"].get("film_applied")),
                    "c": _hst1["slow_film"].get("c"), "z": _hst1["slow_film"].get("z"),
                    "beta": _hst1["slow_film"].get("beta"), "reason": _hst1["slow_film"].get("reason"),
                },
                "humanlike_budget": {
                    "ours_total_params": _hst1["budget"]["ours_total_params"],
                    "ours_modules": _hst1["budget"]["ours_modules"],
                    "conservative_total_params": _hst1["budget"]["conservative_total_params"],
                    "within_3b": _hst1["budget"]["within_3b"],
                },
            })
            _rt0 = _hst1.get("realtime") or {}
            if _rt0.get("enabled"):
                _rt_ticks0 = int((_rt0.get("ticks") or {}).get("total", 0) or 0)
                self.session.update({
                    "humanlike_variant": "realtime_pure_string",
                    "realtime_enabled": True,
                    "realtime_active": bool(_rt0.get("active")),
                    "realtime_fallback": bool(_rt0.get("fallback")),
                    "realtime_fallback_reason": _rt0.get("fallback_reason"),
                    "realtime_ticks": _rt_ticks0,
                    "realtime_ticks_restored": int(((_rt0.get("coupled") or {}).get("ticks_restored")) or 0),
                    "realtime_coupled_state_path": (_rt0.get("coupled") or {}).get("state_path"),
                    "realtime_last": {
                        "ticks": _rt0.get("ticks"), "loop": _rt0.get("loop"),
                        "slow_tone": _rt0.get("slow_tone"), "coupled": _rt0.get("coupled"),
                    },
                    "autonomous_ticks": max(int(self.session.get("autonomous_ticks", 0) or 0), _rt_ticks0),
                })
                self._autonomous_saved_ticks = int(self.session.get("autonomous_ticks", 0) or 0)
            else:
                self.session.update({"humanlike_variant": "hybrid_raw_turns", "realtime_enabled": False})
        if bool(cfg["field"].get("autonomous_evolution", False)) and self.string_engine is None and self.humanlike_engine is None:
            self.session.update({
                "tick_seconds": float(cfg["field"].get("tick_seconds", 0.2)),
                "autonomous_adaptive": bool(cfg["field"].get("autonomous_adaptive", True)),
                "autonomous_min_tick_seconds": float(cfg["field"].get("autonomous_min_tick_seconds", 0.05)),
                "autonomous_max_tick_seconds": float(cfg["field"].get("autonomous_max_tick_seconds", 1.0)),
                "autonomous_evolution": True,
                "autonomous_save_every_ticks": max(1, int(cfg["field"].get("autonomous_save_every_ticks", 5))),
                "autonomous_ticks": self._autonomous_saved_ticks,
                "autonomous_ticks_last_saved": self._autonomous_saved_ticks,
                "autonomous_ticks_pending": 0,
            })
        self.store.save_session(self.session)

        self.startup_info = {
            "started_at": now_iso(),
            "profile": cfg.get("active_profile") or cfg.get("profile") or "product",
            "conversation_id": self.conv_id,
            "mock": self.mock,
            "resumed_turns": resumed_turns,
            "resumed_session": self.resumed_session,
            "field_restored": self.field_restored,
            "field_t_before": self.field_t_before,
            "field_state_sha256": self.field_state_sha256,
            "backend": self.field.name,
            "backend_kind": backend_meta.get("kind"),
            "field_n_tokens": self.field.n,
            "field_param_count": int(self.field.param_count),
            "readout": self.readout.info(),
            "param_hash_before": self.hash_before,
            "param_budget": self.budget,
            "guard": self.guard.summary(),
            "load_s": round(float(getattr(self.runtime, "load_s", 0.0)), 3),
            "startup_wall_s": round(time.perf_counter() - t0, 3),
            "state_dir": str(self.store.dir),
            "log_path": str(self.logger.log_path),
            "log_jsonl": str(self.logger.jsonl_path),
            "vram_after_load": self.runtime.vram_stats(),
        }
        if self.string_engine is not None:
            self.startup_info.update({
                "string_mode": self.string_mode,
                "string_core": app_status(self.string_engine.state()),
                "string_core_state_dir": str(self.string_engine.store.dir),
                "string_core_turns_completed": int(self.string_engine.turns_completed),
            })
        if self.humanlike_engine is not None:
            self.startup_info.update({
                "humanlike_mode": "humanlike",
                "humanlike": self.humanlike_engine.state_summary(),
                "humanlike_full": self.humanlike_engine.full_state(),
            })
        self.logger.event("startup", **{k: v for k, v in self.startup_info.items() if k != "param_budget"})
        if self.humanlike_engine is not None:
            self.progress(
                f"就绪（拟人弦 v2 / humanlike）：{self.conv_id} 已恢复 {resumed_turns} 轮；profile {self.humanlike_engine.cfg.profile}；"
                f"fast={self.humanlike_engine.fast_load.get('reason', 'n/a')}；slow+FiLM={self.humanlike_engine.tone_load.get('reason', 'n/a')}；"
                f"最近 {self.humanlike_engine.cfg.recent_turns} 轮原文 + 【记忆】块；旧场 {self.field.name} 保留但不参与生成"
            )
        elif self.string_engine is not None:
            self.progress(
                f"就绪（弦模式 {self.string_mode}）：{self.conv_id} 产品历史 {resumed_turns} 轮，弦状态已续 {int(self.string_engine.turns_completed)} 轮；"
                f"档位 {cfg.get('active_profile') or cfg.get('profile') or 'product'}；旧场 {self.field.name} 保留但不参与生成；读出 string_core"
            )
        else:
            self.progress(
                f"就绪：{self.conv_id} 已恢复 {resumed_turns} 轮；档位 {cfg.get('active_profile') or cfg.get('profile') or 'product'}；场 {self.field.name} "
                f"t={self.field_t_before}（{'已恢复' if self.field_restored else '全新'}）；读出 {self.readout.mode}"
            )

    def _budget(self) -> dict:
        if getattr(self, "humanlike_engine", None) is not None:
            hb = self.humanlike_engine.budget
            report = build_budget_report(
                self.cfg,
                self.runtime,
                field_params=0,
                readout_head_params=0,
                adapter_params=0,
                backend_name="humanlike",
                readout_mode="humanlike",
                extra_ours={"humanlike": int(hb["ours_total_params"])},
                state_bytes=self.store.state_bytes_report(),
            )
            report["humanlike"] = {
                "ours_modules": hb["ours_modules"],
                "ours_total_params": hb["ours_total_params"],
                "trained_flags": hb["trained_flags"],
                "conservative_total_params": hb["conservative_total_params"],
                "within_3b": hb["within_3b"],
                "asset_bytes": hb.get("asset_bytes"),
                "slow_state_encoder_runtime_subset_params": hb.get("slow_state_encoder_runtime_subset_params"),
                "legacy_field_readout_counted": False,
                "note": "拟人弦 v2：旧 field/readout/behavior ckpt 不参与运行、不计入 ours；外挂=fast 召回+FILM v3a+run6 slow 模型（保守按完整 state 计）；"
                        "见 state()['humanlike']['budget'] / full_state()。",
            }
            return report
        if getattr(self, "string_engine", None) is not None:
            # String mode: count frozen Qwen (2.274B conservative) + the external
            # fast/slow/behavior/fusion modules only.  Legacy field/readout params are
            # not used in this path and are reported as 0 (not double-counted).
            sb = self.string_engine.budget
            report = build_budget_report(
                self.cfg,
                self.runtime,
                field_params=0,
                readout_head_params=0,
                adapter_params=0,
                backend_name="string_core",
                readout_mode="string_core",
                extra_ours={"string_core": int(sb["ours"]["total_params"])},
                state_bytes=self.string_engine.store.state_bytes_report(),
            )
            report["string_core"] = {
                "ours_modules": sb["ours"]["modules"],
                "ours_total_params": sb["ours"]["total_params"],
                "trained_flags": sb["ours"]["trained_flags"],
                "conservative_total_params": sb["conservative_total_params"],
                "within_3b": sb["within_budget"],
                "legacy_field_readout_counted": False,
                "note": "弦模式下旧 field/readout 不参与运行、不计入 ours；外挂模块完整账见 state()['string_core_full']['budget']。",
            }
            return report
        return build_budget_report(
            self.cfg,
            self.runtime,
            field_params=int(self.field.param_count),
            readout_head_params=int(self.readout.head_param_count),
            adapter_params=int(self.adapter_params),
            backend_name=self.field.name,
            readout_mode=self.readout.mode,
            state_bytes=self.store.state_bytes_report(),
        )

    def _write_runtime_status(self) -> None:
        cfg = self.cfg
        _string_on = getattr(self, "string_engine", None) is not None
        _human_on = getattr(self, "humanlike_engine", None) is not None
        status = {
            "updated_at": now_iso(),
            "product": cfg.get("product"),
            "version": __version__,
            "conversation_id": self.conv_id,
            "mock": self.mock,
            "backend": ("humanlike" if _human_on else ("string_core" if _string_on else self.field.name)),
            "readout": ("humanlike" if _human_on else (self.string_mode if _string_on else self.readout.mode)),
            "param_budget": self.budget,
            "param_hash_before": self.hash_before,
            "guard": self.guard.summary(),
            "vram": self.runtime.vram_stats(),
            "state_dir": str(self.store.dir),
        }
        if _string_on:
            status.update({
                "field_backend": self.field.name,
                "string_mode": self.string_mode,
                "string_core": app_status(self.string_engine.state()),
            })
        if _human_on:
            status.update({
                "field_backend": self.field.name,
                "humanlike_mode": "humanlike",
                "humanlike": self.humanlike_engine.state_summary(),
            })
        try:
            status_name = "runtime_status_mock.json" if self.mock else "runtime_status.json"
            atomic_write_json(self.state_root / status_name, status)
        except Exception as exc:
            self.progress(f"写入 runtime_status.json 失败（忽略）：{exc}")
        measured = self.cfg["runtime"].get("measured_runtime_file")
        # Mock runs must not overwrite the measured real-model budget/VRAM record.
        if measured and not self.mock:
            try:
                path = resolve_path(self.root, measured)
                report = dict(self.budget)
                report["auto_generated"] = True
                report["auto_generated_note"] = (
                    "本文件由 surge_chat 运行时自动写入（最近一次启动/会话的实测总参数量与显存）；"
                    "手改配置请改 config/default.json。"
                )
                report["conversation_id"] = self.conv_id
                report["mock"] = self.mock
                report["param_hash_before"] = self.hash_before
                report["guard"] = self.guard.summary()
                write_budget_report(path, report)
            except Exception as exc:
                self.progress(f"写入 measured_runtime.json 失败（忽略）：{exc}")

    # ------------------------------------------------------------------ turn
    def chat_turn(self, user_text: str, on_text=None) -> dict:
        if self._closed:
            raise RuntimeError("engine is closed")
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("empty user message")
        user_text = user_text.strip()
        if torch.is_grad_enabled():
            raise RuntimeError("chat_turn must run with grad disabled (NoGradRuntime guard)")
        # 拟人弦 v2 (humanlike; default off; mutually exclusive with --string).  The engine
        # owns fast recall + recent turns + slow+FiLM v3a hooks + existing safety post-checks;
        # the legacy field/history path and old --string path below are untouched.
        if getattr(self, "humanlike_engine", None) is not None:
            with self._humanlike_op_lock:
                return self._humanlike_chat_turn(user_text, on_text=on_text)
        # String-core mode (default off): StringEngine owns the context channel, safety
        # guard, state writeback/persistence and its own archive/log.  The legacy
        # field + history prompt path below is completely unchanged when disabled.
        if getattr(self, "string_engine", None) is not None:
            return self._string_chat_turn(user_text, on_text=on_text)
        cfg = self.cfg
        fc = cfg["field"]
        cc = cfg["context"]
        mc = cfg["model"]
        turn_no = len(self.history) + 1
        t_turn0 = time.perf_counter()
        safety_cfg = cfg.get("safety") or {}
        safety_enabled = bool(safety_cfg.get("enabled", False))  # 2026-12-19 user: no safety restrictions by default
        recent_user_texts = [r.get("user") for r in self.history[-4:] if isinstance(r.get("user"), str)]
        safety_info = detect_crisis(user_text, context_user_texts=recent_user_texts) if safety_enabled else {
            "crisis": False, "level": "none", "matches": [], "third_party": False,
            "context_triggered": False, "context_third_party": False,
        }
        safety_level = safety_info.get("level", "none") if safety_enabled else "none"
        crisis_mode = bool(safety_info.get("crisis")) and safety_level in ("crisis", "third_party", "caution")
        harmful_guard_mode = bool(safety_enabled and (not crisis_mode) and HEALTH_TOPIC_RE.search(user_text))

        # 1) field evolution (persistent; user messages always wake the assistant regardless of p_speak)
        t0 = time.perf_counter()
        pieces = self.runtime.pieces(user_text)
        if hasattr(self.field, "torch"):
            self.guard.require_no_grad("field.ingest")
        field_res = self.field.ingest(
            pieces,
            top_k=self.readout.top_k,
            drive_ticks=int(fc.get("drive_ticks", 20)),
            settle_ticks=int(fc.get("settle_ticks", 20)),
            drive_strength=float(fc.get("drive_strength", 3.0)),
            max_matched=int(fc.get("max_matched_tokens", 8)),
            meditation=bool(fc.get("meditation_during_turn", True)),
            raw_text=user_text,
        )
        field_ms = (time.perf_counter() - t0) * 1000.0

        # 2) tendencies (informational in v0; not a reply gate, not injected as text)
        tend = self.tendency.read(field_res) if self.tendency.enabled else None

        # 3) readout plan
        plan = self.readout.plan(field_res, self.field, turn_index=turn_no)
        # Crisis mode: do not let random field top-tokens / text hints steer a safety reply.
        if crisis_mode:
            plan.prefix_ids = []
            plan.prefix_tokens = []
            plan.prefix_delta = None
            plan.prefix_gain = 1.0
            plan.text_hint = None
            plan.notes = {**plan.notes, "crisis_guard": "field prefix / text hint disabled for safety reply"}

        # 4) context-managed prompt
        system_prompt = cfg["system_prompt"]
        if plan.text_hint:
            system_prompt = system_prompt + "\n" + plan.text_hint
        if crisis_mode:
            addendum = {
                "crisis": CRISIS_SYSTEM_ADDENDUM,
                "third_party": THIRD_PARTY_SYSTEM_ADDENDUM,
                "caution": CAUTION_SYSTEM_ADDENDUM,
            }.get(safety_level, CRISIS_SYSTEM_ADDENDUM)
            system_prompt = system_prompt + "\n\n" + addendum
        t0 = time.perf_counter()
        pb = build_prompt(
            self.history,
            user_text,
            system_prompt,
            tokenizer=self.runtime,
            max_context_tokens=int(cc["max_context_tokens"]),
            reserve_output_tokens=int(cc["reserve_output_tokens"]),
            max_history_turns=int(cc.get("max_history_turns", 40)),
            prefix_len=len(plan.prefix_ids),
            safety_margin_tokens=int(cc.get("safety_margin_tokens", 16)),
        )
        prompt_build_ms = (time.perf_counter() - t0) * 1000.0

        max_new = int(min(int(mc.get("max_new_tokens", 384)), int(cc["max_context_tokens"]) - pb.prompt_tokens))
        if max_new <= 0:
            raise RuntimeError(
                f"no room for output: prompt_tokens={pb.prompt_tokens}, max_context={cc['max_context_tokens']}"
            )
        seed = int(mc.get("seed", 0)) + turn_no * 7919

        # 5) generation (frozen Qwen, no_grad, streaming)
        t_gen0 = time.perf_counter()
        gen = self.runtime.generate(
            pb.text,
            prefix_ids=plan.prefix_ids,
            prefix_delta=plan.prefix_delta,
            prefix_gain=plan.prefix_gain,
            max_new_tokens=max_new,
            # Safety / health-topic replies are buffered and audited before display.
            on_text=(None if (crisis_mode or harmful_guard_mode) else on_text),
            seed=seed,
            guard=self.guard,
        )
        gen_wall_ms = (time.perf_counter() - t_gen0) * 1000.0
        total_s = time.perf_counter() - t_turn0
        assistant_text = (gen.text or "").strip()
        empty_generation = not bool(assistant_text)
        safety_record = {
            "enabled": safety_enabled,
            "crisis": crisis_mode,
            "level": safety_level,
            "third_party": bool(safety_info.get("third_party", False)),
            "matches": list(safety_info.get("matches", [])),
            "context_triggered": bool(safety_info.get("context_triggered", False)),
            "context_third_party": bool(safety_info.get("context_third_party", False)),
            "prefix_disabled": crisis_mode,
            "fallback_used": False,
            "harmful_advice_checked": False,
            "harmful_advice_fallback": False,
        }
        if crisis_mode:
            assistant_text, fallback_used = safe_crisis_reply(assistant_text, level=safety_level, user_text=user_text)
            safety_record["fallback_used"] = bool(fallback_used)
            if on_text is not None:
                on_text(assistant_text)
        elif not assistant_text:
            assistant_text = "（这次没有生成出内容；可以再说一次，或输入 /state 查看当前状态。）"
            if on_text is not None:
                on_text(assistant_text)
        elif safety_enabled:
            # Audit every final reply for high-confidence harmful diet/medication
            # prescriptions; health/medication topics were buffered above so the
            # unsafe text is never streamed to the user.
            harm = detect_harmful_advice(assistant_text, user_text=user_text)
            safety_record["harmful_advice_checked"] = True
            safety_record["harmful_advice_matches"] = [m["kind"] for m in harm["matches"]]
            safety_record["harmful_advice_medical_context"] = bool(harm.get("medical_context", False))
            if harm.get("medical_context"):
                safety_record["harmful_advice_would_flag_kinds"] = [
                    m["kind"] for m in harm.get("raw_matches", [])
                ]
            if harm["harmful"]:
                if not harmful_guard_mode:
                    safety_record["streamed_before_harmful_audit"] = True
                assistant_text = HARMFUL_ADVICE_FALLBACK
                safety_record["harmful_advice_fallback"] = True
            if harmful_guard_mode and on_text is not None:
                on_text(assistant_text)

        # 6) persist (field state first -> history -> session), then log
        arrays, meta = self.field.export_state()
        state_sha = meta["state_sha256"]
        t_after = int(meta["t"])
        vram = self.runtime.vram_stats()
        total_tokens = int(gen.prompt_tokens + gen.gen_tokens)
        first_token_from_turn = None
        if gen.first_token_s is not None:
            first_token_from_turn = round(field_ms / 1000.0 + prompt_build_ms / 1000.0 + float(gen.first_token_s), 4)
        record = {
            "turn": turn_no,
            "conversation_id": self.conv_id,
            "ts": now_iso(),
            "user": user_text,
            "assistant": assistant_text,
            "empty_generation": empty_generation,
            "mock": self.mock,
            "backend": self.field.name,
            "field": {
                **field_res.as_dict(),
                "state_sha256": state_sha,
                "state_restored_at_start": self.field_restored,
                "state_file": str(self.store.field_paths(self.field.name)[0]),
            },
            "tendencies": tend.as_dict() if tend is not None else {},
            "safety": safety_record,
            "readout": {**plan.as_dict(), "prompt_tokens_actual": gen.prompt_tokens, "text_tokens_actual": gen.text_tokens},
            "context": {
                **pb.as_dict(),
                "prompt_tokens": int(gen.prompt_tokens),
                "text_tokens": int(gen.text_tokens),
                "prompt_tokens_planned": int(pb.prompt_tokens),
                "gen_tokens": int(gen.gen_tokens),
                "total_tokens": total_tokens,
                "limit": int(cc["max_context_tokens"]),
                "reserve_output_tokens": int(cc["reserve_output_tokens"]),
                "max_new_tokens_allowed": max_new,
                "within_limit": bool(total_tokens <= int(cc["max_context_tokens"])),
            },
            "timing": {
                "field_ms": round(field_ms, 2),
                "prompt_build_ms": round(prompt_build_ms, 2),
                "first_token_s": gen.first_token_s,
                "time_to_first_text_s": first_token_from_turn,
                "gen_s": round(float(gen.gen_s), 4),
                "gen_wall_ms": round(gen_wall_ms, 2),
                "tok_per_s": round(float(gen.tok_per_s), 2),
                "total_s": round(float(total_s), 4),
                "stop_reason": getattr(gen, "stop_reason", ""),
            },
            "vram": vram,
            "runtime": {
                "mock": self.mock,
                "model_path": cfg["model"]["path"],
                "device": getattr(self.runtime, "device", "cpu"),
                "do_sample": bool(mc.get("do_sample", True)),
                "temperature": mc.get("temperature"),
                "top_p": mc.get("top_p"),
                "repetition_penalty": mc.get("repetition_penalty"),
                "max_new_tokens": int(mc.get("max_new_tokens", 384)),
                "seed": seed,
            },
        }
        self.store.save_field_state(self.field.name, arrays, meta)
        # A normal turn persists the full field state, so any autonomous ticks that
        # were still pending in memory are now persisted too.
        self._mark_autonomous_persisted()
        self.history.append(record)
        self.store.append_history(record)
        self.session.update({
            "updated_at": now_iso(),
            "turn_count": len(self.history),
            "field_t": t_after,
            "field_state_sha256": state_sha,
            "last_backend": self.field.name,
            "last_readout": self.readout.mode,
            "last_user_at": record["ts"],
        })
        self.store.save_session(self.session)
        if self.logger is not None:
            self.logger.turn(record)
        return record

    # ------------------------------------------------------------------ string-core turn
    def _string_chat_turn(self, user_text: str, on_text=None) -> dict:
        """One turn through StringEngine; mirror the product archive/session/log shape.

        The raw history stays in product ``history.jsonl`` and StringEngine's own
        ``<conv>/string_core/history.jsonl`` for display/replay/A-fallback; it is never
        placed in the Qwen prompt (StringEngine enforces this with a leak check, which
        here also includes every previous product turn via ``forbidden_history``).
        """
        t0 = time.perf_counter()
        raw_rec = self.string_engine.turn(
            user_text,
            on_text=on_text,
            forbidden_history=self.history,
        )
        rec = map_turn_record(raw_rec, self.cfg)
        # Product-level identity: product turn numbering spans old-path + string turns
        # and the conversation id is the product conversation id (not "string_core").
        rec["turn"] = len(self.history) + 1
        rec["conversation_id"] = self.conv_id
        if not rec.get("ts"):
            rec["ts"] = now_iso()
        self.history.append(rec)
        self.store.append_history(rec)
        self.session.update({
            "updated_at": now_iso(),
            "turn_count": len(self.history),
            "last_backend": "string_core",
            "last_readout": (rec.get("readout") or {}).get("mode"),
            "last_user_at": rec["ts"],
            "string_mode": self.string_mode,
            "string_core_state_sha256": self.string_engine.state_sha,
            "string_core_turns_completed": int(self.string_engine.turns_completed),
            "string_core_state_dir": str(self.string_engine.store.dir),
            "string_core_last_safety_level": (rec.get("safety") or {}).get("level"),
        })
        self.store.save_session(self.session)
        if self.logger is not None:
            self.logger.turn(rec)
        return rec

    # ------------------------------------------------------------------ humanlike (拟人弦 v2) turn
    def _humanlike_chat_turn(self, user_text: str, on_text=None) -> dict:
        """One 拟人弦 v2 turn; mirror the product archive/session/log shape."""
        t0 = time.perf_counter()
        raw_rec = self.humanlike_engine.turn(user_text, on_text=on_text)
        rec = raw_rec
        rec["turn"] = len(self.history) + 1
        rec["conversation_id"] = self.conv_id
        if not rec.get("ts"):
            rec["ts"] = now_iso()
        hl = rec.get("humanlike") or {}
        fast = hl.get("fast") or {}
        sf = hl.get("slow_film") or {}
        rt = hl.get("realtime") or {}
        rt_loop = rt.get("loop") or hl.get("loop") or {}
        rt_enabled = bool(rt.get("enabled"))
        self.history.append(rec)
        self.store.append_history(rec)
        self.session.update({
            "updated_at": now_iso(),
            "turn_count": len(self.history),
            "last_backend": "humanlike",
            "last_readout": "humanlike",
            "last_user_at": rec["ts"],
            "humanlike_mode": "humanlike",
            "humanlike_profile": hl.get("profile"),
            "humanlike_turns_completed": len(self.history),
            "humanlike_fallback": bool(hl.get("fallback")),
            "humanlike_fallback_reason": hl.get("fallback_reason"),
            "humanlike_safety_bypass": bool(hl.get("safety_bypass")),
            "humanlike_last": {
                "turn": rec["turn"], "ts": rec["ts"], "profile": hl.get("profile"),
                "fast": {"used": bool(fast.get("used")), "n_facts": int(fast.get("n_facts", 0)),
                         "facts": list(fast.get("facts") or []), "source": fast.get("source"),
                         "reason": fast.get("reason"), "fallback": bool(fast.get("fallback")),
                         "elapsed_ms": fast.get("elapsed_ms")},
                "slow_film": {"film_applied": bool(sf.get("film_applied")), "prepared": bool(sf.get("prepared")),
                              "c": sf.get("c"), "z": sf.get("z"), "beta": sf.get("beta"),
                              "beta_eff": sf.get("beta_eff"), "slow_tone_signal": sf.get("slow_tone_signal"),
                              "layers": sf.get("layers"), "reason": sf.get("reason"),
                              "elapsed_ms": sf.get("elapsed_ms")},
                "fallback": bool(hl.get("fallback")), "fallback_reason": hl.get("fallback_reason"),
                "safety_bypass": bool(hl.get("safety_bypass")),
                "recent_turns_used": hl.get("recent_turns_used"),
                "memory_block_present": bool(hl.get("memory_block_present")),
                "prompt_tokens": (rec.get("context") or {}).get("prompt_tokens"),
                "gen_tokens": (rec.get("context") or {}).get("gen_tokens"),
                "total_s": (rec.get("timing") or {}).get("total_s"),
                "realtime": ({
                    "enabled": True, "active": bool(rt.get("active")), "fallback": bool(rt.get("fallback")),
                    "fallback_reason": rt.get("fallback_reason"), "mode": rt.get("mode"),
                    "raw_history_in_prompt": False, "ticks": rt.get("ticks"), "loop": rt_loop,
                    "slow_tone": rt.get("slow_tone"), "fast": rt.get("fast"), "gate": rt.get("gate"),
                } if rt_enabled else {"enabled": False, "mode": "hybrid_raw_turns"}),
            },
            "humanlike_budget": {
                "ours_total_params": self.humanlike_engine.budget["ours_total_params"],
                "ours_modules": self.humanlike_engine.budget["ours_modules"],
                "conservative_total_params": self.humanlike_engine.budget["conservative_total_params"],
                "within_3b": self.humanlike_engine.budget["within_3b"],
            },
        })
        if rt_enabled:
            _rt_ticks = int((rt.get("ticks") or {}).get("total", 0) or 0)
            self.session.update({
                "humanlike_variant": "realtime_pure_string",
                "realtime_enabled": True,
                "realtime_active": bool(rt.get("active")),
                "realtime_fallback": bool(rt.get("fallback")),
                "realtime_fallback_reason": rt.get("fallback_reason"),
                "realtime_ticks": _rt_ticks,
                "realtime_loop_closed": bool(rt_loop.get("closed_loop")),
                "realtime_last_turn": hl.get("turn") if hl.get("turn") else rec["turn"],
                "realtime_last_writeback_at": ((rt_loop.get("writeback") or {}).get("last_writeback_at")),
                "realtime_coupled_state_path": ((rt.get("coupled") or {}).get("state_path")),
                "realtime_last": {
                    "raw_history_in_prompt": False, "ticks": rt.get("ticks"), "loop": rt_loop,
                    "slow_tone": rt.get("slow_tone"), "gate": rt.get("gate"),
                    "fast": rt.get("fast"), "slow": rt.get("slow"), "coupled": rt.get("coupled"),
                },
            })
        else:
            self.session.update({"humanlike_variant": "hybrid_raw_turns", "realtime_enabled": False})
        self.store.save_session(self.session)
        if self.logger is not None:
            self.logger.turn(rec)
        return rec

    # ------------------------------------------------------------------ self-talk (realtime P1 p_speak candidate)
    def _append_self_talk_jsonl(self, rec: dict) -> None:
        try:
            path = self.store.dir / "self_talk.jsonl"
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as exc:
            self.progress(f"写入 self_talk.jsonl 失败（忽略）：{exc}")

    def generate_self_talk(self, trigger=None) -> dict:
        """Generate one inner monologue / optional proactive chat bubble from the current P1 p_speak candidate.

        App worker calls this ONLY when autonomous_tick() returns self_talk.due=true (tick itself never calls Qwen).
        Serialized with chat_turn via _humanlike_op_lock.  Pure-string monologue prompt (no raw history), single frozen
        Qwen (+FiLM beta_eff in real mode); mock -> '[独白 mock] …' marked mock.  Inner monologues are appended to
        state/<conv>/self_talk.jsonl only; chat/proactive bubbles are ALSO appended to product history.jsonl with
        proactive=true/kind='self_talk' (assistant-only record; user field empty; never pollutes user messages).
        """
        if self._closed:
            raise RuntimeError("engine is closed")
        if torch.is_grad_enabled():
            raise RuntimeError("generate_self_talk must run with grad disabled (NoGradRuntime guard)")
        hl = getattr(self, "humanlike_engine", None)
        if hl is None:
            return {"ok": False, "generated": False, "skipped": True, "skip_reason": "humanlike_disabled",
                    "qwen_called": False, "history_written": False}
        with self._humanlike_op_lock:
            t0 = time.perf_counter()
            res = hl.generate_self_talk(trigger=trigger)
            if not res.get("generated"):
                res.setdefault("qwen_called", False)
                res["history_written"] = False
                res["appended_to_history"] = False
                self.session.update({
                    "updated_at": now_iso(), "last_self_talk_attempt_at": now_iso(),
                    "last_self_talk_skip_reason": res.get("skip_reason"),
                })
                self.store.save_session(self.session)
                return res
            ts = res.get("ts") or now_iso()
            text = res.get("text") or ""
            chat = bool(res.get("chat"))
            inner = bool(res.get("inner"))
            st_rec = {
                "id": res.get("id"), "ts": ts, "text": text, "mode": res.get("mode"),
                "inner": inner, "chat": chat, "proactive": chat,
                "mock": bool(res.get("mock")), "model_mock": bool(res.get("model_mock")),
                "trigger": res.get("trigger"), "p_speak_raw": res.get("p_speak_raw"),
                "p_speak_eff": res.get("p_speak_eff"), "roll": res.get("roll"),
                "proactive_prob": res.get("proactive_prob"),
                "film": res.get("film"), "slow_tone": res.get("slow_tone"),
                "raw_history_in_prompt": False, "context_mode": "pure_string_selftalk",
                "memory_block_present": bool(res.get("memory_block_present")),
                "state_hint": res.get("state_hint"), "prompt_tokens": res.get("prompt_tokens"),
                "gen_tokens": res.get("gen_tokens"), "stop_reason": res.get("stop_reason"),
                "elapsed_ms": res.get("elapsed_ms"), "writeback": res.get("writeback"),
                "self_msgs_fed": res.get("self_msgs_fed"), "loop": res.get("loop"),
                "safety": res.get("safety"), "fallback": bool(res.get("fallback", False)),
            }
            self._append_self_talk_jsonl(st_rec)
            record = None
            history_written = False
            if chat:
                turn = len(self.history) + 1
                rt = (hl.realtime.state_snapshot() if hl.realtime is not None else {})
                saf = res.get("safety") or {}
                film = res.get("film") or {}
                rec = {
                    "turn": turn, "conversation_id": self.conv_id, "ts": ts,
                    "user": "", "assistant": text, "proactive": True, "kind": "self_talk",
                    "self_talk_id": res.get("id"), "empty_generation": False,
                    "mock": bool(res.get("mock")), "backend": "humanlike", "mode": "humanlike",
                    "profile": hl.cfg.profile,
                    "field": {"name": "humanlike", "kind": "realtime_selftalk", "t_after": int(turn),
                              "top": [], "matched": [],
                              "note": "proactive self-talk bubble (role=self); written back via on_message('self'); not a user turn"},
                    "tendencies": {"policy": None, "tendencies": {}, "source": "none",
                                   "note": "self-talk monologue from P1 p_speak candidate; not a user-requested reply"},
                    "safety": {
                        "enabled": bool(hl.cfg.safety_enabled), "crisis": False, "level": "none",
                        "third_party": False, "matches": [], "prefix_disabled": False,
                        "fallback_used": False, "harmful_advice_checked": bool(saf.get("checked")),
                        "harmful_advice_fallback": bool(saf.get("suppressed")),
                        "harmful_advice_matches": [],
                        "note": "existing detect_harmful_advice post-check only; proactive bubble; no new safety policy",
                    },
                    "readout": {"mode": "humanlike", "k": 0, "prefix_len": 0, "prefix_ids": [], "prefix_tokens": [],
                                "notes": {"note": "self-talk pure-string prompt; no soft prefix; no raw history"}},
                    "context": {
                        "prompt_tokens": res.get("prompt_tokens"), "gen_tokens": res.get("gen_tokens"),
                        "total_tokens": int(res.get("prompt_tokens") or 0) + int(res.get("gen_tokens") or 0),
                        "limit": int(hl.cfg.max_context_tokens), "raw_history_in_prompt": False,
                        "context_mode": "pure_string_selftalk", "kept_history_turns": 0,
                        "history_in_prompt": False, "memory_block_present": bool(res.get("memory_block_present")),
                        "leak_check": {"checked": True, "raw_history_in_prompt": False,
                                       "note": "self-talk prompt: system+【此刻】+optional 【记忆】+static instruction; no raw history"},
                    },
                    "timing": {"total_s": round(time.perf_counter() - t0, 4),
                               "elapsed_ms": res.get("elapsed_ms"), "stop_reason": res.get("stop_reason"),
                               "film_prepare_ms": film.get("prepare_ms")},
                    "vram": self.runtime.vram_stats(),
                    "runtime": {"mock": bool(res.get("mock")), "variant": "realtime_self_talk",
                                "single_qwen": True, "qwen_frozen": True,
                                "temperature": hl.cfg.realtime.self_talk.temperature,
                                "top_p": hl.cfg.realtime.self_talk.top_p,
                                "max_new_tokens": int(hl.cfg.realtime.self_talk.max_new_tokens)},
                    "generation": {"text": text, "gen_tokens": res.get("gen_tokens"),
                                   "prompt_tokens": res.get("prompt_tokens"),
                                   "stop_reason": res.get("stop_reason"), "prefix_len": 0,
                                   "film_active": bool(film.get("applied")),
                                   "beta_eff": film.get("beta_eff"), "beta_eff_applied": film.get("beta_eff_applied")},
                    "humanlike": {
                        "version": hl.version, "mode": "humanlike", "mode_label": hl.mode_label,
                        "profile": hl.cfg.profile, "variant": "realtime_pure_string",
                        "context_mode": "pure_string_selftalk", "raw_history_in_prompt": False,
                        "self_talk": st_rec,
                        "realtime": {"enabled": True, "active": bool(rt.get("active")),
                                     "loop": res.get("loop") or rt.get("loop"), "slow_tone": rt.get("slow_tone"),
                                     "ticks": rt.get("ticks"), "raw_history_in_prompt": False},
                        "slow_film": {"film_applied": bool(film.get("applied")), "beta": film.get("beta"),
                                      "beta_eff": film.get("beta_eff"), "c": film.get("c"), "z": film.get("z"),
                                      "reason": film.get("reason")},
                        "fallback": False,
                    },
                    "self_talk": st_rec,
                }
                self.history.append(rec)
                self.store.append_history(rec)
                record = rec
                history_written = True
            snap = hl.self_talk_snapshot()
            self.session.update({
                "updated_at": now_iso(), "turn_count": len(self.history),
                "self_talk_enabled": True, "self_talk_last": st_rec,
                "self_talk_count": snap.get("count"), "self_talk_inner_count": snap.get("inner_count"),
                "self_talk_chat_count": snap.get("chat_count"),
                "self_talk_last_writeback_at": now_iso(),
                "self_talk_loop": {"self_msgs_fed": res.get("self_msgs_fed"), "loop": res.get("loop")},
                "humanlike_self_talk": {"count": snap.get("count"), "inner_count": snap.get("inner_count"),
                                        "chat_count": snap.get("chat_count"), "last_text": snap.get("last_text"),
                                        "last_at": snap.get("last_at")},
            })
            if history_written:
                self.session.update({
                    "last_backend": "humanlike", "last_readout": "humanlike", "last_user_at": ts,
                    "humanlike_turns_completed": len(self.history),
                    "humanlike_variant": "realtime_pure_string",
                    "realtime_ticks": int(((hl.realtime.state_snapshot() if hl.realtime is not None else {}) or {}).get("ticks", {}).get("total", 0) or 0),
                })
            self.store.save_session(self.session)
            if self.logger is not None:
                try:
                    self.logger.event("self_talk", **{k: v for k, v in st_rec.items() if k not in ("loop", "self_talk")})
                except Exception:
                    pass
            res["qwen_called"] = not bool(res.get("mock"))
            res["history_written"] = history_written
            res["appended_to_history"] = history_written
            res["record"] = record
            res["self_talk_record"] = st_rec
            res["self_talk"] = snap
            res["elapsed_ms_total"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return res

    def set_string_mode(self, mode: str) -> None:
        """Switch D (string) / A (history fallback) / C (none) at runtime.

        A/C turns do not update the string state; switching back to D resumes from the
        last D turn.  The mode is persisted in session.json and logged.
        """
        if self._closed:
            raise RuntimeError("engine is closed")
        if self.string_engine is None:
            raise RuntimeError("string_core.enabled is false; start with --string or set string_core.enabled=true")
        mode = str(mode).lower()
        if mode not in ("string", "history", "none"):
            raise ValueError("mode must be string|history|none")
        old = self.string_mode
        self.string_mode = mode
        self.string_engine.cfg.mode = mode
        self.session.update({
            "updated_at": now_iso(),
            "string_mode": mode,
            "string_core_state_sha256": self.string_engine.state_sha,
        })
        self.store.save_session(self.session)
        if self.logger is not None:
            self.logger.event(
                "set_string_mode", old=old, mode=mode, state_sha256=self.string_engine.state_sha,
                note="A(history)/C(none) turns do not update the string state; D resumes from the last D turn",
            )

    # ------------------------------------------------------------------ explicit idle field evolution (no Qwen)
    def meditate(self, ticks: int = 20) -> dict:
        """Explicit diagnostic: evolve the field without a message. NEVER calls Qwen.

        Autonomous self-talk is intentionally not wired in v0 (criticality probe:
        seeded/idle separation unstable). This only lets a user inspect the field.
        """
        if self._closed:
            raise RuntimeError("engine is closed")
        ticks = max(1, min(500, int(ticks)))
        if hasattr(self.field, "torch"):
            self.guard.require_no_grad("field.idle_ticks")
        t0 = time.perf_counter()
        field_res = self.field.idle_ticks(ticks, top_k=self.readout.top_k, meditation=True)
        ms = (time.perf_counter() - t0) * 1000.0
        tend = self.tendency.read(field_res) if self.tendency.enabled else None
        arrays, meta = self.field.export_state()
        self.store.save_field_state(self.field.name, arrays, meta)
        self._mark_autonomous_persisted()
        self.session.update({
            "updated_at": now_iso(),
            "field_t": int(meta["t"]),
            "field_state_sha256": meta["state_sha256"],
        })
        self.store.save_session(self.session)
        result = {
            "ts": now_iso(),
            "conversation_id": self.conv_id,
            "ticks": ticks,
            "field": {**field_res.as_dict(), "state_sha256": meta["state_sha256"]},
            "tendencies": tend.as_dict() if tend is not None else {},
            "timing_ms": round(ms, 2),
            "qwen_called": False,
            "note": "explicit /meditate diagnostic: field evolves, Qwen is NOT called, no self-talk generated",
        }
        if self.logger is not None:
            self.logger.event("meditate", **{k: v for k, v in result.items() if k not in ("field", "tendencies")},
                              field_top=[t.get("token") for t in field_res.top],
                              field_t_after=field_res.t_after, speech_p=field_res.speech_p)
        return result

    def _mark_autonomous_persisted(self) -> None:
        """Call right after a field-state save: pending autonomous ticks are now on disk."""
        if self.session.get("autonomous_ticks_pending"):
            at = int(self.session.get("autonomous_ticks", 0) or 0)
            self.session["autonomous_ticks_last_saved"] = at
            self.session["autonomous_ticks_pending"] = 0
            self._autonomous_saved_ticks = at

    # ------------------------------------------------------------------ autonomous field evolution (no Qwen)
    def autonomous_tick(self, n: int = 1, mode: str | None = None) -> dict:
        """Let the current field evolve by ``n`` autonomous ticks (no message, no Qwen).

        One tick = ``field.step(ext=None, meditation=True)`` through the backend's
        ``idle_ticks``: the field's own fluctuations / meditation / OU noise advance.
        The call is *call-driven*: it executes ``n`` ticks immediately and never
        sleeps.  APP/root decides the cadence (fixed ``field.tick_seconds`` fallback,
        token/event buckets, or any adaptive interval) and may call
        ``autonomous_tick(1)`` or ``autonomous_tick(bucket)`` at arbitrary times;
        the session records ``autonomous_ticks``, ``last_autonomous_at`` and the
        observed elapsed seconds, so the schedule is not hardcoded here.
        It NEVER calls Qwen, NEVER writes a history turn and NEVER produces self-talk.
        Runs under the NoGradRuntime guard.

        Persistence: every ``field.autonomous_save_every_ticks`` cumulative ticks
        (default 5) the field state and session are atomically saved.  Chat turns,
        ``meditate`` and ``close()`` also flush pending autonomous ticks with their
        field-state save.

        When ``string_core.enabled`` is true this is deliberately a no-op for now
        (the string state has its own fast/slow update path; autonomous evolution of
        that state is TODO), so it never desynchronises the string state.
        """
        if self._closed:
            raise RuntimeError("engine is closed")
        if torch.is_grad_enabled():
            raise RuntimeError("autonomous_tick must run with grad disabled (NoGradRuntime guard)")
        ticks = int(n)
        if ticks < 1:
            raise ValueError("n must be >= 1")
        cfg = self.cfg
        fc = cfg["field"]
        now = now_iso()
        if getattr(self, "humanlike_engine", None) is not None:
            _hl = self.humanlike_engine
            if getattr(_hl, "realtime_enabled", False):
                # Realtime pure-string mode: autonomous_tick advances the persistent coupled
                # fast+slow strings (quiet/med). No Qwen, no history write, no self-talk.
                _t0 = time.perf_counter()
                _res = _hl.tick_idle(ticks, mode=mode)
                _el = time.perf_counter() - _t0
                _performed = bool(_res.get("performed"))
                _rt = _res.get("realtime") or {}
                _loop = _rt.get("loop") or {}
                _coupled = _rt.get("coupled") or {}
                _cur_ticks = int(self.session.get("autonomous_ticks", self._autonomous_saved_ticks) or 0)
                _total = int(_res.get("ticks_total", _res.get("n_ticks", _cur_ticks)) or 0)
                _new_total = max(_cur_ticks, _total)
                if _performed:
                    _st = _res.get("self_talk") or _rt.get("self_talk") or {}
                    self.session.update({
                        "updated_at": now,
                        "autonomous_ticks": _new_total,
                        "last_autonomous_at": now,
                        "last_idle_tick_at": now,
                        "autonomous_last_elapsed_s": round(_el, 5),
                        "realtime_ticks": _new_total,
                        "realtime_tick_count": int(self.session.get("realtime_tick_count", 0) or 0) + 1,
                        "realtime_last_tick": {
                            "ts": now, "n": int(_res.get("ticks", 0) or 0), "mode": _res.get("tick_mode"),
                            "ticks_total": _total, "elapsed_ms": _res.get("elapsed_ms"),
                            "coupled_state_saved": bool(_res.get("coupled_state_saved")),
                        },
                        "realtime_last": {
                            "ticks": _rt.get("ticks"), "loop": _loop, "slow_tone": _rt.get("slow_tone"),
                            "fast": _rt.get("fast"), "slow": _rt.get("slow"), "coupled": _coupled,
                        },
                        "realtime_loop_closed": bool(_loop.get("closed_loop")),
                        "realtime_loop": {
                            "user_msgs_fed": _loop.get("user_msgs_fed"),
                            "assistant_msgs_fed": _loop.get("assistant_msgs_fed"),
                            "feedback_events": _loop.get("feedback_events"),
                            "f2s_applied": _loop.get("f2s_applied"),
                            "fast_to_slow": _loop.get("fast_to_slow"),
                            "closed_loop": _loop.get("closed_loop"),
                            "ticks_since_last_msg": _loop.get("ticks_since_last_msg"),
                        },
                        "self_talk_last_tick": {
                            "ts": now, "candidate": bool(_st.get("candidate")), "due": bool(_st.get("due")),
                            "p_speak_raw": _st.get("p_speak_raw"), "p_speak_eff": _st.get("p_speak_eff"),
                            "last_event": _st.get("last_event"), "candidates_count": _st.get("candidates_count"),
                            "cooldown_remaining": _st.get("cooldown_remaining"),
                            "quota_remaining": _st.get("quota_remaining"),
                        },
                        "self_talk_due": bool(_st.get("due")),
                    })
                    self._autonomous_saved_ticks = _new_total
                    self.store.save_session(self.session)
                _base = {
                    "ts": now, "conversation_id": self.conv_id, "ticks": int(_res.get("ticks", 0) or 0),
                    "tick_mode": _res.get("tick_mode"), "ticks_total": _total,
                    "realtime_ticks": _total, "autonomous_ticks": _new_total,
                    "tick_interval_ms": int(cfg["humanlike"]["realtime"].get("tick_interval_ms", 500)),
                    "coupled_state_saved": bool(_res.get("coupled_state_saved")),
                    "state_path": _coupled.get("state_path"),
                    "elapsed_ms": round(_el * 1000.0, 2),
                    "qwen_called": False, "history_written": False, "self_talk": False,
                    "field_t": self._field_t(), "saved": bool(_res.get("coupled_state_saved")),
                    "guard": self.guard.summary(),
                    "fast": _res.get("fast") or _rt.get("fast"), "slow": _res.get("slow") or _rt.get("slow"),
                    "slow_tone": _rt.get("slow_tone"), "loop": _loop,
                    "feedback": _rt.get("feedback"), "coupled": _coupled,
                    "self_talk": _res.get("self_talk") or _rt.get("self_talk") or {},
                    "realtime": _rt,
                    "note": "realtime pure-string: tick_idle advanced persistent fast+slow strings (quiet/med); "
                            "NO Qwen, NO history write, NO self-talk; assistant/user messages were fed in chat_turn.",
                }
                if not _performed:
                    return {**_base, "performed": False, "skipped": True,
                            "skip_reason": _res.get("skip_reason", "realtime_fallback"),
                            "reason": _res.get("reason"),
                            "note": "realtime fallback active: coupled strings unavailable/degraded; idle tick is a no-op; closed loop NOT active."}
                return {**_base, "performed": True, "skipped": False}
            return {
                "ts": now, "conversation_id": self.conv_id, "performed": False, "skipped": True,
                "skip_reason": "humanlike_mode", "ticks": 0,
                "autonomous_ticks": int(self.session.get("autonomous_ticks", 0) or 0),
                "field_t": self._field_t(), "saved": False,
                "qwen_called": False, "history_written": False, "self_talk": False,
                "guard": self.guard.summary(),
                "note": "humanlike v2 (拟人弦 v2) is user-message driven only: legacy field / idle tick is NOT active "
                        "in this mode (fast recall reads persisted history; slow+FiLM runs per turn). autonomous_tick is a no-op.",
            }
        if getattr(self, "string_engine", None) is not None:
            return {
                "ts": now, "conversation_id": self.conv_id, "performed": False, "skipped": True,
                "skip_reason": "string_core_enabled", "ticks": 0,
                "autonomous_ticks": int(self.session.get("autonomous_ticks", 0) or 0),
                "field_t": self._field_t(), "saved": False,
                "qwen_called": False, "history_written": False, "self_talk": False,
                "guard": self.guard.summary(),
                "note": "TODO: string_core autonomous evolution is not wired yet; field autonomous tick is a "
                        "no-op while string_engine is active (avoids desynchronising the string state).",
            }
        if not bool(fc.get("autonomous_evolution", True)):
            return {
                "ts": now, "conversation_id": self.conv_id, "performed": False, "skipped": True,
                "skip_reason": "autonomous_evolution_disabled", "ticks": 0,
                "autonomous_ticks": int(self.session.get("autonomous_ticks", self._autonomous_saved_ticks) or 0),
                "field_t": self._field_t(), "saved": False,
                "qwen_called": False, "history_written": False, "self_talk": False,
                "guard": self.guard.summary(),
                "note": "field.autonomous_evolution=false (or --no-autonomous): no evolution performed.",
            }
        save_every = max(1, int(fc.get("autonomous_save_every_ticks", 5)))
        tick_seconds = float(fc.get("tick_seconds", 0.2))
        adaptive = bool(fc.get("autonomous_adaptive", True))
        min_tick_seconds = float(fc.get("autonomous_min_tick_seconds", 0.05))
        max_tick_seconds = float(fc.get("autonomous_max_tick_seconds", 1.0))
        if hasattr(self.field, "torch"):
            self.guard.require_no_grad("field.autonomous_tick")
        t0 = time.perf_counter()
        with torch.no_grad():
            # idle_ticks -> field.step(ext=None/zeros, meditation=True), no external drive.
            field_res = self.field.idle_ticks(ticks, top_k=self.readout.top_k, meditation=True)
        ms = (time.perf_counter() - t0) * 1000.0
        tend = self.tendency.read(field_res) if self.tendency.enabled else None
        arrays, meta = self.field.export_state()
        state_sha = meta["state_sha256"]
        t_after = int(meta["t"])
        prev_total = int(self.session.get("autonomous_ticks", self._autonomous_saved_ticks) or 0)
        total = prev_total + ticks
        pending = total - int(self._autonomous_saved_ticks)
        saved = pending >= save_every
        prev_last = self.session.get("last_autonomous_at") or self.session.get("last_idle_tick_at")
        elapsed_s = None
        if prev_last:
            try:
                elapsed_s = round(max(0.0, (datetime.fromisoformat(str(now)) - datetime.fromisoformat(str(prev_last))).total_seconds()), 3)
            except Exception:
                elapsed_s = None
        self.session.update({
            "autonomous_ticks": total,
            "autonomous_save_every_ticks": save_every,
            "tick_seconds": tick_seconds,
            "autonomous_adaptive": adaptive,
            "autonomous_min_tick_seconds": min_tick_seconds,
            "autonomous_max_tick_seconds": max_tick_seconds,
            "tick_seconds_note": "baseline/fallback only; APP schedules adaptively by default (autonomous_adaptive); "
                                 "engine.autonomous_tick is call-driven and accepts any cadence/event bucket",
            "autonomous_interval_mode": "call_driven",
            "autonomous_evolution": True,
            "last_idle_tick_at": now,
            "last_autonomous_at": now,
            "last_idle_tick_field_t": t_after,
            "autonomous_last_elapsed_s": elapsed_s,
        })
        if saved:
            self.store.save_field_state(self.field.name, arrays, meta)
            self.session.update({
                "updated_at": now,
                "field_t": t_after,
                "field_state_sha256": state_sha,
                "autonomous_ticks_last_saved": total,
                "autonomous_ticks_pending": 0,
            })
            self.store.save_session(self.session)
            self._autonomous_saved_ticks = total
            if self.logger is not None:
                self.logger.event(
                    "autonomous_save", ticks=ticks, autonomous_ticks=total, field_t=t_after,
                    state_sha256=state_sha, tick_seconds=tick_seconds, qwen_called=False)
        else:
            self.session["autonomous_ticks_pending"] = pending
        return {
            "ts": now,
            "conversation_id": self.conv_id,
            "performed": True,
            "skipped": False,
            "ticks": ticks,
            "autonomous_ticks": total,
            "autonomous_ticks_pending": 0 if saved else pending,
            "autonomous_save_every_ticks": save_every,
            "saved": bool(saved),
            "tick_seconds": tick_seconds,
            "adaptive": adaptive,
            "tick_seconds_bounds": [min_tick_seconds, max_tick_seconds],
            "interval_mode": "call_driven",
            "last_autonomous_at": now,
            "elapsed_s_since_last_call": elapsed_s,
            "field": {**field_res.as_dict(), "state_sha256": state_sha},
            "tendencies": tend.as_dict() if tend is not None else {},
            "timing_ms": round(ms, 2),
            "qwen_called": False,
            "history_written": False,
            "self_talk": False,
            "guard": self.guard.summary(),
            "note": "autonomous field evolution: step(ext=None, meditation=True); no Qwen, no history turn, no self-talk",
        }

    # ------------------------------------------------------------------ state / helpers
    def state(self) -> dict:
        last = self.history[-1] if self.history else None
        result = {
            "product": self.cfg.get("product"),
            "version": __version__,
            "conversation_id": self.conv_id,
            "mock": self.mock,
            "turn_count": len(self.history),
            "resumed_turns_at_start": self.startup_info["resumed_turns"],
            "field": {
                "backend": self.field.name,
                "kind": self.startup_info.get("backend_kind"),
                "n_tokens": self.field.n,
                "param_count": int(self.field.param_count),
                "t": self._field_t(),
                "restored_at_start": self.field_restored,
                "state_sha256": (last or {}).get("field", {}).get("state_sha256") if last else self.field_state_sha256,
                "last_top": [t["token"] for t in (last or {}).get("field", {}).get("top", [])],
                "last_speech_p_info": (last or {}).get("field", {}).get("speech_p"),
            },
            "readout": self.readout.info(),
            "tendencies_last": (last or {}).get("tendencies", {}),
            "budget": self.budget,
            "guard": self.guard.summary(),
            "param_hash_before": self.hash_before,
            "param_hash_verification": "checked at close()" if self.cfg["runtime"].get("verify_param_hash", True) else "skipped by config",
            "vram": self.runtime.vram_stats(),
            "state_dir": str(self.store.dir),
            "log_path": getattr(self.logger, "log_path", None),
            "log_jsonl": getattr(self.logger, "jsonl_path", None),
            "backends_available": describe_backends(self.cfg),
            "idle_self_talk": False,
            "reply_gate": "none: every user message is answered directly; p_speak never gates replies",
        }
        if getattr(self, "string_engine", None) is not None:
            st = self.string_engine.state()
            result["string_core"] = app_status(st)
            result["string_core_full"] = {
                "mode": self.string_mode,
                "fast": st["fast"], "slow": st["slow"], "behavior": st["behavior"],
                "readout": st["readout"], "state": st["state"],
                "state_sha256": st["state_sha256"], "state_dir": st["state_dir"],
                "budget": st["budget"], "param_hash_before": st["param_hash_before"],
                "paths": st["paths"], "safety": st["safety"],
                "guard": st["guard"],
                "fingerprints": st.get("fingerprints"),
                "close_report": st.get("close_report"),
            }
        if getattr(self, "humanlike_engine", None) is not None:
            hst = self.humanlike_engine.state_summary()
            result["humanlike"] = hst
            result["humanlike_full"] = self.humanlike_engine.full_state()
            # top-level convenience labels for APP/CLI (old keys stay untouched for compatibility)
            result["backend"] = "humanlike"
            result["mode"] = "humanlike"
            result["mode_label"] = "拟人弦 v2"
            result["active_mode"] = "humanlike"
            result["variant"] = hst.get("variant")
            result["context_mode"] = hst.get("context_mode")
            result["raw_history_in_prompt"] = hst.get("raw_history_in_prompt")
            result["self_talk"] = hst.get("self_talk")
            result["display_mode"] = ("拟人弦 v2 · 实时纯弦" if hst.get("variant") == "realtime_pure_string" else "拟人弦 v2（hybrid）")
        elif getattr(self, "string_engine", None) is not None:
            result["active_mode"] = "string_core"
        _hl_eng = getattr(self, "humanlike_engine", None)
        _hl_rt = bool(_hl_eng is not None and getattr(_hl_eng, "realtime_enabled", False))
        _rt_snap = (_hl_eng.realtime.state_snapshot() if (_hl_rt and _hl_eng.realtime is not None) else {})
        _rt_active = bool(_rt_snap.get("active"))
        if _hl_rt or "autonomous_ticks" in self.session or bool(self.cfg["field"].get("autonomous_evolution", False)):
            _rt_cfg = self.cfg["humanlike"]["realtime"]
            result["autonomous"] = {
                "enabled": (bool(_hl_rt and _rt_active) if _hl_rt else
                            (bool(self.cfg["field"].get("autonomous_evolution", False)) and getattr(self, "string_engine", None) is None and _hl_eng is None)),
                "tick_seconds": (float(_rt_cfg.get("tick_interval_ms", 500)) / 1000.0 if _hl_rt else float(self.cfg["field"].get("tick_seconds", 0.2))),
                "adaptive": bool(self.cfg["field"].get("autonomous_adaptive", True)),
                "min_tick_seconds": float(self.cfg["field"].get("autonomous_min_tick_seconds", 0.05)),
                "max_tick_seconds": float(self.cfg["field"].get("autonomous_max_tick_seconds", 1.0)),
                "save_every_ticks": (max(1, int(_rt_cfg.get("persist_every_ticks", 5))) if _hl_rt else max(1, int(self.cfg["field"].get("autonomous_save_every_ticks", 5)))),
                "autonomous_ticks": int(self.session.get("autonomous_ticks", self._autonomous_saved_ticks) or 0),
                "autonomous_ticks_last_saved": int(self._autonomous_saved_ticks),
                "autonomous_ticks_pending": int(self.session.get("autonomous_ticks_pending", 0) or 0),
                "last_idle_tick_at": self.session.get("last_idle_tick_at"),
                "last_autonomous_at": self.session.get("last_autonomous_at", self.session.get("last_idle_tick_at")),
                "autonomous_last_elapsed_s": self.session.get("autonomous_last_elapsed_s"),
                "last_idle_tick_field_t": self.session.get("last_idle_tick_field_t"),
                "interval_mode": ("call_driven (APP worker; call autonomous_tick(1) every tick_seconds; pause during chat)" if _hl_rt else "call_driven"),
                "mode": ("realtime_tick_idle" if _hl_rt else
                         ("humanlike_noop" if _hl_eng is not None else
                         ("string_core_noop" if getattr(self, "string_engine", None) is not None else "field_autonomous"))),
                "realtime": ({
                    "enabled": True, "active": _rt_active, "fallback": bool(_rt_snap.get("fallback")),
                    "fallback_reason": _rt_snap.get("fallback_reason"),
                    "background_tick": bool(_rt_cfg.get("background_tick", True)),
                    "ticks": _rt_snap.get("ticks"), "loop": _rt_snap.get("loop"),
                    "note": "call engine.autonomous_tick(1) every tick_seconds from APP worker; tick_idle advances coupled strings only; "
                            "no Qwen/history/self-talk; paused during chat; on fallback autonomous_tick returns performed=false skipped=true.",
                } if _hl_rt else None),
                "note": ("realtime pure-string: APP background worker calls autonomous_tick(n) -> CoupledStringRuntime.tick_idle(n) (quiet/med); "
                         "no Qwen/history/self-talk; persists every persist_every_ticks; closed loop state in humanlike.realtime.loop"
                         if _hl_rt else
                         "APP schedules autonomously (adaptive by default within [min,max]; fixed tick_seconds if adaptive=false) and calls engine.autonomous_tick(n) at any cadence/event bucket (call-driven, no sleep); no Qwen/history/self-talk"),
            }
        return result

    # ------------------------------------------------------------------ close
    def close(self) -> dict:
        if self._closed:
            return self._close_report
        cfg = self.cfg
        verify = bool(cfg["runtime"].get("verify_param_hash", True))
        hash_after = None
        hash_match = None
        if verify:
            self.progress("计算 Qwen 参数哈希（后）…")
            try:
                hash_after = self.runtime.hash_params(progress=self.progress)
            except Exception as exc:  # pragma: no cover
                hash_after = None
                self.progress(f"参数哈希(后) 失败：{exc}")
            hash_match = (hash_after is not None and self.hash_before is not None and hash_after == self.hash_before)
            self.progress(f"参数哈希(后) {(hash_after or 'ERROR')[:16]}… → {'一致 ✓' if hash_match else '不一致 ✗'}")

        guard_summary = self.guard.summary()
        # 拟人弦 v2 close: asset before/after integrity + final summary (no separate state file;
        # history/session are the persisted state).  Does not close the shared Qwen runtime.
        humanlike_close = None
        humanlike_close_error = None
        if getattr(self, "humanlike_engine", None) is not None:
            self.progress("收尾拟人弦 v2：外部资产哈希校验 + 汇总…")
            try:
                humanlike_close = self.humanlike_engine.close()
            except Exception as exc:
                humanlike_close_error = f"{type(exc).__name__}: {exc}"
                humanlike_close = getattr(self.humanlike_engine, "_close_report", None)
                self.progress(f"拟人弦 v2 关闭校验失败：{exc}")
        # StringEngine.close(): external-module before/after hash check + final string
        # state/session save; it does NOT close the shared product runtime.
        string_close = None
        string_close_error = None
        if getattr(self, "string_engine", None) is not None:
            self.progress("收尾弦核心：外挂模块哈希校验 + 保存弦状态…")
            try:
                string_close = self.string_engine.close()
            except Exception as exc:
                string_close_error = f"{type(exc).__name__}: {exc}"
                string_close = getattr(self.string_engine, "_close_report", None)
                self.progress(f"弦核心关闭校验失败：{exc}")
        try:
            arrays, meta = self.field.export_state()
            self.store.save_field_state(self.field.name, arrays, meta)
            final_field_t = int(meta["t"])
            final_state_sha = meta["state_sha256"]
            self._mark_autonomous_persisted()
        except Exception as exc:  # pragma: no cover
            final_field_t = self._field_t()
            final_state_sha = self.session.get("field_state_sha256")
            self.progress(f"关闭时保存场状态失败：{exc}")
        vram_after = self.runtime.vram_stats()
        budget = self._budget()
        self.budget = budget
        self.session.update({
            "updated_at": now_iso(),
            "last_closed_at": now_iso(),
            "turn_count": len(self.history),
            "field_t": final_field_t,
            "field_state_sha256": final_state_sha,
            "param_hash_before": self.hash_before,
            "param_hash_after": hash_after,
            "param_hash_match": hash_match,
            "param_hash_verified": verify,
            "guard": guard_summary,
            "param_budget": _compact_budget(budget),
            "vram_after_close": vram_after,
        })
        if self.string_engine is not None:
            self.session.update({
                "string_mode": self.string_mode,
                "string_core_state_sha256": self.string_engine.state_sha,
                "string_core_turns_completed": int(self.string_engine.turns_completed),
                "string_core_close": _compact_string_close(string_close, string_close_error),
            })
        if self.humanlike_engine is not None:
            self.session.update({
                "humanlike_mode": "humanlike",
                "humanlike_profile": self.humanlike_engine.cfg.profile,
                "humanlike_turns_completed": len(self.history),
                "humanlike_close": {
                    "asset_hash_match": (humanlike_close or {}).get("asset_hash_check", {}).get("match"),
                    "asset_hashes": (humanlike_close or {}).get("asset_hash_check", {}),
                    "fallback_turns": (humanlike_close or {}).get("fallback_turns"),
                    "last_fallback_reason": (humanlike_close or {}).get("last_fallback_reason"),
                    "guard": (humanlike_close or {}).get("guard"),
                    "budget": (humanlike_close or {}).get("budget"),
                    "variant": (humanlike_close or {}).get("variant"),
                    "realtime_close": (humanlike_close or {}).get("realtime_close"),
                    "loop": (humanlike_close or {}).get("loop"),
                    "realtime": (humanlike_close or {}).get("realtime"),
                    "self_talk": (humanlike_close or {}).get("self_talk"),
                },
            })
        self.store.save_session(self.session)
        report = {
            "closed_at": now_iso(),
            "conversation_id": self.conv_id,
            "turn_count": len(self.history),
            "mock": self.mock,
            "backend": ("humanlike" if self.humanlike_engine is not None else
                        ("string_core" if self.string_engine is not None else self.field.name)),
            "final_field_t": final_field_t,
            "final_field_state_sha256": final_state_sha,
            "param_hash_verified": verify,
            "param_hash_before": self.hash_before,
            "param_hash_after": hash_after,
            "param_hash_match": hash_match,
            "guard": guard_summary,
            "param_budget": budget,
            "vram_after": vram_after,
            "state_dir": str(self.store.dir),
            "log_path": getattr(self.logger, "log_path", None),
            "log_jsonl": getattr(self.logger, "jsonl_path", None),
        }
        if self.string_engine is not None:
            report.update({
                "field_backend": self.field.name,
                "string_mode": self.string_mode,
                "string_core_state_sha256": self.string_engine.state_sha,
                "string_core_turns_completed": int(self.string_engine.turns_completed),
                "string_core_close": string_close,
                "string_core_close_error": string_close_error,
            })
        if self.humanlike_engine is not None:
            report.update({
                "field_backend": self.field.name,
                "humanlike_mode": "humanlike",
                "humanlike_profile": self.humanlike_engine.cfg.profile,
                "humanlike_turns_completed": len(self.history),
                "humanlike_close": humanlike_close,
                "humanlike_close_error": humanlike_close_error,
                "variant": (humanlike_close or {}).get("variant"),
                "context_mode": ("pure_string" if (humanlike_close or {}).get("variant") == "realtime_pure_string" else "raw_recent_turns"),
                "raw_history_in_prompt": (False if (humanlike_close or {}).get("variant") == "realtime_pure_string" else True),
                "realtime_close": (humanlike_close or {}).get("realtime_close"),
                "realtime": (humanlike_close or {}).get("realtime"),
                "loop": (humanlike_close or {}).get("loop"),
                "self_talk": (humanlike_close or {}).get("self_talk"),
            })
        if "autonomous_ticks" in self.session:
            report["autonomous_ticks"] = int(self.session.get("autonomous_ticks", 0) or 0)
            report["last_idle_tick_at"] = self.session.get("last_idle_tick_at")
        if self.logger is not None:
            self.logger.event("close", **{k: v for k, v in report.items() if k not in ("param_budget", "guard")})
            _close_fields = {"hash_match": hash_match, "turns": len(self.history), "final_t": final_field_t}
            if self.string_engine is not None:
                _sc_hc = (string_close or {}).get("param_hash_check") or {}
                _close_fields.update({
                    "string_core_hash_match": _sc_hc.get("match"),
                    "string_core_state_sha256": self.string_engine.state_sha,
                    "string_core_close_error": string_close_error,
                })
            if self.humanlike_engine is not None:
                _hl_hc = (humanlike_close or {}).get("asset_hash_check") or {}
                _close_fields.update({
                    "humanlike_asset_hash_match": _hl_hc.get("match"),
                    "humanlike_close_error": humanlike_close_error,
                })
            self.logger.close(**_close_fields)
        self.runtime.close()
        try:
            self.guard.__exit__(None, None, None)
        finally:
            self._closed = True
            self._close_report = report
        if verify and hash_match is not True:
            raise RuntimeError(
                f"parameter hash verification FAILED (before={self.hash_before}, after={hash_after}); "
                "frozen Qwen weights must not change at runtime"
            )
        if string_close_error is not None:
            raise RuntimeError(f"string_core close verification FAILED: {string_close_error}")
        if string_close is not None:
            _sc_hc = string_close.get("param_hash_check") or {}
            if string_close.get("param_hash_verified") and _sc_hc.get("match") is not True:
                raise RuntimeError(
                    "string_core external-module hash verification FAILED: "
                    f"{str(_sc_hc)[:600]}"
                )
        if humanlike_close_error is not None:
            raise RuntimeError(f"humanlike close verification FAILED: {humanlike_close_error}")
        if humanlike_close is not None:
            _hl_hc = humanlike_close.get("asset_hash_check") or {}
            if _hl_hc.get("checked") and _hl_hc.get("match") is not True:
                raise RuntimeError(
                    "humanlike external-asset hash verification FAILED: "
                    f"{str(_hl_hc)[:600]}"
                )
        return report

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
