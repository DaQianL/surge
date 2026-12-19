"""Product adapter for 拟人弦 v2 · 实时纯弦模式 (realtime pure-string).

Wraps fast-scale-v2's ``CoupledStringRuntime`` (persistent P1 fast field + P1 SlowBlackbox +
slow_mod->fast 6 scalars + field-gated F1d fast recall) and owns:

  * per-conversation persistence: pickled ``state_dict`` at
    ``<state_dir>/coupled_state.pkl`` + small ``coupled_state.meta.json`` (ticks, timestamps);
  * message-driven cue tick(s) + explicit quiet/meditation ticks (``tick_idle``);
  * live snapshots for ``state()["humanlike"]["realtime"]`` (cheap; no model/tick inside);
  * honest fallback: if the module/assets fail, the engine uses static FastRecall and marks
    ``realtime.fallback=true`` / ``fallback_reason`` — never pretends to be realtime.

slow readouts (do NOT conflate):
  * ``realtime.slow`` = P1 SlowBlackbox state_norm/energy/change/p_med + slow_mod[6] that
    modulates the fast field (P1 coupled slow, fixed/lightly configurable).
  * ``humanlike.slow_film`` = run6 slow c -> FiLM v3a L12+L16 (tone); prepared from full
    dialogue history; independent readout of the same dialogue, not the same c.
"""
from __future__ import annotations

import base64
import json
import os
import pickle
import threading
import time
from pathlib import Path
from typing import Any

from .config import DEFAULT_REALTIME_FAST_P1, HumanlikeConfig
from .product_adapter import resolve_path

SLOW_MOD_KEYS = ("gain_a", "noise_amp", "med_I", "attention_temp", "swap_rate", "trigger_bias")
_P1_META_KEYS = {"source", "live_tunable", "note"}
DECLARED_COUPLED_SLOW_PARAMS = 1868440  # fast final: SlowBlackbox slow_total (trainable 12 + fixed buffers 1,868,428); conservative budget count


def _r(x, nd=5):
    try:
        return round(float(x), nd)
    except Exception:
        return None


class RealtimeStringAdapter:
    def __init__(self, cfg: HumanlikeConfig, root: str | Path, state_dir: str | Path | None,
                 *, mock: bool = False, progress=None, fast_obj=None):
        self.cfg = cfg
        self.rt = cfg.realtime
        self.root = Path(root)
        self.state_dir = Path(state_dir) if state_dir else None
        self.mock = bool(mock)
        self.progress = progress or (lambda msg: None)
        self.fast_obj = fast_obj
        self.enabled = bool(self.rt.enabled)
        self._lock = threading.RLock()
        self.runtime = None
        self.load_error: str | None = None
        self.fallback_reason: str | None = None
        self.loaded = False
        self.loaded_from_disk = False
        self.restore_error: str | None = None
        self.persist_error: str | None = None
        self.persisted = False
        self.last_save_at: str | None = None
        self.last_load_at: str | None = None
        self.last_recall_at: str | None = None
        self.last_tick_at: str | None = None
        self.last_writeback_at: str | None = None
        self.last_msg_at: str | None = None
        self._user_msgs_fed: int = 0
        self._assistant_msgs_fed: int = 0
        self._user_msg_ticks: int = 0
        self._assistant_msg_ticks: int = 0
        self._feedback_events: int = 0
        self._f2s_active: bool = False
        self._f2s_status: str | None = None
        self._f2s_supported: bool = False
        self._last_feedback: dict = {}
        self._last_fast_to_slow: dict = {}
        self._last_slow_to_fast: dict = {}
        self._s2f_applied: int = 0
        self._last_trigger: float | None = None
        self._last_trigger_eff: float | None = None
        self._last_swaps: int | None = None
        self._last_mod: dict = {}
        self._ticks_at_last_msg: int = 0
        self._loop_info_src: str | None = None
        self._ticks_restored: int = 0
        self._self_msgs_fed: int = 0
        self._self_msg_ticks: int = 0
        self._self_talk_last_event: dict = {}
        self._self_talk_last_candidates: list = []
        self._self_talk_events_recent: list = []
        self._self_talk_fast: dict = {}
        self._align_note: str | None = None
        self._info: dict = {}
        self._last_recall: dict | None = None
        self._last_field: dict = {}
        self._last_slow: dict = {}
        self._last_gate: dict = {}
        self._last_facts: list = []
        self._last_block: str = ""
        self._last_used: bool = False
        self._last_backend: str = ""
        self._degraded: bool = False
        self._degraded_reason: str | None = None
        self._total_ticks: int = 0
        self._idle_quiet: int = 0
        self._idle_med: int = 0
        self._pending_persist: int = 0
        self._last_tick_mode: str | None = None
        self._last_tick_n: int = 0
        self._assets_dir = resolve_path(self.root, self.rt.assets_dir)
        self._fast_assets_dir = resolve_path(self.root, self.cfg.fast_assets_dir)
        self._tokenizer_path = resolve_path(self.root, self.cfg.fast_tokenizer_path) if self.cfg.fast_tokenizer_path else None
        if self.state_dir is not None:
            self.state_path: Path = self.state_dir / (self.rt.state_file or "coupled_state.json")
            self.meta_path: Path = self.state_path.with_suffix(".meta.json")
        else:
            self.state_path = None
            self.meta_path = None
        if self.enabled:
            self._load()

    # ------------------------------------------------------------------ load / persist
    def _coupled_config(self) -> dict:
        """Build CoupledStringRuntime config override: P1 fast params + gate + slow_mod_scale."""
        p1 = {k: v for k, v in (self.rt.fast_p1 or {}).items() if k not in _P1_META_KEYS}
        conf: dict = {
            "p1": p1,
            "slow_mod_scale": float(self.rt.slow_mod_scale),
            "gate": {
                "enabled": bool(self.rt.use_field_gate),
                "adaptive_topk": bool(self.rt.adaptive_topk),
                "field_weight": float(self.rt.field_weight),
                "top_k": int(self.rt.top_k),
                "gate_center": float(self.rt.gate_center),
                "gate_temp": float(self.rt.gate_temp),
                "fact_threshold": float(self.rt.fact_threshold),
                "f1d_weight": float(self.rt.f1d_weight),
                "field_rel_weight": float(self.rt.field_rel_weight),
                "field_bonus": float(self.rt.field_bonus),
                "slow_mod_gain_w": float(self.rt.slow_mod_gain_w),
                "slow_mod_attn_w": float(self.rt.slow_mod_attn_w),
                "slow_mod_trig_w": float(self.rt.slow_mod_trig_w),
                "a_ref": float(self.rt.a_ref),
                "energy_ref": float(self.rt.energy_ref),
                "min_gate": float(self.rt.gate_threshold),
            },
            "tick": {"message_ticks": int(self.rt.cue_ticks), "post_message_quiet": 0},
            "recall": {"enabled": True, "recent_turns": int(self.rt.recall_recent_turns)},
            "self_talk": {"boost": float(self.rt.self_talk.trigger_boost)},
        }
        # explicit pass-through overrides (deep merge, user wins)
        for src in (self.rt.runtime_params or {}, self.rt.extra or {}):
            for k, v in src.items():
                if isinstance(v, dict) and isinstance(conf.get(k), dict):
                    conf[k] = {**conf[k], **v}
                else:
                    conf[k] = v
        return conf

    def _load(self) -> None:
        t0 = time.perf_counter()
        try:
            from .coupled_string import CoupledStringRuntime  # type: ignore
        except Exception as exc:
            self.load_error = f"import_error: {type(exc).__name__}: {exc}"
            self.fallback_reason = f"realtime_fallback: coupled_import_error ({self.load_error})"
            self.progress(f"实时纯弦：coupled_string 不可用（{self.load_error}），将回退静态 FastRecall（明示 realtime_fallback）")
            return
        try:
            kwargs = dict(assets_dir=self._assets_dir, fast_assets_dir=self._fast_assets_dir,
                          enabled=True, config=self._coupled_config(), seed=int(self.cfg.seed))
            if self._tokenizer_path:
                kwargs["tokenizer_path"] = self._tokenizer_path
            try:
                obj = CoupledStringRuntime(**kwargs)
            except TypeError:
                kwargs.pop("tokenizer_path", None)
                obj = CoupledStringRuntime(**kwargs)
            self.runtime = obj
            self.loaded = True
            self._refresh_info()
            self._degraded = self._detect_degraded()
            if self._degraded:
                self._degraded_reason = f"coupled_backend={self._last_backend or self._info.get('backend')}"
                self.fallback_reason = f"realtime_fallback: {self._degraded_reason}"
            # restore persisted state
            if self.rt.restore_state and self.state_path is not None and self.state_path.is_file():
                try:
                    st, meta = self._read_state_file()
                    self.runtime.load_state_dict(st)
                    self.loaded_from_disk = True
                    self.last_load_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                    self._restore_meta(meta)
                    self._refresh_info()
                    self._refresh_metrics_after_restore()
                    self._ingest_loop_info(self._info)
                    self._ticks_restored = int(self.total_ticks)
                    self._degraded = self._detect_degraded()
                    if self._degraded:
                        self._degraded_reason = f"coupled_backend={self._last_backend or self._info.get('backend')}"
                        self.fallback_reason = f"realtime_fallback: {self._degraded_reason}"
                    self.progress(f"实时纯弦：已从 {self.state_path.name} 恢复状态（n_ticks={self.total_ticks}）")
                except Exception as exc:
                    self.restore_error = f"{type(exc).__name__}: {exc}"
                    self.progress(f"实时纯弦：状态恢复失败（{self.restore_error}），从新状态开始")
                    try:
                        self.runtime.reset()
                    except Exception:
                        pass
                    self._refresh_info()
            self.last_load_at = self.last_load_at or time.strftime("%Y-%m-%dT%H:%M:%S%z")
            self.progress(
                f"实时纯弦：CoupledStringRuntime 已加载（backend={self._last_backend or self._info.get('backend')}；"
                f"n_ticks={self.total_ticks}；持久化={self.state_path}；mock={self.mock}）"
            )
        except Exception as exc:
            self.runtime = None
            self.loaded = False
            self.load_error = f"init_error: {type(exc).__name__}: {exc}"
            self.fallback_reason = f"realtime_fallback: coupled_init_error ({self.load_error})"
            self.progress(f"实时纯弦：初始化失败（{self.load_error}），将回退静态 FastRecall（明示 realtime_fallback）")
        self._load_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    def _read_state_file(self) -> tuple[dict, dict]:
        """Read coupled_state.json (JSON container + base64 pickle state_dict) or raw pickle fallback."""
        raw = self.state_path.read_bytes()
        meta: dict = {}
        if raw.lstrip()[:1] == b"{":
            payload = json.loads(raw.decode("utf-8"))
            b64 = payload.get("state_dict_b64")
            if not b64:
                raise ValueError("coupled_state.json missing state_dict_b64")
            st = pickle.loads(base64.b64decode(b64.encode("ascii")))
            meta = {k: v for k, v in payload.items() if k != "state_dict_b64"}
        else:
            st = pickle.loads(raw)
            if self.meta_path is not None and self.meta_path.is_file():
                try:
                    meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
        if not isinstance(st, dict):
            raise TypeError("coupled state payload is not a dict")
        return st, meta

    def _restore_meta(self, meta: dict) -> None:
        def _i(k, dv=0):
            try:
                return int(meta.get(k, dv) or 0)
            except Exception:
                return dv
        self._idle_quiet = _i("idle_quiet")
        self._idle_med = _i("idle_med")
        self._pending_persist = _i("pending_persist")
        self._user_msgs_fed = _i("user_msgs_fed")
        self._assistant_msgs_fed = _i("assistant_msgs_fed")
        self._self_msgs_fed = max(_i("self_msgs_fed"), self._self_msgs_fed)
        self._self_msg_ticks = max(_i("self_msg_ticks"), self._self_msg_ticks)
        self._user_msg_ticks = _i("user_msg_ticks")
        self._assistant_msg_ticks = _i("assistant_msg_ticks")
        self._feedback_events = _i("feedback_events")
        self._ticks_at_last_msg = _i("ticks_at_last_msg")
        self._f2s_active = bool(meta.get("f2s_active", False))
        self._f2s_status = meta.get("f2s_status")
        self._last_feedback = dict(meta.get("last_feedback") or {})
        self._last_mod = dict(meta.get("last_mod") or {})
        self.last_save_at = meta.get("saved_at") or self.last_save_at
        self.last_writeback_at = meta.get("last_writeback_at")
        self.last_msg_at = meta.get("last_msg_at")
        self.last_recall_at = meta.get("last_recall_at")
        self.last_tick_at = meta.get("last_tick_at")
        self._last_tick_mode = meta.get("last_tick_mode")
        self._last_tick_n = _i("last_tick_n")
        self._last_trigger = meta.get("last_trigger")
        self._last_trigger_eff = meta.get("last_trigger_eff")
        self._last_swaps = meta.get("last_swaps")
        self.persisted = bool(meta.get("saved_at"))

    def _refresh_metrics_after_restore(self) -> None:
        """Populate live field/slow snapshot after loading state without advancing ticks (tick_idle(n=0))."""
        if self.runtime is None:
            return
        try:
            fn = getattr(self.runtime, "tick_idle", None)
            if callable(fn):
                res = fn(n=0, mode="quiet_idle")
                if isinstance(res, dict) and res.get("ok") is not False:
                    if isinstance(res.get("field"), dict) and res["field"]:
                        self._last_field = dict(res["field"])
                    if isinstance(res.get("slow"), dict) and res["slow"]:
                        self._last_slow = dict(res["slow"])
                    self._ingest_loop_info({"loop": res.get("loop"), "feedback": res.get("feedback"),
                                            "fast_feedback": res.get("fast_feedback"), "slow": res.get("slow")})
                    self._update_loop_from_metrics()
        except Exception:
            pass

    # ------------------------------------------------------------------ loop / feedback bookkeeping
    def _update_loop_from_metrics(self) -> None:
        f = self._last_field or {}
        s = self._last_slow or {}
        if f:
            if f.get("trigger_eff") is not None:
                self._last_trigger_eff = _r(f.get("trigger_eff"))
            if f.get("trigger_raw") is not None:
                self._last_trigger = _r(f.get("trigger_raw"))
            if f.get("swaps") is not None:
                self._last_swaps = int(f.get("swaps", 0) or 0)
        mod = (s.get("mod") if isinstance(s, dict) else None) or {}
        if mod:
            self._last_mod = {k: _r(v) for k, v in mod.items() if k in SLOW_MOD_KEYS}

    def _ingest_loop_info(self, data: dict | None, *, src: str = "result") -> None:
        """Adopt fast runtime-provided fast->slow feedback/loop fields when present (never fabricate)."""
        if not isinstance(data, dict):
            return
        cand = data
        loop = cand.get("loop") if isinstance(cand.get("loop"), dict) else None
        fb = cand.get("feedback") if isinstance(cand.get("feedback"), dict) else None
        ff = cand.get("fast_feedback") if isinstance(cand.get("fast_feedback"), dict) else None
        f2s = cand.get("fast_to_slow") if isinstance(cand.get("fast_to_slow"), dict) else None
        s2f = None
        if fb:
            self._loop_info_src = src
            if isinstance(fb.get("fast_to_slow"), dict):
                f2s = fb["fast_to_slow"]
            if isinstance(fb.get("slow_to_fast"), dict):
                s2f = fb["slow_to_fast"]
                self._last_slow_to_fast = dict(s2f)
            if isinstance(fb.get("loop"), dict) and not loop:
                loop = fb["loop"]
            self._last_feedback = {**self._last_feedback, **{k: v for k, v in fb.items()
                                                             if k in ("fast_to_slow", "slow_to_fast", "enabled", "method")}}
        slow = cand.get("slow") if isinstance(cand.get("slow"), dict) else None
        if loop:
            self._loop_info_src = src
            lf2s = loop.get("fast_to_slow")
            if isinstance(lf2s, dict):
                f2s = lf2s
            elif isinstance(lf2s, str):
                self._f2s_status = lf2s
                if lf2s == "active":
                    self._f2s_active = True
            if isinstance(loop.get("last_feedback"), dict):
                self._last_feedback = {**self._last_feedback, **loop["last_feedback"]}
            # counts reported by fast runtime
            for lk, attr in (("user_msgs_fed", "_user_msgs_fed"), ("assistant_msgs_fed", "_assistant_msgs_fed"),
                             ("user_msgs", "_user_msgs_fed"), ("assistant_msgs", "_assistant_msgs_fed"),
                             ("self_msgs_fed", "_self_msgs_fed"), ("self_msgs", "_self_msgs_fed")):
                try:
                    v = loop.get(lk)
                    if v is not None and int(v) > getattr(self, attr):
                        setattr(self, attr, int(v))
                except Exception:
                    pass
            try:
                ev = loop.get("feedback_events")
                if ev is not None:
                    self._feedback_events = max(self._feedback_events, int(ev or 0))
            except Exception:
                pass
            try:
                f2sa = loop.get("f2s_applied")
                if f2sa is not None and int(f2sa or 0) > 0:
                    self._f2s_active = True
                    self._f2s_status = "active"
                s2fa = loop.get("s2f_applied")
                if s2fa is not None and int(s2fa or 0) > 0:
                    self._s2f_applied = int(s2fa or 0)
            except Exception:
                pass
            for k, attr in (("last_trigger", "_last_trigger"), ("last_trigger_eff", "_last_trigger_eff"),
                            ("last_swaps", "_last_swaps"), ("last_mod", "_last_mod")):
                if loop.get(k) is not None:
                    if k == "last_mod" and isinstance(loop[k], dict):
                        self._last_mod = {kk: _r(v) for kk, v in loop[k].items() if kk in SLOW_MOD_KEYS}
                    elif k == "last_swaps":
                        self._last_swaps = int(loop[k] or 0)
                    else:
                        setattr(self, attr, loop[k])
        if ff:
            self._last_feedback = {**self._last_feedback, **ff}
            if ff.get("applied") or ff.get("applied_count") or ff.get("events") or ff.get("applied_events"):
                try:
                    self._feedback_events = max(self._feedback_events,
                                                int(ff.get("applied_count", ff.get("events", ff.get("applied_events", 0))) or 0))
                except Exception:
                    pass
                self._f2s_active = True
                self._f2s_status = "active"
        if f2s:
            self._last_fast_to_slow = dict(f2s)
            st = str(f2s.get("status") or "").lower()
            if st in ("active", "applied", "ok", "on", "enabled") or f2s.get("enabled") is True:
                self._f2s_active = True
                self._f2s_status = "active"
            elif st:
                self._f2s_status = st
            for k in ("events", "feedback_events", "applied_count", "applied", "f2s_applied"):
                try:
                    if f2s.get(k) is not None:
                        self._feedback_events = max(self._feedback_events, int(f2s.get(k) or 0))
                except Exception:
                    pass
            if f2s.get("enabled") is True or f2s.get("applied_count") is not None or f2s.get("slow_delta") is not None:
                self._f2s_active = True
                self._f2s_status = "active"
            if f2s.get("last") is not None and not self._last_feedback:
                self._last_feedback = dict(f2s["last"]) if isinstance(f2s["last"], dict) else {"last": f2s["last"]}
            self._last_feedback = {**self._last_feedback, **{k: v for k, v in f2s.items() if k in (
                "enabled", "trigger", "trigger_eff", "salience", "swaps", "swaps_delta", "event", "applied_count",
                "last_applied_at", "slow_delta", "last_role", "method")}}
            self._loop_info_src = src
        if slow:
            sf = slow.get("fast_feedback") or slow.get("feedback") or slow.get("fast_to_slow")
            if isinstance(sf, dict):
                self._last_feedback = {**self._last_feedback, **sf}
                self._loop_info_src = src
                if sf.get("applied") or sf.get("applied_count") or sf.get("events"):
                    self._f2s_active = True
                    self._f2s_status = "active"
                    try:
                        self._feedback_events = max(self._feedback_events,
                                                    int(sf.get("applied_count", sf.get("events", 0)) or 0))
                    except Exception:
                        pass
        # explicit top-level loop flags
        for k in ("f2s_applied", "fast_to_slow_applied"):
            if cand.get(k):
                self._f2s_active = True
                self._f2s_status = "active"
        if self._f2s_active:
            self._f2s_status = "active"
        self._update_loop_from_metrics()
        self._ingest_self_talk(cand)

    def _ingest_self_talk(self, data: dict | None) -> None:
        """Capture P1 p_speak/candidate events exposed by fast runtime (self-talk trigger source)."""
        if not isinstance(data, dict):
            return
        st = data.get("self_talk") if isinstance(data.get("self_talk"), dict) else None
        events = data.get("events") if isinstance(data.get("events"), list) else None
        cands = data.get("candidates") if isinstance(data.get("candidates"), list) else None
        last = data.get("last_event") if isinstance(data.get("last_event"), dict) else None
        if events:
            self._self_talk_events_recent = list(events[-32:])
            if last is None:
                last = events[-1]
        if cands:
            self._self_talk_last_candidates = list(cands[-16:])
        if st:
            self._self_talk_fast = {**self._self_talk_fast, **st}
            if last is None and isinstance(st.get("last_candidate"), dict):
                last = st["last_candidate"]
            if last is None and isinstance(st.get("last_event"), dict):
                last = st["last_event"]
        if last is not None:
            self._self_talk_last_event = dict(last)
            if last.get("candidate") and not any(
                    c.get("tick") == last.get("tick") and c.get("mode") == last.get("mode")
                    for c in self._self_talk_last_candidates if isinstance(c, dict)):
                self._self_talk_last_candidates = (self._self_talk_last_candidates + [dict(last)])[-16:]

    def _refresh_info(self) -> dict:
        info = {}
        if self.runtime is not None:
            try:
                fn = getattr(self.runtime, "info", None)
                if callable(fn):
                    info = dict(fn() or {})
            except Exception as exc:
                info = {"info_error": f"{type(exc).__name__}: {exc}"}
        self._info = info
        try:
            if (isinstance(info.get("feedback"), dict)
                    or "f2s_applied" in (info.get("loop") or {})
                    or "f2s_applied" in info):
                self._f2s_supported = True
        except Exception:
            pass
        # update total from info n_ticks (authoritative)
        for key in ("n_ticks",):
            v = info.get(key)
            if isinstance(v, int):
                self._total_ticks = max(self._total_ticks, int(v))
        if isinstance(info.get("backend"), str):
            self._last_backend = str(info.get("backend"))
        return info

    def _detect_degraded(self) -> bool:
        if self.runtime is not None:
            try:
                if self._info.get("fast_ok") is False or self._info.get("init_error"):
                    return True
            except Exception:
                pass
        backend = str(self._last_backend or self._info.get("backend") or "")
        if not backend:
            return False
        return backend in ("fast_recall_only", "lexical", "disabled", "error") or not backend.startswith("coupled")

    @property
    def total_ticks(self) -> int:
        if self.runtime is not None:
            try:
                info = self._refresh_info()
                v = info.get("n_ticks")
                if isinstance(v, int):
                    return max(self._total_ticks, int(v))
            except Exception:
                pass
        return int(self._total_ticks)

    def _now(self) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%S%z")

    def save(self, force: bool = False) -> bool:
        """Persist coupled state_dict as coupled_state.json (JSON container + base64 pickle) + meta JSON."""
        if not self.enabled or self.runtime is None or not self.rt.persist_state or self.state_path is None:
            return False
        with self._lock:
            if not force and self._pending_persist < int(self.rt.persist_every_ticks):
                return False
            try:
                self.state_dir.mkdir(parents=True, exist_ok=True)
                st = self.runtime.state_dict()
                blob = pickle.dumps(st, protocol=pickle.HIGHEST_PROTOCOL)
                b64 = base64.b64encode(blob).decode("ascii")
                tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
                info = self._refresh_info()
                self._update_loop_from_metrics()
                meta = {
                    "saved_at": self._now(), "format": "coupled_state_json_v1", "encoding": "pickle+base64",
                    "state_file": self.state_path.name,
                    "n_ticks": self.total_ticks, "idle_quiet": self._idle_quiet, "idle_med": self._idle_med,
                    "pending_persist": 0,
                    "user_msgs_fed": self._user_msgs_fed, "assistant_msgs_fed": self._assistant_msgs_fed,
                    "self_msgs_fed": self._self_msgs_fed, "self_msg_ticks": self._self_msg_ticks,
                    "user_msg_ticks": self._user_msg_ticks, "assistant_msg_ticks": self._assistant_msg_ticks,
                    "feedback_events": self._feedback_events, "f2s_active": bool(self._f2s_active),
                    "f2s_status": self._f2s_status, "last_feedback": self._last_feedback,
                    "last_mod": self._last_mod, "last_trigger": self._last_trigger,
                    "last_trigger_eff": self._last_trigger_eff, "last_swaps": self._last_swaps,
                    "ticks_at_last_msg": self._ticks_at_last_msg, "last_msg_at": self.last_msg_at,
                    "last_recall_at": self.last_recall_at, "last_tick_at": self.last_tick_at,
                    "last_tick_mode": self._last_tick_mode, "last_tick_n": self._last_tick_n,
                    "last_writeback_at": self.last_writeback_at,
                    "backend": self._last_backend or info.get("backend"),
                    "version": info.get("version"), "history_len": info.get("history_len"),
                    "coupled_config": info.get("config"), "param_counts": info.get("params") or info.get("param_counts"),
                    "note": "JSON container: metadata + state_dict_b64 (base64 pickle of CoupledStringRuntime.state_dict(), byte-faithful). "
                            "slow+FiLM/run6 state is NOT stored here (tone recomputed from history); P1 SlowBlackbox state IS inside state_dict.",
                }
                payload = {**meta, "state_dict_b64": b64}
                tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, self.state_path)
                meta["state_bytes"] = self.state_path.stat().st_size
                if self.meta_path is not None:
                    tmpm = self.meta_path.with_suffix(self.meta_path.suffix + ".tmp")
                    tmpm.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                    os.replace(tmpm, self.meta_path)
                self.persisted = True
                self._pending_persist = 0
                self.last_save_at = meta["saved_at"]
                self.persist_error = None
                return True
            except Exception as exc:
                self.persist_error = f"{type(exc).__name__}: {exc}"
                return False

    # ------------------------------------------------------------------ turn operations
    def on_message(self, role: str, text: str) -> None:
        if self.runtime is None or not text:
            return
        with self._lock:
            try:
                before = self.total_ticks
                fn = getattr(self.runtime, "on_message", None)
                if callable(fn):
                    fn(role, text)
                info = self._refresh_info()
                after = self.total_ticks
                delta = max(0, after - before)
                r = "user" if str(role).lower() in ("user", "human", "me") else "assistant"
                prev_fed = self._user_msgs_fed if r == "user" else self._assistant_msgs_fed
                self._ingest_loop_info(info, src="info")
                if r == "user":
                    self._user_msgs_fed = max(self._user_msgs_fed, prev_fed + 1)
                else:
                    self._assistant_msgs_fed = max(self._assistant_msgs_fed, prev_fed + 1)
                if r == "user":
                    self._user_msg_ticks += delta
                else:
                    self._assistant_msg_ticks += delta
                if delta > 0:
                    self._ticks_at_last_msg = after
                self.last_msg_at = self._now()
            except Exception as exc:
                self.load_error = f"on_message_error: {type(exc).__name__}: {exc}"
                self._degraded = True
                self._degraded_reason = self.load_error
                self.fallback_reason = f"realtime_fallback: {self.load_error}"

    def recall(self, history: list[dict], current: str, system_prompt: str = "") -> tuple[dict | None, dict]:
        """Run coupled recall; returns (raw_result | None, info). On any failure -> (None, fallback info)."""
        info: dict = {"active": False, "fallback": True, "reason": self.fallback_reason or "coupled_unavailable"}
        if self.runtime is None:
            return None, info
        with self._lock:
            t0 = time.perf_counter()
            before_total = self.total_ticks
            self.align_before_recall(history)
            # Drive the current user message explicitly exactly once.  Fast's recall() auto-sync is
            # idempotent when on_message("user", current) was already called; this also handles a
            # repeated user question whose text already appeared earlier in the internal history
            # (recall's "already" check scans past user messages, so without this the repeated
            # question would not get a message tick/feedback and could be missing from _msgs).
            prev_user_fed = self._user_msgs_fed
            drove_user = False
            if current:
                try:
                    msgs = getattr(self.runtime, "_msgs", None) or []
                    last_same = bool(msgs) and msgs[-1][0] == "user" and \
                        "".join(str(msgs[-1][1]).split()) == "".join(str(current).split())
                    if not last_same:
                        self.runtime.on_message("user", current)
                        drove_user = True
                except Exception:
                    drove_user = False
            try:
                fn = self.runtime.recall
                try:
                    res = fn(history=history, current=current, system_prompt=system_prompt)
                except TypeError:
                    res = fn(history, current, system_prompt)
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                self._degraded = True
                self._degraded_reason = f"recall_error: {err}"
                self.fallback_reason = f"realtime_fallback: recall_error ({err})"
                return None, {"active": False, "fallback": True, "reason": self.fallback_reason}
            res = res if isinstance(res, dict) else {}
            diag = dict(res.get("diagnostics") or {})
            backend = str(diag.get("backend") or "")
            field = dict(res.get("field") or {})
            slow = dict(res.get("slow") or {})
            gate = dict(res.get("gate") or {})
            ok = bool(res.get("ok", True))
            coupled_ok = bool(ok and field and backend.startswith("coupled"))
            self._last_recall = res
            self._last_field = field
            self._last_slow = slow
            self._last_gate = gate
            self._last_facts = list(res.get("facts") or [])
            self._last_block = str(res.get("block") or "")
            self._last_used = bool(res.get("used", False))
            self._last_backend = backend or "unknown"
            self._last_recall_at = self._now()
            n_ticks = field.get("n_ticks") or field.get("tick_n") or diag.get("n_ticks")
            if isinstance(n_ticks, int):
                self._total_ticks = max(self._total_ticks, int(n_ticks))
            self._refresh_info()
            if isinstance(self._info.get("n_ticks"), int):
                self._total_ticks = max(self._total_ticks, int(self._info["n_ticks"]))
            after_total = self.total_ticks
            delta = max(0, after_total - before_total)
            if delta > 0:
                self._user_msg_ticks += delta
                self._ticks_at_last_msg = after_total
                self.last_msg_at = self._last_recall_at
            elif drove_user:
                self.last_msg_at = self._last_recall_at
            self._ingest_loop_info(res, src="recall")
            self._ingest_loop_info(self._info, src="info")
            # count this user message once (whether driven here or already last user in internal ledger)
            if current and (drove_user or delta > 0):
                self._user_msgs_fed = max(self._user_msgs_fed, prev_user_fed + 1)
            self._update_loop_from_metrics()
            if not ok:
                reason = f"realtime_fallback: recall_not_ok ({diag.get('error') or diag.get('reason') or 'error'})"
                self._degraded = True
                self._degraded_reason = reason
                self.fallback_reason = reason
                return res, {"active": False, "fallback": True, "reason": reason, "backend": backend}
            if not coupled_ok:
                # runtime loaded but degraded to FastRecall-only / lexical; don't pretend realtime
                reason = f"realtime_fallback: backend={backend or 'unknown'} (field/slow unavailable)"
                self._degraded = True
                self._degraded_reason = reason
                self.fallback_reason = reason
                return res, {"active": False, "fallback": True, "reason": reason, "backend": backend}
            self._degraded = False
            self._degraded_reason = None
            self.fallback_reason = None
            latency = res.get("latency_ms")
            if latency is None:
                latency = round((time.perf_counter() - t0) * 1000.0, 2)
            return res, {"active": True, "fallback": False, "reason": "ok", "backend": backend,
                         "latency_ms": latency}

    def align_before_recall(self, history: list[dict] | None) -> None:
        """Product-side alignment for pre-first-message self-talk writebacks.

        Self monologues are fed via on_message('self', text) (role self, weighted feedback).  If one or
        more occur before the first regular user turn, fast's _sync_history would adopt them as internal
        history and later rebuild (reset tick/slow continuity) when product history begins.  We drop
        ONLY those leading self entries from the internal message ledger right before the first regular
        user turn: field/slow/tick/feedback state and self_msgs counters are preserved (the writeback
        already happened); the user message then drives normally.  Trailing self entries after regular
        turns are handled by fast's own prefix/drop logic; proactive chat bubbles are excluded from
        coupled history sync (already fed as self).
        """
        if self.runtime is None:
            return
        try:
            has_regular_history = bool(history)
            if has_regular_history:
                return
            msgs = getattr(self.runtime, "_msgs", None)
            if msgs and all(isinstance(m, (list, tuple)) and len(m) >= 1 and m[0] == "self" for m in msgs):
                self.runtime._msgs = []
                self._align_note = ("dropped_leading_self_msgs_before_first_user: "
                                    f"{len(msgs)} self msg(s) removed from internal ledger; field/slow/tick/feedback/self_msgs preserved")
        except Exception as exc:
            self._align_note = f"align_error: {type(exc).__name__}: {exc}"

    def tick_idle(self, n: int | None = None, mode: str | None = None) -> dict:
        """Advance persistent coupled strings (quiet_idle/meditation); NO Qwen, NO history write."""
        n = int(self.rt.idle_ticks if n is None else n)
        n = max(1, min(64, n))
        if self.runtime is None:
            return {"performed": False, "skipped": True, "skip_reason": "realtime_fallback",
                    "reason": self.fallback_reason or "coupled_unavailable", "ticks": 0,
                    "qwen_called": False, "history_written": False, "self_talk": False}
        mode_req = mode or self.rt.idle_mode or "quiet_idle"
        if mode_req == "alternate":
            mode_req = "meditation" if ((self._idle_quiet + self._idle_med) % 2 == 1) else "quiet_idle"
        if mode_req not in ("quiet_idle", "meditation"):
            mode_req = "quiet_idle"
        with self._lock:
            t0 = time.perf_counter()
            before_total = self.total_ticks
            try:
                res = None
                try:
                    res = self.runtime.tick_idle(n=n, mode=mode_req)
                except TypeError:
                    try:
                        res = self.runtime.tick_idle(n=n)
                    except TypeError:
                        res = self.runtime.tick_idle(n, mode_req)
                res = res if isinstance(res, dict) else {"raw": res}
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                return {"performed": False, "skipped": True, "skip_reason": "tick_error", "reason": err,
                        "ticks": 0, "qwen_called": False, "history_written": False, "self_talk": False,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
            if res.get("ok") is False:
                reason = str(res.get("reason") or "tick_unavailable")
                return {"performed": False, "skipped": True, "skip_reason": reason,
                        "reason": reason, "ticks": 0, "n_ticks": before_total,
                        "qwen_called": False, "history_written": False, "self_talk": False,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
            after_ticks = res.get("n_ticks")
            try:
                after_total = int(after_ticks) if after_ticks is not None else int(self._engine_ticks_hint(before_total, n))
            except Exception:
                after_total = before_total + n
            n_done = int(after_total - before_total)
            if n_done <= 0:
                n_done = n
                after_total = max(after_total, before_total + n_done)
            if mode_req == "meditation":
                self._idle_med += n_done
            else:
                self._idle_quiet += n_done
            self._pending_persist += n_done
            self._total_ticks = max(self._total_ticks, after_total)
            self._last_tick_mode = mode_req
            self._last_tick_n = n_done
            self.last_tick_at = self._now()
            if isinstance(res.get("field"), dict) and res["field"]:
                self._last_field = dict(res["field"])
            if isinstance(res.get("slow"), dict) and res["slow"]:
                self._last_slow = dict(res["slow"])
            self._refresh_info()
            self._ingest_loop_info(res, src="tick_idle")
            self._ingest_loop_info(self._info, src="info")
            self._update_loop_from_metrics()
            total = self.total_ticks
            if total < after_total:
                self._total_ticks = after_total
                total = after_total
            saved = self.save(force=False)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return {"performed": True, "skipped": False, "ticks": n_done, "tick_mode": mode_req,
                    "n_ticks": self.total_ticks, "coupled_state_saved": bool(saved),
                    "elapsed_ms": elapsed, "qwen_called": False, "history_written": False, "self_talk": False,
                    "field": self._field_compact(), "slow": self._slow_compact(),
                    "events": res.get("events") or [], "candidates": res.get("candidates") or [],
                    "last_event": res.get("last_event"), "fast_self_talk": res.get("self_talk") or {},
                    "loop": self._loop_compact()}

    def _engine_ticks_hint(self, before_total: int, n: int) -> int:
        return before_total + n

    def on_assistant(self, text: str, quiet_ticks: int | None = None, med_ticks: int | None = None) -> dict:
        """Ingest assistant reply + configured quiet/med ticks; persist at end of turn."""
        qn = int(self.rt.assistant_quiet_ticks if quiet_ticks is None else quiet_ticks)
        mn = int(self.rt.turn_med_ticks if med_ticks is None else med_ticks)
        out = {"assistant_ingested": False, "quiet_ticks": 0, "med_ticks": 0, "saved": False}
        if self.runtime is None:
            return out
        with self._lock:
            try:
                before = self.total_ticks
                fn = getattr(self.runtime, "on_message", None)
                if callable(fn):
                    fn("assistant", text)
                out["assistant_ingested"] = True
                info = self._refresh_info()
                after = self.total_ticks
                delta = max(0, after - before)
                self._assistant_msg_ticks += delta
                if delta > 0:
                    self._ticks_at_last_msg = after
                self.last_msg_at = self._now()
                prev_a_fed = self._assistant_msgs_fed
                self._ingest_loop_info(info, src="info")
                self._assistant_msgs_fed = max(self._assistant_msgs_fed, prev_a_fed + 1)
            except Exception as exc:
                self.load_error = f"assistant_ingest_error: {type(exc).__name__}: {exc}"
            if qn > 0:
                r = self.tick_idle(qn, "quiet_idle")
                out["quiet_ticks"] = int(r.get("ticks", 0) or 0)
            if mn > 0:
                r = self.tick_idle(mn, "meditation")
                out["med_ticks"] = int(r.get("ticks", 0) or 0)
            self.last_writeback_at = self._now()
            out["saved"] = bool(self.save(force=True))
            out["last_writeback_at"] = self.last_writeback_at
            out["n_ticks"] = self.total_ticks
            out["assistant_msgs_fed"] = self._assistant_msgs_fed
            out["user_msgs_fed"] = self._user_msgs_fed
            return out

    def flush(self) -> bool:
        return bool(self.save(force=True))

    def on_self_message(self, text: str) -> dict:
        """Feed a generated monologue back into the coupled strings (role=self) + persist."""
        out = {"ingested": False, "ticks_delta": 0, "saved": False, "self_msgs_fed": self._self_msgs_fed}
        if self.runtime is None or not text:
            return out
        with self._lock:
            try:
                before = self.total_ticks
                self.runtime.on_message("self", text)
                info = self._refresh_info()
                after = self.total_ticks
                delta = max(0, after - before)
                prev_self = self._self_msgs_fed
                self._ingest_loop_info(info, src="info")
                self._self_msgs_fed = max(self._self_msgs_fed, prev_self + 1)
                self._self_msg_ticks += delta
                if delta > 0:
                    self._ticks_at_last_msg = after
                self.last_msg_at = self._now()
                self.last_writeback_at = self._now()
                out.update({"ingested": True, "ticks_delta": delta, "self_msgs_fed": self._self_msgs_fed,
                            "feedback_events": self._feedback_events,
                            "n_ticks": self.total_ticks, "last_writeback_at": self.last_writeback_at})
            except Exception as exc:
                out["error"] = f"{type(exc).__name__}: {exc}"
                self.load_error = f"self_message_error: {out['error']}"
            out["saved"] = bool(self.save(force=True))
            out["loop"] = self._loop_compact()
            return out

    def close(self) -> dict:
        saved = bool(self.save(force=True))
        return {"saved": saved, "state_path": str(self.state_path) if self.state_path else None,
                "meta_path": str(self.meta_path) if self.meta_path else None,
                "state_bytes": (self.state_path.stat().st_size if self.state_path and self.state_path.is_file() else 0),
                "n_ticks": self.total_ticks, "persist_error": self.persist_error,
                "loaded_from_disk": self.loaded_from_disk, "restore_error": self.restore_error,
                "loop": self.state_snapshot().get("loop")}

    # ------------------------------------------------------------------ snapshots
    def _field_compact(self) -> dict:
        f = self._last_field or {}
        return {
            "energy": _r(f.get("energy")), "a_mean": _r(f.get("a_mean", f.get("amplitude_mean"))),
            "a_std": _r(f.get("a_std", f.get("amplitude_std"))),
            "amplitude_mean": _r(f.get("a_mean", f.get("amplitude_mean"))),
            "amplitude_std": _r(f.get("a_std", f.get("amplitude_std"))),
            "a_top": _r(f.get("a_top")), "attn_peak": _r(f.get("attn_peak")),
            "trigger": _r(f.get("trigger_eff", f.get("trigger"))),
            "trigger_raw": _r(f.get("trigger_raw")), "trigger_eff": _r(f.get("trigger_eff", f.get("trigger"))),
            "trigger_bias": _r(f.get("trigger_bias")), "swaps": int(f.get("swaps", 0) or 0),
            "phase_coh": _r(f.get("phase_coh")), "med_mean": _r(f.get("med_mean")),
            "n_ticks": int(f.get("n_ticks", self.total_ticks) or 0), "tick_n": int(f.get("tick_n", 0) or 0),
            "top_tokens": list(f.get("top_tokens") or [])[:8],
        }

    def _slow_compact(self) -> dict:
        s = self._last_slow or {}
        mod = dict(s.get("mod") or s.get("slow_mod") or {})
        mod_named = {k: _r(mod.get(k), 5) for k in SLOW_MOD_KEYS}
        mod_list = [mod_named[k] if mod_named[k] is not None else None for k in SLOW_MOD_KEYS]
        return {
            "norm": _r(s.get("state_norm", s.get("norm"))), "state_norm": _r(s.get("state_norm", s.get("norm"))),
            "energy": _r(s.get("energy")), "change": _r(s.get("change")), "p_med": _r(s.get("p_med")),
            "slow_mod": mod_list, "slow_mod_named": mod_named,
            "slow_mod_scale": _r(s.get("slow_mod_scale", self.rt.slow_mod_scale)),
            "n_ticks": int(s.get("n_ticks", 0) or 0),
            "note": "P1 SlowBlackbox state + slow_mod(6)->fast field; separate from slow+FiLM run6 c (slow_film).",
        }

    def _gate_compact(self) -> dict:
        g = dict(self._last_gate or {})
        facts_str: list[str] = []
        for f in self._last_facts or []:
            if isinstance(f, dict):
                t = str(f.get("text") or f.get("value") or "").strip()
            else:
                t = str(f).strip()
            if t and t not in facts_str:
                facts_str.append(t)
        reason = str(g.get("reason") or ("ok" if self._last_used else "no_facts"))
        return {
            "used": bool(self._last_used), "passed": bool(self._last_used),
            "selected_facts": facts_str, "facts": facts_str,
            "block_present": bool(self._last_block), "block": self._last_block,
            "reason": reason, "gate": g.get("gate"), "field_signal": _r(g.get("field_signal")),
            "field_weight": _r(g.get("field_weight", self.rt.field_weight)),
            "gate_center": _r(g.get("gate_center")), "gate_temp": _r(g.get("gate_temp")),
            "fact_threshold": _r(g.get("fact_threshold")),
            "top_k": int(g.get("top_k", self.rt.top_k) or self.rt.top_k),
            "selected": list(g.get("selected") or []), "dropped": list(g.get("dropped") or []),
            "slow_mod_scale": _r(g.get("slow_mod_scale", self.rt.slow_mod_scale)),
        }

    def tick_counters(self) -> dict:
        total = self.total_ticks
        quiet = int(self._idle_quiet)
        med = int(self._idle_med)
        idle = quiet + med
        cue = max(0, total - idle)
        ticks_since = max(0, total - self._ticks_at_last_msg) if self._ticks_at_last_msg else total
        return {
            "total": int(total), "cue": int(cue), "quiet": quiet, "med": med,
            "idle_total": idle, "message_ticks": int(cue),
            "user_msg_ticks": int(self._user_msg_ticks), "assistant_msg_ticks": int(self._assistant_msg_ticks),
            "user_msgs_fed": int(self._user_msgs_fed), "assistant_msgs_fed": int(self._assistant_msgs_fed),
            "self_msgs_fed": int(self._self_msgs_fed), "self_msg_ticks": int(self._self_msg_ticks),
            "ticks_since_last_msg": int(ticks_since),
            "last_mode": self._last_tick_mode, "last_n": int(self._last_tick_n), "last_at": self.last_tick_at,
            "last_recall_at": self.last_recall_at, "last_writeback_at": self.last_writeback_at,
            "persist_pending": int(self._pending_persist),
        }

    def slow_tone_coupling(self, beta_base: float) -> dict:
        """Persistent slow state -> FiLM residual strength beta_eff (small experimental coupling).

        beta_eff = beta_base * clip(1 + slow_tone_gain * slow_tone_signal, slow_tone_beta_min, slow_tone_beta_max)

        slow_tone_signal in [-1, 1] is a deterministic composite of the P1 SlowBlackbox state
        (state_norm, energy, slow_mod 6 scalars): normalized deviations around reference values,
        weighted and clipped.  It only scales FiLM residual strength; v3a c/z direction and
        run6 calibration are untouched.  slow_tone_gain=0 (or no realtime slow state) ->
        beta_eff == beta_base (strict previous behavior).
        """
        base = float(beta_base)
        gain = float(self.rt.slow_tone_gain)
        bmin = float(self.rt.slow_tone_beta_min)
        bmax = float(self.rt.slow_tone_beta_max)
        slow = self._slow_compact() if self.runtime is not None else {}
        comp: dict = {}

        def _cl(x, lo=-1.0, hi=1.0):
            try:
                return max(lo, min(hi, float(x)))
            except Exception:
                return 0.0

        has_slow = bool(slow.get("state_norm") is not None or slow.get("slow_mod_named"))
        signal = 0.0
        raw_sig = 0.0
        if has_slow:
            mod = slow.get("slow_mod_named") or {}
            comp = {
                "norm": _cl(((slow.get("state_norm") or 0.0) - 1.5) / 0.6),
                "energy": _cl(((slow.get("energy") or 0.0) - 0.35) / 0.20),
                "atten": _cl(((mod.get("attention_temp", 1.0) or 1.0) - 1.0) / 0.15),
                "med": _cl(((mod.get("med_I", 1.0) or 1.0) - 1.0) / 0.10),
                "trigger": _cl((mod.get("trigger_bias", 0.0) or 0.0) / 0.30),
                "swap": _cl(((mod.get("swap_rate", 1.0) or 1.0) - 1.0) / 0.60),
                "gain": _cl(((mod.get("gain_a", 1.0) or 1.0) - 1.0) / 0.10),
                "noise": _cl(((mod.get("noise_amp", 1.0) or 1.0) - 1.0) / 0.60),
            }
            raw_sig = (0.28 * comp["norm"] + 0.20 * comp["energy"] + 0.14 * comp["atten"]
                       + 0.12 * comp["med"] + 0.10 * comp["trigger"] + 0.06 * comp["swap"]
                       + 0.06 * comp["gain"] - 0.04 * comp["noise"])
            signal = _cl(raw_sig * 2.0)
        factor_raw = 1.0 + gain * signal
        factor = max(bmin, min(bmax, factor_raw))
        beta_eff = base * factor if has_slow else base
        if not has_slow:
            factor = 1.0
        return {
            "beta_base": round(base, 5), "beta_eff": round(float(beta_eff), 5),
            "slow_tone_gain": round(gain, 5), "slow_tone_signal": round(float(signal), 5),
            "slow_tone_signal_raw": round(float(raw_sig), 5),
            "slow_tone_signal_components": {k: round(v, 5) for k, v in comp.items()},
            "factor": round(float(factor), 5), "factor_raw": round(float(factor_raw), 5),
            "clip": [bmin, bmax], "signal_available": bool(has_slow),
            "formula": "beta_eff = beta_base * clip(1 + slow_tone_gain * slow_tone_signal, beta_min, beta_max)",
            "note": "experimental persistent-slow -> FiLM strength coupling; scales residual beta only; "
                    "v3a c/z direction unchanged; not human-rated; slow_tone_gain=0 -> beta_eff=beta_base",
        }

    def self_talk_fast_snapshot(self) -> dict:
        """Raw P1 p_speak/candidate info exposed by the coupled runtime (no generation, no cooldown logic here)."""
        info = self._refresh_info() if self.runtime is not None else {}
        st = info.get("self_talk") if isinstance(info.get("self_talk"), dict) else {}
        if not st:
            st = dict(self._self_talk_fast or {})
        last = self._self_talk_last_event or st.get("last_event") or st.get("last_candidate") or {}
        last_cand = st.get("last_candidate") or (last if last.get("candidate") else {})
        return {
            "events_total": st.get("total_events", st.get("events")),
            "candidates_total": st.get("total_candidates", st.get("candidates")),
            "candidate_rate": st.get("candidate_rate"),
            "boost": st.get("boost", self.rt.self_talk.trigger_boost),
            "boost_mode": st.get("boost_mode"),
            "last_event": dict(last) if isinstance(last, dict) else {},
            "last_candidate": dict(last_cand) if isinstance(last_cand, dict) else {},
            "recent_candidates": list(st.get("recent_candidates") or self._self_talk_last_candidates[-8:] or []),
            "recent_events": list(self._self_talk_events_recent[-16:]),
            "note": "verbatim P1 p_speak/candidate/refractory/chain samples from coupled runtime; boost only adds to trigger_bias.",
        }

    def _loop_compact(self) -> dict:
        total = self.total_ticks if self.runtime is not None else 0
        ticks = self.tick_counters() if self.runtime is not None else {
            "total": 0, "cue": 0, "quiet": 0, "med": 0, "idle_total": 0, "message_ticks": 0,
            "user_msg_ticks": 0, "assistant_msg_ticks": 0, "user_msgs_fed": 0, "assistant_msgs_fed": 0,
            "ticks_since_last_msg": 0, "last_mode": None, "last_n": 0, "last_at": None,
            "last_recall_at": None, "last_writeback_at": self.last_writeback_at, "persist_pending": 0,
        }
        slow = self._slow_compact() if self.runtime is not None else {}
        fast = self._field_compact() if self.runtime is not None else {}
        last_mod = dict(self._last_mod or slow.get("slow_mod_named") or {})
        if not fast:
            size = slow.get("n_ticks")
        else:
            pass
        active = bool(self.runtime is not None and not self._degraded)
        f2s_active = bool(active and self._f2s_active)
        f2s_summary = dict(self._last_fast_to_slow or {})
        if f2s_active and not f2s_summary:
            f2s_summary = {"enabled": True, "applied_count": int(self._feedback_events)}
        closed_loop = bool(f2s_active and active and self._assistant_msgs_fed > 0
                           and (self._feedback_events > 0 or bool(self._f2s_active)))
        loop = {
            "user_msgs_fed": int(ticks.get("user_msgs_fed", self._user_msgs_fed)),
            "assistant_msgs_fed": int(ticks.get("assistant_msgs_fed", self._assistant_msgs_fed)),
            "user_msgs": int(ticks.get("user_msgs_fed", self._user_msgs_fed)),
            "assistant_msgs": int(ticks.get("assistant_msgs_fed", self._assistant_msgs_fed)),
            "self_msgs": int(self._self_msgs_fed), "self_msgs_fed": int(self._self_msgs_fed),
            "self_msg_ticks": int(self._self_msg_ticks),
            "turns_fed": int(ticks.get("user_msgs_fed", self._user_msgs_fed)),
            "feedback_events": int(self._feedback_events),
            "f2s_applied": int(self._feedback_events),
            "s2f_applied": int(self._s2f_applied or ticks.get("total", 0)),
            "last_trigger": self._last_trigger, "last_trigger_eff": self._last_trigger_eff,
            "last_swaps": self._last_swaps,
            "last_mod": last_mod,
            "last_feedback": self._last_feedback,
            "last_msg": self.last_msg_at,
            "n_ticks": int(total),
            "ticks_since_last_msg": int(ticks.get("ticks_since_last_msg", 0)),
            "last_msg_at": self.last_msg_at,
            "slow_to_fast": {
                "status": ("active" if active else "inactive"),
                "slow_mod_scale": round(float(self.rt.slow_mod_scale), 5),
                "mod": last_mod,
                "note": "P1 SlowBlackbox -> slow_mod 6 scalars -> fast field each tick (StringCoupledP1); active in coupled runtime.",
            },
            "fast_to_slow": {
                "status": ("active" if f2s_active else
                           ("ready" if (active and self._f2s_supported) else
                            ("awaiting_fast_runtime" if active else "inactive"))),
                "events": int(self._feedback_events),
                "last": self._last_feedback,
                "last_fast_to_slow": f2s_summary,
                "enabled": bool(f2s_active),
                "applied_count": int(self._feedback_events),
                "info_source": self._loop_info_src,
                "note": ("fast runtime reports fast->slow salience/trigger/swap feedback applied to slow state"
                         if f2s_active else
                         ("fast runtime supports fast->slow feedback (coupled final); no feedback event applied yet — "
                          "first message/idle tick will populate feedback_events and set status=active"
                          if (active and self._f2s_supported) else
                          "NOT ACTIVE: coupled runtime does not report fast->slow feedback fields/method; "
                          "slow receives message text + autonomous ticks + slow->fast modulation only; closed_loop=false")),
            },
            "closed_loop": closed_loop,
            "closed_loop_rule": "f2s_applied>0 (fast->slow feedback active) AND assistant_msgs_fed>0 AND coupled active",
            "chain": [
                "user_msg -> on_message(user) -> coupled message tick",
                "assistant_reply -> on_message(assistant, reply) -> coupled message tick + writeback",
                ("fast salience/trigger/swaps/event -> slow feedback (fast runtime)" if f2s_active
                 else "fast salience/trigger/swaps/event -> slow feedback: AWAITING fast runtime"),
                "slow state -> slow_mod 6 -> fast field (slow_to_fast active)",
                "slow state -> slow_tone_signal -> beta_eff -> FiLM L12+L16 residual strength",
                "state_dict -> coupled_state.json -> restore on next boot + idle ticks continue",
            ],
            "writeback": {
                "assistant_msgs_fed": int(ticks.get("assistant_msgs_fed", self._assistant_msgs_fed)),
                "last_writeback_at": self.last_writeback_at,
                "saved": bool(self.persisted), "state_path": str(self.state_path) if self.state_path else None,
                "last_save_at": self.last_save_at,
            },
        }
        return loop

    def state_snapshot(self, *, last_recall_info: dict | None = None) -> dict:
        """Cheap live realtime snapshot for state()/record/startup (no tick, no model call)."""
        with self._lock:
            info = self._refresh_info() if self.runtime is not None else {}
            active = bool(self.runtime is not None and not self._degraded)
            fallback = bool(self.rt.enabled and not active)
            fb_reason = None
            if fallback:
                fb_reason = self.fallback_reason or self._degraded_reason or "coupled_unavailable"
            total = self.total_ticks if self.runtime is not None else 0
            ticks = self.tick_counters() if self.runtime is not None else {
                "total": 0, "cue": 0, "quiet": 0, "med": 0, "idle_total": 0, "message_ticks": 0,
                "user_msg_ticks": 0, "assistant_msg_ticks": 0, "user_msgs_fed": 0, "assistant_msgs_fed": 0,
                "ticks_since_last_msg": 0, "last_mode": None, "last_n": 0, "last_at": None,
                "last_recall_at": None, "last_writeback_at": self.last_writeback_at, "persist_pending": 0,
            }
            slow_comp = self._slow_compact() if self.runtime is not None else {}
            tone_cpl = self.slow_tone_coupling(self.cfg.tone_beta)
            if slow_comp:
                slow_comp = {**slow_comp,
                             "tone_gain": tone_cpl["slow_tone_gain"], "tone_signal": tone_cpl["slow_tone_signal"],
                             "beta_base": tone_cpl["beta_base"], "beta_eff": tone_cpl["beta_eff"]}
            loop = self._loop_compact()
            return {
                "enabled": bool(self.rt.enabled), "active": active, "fallback": fallback,
                "fallback_reason": fb_reason,
                "mode": ("realtime_pure_string" if active else "realtime_fallback_static_recall"),
                "layout": "fast_coupled+slow_blackbox+slow_mod->fast+field_gated_recall",
                "raw_history_in_prompt": False, "recent_turns_used": 0, "context_mode": "pure_string",
                "tick_interval_ms": int(self.rt.tick_interval_ms), "background_tick": bool(self.rt.background_tick),
                "idle_mode": self.rt.idle_mode, "ticks": ticks,
                "fast": self._field_compact() if self.runtime is not None else {},
                "slow": slow_comp, "slow_tone": tone_cpl,
                "loop": loop,
                "feedback": {
                    "fast_to_slow": self._last_fast_to_slow or ({"enabled": True, "applied_count": int(self._feedback_events)} if self._f2s_active else {}),
                    "slow_to_fast": self._last_slow_to_fast or {
                        "slow_mod": (slow_comp.get("slow_mod_named") if slow_comp else {}),
                        "applied_every_tick": True, "applied_count": int(total), "fields": list(SLOW_MOD_KEYS),
                    },
                    "loop": loop,
                    "self_to_fast": {
                        "self_msgs": int(self._self_msgs_fed), "self_msgs_fed": int(self._self_msgs_fed),
                        "self_msg_ticks": int(self._self_msg_ticks), "role_weight": 0.70,
                        "writeback": bool(self._self_msgs_fed),
                        "note": "generated monologue written back via on_message('self', text); feedback role=self (weight .70) -> slow -> slow_mod -> fast; does not pollute user facts",
                    },
                },
                "gate": self._gate_compact() if self.runtime is not None else {
                    "used": False, "passed": False, "selected_facts": [], "facts": [], "block_present": False,
                    "reason": fb_reason or "coupled_unavailable", "top_k": self.rt.top_k,
                    "field_weight": self.rt.field_weight,
                },
                "coupled": {
                    "loaded": bool(self.runtime is not None), "loaded_from_disk": bool(self.loaded_from_disk),
                    "persisted": bool(self.persisted), "state_path": str(self.state_path) if self.state_path else None,
                    "meta_path": str(self.meta_path) if self.meta_path else None,
                    "state_format": "json+base64(pickle state_dict)",
                    "state_bytes": (self.state_path.stat().st_size if self.state_path and self.state_path.is_file() else 0),
                    "assets_dir": self._assets_dir, "fast_assets_dir": self._fast_assets_dir,
                    "backend": self._last_backend or info.get("backend"), "version": info.get("version"),
                    "n_nodes": info.get("n_nodes"), "n_ticks": int(total),
                    "history_len": info.get("history_len"),
                    "last_save_at": self.last_save_at, "last_load_at": self.last_load_at,
                    "ticks_restored": int(getattr(self, "_ticks_restored", 0) or 0),
                    "load_error": self.load_error, "restore_error": self.restore_error, "persist_error": self.persist_error,
                    "load_ms": getattr(self, "_load_ms", None), "persist_every_ticks": int(self.rt.persist_every_ticks),
                    "param_counts": self.param_counts(),
                    "info_config": info.get("config"),
                    "note": "persistent per-conversation state; saved every persist_every_ticks idle ticks + end of turn + close; "
                            "restored on startup; keyed by conversation_id (state/<conv>/)",
                },
                "tick_plan": {
                    "cue_ticks": int(self.rt.cue_ticks), "assistant_quiet_ticks": int(self.rt.assistant_quiet_ticks),
                    "turn_med_ticks": int(self.rt.turn_med_ticks), "idle_ticks": int(self.rt.idle_ticks),
                    "quiet_ticks": int(self.rt.quiet_ticks), "med_ticks": int(self.rt.med_ticks),
                    "idle_mode": self.rt.idle_mode, "persist_every_ticks": int(self.rt.persist_every_ticks),
                    "note": "cue/message tick is driven by CoupledStringRuntime.recall/on_message; idle ticks by autonomous_tick(n) "
                            "(quiet_idle/meditation); no Qwen/history/self-talk.",
                },
                "slow_film_note": "run6 slow c -> FiLM v3a remains in humanlike.slow_film (separate readout from realtime.slow P1 SlowBlackbox).",
            }

    def param_counts(self) -> dict:
        """Actual coupled-runtime parameter ledger (avoid double counting reused F1d head / token table)."""
        info = self._info if self.runtime is not None else {}
        out = {"new_params": 0, "raw": info.get("params") or info.get("param_counts") or {},
               "note": "coupled reuses F1d head 2,313,469 (already counted in fast_recall) + frozen token table (data, not params); "
                       "new trainable params = P1 SlowBlackbox (if any) + optional P1 fast-field trainable params; F1d head counted once."}
        raw = out["raw"]
        try:
            if isinstance(raw, dict):
                for k in ("slow_total", "slow_blackbox", "slow", "blackbox", "p1_slow"):
                    v = raw.get(k)
                    if isinstance(v, int):
                        out["new_params"] += int(v)
                if out["new_params"] == 0:
                    for k in ("total", "total_params", "new_params"):
                        v = raw.get(k)
                        if isinstance(v, int):
                            out["new_params"] = int(v)
                            break
            elif isinstance(raw, (int, float)):
                out["new_params"] = int(raw)
        except Exception:
            pass
        if out["new_params"] == 0 and self.runtime is not None:
            # fresh runtime has params.slow_total=None until bootstrap; use declared SlowBlackbox total for a consistent ledger
            out["new_params"] = int(DECLARED_COUPLED_SLOW_PARAMS)
            out["declared_fallback"] = True
            out["note"] = out["note"] + " Fresh runtime not yet bootstrapped: declared SlowBlackbox total 1,868,440 used (trainable 12 + fixed buffers 1,868,428)."
        return out

    def close_report(self) -> dict:
        snap = self.state_snapshot()
        return {"enabled": snap["enabled"], "active": snap["active"], "fallback": snap["fallback"],
                "fallback_reason": snap["fallback_reason"], "mode": snap["mode"],
                "coupled": snap["coupled"], "ticks": snap["ticks"],
                "fast": snap["fast"], "slow": snap["slow"]}
