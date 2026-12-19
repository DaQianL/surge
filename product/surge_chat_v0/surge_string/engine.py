"""StringEngine: the complete unified turn loop for exp17 ("string-as-context").

One turn (mode="string", condition D):
  1. safety check on the current user message (deterministic; no Qwen);
  2. freeze token embeddings of the current user message (no raw history text);
  3. fast string: bounded memory readout conditioned on the current user query;
     slow L3 string: independent multi-timescale state update (user message);
  4. behaviour head: state summary + current message -> strategy / tendencies /
     short system hint / prefix gain;
  5. readout: fast 6 + slow 6 + behaviour 4 soft-prefix slots (16 total) -> Qwen;
  6. prompt = short system prompt (+ behaviour hint, + safety addendum) + CURRENT
     user message only; NO historical raw text; prefix fed as continuous soft-prefix;
  7. frozen Qwen reply (mock or real); crisis replies buffered + deterministic fallback;
  8. write user + assistant token embeddings back into fast memory and slow state;
  9. atomically persist state + archive record + session + logs; parameter hashes
     before/after session; runtime no-grad guard verified.

Mode "history" (condition A): normal archive-history prompt, no prefix/no behaviour.
Mode "none"    (condition C): current message only, no state/prefix/behaviour.
The raw archive (history.jsonl) is only for display/replay/debug (and for mode A).

No Qwen weights are trained; runtime is forward-only under NoGradRuntime.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import __version__
from . import config as C
from .backends import create_backend
from .behavior_head import (BehaviorDecision, RuleBehaviorHead, build_state_summary,
                            behavior_feature_vector, load_behavior_head)
from .budget import (build_budget, compare_param_hashes, param_hash_snapshot,
                     state_memory_bytes)
from .fast_context import FastContextModule, FastContextState
from .readout import FusedReadout, ReadoutPlan, prefix_sha256
from .runtime_guard import NoGradRuntime
from .safety import (CAUTION_FALLBACK, CAUTION_SYSTEM_ADDENDUM, CRISIS_FALLBACK,
                     CRISIS_IMMEDIATE_FALLBACK, CRISIS_SYSTEM_ADDENDUM, HARMFUL_ADVICE_FALLBACK,
                     HEALTH_TOPIC_RE, THIRD_PARTY_FALLBACK, THIRD_PARTY_SYSTEM_ADDENDUM,
                     audit_crisis_reply, crisis_user_message_ok, detect_crisis,
                     detect_harmful_advice, logic_sha256 as safety_logic_sha256, safe_crisis_reply)
from .slow_l3 import SlowL3Module
from .state_store import (SCHEMA_VERSION, StateCorruptError, StateMismatchError,
                          StringStateStore, compute_state_sha256, now_iso, validate_conversation_id)

REPLY_EMPTY_PLACEHOLDER = "（这次没有生成出内容；可以再说一次。）"


class HistoryLeakError(RuntimeError):
    """Raised if archived history raw text leaks into a string/none mode prompt."""


def _sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _history_pairs(history) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for r in history or []:
        if isinstance(r, dict):
            u, a = r.get("user"), r.get("assistant")
        elif isinstance(r, (tuple, list)) and len(r) >= 2:
            u, a = r[0], r[1]
        else:
            continue
        if isinstance(u, str) and isinstance(a, str) and u and a:
            out.append((u, a))
    return out


def _bigrams(text: str) -> set[str]:
    t = "".join(ch for ch in (text or "") if not ch.isspace())
    return {t[i:i + 2] for i in range(max(0, len(t) - 1))} if len(t) > 1 else ({t} if t else set())


def _repeat_ratio(user_text: str, prev_user: str | None) -> float:
    if not prev_user:
        return 0.0
    a, b = _bigrams(user_text), _bigrams(prev_user)
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


class _RunLog:
    def __init__(self, log_root: str | Path, conversation_id: str, kind: str = "string", header: dict | None = None):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = Path(log_root) / "sessions" / f"{conversation_id}_{kind}_{stamp}_{os.getpid()}"
        base.parent.mkdir(parents=True, exist_ok=True)
        self.log_path = str(base.with_suffix(".log"))
        self.jsonl_path = str(base.with_suffix(".jsonl"))
        self._log = open(self.log_path, "a", encoding="utf-8", newline="\n")
        self._jsonl = open(self.jsonl_path, "a", encoding="utf-8", newline="\n")
        self.event("session_start", **(header or {}))

    def event(self, name: str, **fields) -> None:
        rec = {"ts": now_iso(), "event": name, **fields}
        self._jsonl.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self._jsonl.flush()
        self._log.write(f"[{rec['ts']}] EVENT {name} " + json.dumps(fields, ensure_ascii=False, default=str)[:800] + "\n")
        self._log.flush()

    def turn(self, record: dict) -> None:
        rec = {"ts": now_iso(), "event": "turn", **record}
        self._jsonl.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self._jsonl.flush()
        r = record.get("readout", {})
        p = record.get("prompt", {})
        b = record.get("behavior", {}) or {}
        t = record.get("timing_ms", {})
        self._log.write(
            f"\n[{rec['ts']}] TURN {record.get('turn')} mode={record.get('mode')} ({record.get('condition')})\n"
            f"USER: {record.get('user','')}\nASSISTANT: {record.get('assistant','')}\n"
            f"state: fast_mem={record.get('state',{}).get('after',{}).get('fast',{}).get('memory_tokens')} "
            f"slow_norm={record.get('state',{}).get('after',{}).get('slow',{}).get('state_norm')} "
            f"turns={record.get('state',{}).get('after',{}).get('turns_completed')}\n"
            f"behavior: policy={b.get('policy')} source={b.get('source')} gain={b.get('prefix_gain')} trained={b.get('trained')}\n"
            f"readout: mode={r.get('mode')} slots={r.get('n_slots')} len={r.get('prefix_len')} "
            f"sources={ {k: v.get('used') for k, v in (r.get('sources') or {}).items()} } norm={r.get('prefix_norm')}\n"
            f"prompt: tokens={p.get('prompt_tokens')} text_tokens={p.get('text_tokens')} prefix={p.get('prefix_len')} "
            f"history_in_prompt={p.get('history_in_prompt')} history_turns={p.get('history_turns_in_prompt')} "
            f"leak={p.get('leak_check')}\n"
            f"safety: crisis={record.get('safety',{}).get('crisis')} prefix_disabled={record.get('safety',{}).get('prefix_disabled')} "
            f"fallback={record.get('safety',{}).get('fallback_used')}\n"
            f"timing_ms: {json.dumps(t, ensure_ascii=False)}\n"
        )
        self._log.flush()

    def close(self, **fields) -> None:
        try:
            self.event("session_end", **fields)
        finally:
            try:
                self._log.close()
            finally:
                self._jsonl.close()


class StringEngine:
    def __init__(self, config: StringConfig | None = None, backend=None, progress=None,
                 fresh: bool = False, allow_state_mismatch: bool = False,
                 log: bool = True):
        self.cfg = config or StringConfig()
        self.progress = progress or (lambda *a, **k: None)
        self._closed = False
        self._close_report = None
        self.conversation_id = validate_conversation_id(self.cfg.conversation_id)
        self.store = StringStateStore(self.cfg.state_root, self.conversation_id)
        self.guard = NoGradRuntime(enabled=bool(self.cfg.runtime_guard))
        self.guard.__enter__()
        self.backend = None
        self.logger = None
        try:
            self._startup(backend=backend, fresh=fresh, allow_state_mismatch=allow_state_mismatch, log=log)
        except BaseException:
            if getattr(self, "logger", None) is not None:
                try:
                    self.logger.close(error="startup_failed")
                except Exception:
                    pass
                self.logger = None
            if self.backend is not None:
                try:
                    self.backend.close()
                except Exception:
                    pass
            try:
                self.guard.__exit__(None, None, None)
            except Exception:
                pass
            raise

    # ------------------------------------------------------------------ startup
    def _startup(self, backend=None, fresh=False, allow_state_mismatch=False, log=True) -> None:
        cfg = self.cfg
        t0 = time.perf_counter()
        self.mock = bool(getattr(backend, "is_mock", cfg.backend == "mock")) if backend is not None else (cfg.backend == "mock")
        if backend is None:
            self.backend = create_backend(cfg, progress=self.progress)
        else:
            self.backend = backend
        self.mock = bool(getattr(self.backend, "is_mock", False))
        self.hidden_size = int(getattr(self.backend, "hidden_size", cfg.hidden_size))
        if self.hidden_size != int(cfg.hidden_size):
            raise ValueError(f"backend hidden_size {self.hidden_size} != config hidden_size {cfg.hidden_size}")
        # parameter hashes BEFORE (all external modules + frozen Qwen if real & verified)
        self.hash_before_external = None
        self.qwen_hash_before = None
        # modules
        fast_ckpt = cfg.fast_checkpoint if cfg.fast_checkpoint else None
        self.fast = FastContextModule(hidden_size=self.hidden_size, checkpoint=fast_ckpt,
                                      max_mem_tokens=cfg.max_mem_tokens, placeholder_seed=cfg.seed)
        slow_ckpt = cfg.slow_checkpoint if cfg.slow_checkpoint else None
        self.slow = SlowL3Module(hidden_size=self.hidden_size, checkpoint=slow_ckpt,
                                 impl_path=cfg.slow_impl, device="cpu",
                                 untrained_prefix=cfg.slow_untrained_prefix,
                                 placeholder_seed=cfg.seed)
        self.behavior = load_behavior_head(cfg.behavior_mode, cfg.behavior_checkpoint,
                                           impl_path=cfg.behavior_impl, seed=cfg.seed)
        self.behavior_info = (self.behavior.info() if self.behavior is not None else
                              {"module": "BehaviorHead", "kind": "off", "trained": False, "param_count": 0,
                               "checkpoint": None, "notes": ["behaviour head disabled by config"]})
        full_slots = int(self.fast.n_scales) + int(self.slow.n_prefix) + int(cfg.behavior_slots)
        if int(cfg.n_slots) < full_slots:
            raise ValueError(
                f"n_slots={cfg.n_slots} < full layout fast({self.fast.n_scales})+slow({self.slow.n_prefix})"
                f"+behavior({cfg.behavior_slots})={full_slots}; set n_slots={full_slots} (default 16) or reduce behavior_slots")
        self.readout = FusedReadout(hidden_size=self.hidden_size, fast_slots=self.fast.n_scales,
                                    slow_slots=self.slow.n_prefix, behavior_slots=cfg.behavior_slots,
                                    behavior_feature_dim=cfg.behavior_feature_dim,
                                    behavior_hidden=cfg.behavior_hidden, n_slots=cfg.n_slots,
                                    seed=cfg.seed)
        self.behavior_slot_ckpt_info = None
        if cfg.behavior_slot_ckpt:
            self.behavior_slot_ckpt_info = self.readout.load_behavior_proj(cfg.behavior_slot_ckpt)
        for m in (self.fast, self.slow, self.behavior, self.readout):
            if m is not None and hasattr(m, "freeze"):
                m.freeze()
        self.fast_info = self.fast.info()
        self.slow_info = self.slow.info()
        self.readout_info = self.readout.info()
        self.module_fingerprints = {
            "fast": self.fast.fingerprint(), "slow": self.slow.fingerprint(),
            "behavior": (self.behavior.fingerprint() if self.behavior is not None else "off"),
            "readout": self.readout.fingerprint(),
        }
        self.state_fingerprints = {"fast": self.module_fingerprints["fast"],
                                   "slow": self.module_fingerprints["slow"]}
        # state init / resume
        self.archive = self.store.load_archive()
        self.turns_completed = 0
        self.fast_state = FastContextState.empty(self.hidden_size)
        self.slow_state = self.slow.new_state(dialogue_id=self.conversation_id)
        self.resumed = False
        self.state_sha = None
        self._observed_history = None
        self._fresh_rotated = None
        self.last_prefix = None
        self.last_plan = None
        if fresh and self.store.exists():
            self._fresh_rotated = self.store.rotate_archive("fresh")
            self.archive = []
        if self.store.exists() and not fresh:
            arrays, meta = self.store.load_state(
                expected_fingerprints=(None if allow_state_mismatch else self.state_fingerprints))
            self._import_state(arrays, meta)
            self.resumed = True
        else:
            self.state_sha = self._save_state()
        # hashes after modules are ready (before any turn)
        self.hash_before_external = self._external_hash_snapshot()
        if cfg.verify_param_hash:
            try:
                self.qwen_hash_before = self.backend.hash_params()
            except Exception as exc:
                self.qwen_hash_before = None
                self.progress(f"Qwen parameter hash (before) failed: {exc!r}")
        self.hash_before = {"modules": self.hash_before_external["modules"],
                            "combined": self.hash_before_external["combined"],
                            "qwen_sha256": self.qwen_hash_before}
        # budget
        self.budget = self._budget()
        self._write_session({"event": "startup"})
        # logger
        if log and cfg.log_root:
            self.logger = _RunLog(cfg.log_root, self.conversation_id,
                                  kind=("mock" if self.mock else "qwen"),
                                  header={"version": __version__, "mock": self.mock, "mode": cfg.mode,
                                          "fast_ckpt": cfg.fast_checkpoint, "slow_ckpt": cfg.slow_checkpoint,
                                          "behavior_mode": cfg.behavior_mode,
                                          "resumed": self.resumed, "resumed_turns": int(self.turns_completed),
                                          "state_dir": str(self.store.dir),
                                          "guard": self.guard.summary()})
        self.startup_info = {
            "started_at": now_iso(), "version": __version__, "conversation_id": self.conversation_id,
            "mock": self.mock, "resumed": self.resumed, "resumed_turns": int(self.turns_completed),
            "state_sha256": self.state_sha, "state_dir": str(self.store.dir),
            "fast": self.fast_info, "slow": self.slow_info,
            "behavior": self.behavior_info, "readout": self.readout_info,
            "validated_state_fingerprints": self.state_fingerprints,
            "module_fingerprints": self.module_fingerprints,
            "guard": self.guard.summary(), "state_files": self.store.state_bytes_report(),
            "startup_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # ------------------------------------------------------------------ state helpers
    def _state_meta(self, turns: int | None = None) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "conversation_id": self.conversation_id,
            "turns_completed": int(self.turns_completed if turns is None else turns),
            "fingerprints": dict(self.state_fingerprints),
            "module_fingerprints": dict(self.module_fingerprints),
            "rng": {"seed": int(self.cfg.seed), "note": "deterministic runtime; no stochastic state updates"},
            "fast": {
                "kind": self.fast.kind_detail, "trained": bool(self.fast.trained),
                "n_scales": int(self.fast.n_scales), "max_mem_tokens": int(self.fast.max_mem_tokens),
                "hidden_size": int(self.hidden_size),
                "ckpt_sha256": self.fast.ckpt_sha256,
                "tau": self.fast.tau,
            },
            "slow": {
                "kind": self.slow.kind_detail, "trained": bool(self.slow.trained),
                "n_channels": int(self.slow.n_channels), "channel_dim": int(self.slow.channel_dim),
                "n_prefix": int(self.slow.n_prefix), "state_dim": int(self.slow.state_dim),
                "ckpt_sha256": self.slow.ckpt_sha256,
                "tau_messages": self.slow.tau_messages,
                "prefix_gate": ("raw" if (self.slow.trained or self.slow.untrained_prefix == "raw") else "zero_until_trained"),
            },
            "readout": {"n_slots": int(self.cfg.n_slots),
                        "layout": {"fast": int(self.fast.n_scales), "slow": int(self.slow.n_prefix),
                                   "behavior": int(self.cfg.behavior_slots)}},
            "behavior": {"mode": self.cfg.behavior_mode,
                         "kind": self.behavior_info.get("kind"),
                         "trained": bool(self.behavior_info.get("trained", False))},
            "safety": {"logic_sha256": safety_logic_sha256(), "levels": ["crisis", "third_party", "caution", "none"],
                       "fallbacks": {"crisis": CRISIS_FALLBACK, "crisis_immediate": CRISIS_IMMEDIATE_FALLBACK,
                                     "caution": CAUTION_FALLBACK, "third_party": THIRD_PARTY_FALLBACK,
                                     "harmful_advice": HARMFUL_ADVICE_FALLBACK}},
        }

    def _export_state(self):
        arrays = {
            "fast_mem_emb": self.fast_state.mem_emb.astype(np.float32),
            "fast_mem_age": self.fast_state.mem_age.astype(np.float32),
            "fast_mem_is_user": self.fast_state.mem_is_user.astype(np.float32),
        }
        arrays.update(self.slow.export_state(self.slow_state))
        meta = self._state_meta()
        return arrays, meta

    def _import_state(self, arrays: dict, meta: dict) -> None:
        try:
            emb = np.asarray(arrays["fast_mem_emb"], dtype=np.float32)
            age = np.asarray(arrays["fast_mem_age"], dtype=np.float32)
            is_user = np.asarray(arrays["fast_mem_is_user"], dtype=np.float32)
        except KeyError as exc:
            raise StateCorruptError(f"state arrays missing key: {exc}") from exc
        if emb.ndim != 2 or emb.shape[1] != self.hidden_size:
            raise StateCorruptError(f"fast_mem_emb shape {emb.shape} incompatible with hidden_size={self.hidden_size}")
        if age.shape[0] != emb.shape[0] or is_user.shape[0] != emb.shape[0]:
            raise StateCorruptError("fast memory arrays length mismatch")
        if emb.shape[0] > int(self.fast.max_mem_tokens):
            raise StateCorruptError(f"state memory tokens {emb.shape[0]} > max_mem_tokens={self.fast.max_mem_tokens}")
        slow_state = self.slow.import_state(arrays)
        slow_state.dialogue_id = self.conversation_id
        self.fast_state = FastContextState(emb.copy(), age.copy(), is_user.copy(),
                                           int(meta.get("turns_completed", 0)))
        fast_turns = int(meta.get("fast", {}).get("turns_completed", self.fast_state.turns_completed))
        slow_turns = int(meta.get("slow", {}).get("n_turns", slow_state.n_turns))
        turns = int(meta.get("turns_completed", self.fast_state.turns_completed))
        # consistency: turns_completed should match fast memory's turn count and slow n_turns (2 msgs/turn)
        if int(self.fast_state.turns_completed) != turns:
            raise StateCorruptError(f"turns_completed={turns} != fast turns {self.fast_state.turns_completed}")
        if int(slow_state.n_turns) != turns:
            raise StateCorruptError(f"turns_completed={turns} != slow n_turns {slow_state.n_turns}")
        self.slow_state = slow_state
        self.turns_completed = turns
        self.state_sha = meta.get("state_sha256")

    def _save_state(self) -> str:
        arrays, meta = self._export_state()
        saved = self.store.save_state(arrays, meta)
        self.state_sha = saved["state_sha256"]
        return self.state_sha

    def _current_state_sha(self) -> str:
        arrays, meta = self._export_state()
        meta_for_sha = {k: v for k, v in meta.items() if k not in ("conversation_id",)}
        # store.save_state injects conversation_id/schema/updated_at before hashing; mirror that
        meta_for_sha["conversation_id"] = self.conversation_id
        return compute_state_sha256(arrays, meta_for_sha)

    def _external_hash_snapshot(self) -> dict:
        return param_hash_snapshot(fast=self.fast, slow=self.slow,
                                   behavior=self.behavior, readout=self.readout)

    def _budget(self) -> dict:
        mem = state_memory_bytes(self.fast_state, self.slow_state, None, self.slow)
        files = self.store.state_bytes_report()
        runtime_info = {
            "model_path": str(getattr(self.backend, "model_path", C.QWEN_MODEL_PATH)),
            "param_count_loaded": int(getattr(self.backend, "param_count_loaded", 0) or 0),
        }
        return build_budget(self.fast_info, self.slow_info, self.behavior_info, self.readout_info,
                            runtime_info, state_bytes={"in_memory": mem, "files": files},
                            config=self.cfg.as_dict(), mock=self.mock)

    def _write_session(self, extra: dict | None = None) -> None:
        session = self.store.load_session() or {}
        session.update({
            "schema_version": SCHEMA_VERSION, "version": __version__,
            "conversation_id": self.conversation_id, "mock": self.mock,
            "mode": self.cfg.mode, "turn_count": int(len(self.archive)),
            "turns_completed_in_state": int(self.turns_completed),
            "state_sha256": self.state_sha, "updated_at": now_iso(),
            "fast_checkpoint": self.cfg.fast_checkpoint, "slow_checkpoint": self.cfg.slow_checkpoint,
            "behavior_mode": self.cfg.behavior_mode, "behavior_checkpoint": self.cfg.behavior_checkpoint,
            "module_fingerprints": self.module_fingerprints,
            "state_fingerprints": self.state_fingerprints,
            "param_hash_before": self.hash_before,
            "budget": {
                "ours_total_params": self.budget["ours"]["total_params"],
                "conservative_total_params": self.budget["conservative_total_params"],
                "within_budget": self.budget["within_budget"],
                "trained_flags": self.budget["ours"]["trained_flags"],
            },
            "state_dir": str(self.store.dir),
            "log_path": getattr(self.logger, "log_path", None),
            "log_jsonl": getattr(self.logger, "jsonl_path", None),
            "model_path": str(getattr(self.backend, "model_path", C.QWEN_MODEL_PATH)),
        })
        if extra:
            session.update(extra)
        self.store.save_session(session)

    # ------------------------------------------------------------------ prompt helpers
    def _leak_fragments(self, history_pairs: list[tuple[str, str]], current_user: str,
                        system_prompt: str) -> list[str]:
        """Distinctive fragments of history that must NOT appear in a string-mode prompt."""
        allowed = (current_user or "") + "\n" + (system_prompt or "")
        frags: list[str] = []
        seen: set[str] = set()
        for u, a in history_pairs:
            for text in (u, a):
                t = (text or "").strip()
                if len(t) < 8:
                    continue
                cands = {t, t[:12], t[-12:]}
                for c in cands:
                    if len(c) >= 8 and c not in allowed and c not in seen:
                        seen.add(c)
                        frags.append(c)
        return frags

    def _build_prompt(self, mode: str, history_pairs: list[tuple[str, str]], user_text: str,
                      system_prompt: str, prefix_len: int, max_new_tokens: int) -> dict:
        budget = int(self.cfg.max_context_tokens) - 256 - 16  # reserve output + margin
        kept = list(history_pairs) if mode == "history" else []
        dropped = 0
        while True:
            msgs = [{"role": "system", "content": system_prompt}]
            for u, a in kept:
                msgs.append({"role": "user", "content": u})
                msgs.append({"role": "assistant", "content": a})
            msgs.append({"role": "user", "content": user_text})
            text = self.backend.apply_template(msgs)
            text_tokens = int(self.backend.count_tokens(text))
            if text_tokens + int(prefix_len) <= budget or not kept:
                break
            kept = kept[1:]
            dropped += 1
        if text_tokens + int(prefix_len) > budget:
            # extremely long current message: raise rather than silently truncate
            raise RuntimeError(
                f"prompt too long: text_tokens={text_tokens} + prefix={prefix_len} > budget={budget}; "
                "shorten the message or raise max_context_tokens")
        max_new = int(min(int(max_new_tokens), int(self.cfg.max_context_tokens) - (text_tokens + int(prefix_len))))
        if max_new <= 0:
            raise RuntimeError("no room for output under max_context_tokens")
        return {"text": text, "messages": msgs, "text_tokens": text_tokens,
                "prompt_tokens_planned": text_tokens + int(prefix_len),
                "prefix_len": int(prefix_len), "kept_pairs": len(kept),
                "history_pairs_available": len(history_pairs) if mode == "history" else 0,
                "dropped_history_turns": dropped, "max_new_tokens": max_new}

    # ------------------------------------------------------------------ turn
    def turn(self, user_text: str, on_text=None, *, mode: str | None = None,
             condition: str | None = None, readout_mode: str | None = None,
             behavior_mode: str | None = None, history_override=None,
             forbidden_history=None, system_prompt: str | None = None,
             max_new_tokens: int | None = None) -> dict:
        if self._closed:
            raise RuntimeError("engine is closed")
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("empty user message")
        if torch.is_grad_enabled():
            raise RuntimeError("StringEngine.turn must run with grad disabled (NoGradRuntime guard)")
        user_text = user_text.strip()
        cfg = self.cfg
        eff_mode = str(mode or cfg.mode).lower()
        if eff_mode not in ("string", "history", "none"):
            raise ValueError(f"unknown mode {eff_mode!r}")
        eff_readout = str(readout_mode or cfg.readout_mode).lower()
        eff_behavior_mode = str(behavior_mode if behavior_mode is not None else cfg.behavior_mode).lower()
        cond = condition or {"string": "D", "history": "A", "none": "C"}[eff_mode]
        turn_no = int(len(self.archive)) + 1
        t_turn0 = time.perf_counter()
        timing: dict = {}
        # --- state before
        fast_before = self.fast_state.copy()
        slow_before = self.slow_state.copy()
        turns_before = int(self.turns_completed)
        state_sha_before = self._current_state_sha()
        state_before = {"fast": self.fast_state.summary(), "slow": self.slow.state_summary(self.slow_state),
                        "turns_completed": turns_before}
        try:
            return self._turn_inner(
                user_text, on_text=on_text, mode=eff_mode, condition=cond,
                readout_mode=eff_readout, behavior_mode=eff_behavior_mode,
                history_override=history_override, forbidden_history=forbidden_history,
                system_prompt=system_prompt, max_new_tokens=max_new_tokens,
                turn_no=turn_no, t_turn0=t_turn0, timing=timing,
                fast_before=fast_before, slow_before=slow_before, turns_before=turns_before,
                state_sha_before=state_sha_before, state_before=state_before)
        except BaseException:
            # rollback in-memory state so a failed turn never leaves a half-updated string
            self.fast_state = fast_before
            self.slow_state = slow_before
            self.turns_completed = turns_before
            raise

    def _turn_inner(self, user_text: str, *, on_text=None, mode: str, condition: str,
                    readout_mode: str, behavior_mode: str, history_override=None,
                    forbidden_history=None, system_prompt=None, max_new_tokens=None,
                    turn_no: int, t_turn0: float, timing: dict,
                    fast_before, slow_before, turns_before: int,
                    state_sha_before: str, state_before: dict) -> dict:
        cfg = self.cfg
        eff_mode, cond, eff_readout, eff_behavior_mode = mode, condition, readout_mode, behavior_mode
        # --- 1) safety (product safety.py logic, parity-tested; levels: crisis/third_party/caution/none)
        t0 = time.perf_counter()
        ctx_users = [r.get("user", "") for r in (history_override if history_override is not None else self.archive)
                     if isinstance(r, dict) and r.get("user")]
        if cfg.safety_enabled:
            safety_info = detect_crisis(user_text, context_user_texts=ctx_users[-3:])
        else:
            safety_info = {"crisis": False, "level": "none", "matches": [], "third_party": False,
                           "context_triggered": False}
        safety_level = str(safety_info.get("level", "crisis" if safety_info.get("crisis") else "none"))
        crisis = bool(cfg.safety_enabled and safety_level != "none")   # any safety level -> hard safety path
        health_topic = bool(cfg.safety_enabled and HEALTH_TOPIC_RE.search(user_text))
        buffered = bool(crisis or health_topic)
        timing["safety"] = round((time.perf_counter() - t0) * 1000.0, 3)
        # --- 2) embeddings of current user message
        t0 = time.perf_counter()
        user_ids, user_emb = self.backend.embed_text(user_text)
        q_emb = user_emb.mean(dim=0) if user_emb.shape[0] > 0 else torch.zeros(self.hidden_size)
        timing["embed_user"] = round((time.perf_counter() - t0) * 1000.0, 3)
        # --- 3/4/5) string state, behaviour, readout
        fast_prefix = slow_prefix = None
        fast_stats: dict = {}
        slow_stats: dict = {}
        state_summary: dict = {}
        decision: BehaviorDecision | None = None
        plan: ReadoutPlan | None = None
        fast_called = slow_called = behavior_called = False
        state_updated = False
        behavior_active = False
        fast_gain = 1.0
        state_after_user = None
        if eff_mode == "string":
            # fast readout on prior memory + current query (matches exp13/exp15 training layout)
            t0 = time.perf_counter()
            fast_prefix, fast_stats = self.fast.readout(self.fast_state, q_emb) if cfg.fast_enabled else (None, {})
            fast_called = cfg.fast_enabled
            timing["fast_readout"] = round((time.perf_counter() - t0) * 1000.0, 3)
            # slow state: user message step (forward only)
            t0 = time.perf_counter()
            if cfg.slow_enabled:
                self.slow_state = self.slow.update_message(self.slow_state, "user", user_emb)
                slow_called = True
            timing["slow_user"] = round((time.perf_counter() - t0) * 1000.0, 3)
            # slow readout + behaviour state summary
            t0 = time.perf_counter()
            if cfg.slow_enabled:
                slow_prefix, slow_stats = self.slow.readout(self.slow_state, user_emb)
            timing["slow_readout"] = round((time.perf_counter() - t0) * 1000.0, 3)
            t0 = time.perf_counter()
            mem_mean = (fast_before.mem_emb.mean(axis=0) if fast_before.mem_emb.shape[0] > 0
                        else np.zeros(self.hidden_size, dtype=np.float32))
            qn = q_emb.detach().float().cpu().numpy()
            mem_q_cos = float(np.dot(mem_mean, qn) / max(1e-9, np.linalg.norm(mem_mean) * np.linalg.norm(qn))) \
                if fast_before.mem_emb.shape[0] > 0 else 0.0
            hpairs = _history_pairs(history_override) if history_override is not None else _history_pairs(self.archive)
            prev_user = hpairs[-1][0] if hpairs else None
            state_summary = build_state_summary(fast_before, fast_stats, self.slow, self.slow_state,
                                                slow_stats, user_text, turns_before,
                                                q_emb_norm=float(q_emb.norm()), mem_q_cos=mem_q_cos,
                                                repeat_ratio=_repeat_ratio(user_text, prev_user))
            # behaviour head
            if self.behavior is not None and eff_behavior_mode != "off":
                decision = self.behavior.predict(user_text, state_summary, crisis=crisis)
                behavior_called = True
            behavior_active = bool(decision is not None and not crisis and eff_behavior_mode != "off")
            fast_gain = float(decision.prefix_gain) if behavior_active else 1.0
            timing["behavior"] = round((time.perf_counter() - t0) * 1000.0, 3)
            # readout fusion
            t0 = time.perf_counter()
            rmode = "none" if crisis else eff_readout
            if not cfg.fast_enabled and rmode == "full":
                rmode = "slow_only"
            if not cfg.slow_enabled and rmode == "full":
                rmode = "fast_only"
            bfeat = behavior_feature_vector(decision, state_summary) if decision is not None else None
            plan = self.readout.plan(
                fast_prefix, slow_prefix, bfeat, decision, readout_mode=rmode,
                fast_gain=fast_gain, behavior_enabled=behavior_active,
                fast_info=self.fast_info, slow_info=self.slow_info)
            if crisis:
                plan.notes.append(f"safety guard ({safety_level}): prefix disabled for safety reply")
            timing["readout_fusion"] = round((time.perf_counter() - t0) * 1000.0, 3)
        else:
            plan = self.readout.plan(None, None, None, None, readout_mode="none",
                                     fast_gain=1.0, behavior_enabled=False,
                                     fast_info=self.fast_info, slow_info=self.slow_info)
        self.last_plan = plan
        self.last_prefix = (plan.prefix if plan is not None else None)
        # --- 6) system prompt + prompt construction
        t0 = time.perf_counter()
        base_system = system_prompt if system_prompt is not None else cfg.system_prompt
        directive = (decision.directive_text if (behavior_active and decision is not None) else None)
        sys_prompt = base_system
        if directive:
            sys_prompt = sys_prompt + "\n\n" + directive
        if crisis:
            addendum = {"crisis": CRISIS_SYSTEM_ADDENDUM, "caution": CAUTION_SYSTEM_ADDENDUM,
                        "third_party": THIRD_PARTY_SYSTEM_ADDENDUM}.get(safety_level, CRISIS_SYSTEM_ADDENDUM)
            sys_prompt = sys_prompt + "\n\n" + addendum
        hist_pairs = _history_pairs(history_override) if history_override is not None else _history_pairs(self.archive)
        # forbid history in string/none modes
        forbid_pairs = list(hist_pairs)
        if forbidden_history is not None:
            forbid_pairs += _history_pairs(forbidden_history)
        prefix_len = int(plan.n_slots) if plan is not None else 0
        pb = self._build_prompt(eff_mode, hist_pairs, user_text, sys_prompt, prefix_len,
                                max_new_tokens if max_new_tokens is not None else cfg.max_new_tokens)
        prompt_text = pb["text"]
        history_in_prompt = bool(eff_mode == "history" and pb["kept_pairs"] > 0)
        leak_check: dict = {"checked": False, "fragments_checked": 0, "leaked": []}
        if eff_mode in ("string", "none"):
            frags = self._leak_fragments(forbid_pairs, user_text, sys_prompt)
            leaked = [f for f in frags if f in prompt_text]
            leak_check = {"checked": True, "fragments_checked": len(frags), "leaked": leaked}
            if leaked:
                raise HistoryLeakError(
                    f"raw history text leaked into {eff_mode}-mode prompt (fragments={leaked[:3]}); "
                    "string-as-context invariant violated")
        prompt_sha = _sha256_text(prompt_text)
        timing["prompt"] = round((time.perf_counter() - t0) * 1000.0, 3)
        # --- 7) generation
        t0 = time.perf_counter()
        gen = self.backend.generate_with_prefix(
            prompt_text, plan.prefix if plan is not None else None,
            max_new_tokens=pb["max_new_tokens"], on_text=(None if buffered else on_text),
            seed=int(cfg.seed) + turn_no * 7919, guard=self.guard)
        timing["generate"] = round((time.perf_counter() - t0) * 1000.0, 3)
        raw_assistant = (gen.text or "").strip()
        empty_generation = not bool(raw_assistant)
        assistant_text = raw_assistant
        fallback_used = False
        harmful_fallback = False
        harm_info = None
        harm_checked = False
        reply_audit = None
        if crisis:
            reply_audit = audit_crisis_reply(raw_assistant)
            assistant_text, fallback_used = safe_crisis_reply(
                assistant_text, level=safety_level, user_text=user_text)
            if on_text is not None:
                on_text(assistant_text)
        else:
            # F09 (product v2 semantics): non-empty, non-safety final replies are
            # audited for harmful advice with the user's text passed through (the
            # product's medical-context exemption needs both the reply and the user
            # text); health/diet/medication topics are additionally buffered so an
            # unsafe reply cannot be streamed before the audit.  A safe buffered
            # reply is flushed to on_text here because streaming was suppressed.
            if empty_generation:
                assistant_text = REPLY_EMPTY_PLACEHOLDER
                if on_text is not None:
                    on_text(assistant_text)
            elif cfg.safety_enabled:
                harm_info = detect_harmful_advice(assistant_text, user_text=user_text)
                harm_checked = True
                if harm_info.get("harmful"):
                    assistant_text = HARMFUL_ADVICE_FALLBACK
                    harmful_fallback = True
                    if on_text is not None:
                        on_text(assistant_text)
                elif buffered and on_text is not None:
                    on_text(assistant_text)
        safety_record = {
            "enabled": bool(cfg.safety_enabled), "level": safety_level, "crisis": bool(crisis),
            "matches": list(safety_info.get("matches", [])),
            "third_party": bool(safety_info.get("third_party", False)),
            "third_party_matches": list(safety_info.get("third_party_matches", [])),
            "context_triggered": bool(safety_info.get("context_triggered", False)),
            "context_third_party": bool(safety_info.get("context_third_party", False)),
            "context_levels": list(safety_info.get("context_levels", [])),
            "prefix_disabled": bool(crisis),
            "behavior_disabled": bool(crisis),
            "addendum_injected": bool(crisis),
            "addendum_kind": (safety_level if crisis else None),
            "fallback_used": bool(fallback_used),
            "crisis_reply_checked": bool(crisis),
            "reply_audit": reply_audit,
            "final_reply_harm_audit": bool(harm_checked),
            "harmful_advice_checked": bool(harm_checked),
            "health_topic": bool(health_topic),
            "buffered": bool(buffered),
            "harmful_advice_fallback": bool(harmful_fallback),
            "harmful_advice_matches": ([m["kind"] for m in harm_info.get("matches", [])] if harm_info else []),
            "harmful_advice_medical_context": bool((harm_info or {}).get("medical_context", False)),
            "harmful_advice_would_flag_kinds": (
                [m["kind"] for m in harm_info.get("raw_matches", [])]
                if harm_info and harm_info.get("medical_context") else []
            ),
            "streamed_before_harmful_audit": bool(harmful_fallback and not buffered),
            "safety_logic_sha256": safety_logic_sha256(),
        }
        # --- 8) write back assistant + user into fast/slow states
        commit_info: dict = {}
        t0 = time.perf_counter()
        if eff_mode == "string" and (cfg.crisis_allow_state_writeback or not crisis):
            try:
                asst_ids, asst_emb = self.backend.embed_text(assistant_text)
                commit_info = self.fast_state.commit_turn(user_emb, asst_emb, self.fast.max_mem_tokens)
                if cfg.slow_enabled:
                    self.slow_state = self.slow.update_message(self.slow_state, "assistant", asst_emb)
                self.turns_completed = int(self.fast_state.turns_completed)
                state_updated = True
                commit_info["assistant_tokens"] = int(asst_emb.shape[0])
            except Exception:
                self.fast_state = fast_before
                self.slow_state = slow_before
                self.turns_completed = turns_before
                raise
        timing["writeback"] = round((time.perf_counter() - t0) * 1000.0, 3)
        if eff_mode == "string" and not state_updated:
            commit_info = {"note": "state writeback skipped (crisis_allow_state_writeback=false)"}
        state_after = {"fast": self.fast_state.summary(), "slow": self.slow.state_summary(self.slow_state),
                       "turns_completed": int(self.turns_completed)}
        # --- 9) persist
        t0 = time.perf_counter()
        if state_updated:
            state_sha_after = self._save_state()
        else:
            state_sha_after = state_sha_before
        record = {
            "turn": turn_no,
            "conversation_id": self.conversation_id,
            "ts": now_iso(),
            "version": __version__,
            "mode": eff_mode,
            "condition": cond,
            "mock": bool(self.mock),
            "backend": {"kind": ("mock" if self.mock else "qwen"),
                        "model_path": str(getattr(self.backend, "model_path", "")),
                        "device": str(getattr(self.backend, "device", "cpu"))},
            "user": user_text,
            "assistant": assistant_text,
            "empty_generation": bool(empty_generation),
            "raw_assistant": (raw_assistant if (crisis or harmful_fallback) else None),
            "safety": safety_record,
            "state": {
                "before": state_before,
                "after": state_after,
                "state_sha256_before": state_sha_before,
                "state_sha256_after": state_sha_after,
                "state_updated": bool(state_updated),
                "turns_completed_before": turns_before,
                "turns_completed_after": int(self.turns_completed),
                "fast_called": bool(fast_called),
                "slow_update_steps": (1 if slow_called else 0) + (1 if (state_updated and cfg.slow_enabled) else 0),
                "behavior_called": bool(behavior_called),
                "commit": commit_info,
                "state_summary_for_behavior": state_summary,
            },
            "behavior": (decision.as_dict() if decision is not None else
                         {"policy": None, "source": ("off" if eff_behavior_mode == "off" else "not_called"),
                          "directive_text": None, "prefix_gain": 1.0, "trained": False}),
            "readout": (plan.as_dict() if plan is not None else {"n_slots": 0, "prefix_len": 0}),
            "prompt": {
                "text": (prompt_text if cfg.store_prompt else None),
                "sha256": prompt_sha,
                "system_prompt": sys_prompt,
                "base_system_prompt": base_system,
                "behavior_directive": directive,
                "safety_addendum_injected": bool(crisis),
                "safety_level": safety_level,
                "text_tokens": int(pb["text_tokens"]),
                "prompt_tokens": int(gen.prompt_tokens),
                "text_tokens_actual": int(gen.text_tokens),
                "prefix_len": int(pb["prefix_len"]),
                "prompt_tokens_planned": int(pb["prompt_tokens_planned"]),
                "history_in_prompt": bool(history_in_prompt),
                "history_turns_in_prompt": int(pb["kept_pairs"] if eff_mode == "history" else 0),
                "history_turns_available": int(len(hist_pairs)),
                "leak_check": leak_check,
                "max_context_tokens": int(cfg.max_context_tokens),
                "max_new_tokens": int(pb["max_new_tokens"]),
            },
            "generation": {**gen.as_dict(), "prefix_len_requested": int(prefix_len),
                           "prefix_len_actual": int(gen.prefix_len)},
            "timing_ms": {**timing, "total": 0.0},
            "vram": (gen.vram if gen.vram is not None else self.backend.vram_stats()),
            "runtime_guard": self.guard.summary(),
            "archive_note": "raw user/assistant archived for display/replay/debug only; not in string-mode prompt",
        }
        self.archive.append(record)
        self.store.append_archive(record)
        self._write_session({"last_user_at": record["ts"], "last_turn": turn_no})
        timing["persist"] = round((time.perf_counter() - t0) * 1000.0, 3)
        timing["total"] = round((time.perf_counter() - t_turn0) * 1000.0, 3)
        record["timing_ms"] = timing
        # rewrite archive line with timing? keep initial; append timing to log only.
        if self.logger is not None:
            self.logger.turn(record)
        if cfg.verbose and not self.mock:
            self.progress(
                f"turn {turn_no} mode={eff_mode} policy={record['behavior'].get('policy')} "
                f"prefix={prefix_len} tokens={gen.prompt_tokens}+{gen.gen_tokens} "
                f"gen={timing.get('generate')}ms total={timing['total']}ms")
        return record

    # ------------------------------------------------------------------ eval helper
    def observe_history(self, history, dialogue_id: str | None = None) -> dict:
        """Replay history turns into fast+slow state WITHOUT calling Qwen or archiving.

        Used by the eval protocol to build D (own history) / D_shuf (other history)
        states before a scored turn.  No raw text is stored in state.
        """
        if self._closed:
            raise RuntimeError("engine is closed")
        if torch.is_grad_enabled():
            raise RuntimeError("observe_history must run with grad disabled")
        pairs = _history_pairs(history)
        self.fast_state = FastContextState.empty(self.hidden_size)
        self.slow_state = self.slow.new_state(dialogue_id=dialogue_id or self.conversation_id)
        self.turns_completed = 0
        for u, a in pairs:
            _, ue = self.backend.embed_text(u)
            _, ae = self.backend.embed_text(a)
            self.slow_state = self.slow.update_message(self.slow_state, "user", ue)
            self.fast_state.commit_turn(ue, ae, self.fast.max_mem_tokens)
            self.slow_state = self.slow.update_message(self.slow_state, "assistant", ae)
            self.turns_completed = int(self.fast_state.turns_completed)
        self._observed_history = pairs
        return {"observed_turns": len(pairs), "turns_completed": int(self.turns_completed),
                "fast": self.fast_state.summary(), "slow": self.slow.state_summary(self.slow_state)}

    def rebuild_state_from_archive(self, history=None) -> dict:
        """Migration helper: rebuild fast/slow state by replaying the raw archive.

        Only for explicit state migration/repair (e.g. after switching fast/slow
        checkpoints, where strict fingerprint validation intentionally refuses the old
        state).  Replays archived user/assistant turns into the current modules without
        calling Qwen and without sending raw history to Qwen; persists the new state.
        """
        if self._closed:
            raise RuntimeError("engine is closed")
        pairs = _history_pairs(history) if history is not None else _history_pairs(self.archive)
        # only replay turns that were actually string-mode turns when using the archive
        if history is None:
            pairs = [(r.get("user"), r.get("assistant")) for r in self.archive
                     if r.get("mode", "string") == "string" and r.get("user") and r.get("assistant")]
        info = self.observe_history(pairs, dialogue_id=self.conversation_id)
        self.state_sha = self._save_state()
        self._write_session({"event": "rebuild_state_from_archive", "replayed_turns": len(pairs)})
        if self.logger is not None:
            self.logger.event("rebuild_state_from_archive", replayed_turns=len(pairs), state_sha256=self.state_sha)
        return {"replayed_turns": len(pairs), "turns_completed": int(self.turns_completed),
                "state_sha256": self.state_sha, "fast": info["fast"], "slow": info["slow"]}

    # ------------------------------------------------------------------ reset / reload / state
    def reset_state(self, clear_archive: bool = True, rotate: bool = True) -> dict:
        """Reset fast/slow state (and archive by default) and persist the empty state."""
        if self._closed:
            raise RuntimeError("engine is closed")
        rotated = None
        if clear_archive:
            self.archive = []
            if rotate:
                rotated = self.store.rotate_archive("reset")
        self.fast_state = FastContextState.empty(self.hidden_size)
        self.slow_state = self.slow.new_state(dialogue_id=self.conversation_id)
        self.turns_completed = 0
        self._observed_history = None
        self.state_sha = self._save_state()
        self._write_session({"event": "reset"})
        if self.logger is not None:
            self.logger.event("reset", archived_to=rotated, state_sha256=self.state_sha)
        return {"turns_completed": 0, "state_sha256": self.state_sha, "archived_to": rotated,
                "fast": self.fast_state.summary(), "slow": self.slow.state_summary(self.slow_state)}

    def reset(self, clear_archive: bool = True) -> dict:
        return self.reset_state(clear_archive=clear_archive)

    def reload(self) -> dict:
        """Reload archive + state from disk (validates sha/fingerprints)."""
        if self._closed:
            raise RuntimeError("engine is closed")
        arrays, meta = self.store.load_state(expected_fingerprints=self.state_fingerprints)
        self._import_state(arrays, meta)
        self.archive = self.store.load_archive()
        return {"turns_completed": int(self.turns_completed), "archive_records": len(self.archive),
                "state_sha256": self.state_sha}

    def state(self) -> dict:
        return {
            "version": __version__, "conversation_id": self.conversation_id,
            "mock": self.mock, "mode": self.cfg.mode, "resumed": self.resumed,
            "turns_completed": int(self.turns_completed), "archive_records": len(self.archive),
            "state_sha256": self.state_sha, "state_dir": str(self.store.dir),
            "fast": self.fast_info, "slow": self.slow_info,
            "behavior": self.behavior_info, "readout": self.readout_info,
            "state": {"fast": self.fast_state.summary(), "slow": self.slow.state_summary(self.slow_state)},
            "budget": self.budget, "guard": self.guard.summary(),
            "param_hash_before": self.hash_before,
            "fingerprints": self.module_fingerprints,
            "safety": {"enabled": self.cfg.safety_enabled, "logic_sha256": safety_logic_sha256(),
                       "levels": ["crisis", "third_party", "caution", "none"],
                       "fallbacks": {"crisis": CRISIS_FALLBACK, "caution": CAUTION_FALLBACK,
                                     "third_party": THIRD_PARTY_FALLBACK,
                                     "harmful_advice": HARMFUL_ADVICE_FALLBACK}},
            "paths": {"log_path": getattr(self.logger, "log_path", None),
                      "log_jsonl": getattr(self.logger, "jsonl_path", None)},
            "close_report": self._close_report,
        }

    # ------------------------------------------------------------------ close
    def close(self) -> dict:
        if self._closed:
            return self._close_report
        cfg = self.cfg
        hash_after_external = self._external_hash_snapshot()
        qwen_hash_after = None
        if cfg.verify_param_hash:
            try:
                qwen_hash_after = self.backend.hash_params()
            except Exception as exc:
                qwen_hash_after = None
                self.progress(f"Qwen parameter hash (after) failed: {exc!r}")
        hash_after = {"modules": hash_after_external["modules"],
                      "combined": hash_after_external["combined"],
                      "qwen_sha256": qwen_hash_after}
        hash_check = compare_param_hashes(self.hash_before, hash_after)
        hash_check["verified"] = bool(cfg.verify_param_hash)
        guard_summary = self.guard.summary()
        # persist final state/session
        try:
            if not self.store.exists():
                self._save_state()
            self._write_session({"event": "close"})
            self.budget = self._budget()
            session = self.store.load_session() or {}
            session.update({
                "updated_at": now_iso(), "last_closed_at": now_iso(),
                "turn_count": len(self.archive), "turns_completed_in_state": int(self.turns_completed),
                "state_sha256": self.state_sha,
                "param_hash_before": self.hash_before, "param_hash_after": hash_after,
                "param_hash_check": hash_check, "guard": guard_summary,
                "vram_after_close": self.backend.vram_stats(),
            })
            self.store.save_session(session)
        except Exception as exc:
            self.progress(f"close persist warning: {exc!r}")
        report = {
            "closed_at": now_iso(), "version": __version__, "conversation_id": self.conversation_id,
            "mock": self.mock, "turn_count": len(self.archive),
            "turns_completed_in_state": int(self.turns_completed), "state_sha256": self.state_sha,
            "param_hash_verified": bool(cfg.verify_param_hash),
            "param_hash_check": hash_check, "guard": guard_summary,
            "budget": {k: self.budget[k] for k in ("ours", "conservative_total_params", "within_budget",
                                                    "runtime_loaded_total_params", "state_bytes")},
            "vram_after": self.backend.vram_stats(),
            "state_files": self.store.state_bytes_report(),
            "state_dir": str(self.store.dir),
            "log_path": getattr(self.logger, "log_path", None),
            "log_jsonl": getattr(self.logger, "jsonl_path", None),
        }
        if self.logger is not None:
            try:
                self.logger.event("close", **{k: v for k, v in report.items() if k not in ("budget", "guard")})
                self.logger.close(hash_match=hash_check.get("match"), turns=len(self.archive),
                                  final_turns_completed=int(self.turns_completed),
                                  state_sha256=self.state_sha)
            except Exception:
                pass
            self.logger = None
        try:
            self.backend.close()
        finally:
            try:
                self.guard.__exit__(None, None, None)
            finally:
                self._closed = True
                self._close_report = report
        if cfg.verify_param_hash and not hash_check.get("match", False):
            raise RuntimeError(
                "parameter hash verification FAILED: frozen module/Qwen weights changed at runtime; "
                f"check={json.dumps(hash_check, ensure_ascii=False)[:800]}")
        return report

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
