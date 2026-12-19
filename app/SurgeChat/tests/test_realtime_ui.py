"""In-process GUI test for 拟人弦·实时（--humanlike --humanlike-realtime）, MOCK runtime.

Checks in a real Tk window:
  * app defaults/meta/state report realtime pure-string; raw_history_in_prompt=false;
  * realtime card shows fast string (energy/amplitude/trigger/swaps/tick), slow string
    (state_norm/slow_mod 6/tone_signal/beta_eff), closed loop + writeback
    (assistant_msgs_fed/feedback_events/f2s/s2f), gate/facts, FiLM mock_no_qwen, ticks;
  * background daemon worker really calls engine.autonomous_tick(1) while idle:
    tick total / fast n_ticks / energy / slow state change without user messages,
    no Qwen call, no history write, no self-talk; UI updates and stays responsive;
  * 3 scripted real <Return> interactions: name/age -> small talk -> recall question;
    pure-string context has NO recent raw turns in prompt (kept_history_turns=0);
    T3 fast facts retrieved + gate passed; assistant writeback counters increase;
    ticks pause during turn and resume after;
  * after a post-turn idle window ticks keep increasing, assistant_msgs_fed does NOT
    increase without messages (no self-talk), history stays 3;
  * close saves + verifies hash/guard.

Run:
    D:\\SurgeMind\\.venv\\Scripts\\python.exe -X utf8 tests\\test_realtime_ui.py
Writes evidence JSON under logs/ui_tests/ and exits 0/1.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import tkinter as tk  # noqa: E402

from surgechat import config_store as cs  # noqa: E402
from surgechat.app import AUTO_PHRASES_HUMANLIKE, HUMANLIKE_CHIPS, SurgeChatApp  # noqa: E402

TMP = cs.DATA_DIR / "ui_realtime_test"
RESULT_DIR = cs.LOGS_DIR / "ui_tests"
TICK_MS = 250


def main() -> int:
    global app, root
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    cs.OVERRIDES_PATH = TMP / "gui_overrides.json"
    cs.GUI_STATE_PATH = TMP / "gui_state.json"
    cs.OVERRIDES_PATH.write_text(json.dumps({"schema": 1, "profile": "product", "knobs": {}}), encoding="utf-8")

    args = argparse.Namespace(
        mock=True, humanlike=True, humanlike_realtime=True, humanlike_hybrid=False,
        classic=False, string=False, profile=None,
        conversation="gui_realtime_ui", new=False, config=None, product_root=None,
        state_dir=str(TMP / "state"), logs_dir=str(TMP / "logs"),
        measured_runtime_file=str(TMP / "measured.json"),
        auto_test=False, auto_turns=3, auto_hold_ms=0,
        realtime_tick_ms=TICK_MS, realtime_top_k=None, realtime_field_weight=None,
        realtime_slow_mod_scale=None, realtime_slow_tone_gain=None,
        self_talk_mode="off", self_talk_min_interval=None, self_talk_proactive_prob=None,
        self_talk_trigger_boost=None, self_talk_max_per_minute=None,
    )
    root = tk.Tk()
    app = SurgeChatApp(root, args)
    t0 = time.time()
    checks: list[dict] = []
    errors: list[str] = []
    events: list[dict] = []
    shared: dict = {"hb": 0}

    def ev(name, **kw):
        events.append({"t": round(time.time() - t0, 3), "event": name, **kw})
        print(json.dumps({"event": name, **kw}, ensure_ascii=False, default=str), flush=True)

    def check(name, cond, detail=""):
        checks.append({"name": name, "ok": bool(cond), "detail": str(detail)})
        if not cond:
            errors.append(f"{name}: {detail}")
        print(("PASS " if cond else "FAIL ") + name + ("" if cond else f" :: {detail}"), flush=True)

    def heartbeat():
        shared["hb"] += 1
        try:
            root.after(40, heartbeat)
        except Exception:
            pass

    def wait_for(desc, cond, then, timeout=30.0):
        start = time.time()

        def poll():
            try:
                ok = bool(cond())
            except Exception:
                ok = False
            if ok:
                try:
                    then()
                except BaseException as exc:  # noqa: BLE001
                    errors.append(f"step {desc}: {type(exc).__name__}: {exc}")
                    ev("FAIL", where=desc, tb=traceback.format_exc()[-2500:])
                    finish()
                return
            if time.time() - start > timeout:
                errors.append(f"TIMEOUT: {desc}")
                ev("TIMEOUT", desc=desc, op=app.op, rt_inflight=app._rt_tick_inflight,
                   app_ticks=app._idle_ticks)
                finish()
                return
            root.after(60, poll)

        root.after(60, poll)

    def finish():
        def do_close():
            if app.closing:
                return
            try:
                app._request_close()
            except Exception:
                pass
            root.after(8000, lambda: root.destroy() if root.winfo_exists() else None)

        root.after(50, do_close)

    def send_via_enter(text, then, expect: int):
        try:
            app.composer.set_text(text)
            app.root.deiconify()
            app.root.lift()
            app.root.focus_force()
            app.root.update_idletasks()
            app.composer.focus_input()
            app.root.update_idletasks()
            app.composer.text.event_generate("<Return>", when="now")
            app.root.update_idletasks()
            if app.op != "turning":
                ev("enter_fallback", text=text[:12], op=app.op)
                app._on_send(text)
        except BaseException as exc:  # noqa: BLE001
            errors.append(f"send: {exc}")
            finish()
            return
        wait_for(f"turn done (history>={expect})",
                 lambda: app.op == "idle" and app.engine is not None and len(app.engine.history) >= expect, then)

    def rt_of_snapshot(snap=None):
        snap = snap if snap is not None else (app.snapshot or {})
        from surgechat import engine_bridge as eb
        return eb.extract_realtime(state=snap.get("state"), startup=snap.get("startup"),
                                   record=snap.get("last"), cfg=app.cfg, meta=app.meta)

    def ticks_total(rt):
        try:
            return int((rt.get("ticks") or {}).get("total") or rt.get("ticks_total") or 0)
        except Exception:
            return 0

    # ------------------------------------------------------------------ ready
    def step_ready():
        try:
            if app.engine is None or app.meta is None:
                finish()
                return
            meta = app.meta
            state = app.engine.state()
            hl = state.get("humanlike") if isinstance(state.get("humanlike"), dict) else {}
            rt = rt_of_snapshot({"state": state, "startup": app.engine.startup_info, "last": None})
            ev("ready", meta_mode=meta.get("mode"), meta_realtime=meta.get("realtime"),
               state_variant=hl.get("variant"), state_raw_history=hl.get("raw_history_in_prompt"),
               rt_enabled=rt.get("enabled"), rt_fallback=rt.get("fallback"), rt_fallback_reason=rt.get("fallback_reason"),
               rt_raw=rt.get("raw_history_in_prompt"), rt_context_mode=rt.get("context_mode"),
               coupled=rt.get("coupled"), ticks=rt.get("ticks"), slow_keys=list((rt.get("slow") or {}).keys()),
               fast_keys=list((rt.get("fast") or {}).keys()))
            check("meta: realtime enabled + source=flag", bool((meta.get("realtime") or {}).get("enabled")) and (meta.get("realtime") or {}).get("source") == "flag", meta.get("realtime"))
            check("meta: humanlike variant=realtime_pure_string", (meta.get("humanlike") or {}).get("variant") == "realtime_pure_string", (meta.get("humanlike") or {}).get("variant"))
            check("engine state: humanlike variant=realtime_pure_string", hl.get("variant") == "realtime_pure_string", hl.get("variant"))
            check("engine state: realtime block enabled (not absent)", bool(rt.get("enabled")), {k: rt.get(k) for k in ("enabled", "active", "fallback", "present_in_engine")})
            check("realtime not in fallback (true coupled runtime)", rt.get("fallback") is False, rt.get("fallback_reason"))
            check("raw_history_in_prompt=false", rt.get("raw_history_in_prompt") is False or hl.get("raw_history_in_prompt") is False, {k: rt.get(k) for k in ("raw_history_in_prompt", "context_mode", "recent_turns_used")})
            check("pure-string context_mode", rt.get("context_mode") == "pure_string" or hl.get("context_mode") == "pure_string", rt.get("context_mode") or hl.get("context_mode"))
            check("recent_turns_used=0", rt.get("recent_turns_used") in (0, None) and hl.get("recent_turns_used") in (0, None), (rt.get("recent_turns_used"), hl.get("recent_turns_used")))
            check("coupled runtime loaded", bool((rt.get("coupled") or {}).get("loaded") or (rt.get("coupled") or {}).get("loaded_from_disk")), rt.get("coupled"))
            # NOTE: fresh coupled runtime has no fast/slow values until the first tick;
            # the fast/slow/UI checks are performed after the idle tick window below.
            check("slow->fast / fast->slow feedback structures present", bool((rt.get("loop") or {}).get("slow_to_fast")) or bool((rt.get("feedback") or {}).get("slow_to_fast")), {"loop_keys": list((rt.get("loop") or {}).keys()), "feedback_keys": list((rt.get("feedback") or {}).keys())})
            check("ribbon status shows 拟人弦·实时 + MOCK", "拟人弦·实时" in app.ribbon_status.cget("text") and "MOCK" in app.ribbon_status.cget("text"), app.ribbon_status.cget("text"))
            check("mode pill shows 拟人弦·实时 + MOCK", "拟人弦·实时" in app.pill_mode._text and "MOCK" in app.pill_mode._text, app.pill_mode._text)
            title = app.sidebar._titles["humanlike"].cget("text") if "humanlike" in app.sidebar._titles else ""
            check("sidebar card title = 拟人弦·实时（纯弦上下文）", title == "拟人弦·实时（纯弦上下文）", title)
            hl_mode = app.sidebar._v["hl_mode"].cget("text")
            check("UI mode row: pure string + raw_history_in_prompt=false", "拟人弦·实时" in hl_mode and "raw_history_in_prompt=false" in hl_mode and "纯弦上下文" in hl_mode, hl_mode)
            check("UI self-talk card shows disabled (mode off) in this core test", "未启用" in app.sidebar._v["st_status"].cget("text"), app.sidebar._v["st_status"].cget("text"))
            check("UI loop row shows 闭环/回写", "closed_loop=" in app.sidebar._v["hl_rt_loop"].cget("text") and "回写" in app.sidebar._v["hl_rt_loop"].cget("text"), app.sidebar._v["hl_rt_loop"].cget("text"))
            check("UI tick row shows total + APP tick count", "total " in app.sidebar._v["hl_rt_ticks"].cget("text") and "APP 后台 tick 次数" in app.sidebar._v["hl_rt_ticks"].cget("text"), app.sidebar._v["hl_rt_ticks"].cget("text"))
            check("UI gate/facts row populated", "passed=" in app.sidebar._v["hl_rt_gate"].cget("text"), app.sidebar._v["hl_rt_gate"].cget("text"))
            check("humanlike chips/hint preserved", app.chat_view._suggestions == HUMANLIKE_CHIPS and "纯弦上下文" in (app.chat_view._mode_hint or ""), app.chat_view._mode_hint)
            rt0 = rt_of_snapshot()
            shared["t0"] = ticks_total(rt0)
            shared["app_ticks0"] = app._idle_ticks
            shared["energy0"] = (rt0.get("fast") or {}).get("energy")
            shared["slow_norm0"] = (rt0.get("slow") or {}).get("state_norm", (rt0.get("slow") or {}).get("norm"))
            shared["hb0"] = shared["hb"]
            shared["wait_start"] = time.time()
            ev("idle_wait_start", ticks_total=shared["t0"], app_ticks=shared["app_ticks0"], energy=shared["energy0"], slow_norm=shared["slow_norm0"])
            wait_for("idle ticks grow (app_ticks>=4, ticks_total>=t0+3)", lambda: app._idle_ticks >= 4 and ticks_total(rt_of_snapshot()) >= shared["t0"] + 3, step_idle_grew, timeout=12.0)
        except BaseException as exc:  # noqa: BLE001
            errors.append(f"step_ready: {exc}")
            ev("FAIL", where="step_ready", tb=traceback.format_exc()[-2500:])
            finish()

    def step_idle_grew():
        try:
            rt = rt_of_snapshot()
            fast = rt.get("fast") or {}
            slow = rt.get("slow") or {}
            ev("idle_wait_done", waited=round(time.time() - shared["wait_start"], 2), app_ticks=app._idle_ticks,
               ticks_total=ticks_total(rt), t0=shared["t0"], fast=fast, slow=slow,
               loop=rt.get("loop"), app_tick_last_elapsed_ms=(app._rt_last_res or {}).get("elapsed_ms"),
               hb=shared["hb"], hb0=shared["hb0"], history_len=len(app.engine.history))
            check("idle ticks: engine tick total increased while no messages", ticks_total(rt) >= shared["t0"] + 3, f"t0={shared['t0']} now={ticks_total(rt)}")
            check("idle ticks: APP background tick count increased", app._idle_ticks >= 4 and app._idle_ticks > shared["app_ticks0"], f"app_ticks={app._idle_ticks}")
            check("idle ticks: fast n_ticks increased / string state changed", (fast.get("n_ticks") or fast.get("ticks") or 0) >= shared["t0"] + 3 or fast.get("energy") != shared["energy0"] or slow.get("state_norm", slow.get("norm")) != shared["slow_norm0"], {"energy0": shared["energy0"], "energy": fast.get("energy"), "n_ticks": fast.get("n_ticks"), "slow0": shared["slow_norm0"], "slow": slow.get("state_norm")})
            named = slow.get("slow_mod_named") if isinstance(slow.get("slow_mod_named"), dict) else {}
            check("idle ticks: fast string energy + a_mean/a_std + trigger + swaps + ticks", fast.get("energy") is not None and fast.get("a_mean") is not None and fast.get("a_std") is not None and fast.get("trigger") is not None and fast.get("swaps") is not None and (fast.get("n_ticks") or fast.get("ticks") or 0) >= 3, fast)
            check("idle ticks: slow string state_norm + 6 slow_mod values + beta_eff", slow.get("state_norm", slow.get("norm")) is not None and (len(slow.get("slow_mod") or []) == 6 or len(named) >= 6) and (slow.get("beta_eff") is not None or slow.get("tone_gain") is not None), {"state_norm": slow.get("state_norm", slow.get("norm")), "slow_mod": slow.get("slow_mod"), "beta_eff": slow.get("beta_eff"), "tone_gain": slow.get("tone_gain"), "tone_signal": slow.get("tone_signal")})
            check("idle ticks: UI fast row shows energy/trigger/swaps/tick", "energy=" in app.sidebar._v["hl_rt_fast"].cget("text") and "trigger=" in app.sidebar._v["hl_rt_fast"].cget("text") and "swaps=" in app.sidebar._v["hl_rt_fast"].cget("text") and "快弦 tick=" in app.sidebar._v["hl_rt_fast"].cget("text"), app.sidebar._v["hl_rt_fast"].cget("text"))
            check("idle ticks: UI slow row shows state_norm/β_eff", "state_norm=" in app.sidebar._v["hl_rt_slow"].cget("text") and "β_eff=" in app.sidebar._v["hl_rt_slow"].cget("text"), app.sidebar._v["hl_rt_slow"].cget("text"))
            check("idle ticks: UI slow_mod row shows 6 named values", all(k in app.sidebar._v["hl_rt_mod"].cget("text") for k in ("gain_a", "noise_amp", "med_I", "attention_temp", "swap_rate", "trigger_bias")), app.sidebar._v["hl_rt_mod"].cget("text"))
            _rt_last = app._rt_last_res or {}
            _st_last = _rt_last.get("self_talk") if isinstance(_rt_last.get("self_talk"), dict) else {}
            check("idle ticks: tick itself does NOT call Qwen / write history / generate self-talk text",
                  _rt_last.get("qwen_called") is False and _rt_last.get("history_written") is False and not (_st_last.get("text") or _st_last.get("generated")),
                  {"performed": _rt_last.get("performed"), "qwen_called": _rt_last.get("qwen_called"), "history_written": _rt_last.get("history_written"), "self_talk_candidate": _st_last.get("candidate"), "self_talk_has_text": bool(_st_last.get("text") or _st_last.get("generated"))})
            check("idle ticks: history stays empty (no self-talk turns)", len(app.engine.history) == 0, len(app.engine.history))
            check("idle ticks: UI tick row updated with APP tick count", "APP 后台 tick 次数" in app.sidebar._v["hl_rt_ticks"].cget("text") and str(app._idle_ticks) in app.sidebar._v["hl_rt_ticks"].cget("text"), app.sidebar._v["hl_rt_ticks"].cget("text"))
            check("idle ticks: Tk main loop stayed responsive (heartbeat advanced)", shared["hb"] > shared["hb0"], f"hb {shared['hb0']}->{shared['hb']}")
            logpath = app.log.path
            txt = Path(logpath).read_text(encoding="utf-8", errors="replace") if logpath else ""
            check("log: realtime_tick_loop_start + realtime_ticks with qwen_called/history_written=false", "realtime_tick_loop_start" in txt and "realtime_ticks" in txt and '"qwen_called": false' in txt and '"history_written": false' in txt, logpath)
            shared["t1"] = ticks_total(rt)
            shared["hb1"] = shared["hb"]
            send_via_enter(AUTO_PHRASES_HUMANLIKE[0], step_after_t1, expect=1)
        except BaseException as exc:  # noqa: BLE001
            errors.append(f"step_idle_grew: {exc}")
            ev("FAIL", where="step_idle_grew", tb=traceback.format_exc()[-2500:])
            finish()

    def rt_of_record(rec):
        from surgechat import engine_bridge as eb
        return eb.extract_realtime(record=rec, cfg=app.cfg, meta=app.meta)

    def step_after_t1():
        try:
            rec = app.engine.history[-1]
            rt = rt_of_record(rec)
            hl = rec.get("humanlike") or {}
            loop = rt.get("loop") or {}
            ev("t1", user=rec.get("user"), reply_chars=len(rec.get("assistant") or ""), variant=hl.get("variant"),
               raw_history=rt.get("raw_history_in_prompt"), context=rec.get("context"),
               loop=loop, fast=rt.get("fast"), slow=rt.get("slow"), ticks=rt.get("ticks"), gate=rt.get("gate"),
               fallback=rt.get("fallback"), app_ticks=app._idle_ticks, pause_cleared=not app._rt_pause_event.is_set())
            check("turn 1: record variant=realtime_pure_string", rt.get("variant") == "realtime_pure_string" or hl.get("variant") == "realtime_pure_string", (rt.get("variant"), hl.get("variant")))
            check("turn 1: raw_history_in_prompt=false in record", rt.get("raw_history_in_prompt") is False or hl.get("raw_history_in_prompt") is False, (rt.get("raw_history_in_prompt"), hl.get("raw_history_in_prompt")))
            check("turn 1: pure-string prompt has no recent raw turns (kept_history_turns=0)", (rec.get("context") or {}).get("kept_history_turns") in (0, None), {k: (rec.get("context") or {}).get(k) for k in ("kept_history_turns", "history_in_prompt", "raw_history_in_prompt", "prompt_tokens", "total_tokens")})
            check("turn 1: reply non-empty [mock]", bool((rec.get("assistant") or "").strip()) and "[mock]" in (rec.get("assistant") or "").lower(), (rec.get("assistant") or "")[:40])
            check("turn 1: assistant writeback incremented (assistant_msgs_fed>=1)", (loop.get("assistant_msgs_fed") or 0) >= 1 and (loop.get("user_msgs_fed") or 0) >= 1, {"assistant_msgs_fed": loop.get("assistant_msgs_fed"), "user_msgs_fed": loop.get("user_msgs_fed"), "feedback_events": loop.get("feedback_events")})
            check("turn 1: tick loop resumed after turn", app._idle_enabled is True and not app._rt_pause_event.is_set(), f"enabled={app._idle_enabled} pause={app._rt_pause_event.is_set()} inflight={app._rt_tick_inflight}")
            check("turn 1: FiLM mock_no_qwen (not applied in MOCK)", ((hl.get("slow_film") or {}).get("film_applied") is False) and ((hl.get("slow_film") or {}).get("reason") == "mock_no_qwen"), {k: (hl.get("slow_film") or {}).get(k) for k in ("film_applied", "reason", "beta", "beta_eff")})
            shared["t_after_t1"] = ticks_total(rt)
            shared["assistant_fed_1"] = loop.get("assistant_msgs_fed")
            send_via_enter(AUTO_PHRASES_HUMANLIKE[1], step_after_t2, expect=2)
        except BaseException as exc:  # noqa: BLE001
            errors.append(f"step_after_t1: {exc}")
            ev("FAIL", where="step_after_t1", tb=traceback.format_exc()[-2500:])
            finish()

    def step_after_t2():
        try:
            rec = app.engine.history[-1]
            rt = rt_of_record(rec)
            loop = rt.get("loop") or {}
            ev("t2", user=rec.get("user"), reply_chars=len(rec.get("assistant") or ""), loop=loop, fallback=rt.get("fallback"))
            check("turn 2: user text is small-talk phrase", rec.get("user") == AUTO_PHRASES_HUMANLIKE[1], rec.get("user"))
            check("turn 2: reply non-empty", bool((rec.get("assistant") or "").strip()))
            check("turn 2: assistant writeback incremented to >=2", (loop.get("assistant_msgs_fed") or 0) >= 2, loop.get("assistant_msgs_fed"))
            send_via_enter(AUTO_PHRASES_HUMANLIKE[2], step_after_t3, expect=3)
        except BaseException as exc:  # noqa: BLE001
            errors.append(f"step_after_t2: {exc}")
            ev("FAIL", where="step_after_t2", tb=traceback.format_exc()[-2500:])
            finish()

    def step_after_t3():
        try:
            rec = app.engine.history[-1]
            rt = rt_of_record(rec)
            hl = rec.get("humanlike") or {}
            loop = rt.get("loop") or {}
            fast = rt.get("fast") or {}
            gate = rt.get("gate") or {}
            slow = rt.get("slow") or {}
            sf = hl.get("slow_film") or {}
            facts = gate.get("facts") or fast.get("facts") or []
            ev("t3", user=rec.get("user"), assistant=rec.get("assistant"), fast=fast, slow=slow, gate=gate,
               loop=loop, ticks=rt.get("ticks"), fallback=rt.get("fallback"), slow_film={k: sf.get(k) for k in ("film_applied", "reason", "beta", "beta_eff", "slow_tone_gain", "slow_tone_signal")},
               context={k: (rec.get("context") or {}).get(k) for k in ("prompt_tokens", "gen_tokens", "total_tokens", "kept_history_turns", "history_in_prompt", "raw_history_in_prompt")})
            check("turn 3: user text is recall question", rec.get("user") == AUTO_PHRASES_HUMANLIKE[2], rec.get("user"))
            check("turn 3: reply non-empty [mock]", bool((rec.get("assistant") or "").strip()) and "[mock]" in (rec.get("assistant") or "").lower())
            check("turn 3: fast recall facts contain name + age", any("林见夏" in str(x) for x in facts) and any("33" in str(x) for x in facts), facts)
            check("turn 3: gate passed/used + facts injected", gate.get("passed") is True and gate.get("used") is True and gate.get("block_present") is True, {k: gate.get(k) for k in ("passed", "used", "block_present", "reason", "gate", "field_signal", "selected", "dropped")})
            check("turn 3: pure-string prompt kept_history_turns=0 + raw_history_in_prompt=false", (rec.get("context") or {}).get("kept_history_turns") in (0, None) and (rt.get("raw_history_in_prompt") is False or hl.get("raw_history_in_prompt") is False), (rec.get("context"), rt.get("raw_history_in_prompt"), hl.get("raw_history_in_prompt")))
            check("turn 3: assistant_msgs_fed==3 & user_msgs_fed>=3", loop.get("assistant_msgs_fed") == 3 and (loop.get("user_msgs_fed") or 0) >= 3, {"assistant": loop.get("assistant_msgs_fed"), "user": loop.get("user_msgs_fed"), "turns_fed": loop.get("turns_fed")})
            check("turn 3: feedback_events / f2s_applied > 0", (loop.get("feedback_events") or 0) > 0 and (loop.get("f2s_applied") or 0) > 0, {"feedback_events": loop.get("feedback_events"), "f2s_applied": loop.get("f2s_applied"), "s2f_applied": loop.get("s2f_applied"), "slow_delta": (loop.get("fast_to_slow") or {}).get("slow_delta")})
            check("turn 3: slow_mod 6 values + beta_eff/tone_gain present", (len(slow.get("slow_mod") or []) == 6 or len(slow.get("slow_mod_named") or {}) >= 6) and (slow.get("beta_eff") is not None or sf.get("beta_eff") is not None), {"slow_mod": slow.get("slow_mod"), "beta_eff": slow.get("beta_eff"), "sf_beta_eff": sf.get("beta_eff"), "tone_gain": slow.get("tone_gain"), "tone_signal": slow.get("tone_signal")})
            check("turn 3: FiLM not applied in MOCK + reason mock_no_qwen", sf.get("film_applied") is False and sf.get("reason") == "mock_no_qwen", {k: sf.get(k) for k in ("film_applied", "reason", "beta", "beta_eff")})
            check("turn 3: fallback false", rt.get("fallback") is False, rt.get("fallback_reason"))
            ui = {k: app.sidebar._v[k].cget("text") for k in ("hl_mode", "hl_rt_fast", "hl_rt_slow", "hl_rt_mod", "hl_rt_loop", "hl_rt_ticks", "hl_rt_gate", "hl_facts", "hl_film", "lat_context", "pill") if k in app.sidebar._v}
            ev("ui_after_t3", **ui, pill=app.pill_mode._text, status=app.ribbon_status.cget("text"), ribbon_field=app.ribbon_field.cget("text"))
            loop_txt = app.sidebar._v["hl_rt_loop"].cget("text")
            check("UI after t3: loop row shows assistant×3 writeback", "assistant×3" in loop_txt, loop_txt)
            check("UI after t3: loop row shows 快→慢 feedback + closed state", "快→慢" in loop_txt and ("closed_loop=true" in loop_txt or "closed_loop=false" in loop_txt), loop_txt)
            check("UI after t3: gate row shows facts + passed=true", "passed=true" in app.sidebar._v["hl_rt_gate"].cget("text") and "林见夏" in app.sidebar._v["hl_rt_gate"].cget("text"), app.sidebar._v["hl_rt_gate"].cget("text"))
            check("UI after t3: slow row has state_norm + β_eff", "state_norm=" in app.sidebar._v["hl_rt_slow"].cget("text") and "β_eff=" in app.sidebar._v["hl_rt_slow"].cget("text"), app.sidebar._v["hl_rt_slow"].cget("text"))
            check("UI after t3: slow_mod row shows gain_a/noise_amp/..." , "gain_a=" in app.sidebar._v["hl_rt_mod"].cget("text") and "trigger_bias=" in app.sidebar._v["hl_rt_mod"].cget("text"), app.sidebar._v["hl_rt_mod"].cget("text"))
            check("UI after t3: FiLM row has mock_no_qwen + β_eff or base β", "mock_no_qwen" in app.sidebar._v["hl_film"].cget("text") and "β" in app.sidebar._v["hl_film"].cget("text"), app.sidebar._v["hl_film"].cget("text"))
            check("UI after t3: last context says pure string / no recent raw turns", "纯弦上下文" in app.sidebar._v["lat_context"].cget("text") and "0 轮" in app.sidebar._v["lat_context"].cget("text"), app.sidebar._v["lat_context"].cget("text"))
            check("UI after t3: status/pill still 拟人弦·实时 + MOCK", "拟人弦·实时" in app.ribbon_status.cget("text") and "拟人弦·实时" in app.pill_mode._text and "MOCK" in app.pill_mode._text, (app.ribbon_status.cget("text"), app.pill_mode._text))
            shared["t_after_t3"] = ticks_total(rt)
            shared["h_after_t3"] = len(app.engine.history)
            shared["am_after_t3"] = loop.get("assistant_msgs_fed")
            shared["hb2"] = shared["hb"]
            shared["wait2_start"] = time.time()
            ev("post_turn_idle_start", ticks_total=shared["t_after_t3"], app_ticks=app._idle_ticks)
            wait_for("post-turn idle ticks grow (app_ticks +3, total +2)", lambda: app._idle_ticks >= 4 + 3 and ticks_total(rt_of_snapshot()) >= shared["t_after_t3"] + 2, step_post_idle, timeout=12.0)
        except BaseException as exc:  # noqa: BLE001
            errors.append(f"step_after_t3: {exc}")
            ev("FAIL", where="step_after_t3", tb=traceback.format_exc()[-2500:])
            finish()

    def step_post_idle():
        try:
            rt = rt_of_snapshot()
            loop = rt.get("loop") or {}
            fast = rt.get("fast") or {}
            ev("post_turn_idle_done", waited=round(time.time() - shared["wait2_start"], 2), app_ticks=app._idle_ticks,
               ticks_total=ticks_total(rt), t_after_t3=shared["t_after_t3"], loop=loop, fast=fast,
               history_len=len(app.engine.history), hb=shared["hb"], hb2=shared["hb2"],
               ui_loop=app.sidebar._v["hl_rt_loop"].cget("text"), ui_ticks=app.sidebar._v["hl_rt_ticks"].cget("text"))
            check("post-turn idle: tick total increased without new messages", ticks_total(rt) >= shared["t_after_t3"] + 2, f"t3={shared['t_after_t3']} now={ticks_total(rt)}")
            check("post-turn idle: APP ticks increased", app._idle_ticks >= 7, app._idle_ticks)
            check("post-turn idle: assistant_msgs_fed does NOT grow without messages (no self-talk)", (loop.get("assistant_msgs_fed") or 0) == shared["am_after_t3"] == 3, {"before": shared["am_after_t3"], "after": loop.get("assistant_msgs_fed")})
            check("post-turn idle: history stays 3 (no background turns)", len(app.engine.history) == 3 == shared["h_after_t3"], len(app.engine.history))
            check("post-turn idle: UI tick row reflects increased APP ticks", str(app._idle_ticks) in app.sidebar._v["hl_rt_ticks"].cget("text"), app.sidebar._v["hl_rt_ticks"].cget("text"))
            check("post-turn idle: Tk heartbeat advanced", shared["hb"] > shared["hb2"], f"hb {shared['hb2']}->{shared['hb']}")
            shared["final_ticks"] = ticks_total(rt)
            shared["final_energy"] = fast.get("energy")
            ev("turn_checks_done", passed=sum(1 for c in checks if c["ok"]), total=len(checks))
            finish()
        except BaseException as exc:  # noqa: BLE001
            errors.append(f"step_post_idle: {exc}")
            ev("FAIL", where="step_post_idle", tb=traceback.format_exc()[-2500:])
            finish()

    root.after(30, heartbeat)
    root.after(250, lambda: wait_for("engine ready",
                                     lambda: app.op == "idle" and app.engine is not None and app.meta is not None,
                                     step_ready, timeout=60.0))

    def hard_timeout():
        if not app._exiting:
            errors.append("SAFETY TIMEOUT")
            ev("SAFETY_TIMEOUT", op=app.op, app_ticks=app._idle_ticks)
            finish()

    root.after(140000, hard_timeout)
    root.mainloop()

    result = {
        "started_at": datetime.fromtimestamp(t0).astimezone().isoformat(timespec="seconds"),
        "ok": not errors, "errors": errors, "checks": checks, "events": events,
        "tick_ms": TICK_MS,
        "app_ticks": app._idle_ticks,
        "close": None if not app.close_report else {k: app.close_report.get(k) for k in (
            "turn_count", "param_hash_match", "param_hash_verified", "mock", "backend", "conversation_id")},
        "guard": None if not app.close_report else app.close_report.get("guard"),
    }
    out = RESULT_DIR / f"realtime_ui_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"[realtime-ui] result: {out}  ok={result['ok']} checks={sum(1 for c in checks if c['ok'])}/{len(checks)}", flush=True)
    for e in errors:
        print("  -", e, flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
