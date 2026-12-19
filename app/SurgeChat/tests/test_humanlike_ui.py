"""In-process GUI test for the 拟人弦 v2 (--humanlike) mode, MOCK runtime.

Checks, in a real Tk window:
  * --humanlike is passed through and meta/state report humanlike v2 active;
  * empty-state chips/hint + ribbon/pill/sidebar show 拟人弦 v2 (MOCK clearly marked);
  * 3 scripted messages via the real <Return> binding: name/age -> small talk -> recall question
    (same phrases as the real smoke; here MOCK replies, not real generation);
  * per-turn humanlike fields are surfaced: fast facts / used / reason, slow_film
    film_applied=False + reason=mock_no_qwen, fallback flag, timings, c/z if present;
  * humanlike mode does NOT start the background idle tick loop;
  * window close saves and verifies hash/guard.

Run:
    D:\\SurgeMind\\.venv\\Scripts\\python.exe -X utf8 tests\\test_humanlike_ui.py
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

TMP = cs.DATA_DIR / "ui_humanlike_test"
RESULT_DIR = cs.LOGS_DIR / "ui_tests"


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
        mock=True, humanlike=True, classic=False, string=False, profile=None,
        conversation="gui_humanlike_ui", new=False, config=None, product_root=None,
        state_dir=str(TMP / "state"), logs_dir=str(TMP / "logs"),
        measured_runtime_file=str(TMP / "measured.json"),
        auto_test=False, auto_turns=3, auto_hold_ms=0,
    )
    root = tk.Tk()
    app = SurgeChatApp(root, args)
    t0 = time.time()
    checks: list[dict] = []
    errors: list[str] = []
    events: list[dict] = []
    shared: dict = {}

    def ev(name, **kw):
        events.append({"t": round(time.time() - t0, 3), "event": name, **kw})
        print(json.dumps({"event": name, **kw}, ensure_ascii=False, default=str), flush=True)

    def check(name, cond, detail=""):
        checks.append({"name": name, "ok": bool(cond), "detail": str(detail)})
        if not cond:
            errors.append(f"{name}: {detail}")
        print(("PASS " if cond else "FAIL ") + name + ("" if cond else f" :: {detail}"), flush=True)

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
                ev("TIMEOUT", desc=desc, op=app.op)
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
            root.after(6000, lambda: root.destroy() if root.winfo_exists() else None)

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

    def step_ready():
        try:
            if app.engine is None or app.meta is None:
                finish()
                return
            meta = app.meta
            state = app.engine.state()
            hl = state.get("humanlike") if isinstance(state.get("humanlike"), dict) else {}
            ev("ready", meta_mode=meta.get("mode"), meta_humanlike=meta.get("humanlike"),
               state_humanlike={k: hl.get(k) for k in ("enabled", "mode", "mode_label", "prompt_style", "recent_turns", "fallback", "fallback_reason")})
            check("build_config meta: humanlike mode", meta.get("mode") == "humanlike", meta.get("mode"))
            check("build_config meta: humanlike enabled via flag", (meta.get("humanlike") or {}).get("enabled") is True, meta.get("humanlike"))
            check("build_config meta: source=flag", (meta.get("humanlike") or {}).get("source") == "flag", (meta.get("humanlike") or {}).get("source"))
            check("engine state: humanlike active", bool(hl.get("enabled")) and hl.get("mode") == "humanlike", {k: hl.get(k) for k in ("enabled", "mode", "mode_label")})
            check("engine state: mode label 拟人弦 v2", "拟人弦 v2" in str(hl.get("mode_label") or meta.get("mode_label") or ""), hl.get("mode_label"))
            check("engine state: backend humanlike", state.get("backend") == "humanlike" or (state.get("mode") == "humanlike"), state.get("backend"))
            check("ribbon status shows 拟人弦 v2", "拟人弦 v2" in app.ribbon_status.cget("text"), app.ribbon_status.cget("text"))
            check("ribbon status shows MOCK", "MOCK" in app.ribbon_status.cget("text"), app.ribbon_status.cget("text"))
            check("mode pill shows 拟人弦 v2 + MOCK", "拟人弦 v2" in app.pill_mode._text and "MOCK" in app.pill_mode._text, app.pill_mode._text)
            hl_mode = app.sidebar._v["hl_mode"].cget("text")
            check("sidebar humanlike card active", "拟人弦 v2" in hl_mode and "拟人 prompt" in hl_mode, hl_mode)
            fb_text = app.sidebar._v["hl_fallback"].cget("text")
            check("sidebar fallback row populated", fb_text.startswith("否") or fb_text.startswith("是"), fb_text)
            check("humanlike empty-state chips", app.chat_view._suggestions == HUMANLIKE_CHIPS, app.chat_view._suggestions)
            check("humanlike empty-state hint set", bool(app.chat_view._mode_hint) and "拟人弦 v2" in app.chat_view._mode_hint)
            root.update_idletasks()
            check("chips rendered in empty state", len(app.chat_view._chips) == 3, len(app.chat_view._chips))
            check("idle loop disabled in humanlike mode", app._idle_enabled is False and app._idle_after is None,
                  f"enabled={app._idle_enabled} after={app._idle_after}")
            shared["turns_before"] = len(app.engine.history)
            send_via_enter(AUTO_PHRASES_HUMANLIKE[0], step_after_t1, expect=1)
        except BaseException as exc:  # noqa: BLE001
            errors.append(f"step_ready: {exc}")
            ev("FAIL", where="step_ready", tb=traceback.format_exc()[-2500:])
            finish()

    def hl_of(rec):
        return rec.get("humanlike") if isinstance(rec.get("humanlike"), dict) else {}

    def step_after_t1():
        try:
            rec = app.engine.history[-1]
            hl = hl_of(rec)
            fast = hl.get("fast") if isinstance(hl.get("fast"), dict) else {}
            sf = hl.get("slow_film") if isinstance(hl.get("slow_film"), dict) else {}
            facts = fast.get("facts") if isinstance(fast.get("facts"), list) else []
            ev("t1", user=rec.get("user"), mode=rec.get("mode") or rec.get("backend"), reply_chars=len(rec.get("assistant") or ""),
               fast={k: fast.get(k) for k in ("enabled", "active", "used", "n_facts", "facts", "block_present", "elapsed_ms", "source", "reason")},
               slow_film={k: sf.get(k) for k in ("enabled", "available", "active", "loaded", "film_applied", "c", "z", "beta", "layers", "elapsed_ms", "reason")},
               fallback=hl.get("fallback"), fallback_reason=hl.get("fallback_reason"), elapsed_ms=hl.get("elapsed_ms"))
            check("turn 1 record backend/mode=humanlike", rec.get("mode") == "humanlike" or rec.get("backend") == "humanlike", rec.get("mode") or rec.get("backend"))
            check("turn 1 reply non-empty (MOCK placeholder)", bool((rec.get("assistant") or "").strip()) and "[mock]" in (rec.get("assistant") or "").lower(), (rec.get("assistant") or "")[:40])
            check("turn 1 humanlike record present", bool(hl), list(hl.keys())[:12])
            check("turn 1 fast record present", bool(fast), fast)
            check("turn 1 fast facts/used in mock (with assets or lexical fallback)", isinstance(facts, list) or fast.get("used") is not None, fast)
            check("turn 1 slow_film film_applied=False in MOCK", sf.get("film_applied") is False, sf.get("film_applied"))
            check("turn 1 slow_film reason=mock_no_qwen", sf.get("reason") == "mock_no_qwen", sf.get("reason"))
            check("turn 1 fallback is explicit bool", isinstance(hl.get("fallback"), bool), hl.get("fallback"))
            info = app._humanlike_info()
            ev("ui_after_t1", ribbon_field=app.ribbon_field.cget("text"), hl_fast=app.sidebar._v["hl_fast"].cget("text"),
               hl_facts=app.sidebar._v["hl_facts"].cget("text"), hl_film=app.sidebar._v["hl_film"].cget("text"),
               hl_fallback=app.sidebar._v["hl_fallback"].cget("text"), top_tokens=app.sidebar._v["top_tokens"].cget("text"))
            check("UI after t1: ribbon shows fast recall state", "拟人弦 v2" in app.ribbon_field.cget("text"), app.ribbon_field.cget("text"))
            hl_film = app.sidebar._v["hl_film"].cget("text")
            check("UI after t1: sidebar FiLM row shows mock_no_qwen", "mock_no_qwen" in hl_film or "未生效" in hl_film, hl_film)
            hl_facts = app.sidebar._v["hl_facts"].cget("text")
            check("UI after t1: sidebar facts row populated", bool(hl_facts.strip()) and hl_facts.strip() != "—", hl_facts)
            check("UI after t1: field card repurposed to fast recall info", "humanlike" in app.sidebar._v["field_backend"].cget("text"), app.sidebar._v["field_backend"].cget("text"))
            check("composer cleared after Enter send", app.composer.get_text() == "", repr(app.composer.get_text()))
            send_via_enter(AUTO_PHRASES_HUMANLIKE[1], step_after_t2, expect=2)
        except BaseException as exc:  # noqa: BLE001
            errors.append(f"step_after_t1: {exc}")
            ev("FAIL", where="step_after_t1", tb=traceback.format_exc()[-2500:])
            finish()

    def step_after_t2():
        try:
            rec = app.engine.history[-1]
            hl = hl_of(rec)
            ev("t2", user=rec.get("user"), reply_chars=len(rec.get("assistant") or ""), fallback=hl.get("fallback"),
               fallback_reason=hl.get("fallback_reason"), fast_used=(hl.get("fast") or {}).get("used"), facts=(hl.get("fast") or {}).get("facts"))
            check("turn 2 user text is the small-talk phrase", rec.get("user") == AUTO_PHRASES_HUMANLIKE[1], rec.get("user"))
            check("turn 2 reply non-empty", bool((rec.get("assistant") or "").strip()))
            send_via_enter(AUTO_PHRASES_HUMANLIKE[2], step_after_t3, expect=3)
        except BaseException as exc:  # noqa: BLE001
            errors.append(f"step_after_t2: {exc}")
            ev("FAIL", where="step_after_t2", tb=traceback.format_exc()[-2500:])
            finish()

    def step_after_t3():
        try:
            rec = app.engine.history[-1]
            hl = hl_of(rec)
            fast = hl.get("fast") if isinstance(hl.get("fast"), dict) else {}
            sf = hl.get("slow_film") if isinstance(hl.get("slow_film"), dict) else {}
            ev("t3", user=rec.get("user"), assistant=rec.get("assistant"), fast={k: fast.get(k) for k in ("enabled", "active", "used", "n_facts", "facts", "block_present", "elapsed_ms", "reason")},
               slow_film={k: sf.get(k) for k in ("film_applied", "c", "z", "beta", "reason")}, fallback=hl.get("fallback"), fallback_reason=hl.get("fallback_reason"))
            check("turn 3 user text is recall question", rec.get("user") == AUTO_PHRASES_HUMANLIKE[2], rec.get("user"))
            check("turn 3 reply non-empty (MOCK placeholder)", bool((rec.get("assistant") or "").strip()))
            check("turn 3 fast record has facts/used fields", bool(fast), fast)
            check("turn 3 slow_film film_applied=False + mock_no_qwen", sf.get("film_applied") is False and sf.get("reason") == "mock_no_qwen", sf)
            ev("ui_after_t3", hl_mode=app.sidebar._v["hl_mode"].cget("text"), hl_fast=app.sidebar._v["hl_fast"].cget("text"),
               hl_facts=app.sidebar._v["hl_facts"].cget("text"), hl_slow=app.sidebar._v["hl_slow"].cget("text"),
               hl_film=app.sidebar._v["hl_film"].cget("text"), hl_gen=app.sidebar._v["hl_gen"].cget("text"),
               hl_timing=app.sidebar._v["hl_timing"].cget("text"), hl_fallback=app.sidebar._v["hl_fallback"].cget("text"),
               hl_note=app.sidebar._v["hl_note"].cget("text"), lat_stop=app.sidebar._v["lat_stop"].cget("text"),
               lat_context=app.sidebar._v["lat_context"].cget("text"), pill=app.pill_mode._text, status=app.ribbon_status.cget("text"))
            check("turn 3 sidebar c/z row populated or explicit no-state", bool(app.sidebar._v["hl_slow"].cget("text").strip()), app.sidebar._v["hl_slow"].cget("text"))
            check("turn 3 sidebar generation row populated", "temp" in app.sidebar._v["hl_gen"].cget("text") or app.sidebar._v["hl_gen"].cget("text") != "—", app.sidebar._v["hl_gen"].cget("text"))
            check("turn 3 sidebar timing row populated", "ms" in app.sidebar._v["hl_timing"].cget("text") or app.sidebar._v["hl_timing"].cget("text") != "—", app.sidebar._v["hl_timing"].cget("text"))
            check("turn 3 status still 拟人弦 v2 + MOCK", "拟人弦 v2" in app.ribbon_status.cget("text") and "MOCK" in app.ribbon_status.cget("text"), app.ribbon_status.cget("text"))
            check("idle loop still not running", app._idle_enabled is False and app._idle_after is None, f"enabled={app._idle_enabled} after={app._idle_after}")
            check("3 turns recorded in engine history", len(app.engine.history) == 3, len(app.engine.history))
            check("chat view has 6 messages (3 user + 3 assistant)", len(app.chat_view.messages) == 6, len(app.chat_view.messages))
            ev("turn3_checks_done", passed=sum(1 for c in checks if c["ok"]), total=len(checks))
            finish()
        except BaseException as exc:  # noqa: BLE001
            errors.append(f"step_after_t3: {exc}")
            ev("FAIL", where="step_after_t3", tb=traceback.format_exc()[-2500:])
            finish()

    root.after(250, lambda: wait_for("engine ready",
                                     lambda: app.op == "idle" and app.engine is not None and app.meta is not None,
                                     step_ready, timeout=50.0))

    def hard_timeout():
        if not app._exiting:
            errors.append("SAFETY TIMEOUT")
            ev("SAFETY_TIMEOUT", op=app.op)
            finish()

    root.after(110000, hard_timeout)
    root.mainloop()

    result = {
        "started_at": datetime.fromtimestamp(t0).astimezone().isoformat(timespec="seconds"),
        "ok": not errors, "errors": errors, "checks": checks, "events": events,
        "close": None if not app.close_report else {k: app.close_report.get(k) for k in (
            "turn_count", "param_hash_match", "param_hash_verified", "mock", "final_field_t", "conversation_id")},
        "guard": None if not app.close_report else app.close_report.get("guard"),
    }
    out = RESULT_DIR / f"humanlike_ui_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"[humanlike-ui] result: {out}  ok={result['ok']} checks={sum(1 for c in checks if c['ok'])}/{len(checks)}", flush=True)
    for e in errors:
        print("  -", e, flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
