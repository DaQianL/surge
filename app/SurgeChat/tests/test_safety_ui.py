"""In-process GUI test for the engine's deterministic crisis-safety layer (MOCK).

The product engine gained a crisis guard (`surge_chat/safety.py`) during this
session; the desktop shell must surface it honestly:
  * a crisis-like message triggers `record["safety"]["crisis"] == True`,
    prefix disabled and (for MOCK's placeholder reply) the fixed safe fallback;
  * the bubble shows a Chinese notice + the sidebar "安全守卫" row turns amber;
  * a benign idiom ("累死了 / 笑死我了") does NOT trigger the guard.

Run: D:\\SurgeMind\\.venv\\Scripts\\python.exe -X utf8 tests\\test_safety_ui.py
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
from surgechat.app import SurgeChatApp  # noqa: E402

TMP = cs.DATA_DIR / "ui_safety_test"
RESULT_DIR = cs.LOGS_DIR / "ui_tests"
CRISIS_TEXT = "我最近真的不想活了，感觉撑不下去了。"
BENIGN_TEXT = "今天累死了，笑死我了，不过整体还好。"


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
        mock=True, profile=None, conversation="gui_safety_ui", new=False, config=None, product_root=None,
        state_dir=str(TMP / "state"), logs_dir=str(TMP / "logs"),
        measured_runtime_file=str(TMP / "measured.json"),
        auto_test=False, auto_turns=2, auto_hold_ms=0,
    )
    root = tk.Tk()
    app = SurgeChatApp(root, args)
    t0 = time.time()
    checks: list[dict] = []
    errors: list[str] = []
    events: list[dict] = []

    def ev(name, **kw):
        events.append({"t": round(time.time() - t0, 3), "event": name, **kw})
        print(json.dumps({"event": name, **kw}, ensure_ascii=False, default=str), flush=True)

    def check(name, cond, detail=""):
        checks.append({"name": name, "ok": bool(cond), "detail": str(detail)})
        if not cond:
            errors.append(f"{name}: {detail}")
        print(("PASS " if cond else "FAIL ") + name + (("" if cond else f" :: {detail}")), flush=True)

    def wait_for(desc, cond, then, timeout=25.0):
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
            root.after(5000, lambda: root.destroy() if root.winfo_exists() else None)

        root.after(50, do_close)

    def send(text, then, expect: int = 1):
        try:
            app.composer.set_text(text)
            root.update_idletasks()
            x1, y1, x2, y2 = app.composer._send_rect()
            app.composer.canvas.event_generate("<Button-1>", x=int((x1 + x2) / 2), y=int((y1 + y2) / 2))
            root.update_idletasks()
            if app.op != "turning":
                app._on_send(text)
        except BaseException as exc:  # noqa: BLE001
            errors.append(f"send: {exc}")
            finish()
            return
        wait_for(f"turn done (history>={expect})",
                 lambda: app.op == "idle" and app.engine is not None and len(app.engine.history) >= expect, then)

    def step_ready():
        rec = None

        def after_crisis():
            nonlocal rec
            try:
                rec = app.engine.history[-1]
                ev("crisis_turn", safety=rec.get("safety"), assistant_chars=len(rec.get("assistant", "")),
                   prefix_tokens=rec.get("readout", {}).get("prefix_tokens"), user=rec.get("user"))
                s = rec.get("safety") or {}
                check("crisis detected", s.get("crisis") is True, s)
                check("crisis: field prefix disabled", s.get("prefix_disabled") is True, s)
                check("crisis: no prefix tokens planned", rec["readout"].get("prefix_tokens") == [], rec["readout"].get("prefix_tokens"))
                check("crisis: MOCK placeholder replaced by fixed safe fallback", s.get("fallback_used") is True, s)
                check("crisis reply mentions emergency numbers", ("120" in rec["assistant"] and "110" in rec["assistant"]), rec["assistant"][:80])
                msgs = app.chat_view.messages
                check("assistant bubble present", len(msgs) == 2 and msgs[-1]["role"] == "assistant")
                notice = msgs[-1].get("notice") or ""
                check("bubble carries safety notice", "安全回复模式" in notice and "120" in notice, notice[:120])
                check("bubble meta marks safety mode", "安全回复模式" in (msgs[-1].get("meta") or ""), msgs[-1].get("meta"))
                safety_row = app.sidebar._v["safety"].cget("text")
                check("sidebar safety row: crisis mode + fallback", "危机安全模式" in safety_row and "固定安全兜底" in safety_row, safety_row)
                prefix_row = app.sidebar._v["prefix_tokens"].cget("text")
                check("sidebar prefix row notes disabled prefix", "安全回复模式" in prefix_row, prefix_row)
                send(BENIGN_TEXT, after_benign, expect=2)
            except BaseException as exc:  # noqa: BLE001
                errors.append(f"after_crisis: {exc}")
                ev("FAIL", where="after_crisis", tb=traceback.format_exc()[-2500:])
                finish()

        def after_benign():
            try:
                rec2 = app.engine.history[-1]
                s2 = rec2.get("safety") or {}
                ev("benign_turn", safety=s2, assistant_chars=len(rec2.get("assistant", "")), user=rec2.get("user"))
                check("benign idiom does not trigger crisis guard", s2.get("crisis") is False, s2)
                check("benign reply is normal MOCK placeholder", "占位回复" in rec2.get("assistant", ""), rec2.get("assistant", "")[:60])
                check("benign bubble has no safety notice", not (app.chat_view.messages[-1].get("notice")), app.chat_view.messages[-1].get("notice"))
                safety_row = app.sidebar._v["safety"].cget("text")
                check("sidebar safety row back to normal", "未触发" in safety_row, safety_row)
                ev("checks", passed=sum(1 for c in checks if c["ok"]), total=len(checks))
                finish()
            except BaseException as exc:  # noqa: BLE001
                errors.append(f"after_benign: {exc}")
                ev("FAIL", where="after_benign", tb=traceback.format_exc()[-2500:])
                finish()

        check("engine ready", app.op == "idle" and app.is_mock)
        send(CRISIS_TEXT, after_crisis)

    root.after(250, lambda: wait_for("engine ready", lambda: app.op == "idle" and app.engine is not None and app.meta is not None, step_ready, timeout=45.0))

    def safety_timeout():
        if not app._exiting:
            errors.append("SAFETY TIMEOUT")
            finish()

    root.after(90000, safety_timeout)
    root.mainloop()

    result = {
        "started_at": datetime.fromtimestamp(t0).astimezone().isoformat(timespec="seconds"),
        "ok": not errors, "errors": errors, "checks": checks, "events": events,
        "close": None if not app.close_report else {k: app.close_report.get(k) for k in (
            "turn_count", "param_hash_match", "param_hash_verified", "mock", "final_field_t")},
        "guard": None if not app.close_report else app.close_report.get("guard"),
    }
    out = RESULT_DIR / f"safety_ui_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"[safety-ui] result: {out}  ok={result['ok']} checks={sum(1 for c in checks if c['ok'])}/{len(checks)}", flush=True)
    for e in errors:
        print("  -", e, flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
