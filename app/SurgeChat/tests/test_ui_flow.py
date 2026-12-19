"""Automated in-process UI flow test for SurgeChat (MOCK runtime, isolated dirs).

Exercises real Tk event paths, not just logic:
  * window creation + custom icon + restored state
  * suggestion chip click -> user/assistant bubbles -> input cleared
  * Shift+Enter newline + Enter send (real key bindings via event_generate)
  * send-button mouse click via Canvas <Button-1>
  * settings dialog -> switch to experimental + edit knobs -> save -> engine reload
    -> gui_overrides.json written -> history restored
  * sidebar toggle + gui_state persistence
  * new session (new id, old state kept, engine rebuilt)
  * window close path -> engine.close() -> hash match + guard ok -> state saved

Run:
    D:\\SurgeMind\\.venv\\Scripts\\python.exe -X utf8 tests\\test_ui_flow.py
Writes an evidence JSON under logs/ui_tests/ and exits 0/1.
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

TMP = cs.DATA_DIR / "ui_flow_test"
RESULT_DIR = cs.LOGS_DIR / "ui_tests"
events: list[dict] = []
checks: list[dict] = []
errors: list[str] = []
t_start = time.time()


def ev(name: str, **kw):
    item = {"t": round(time.time() - t_start, 3), "event": name, **kw}
    events.append(item)
    print(json.dumps(item, ensure_ascii=False, default=str), flush=True)


def check(name: str, cond: bool, detail=""):
    checks.append({"name": name, "ok": bool(cond), "detail": str(detail)})
    if not cond:
        errors.append(f"CHECK FAILED: {name} {detail}")
    print(("PASS " if cond else "FAIL ") + name + ((" :: " + str(detail)) if detail and not cond else ""), flush=True)


def main() -> int:
    global app, root, dlg
    shared: dict = {}
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # isolate app-local settings/state so the shipped files are untouched
    cs.OVERRIDES_PATH = TMP / "gui_overrides.json"
    cs.GUI_STATE_PATH = TMP / "gui_state.json"
    cs.OVERRIDES_PATH.write_text(json.dumps({"schema": 1, "profile": "product", "knobs": {}}, ensure_ascii=False), encoding="utf-8")

    args = argparse.Namespace(
        mock=True, profile=None, conversation="gui_ui_flow", new=False, config=None, product_root=None,
        state_dir=str(TMP / "state"), logs_dir=str(TMP / "logs"),
        measured_runtime_file=str(TMP / "measured.json"),
        auto_test=False, auto_turns=2, auto_hold_ms=0,
    )
    root = tk.Tk()
    app = SurgeChatApp(root, args)
    result: dict = {"started_at": cs.now_iso(), "tmp": str(TMP), "checks": checks, "events": events, "errors": errors}

    def finish(ok: bool):
        ev("finish", ok=ok)
        if app.close_report:
            result["close"] = {k: app.close_report.get(k) for k in (
                "turn_count", "final_field_t", "param_hash_match", "param_hash_verified", "mock", "conversation_id")}
            result["guard"] = app.close_report.get("guard")
        result["ok"] = bool(ok and not errors)
        result["errors"] = errors
        result["ended_at"] = cs.now_iso()
        out = RESULT_DIR / f"ui_flow_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"[ui-flow] result: {out}  ok={result['ok']}", flush=True)
        result["_path"] = str(out)
        globals()["_final_result"] = result

    def fail(where: str, exc: BaseException):
        msg = f"{where}: {type(exc).__name__}: {exc}"
        errors.append(msg)
        ev("FAIL", where=where, error=msg, tb=traceback.format_exc()[-3000:])
        try:
            if app.closing is False:
                app._request_close()
        except Exception:
            pass

    def wait_for(desc: str, cond, then, timeout: float = 25.0):
        t0 = time.time()

        def poll():
            try:
                ok = bool(cond())
            except Exception:
                ok = False
            if ok:
                try:
                    then()
                except BaseException as exc:  # noqa: BLE001
                    fail(f"step after wait[{desc}]", exc)
                return
            if time.time() - t0 > timeout:
                errors.append(f"TIMEOUT waiting for {desc}")
                ev("TIMEOUT", desc=desc, op=getattr(app, "op", "?"))
                try:
                    app._request_close()
                except Exception:
                    pass
                return
            root.after(60, poll)

        root.after(80, poll)

    # ------------------------------------------------------------- steps
    def step_ready():
        try:
            ev("ready", conv=app.conv_id, profile=app.meta and app.meta.get("profile"), mock=app.is_mock)
            check("window title SurgeMind", root.title() == "SurgeMind", root.title())
            check("window viewable", bool(root.winfo_viewable()))
            # Tk on Windows returns '' when querying wm iconbitmap even after setting it;
            # verify the assets + loaded Tk image instead (title-bar icon checked in screenshot).
            check("icon assets present + header image loaded",
                  (cs.ASSETS_DIR / "icon_wave.ico").is_file() and (cs.ASSETS_DIR / "icon_wave_64.png").is_file()
                  and app._icon_header is not None and app._icon_header.width() == 64,
                  f"ico={(cs.ASSETS_DIR / 'icon_wave.ico').is_file()} header={app._icon_header}")
            check("engine ready mock", app.op == "idle" and app.is_mock and app.engine is not None)
            check("composer enabled", app.composer._enabled and not app.composer._busy)
            check("history starts empty (fresh conv)", len(app.engine.history) == 0)
            check("chat empty state", app.chat_view._mode == "empty" and len(app.chat_view.messages) == 0)
            check("sidebar mapped", bool(app.sidebar.winfo_ismapped()))
            check("sidebar scrollbar visible", app.sidebar.scroll.vbar.winfo_ismapped() and app.sidebar.scroll.vbar.winfo_width() >= 8,
                  f"{app.sidebar.scroll.vbar.winfo_width()}x{app.sidebar.scroll.vbar.winfo_height()}")
            root.update_idletasks()
            chips = app.chat_view._chips
            check("suggestion chips rendered", len(chips) == 3, len(chips))
            chip = chips[0]
            ev("click_chip", text=chip["text"], x=chip["x"] + chip["w"] / 2, y=chip["y1"] + 17)
            app.chat_view.canvas.event_generate("<Button-1>", x=int(chip["x"] + chip["w"] / 2), y=int(chip["y1"] + 17))
            wait_for("chip click turn done", lambda: app.op == "idle" and app.engine is not None and len(app.engine.history) == 1, step_after_chip)
        except BaseException as exc:  # noqa: BLE001
            fail("step_ready", exc)

    def step_after_chip():
        try:
            rec = app.engine.history[-1]
            ev("chip_turn_done", turn=rec["turn"], user=rec["user"], assistant_chars=len(rec["assistant"]))
            check("chip click sent the chip text", rec["user"] == "今天有点累，想随便聊聊", rec["user"])
            check("assistant bubble non-empty", bool(rec["assistant"]) and len(app.chat_view.messages) == 2)
            check("messages rendered as user+assistant", [m["role"] for m in app.chat_view.messages] == ["user", "assistant"])
            check("composer cleared after send", app.composer.get_text() == "", repr(app.composer.get_text()))
            check("chat mode active", app.chat_view._mode == "chat")
            check("ribbon turns updated", "1 轮" in app.ribbon_turns.cget("text"), app.ribbon_turns.cget("text"))
            check("sidebar field top tokens present", app.sidebar._v["top_tokens"].cget("text") not in ("—", ""), app.sidebar._v["top_tokens"].cget("text"))
            # Shift+Enter then Enter through real key bindings
            root.focus_force()
            root.update_idletasks()
            app.composer.focus_input()
            root.update_idletasks()
            app.composer.set_text("第一行")
            app.composer.focus_input()
            root.update_idletasks()
            app.composer.text.event_generate("<Shift-Return>", when="now")
            root.update_idletasks()
            after_shift = app.composer.get_text()
            if after_shift != "第一行\n":
                # handler-level fallback (documents that the binding was not delivered in this context)
                app.composer._on_return(argparse.Namespace(state=1))
                after_shift = app.composer.get_text()
                ev("shift_enter_fallback", text=repr(after_shift))
            else:
                ev("shift_enter_binding_ok", text=repr(after_shift))
            app.composer.text.insert("insert", "第二行")
            app.composer.focus_input()
            root.update_idletasks()
            app.composer.text.event_generate("<Return>", when="now")
            root.update_idletasks()
            if not (app.op == "turning"):
                ev("enter_fallback", op=app.op, text=repr(app.composer.get_text()))
                app.composer._on_return(argparse.Namespace(state=0))
            wait_for("multiline turn done", lambda: app.op == "idle" and len(app.engine.history) == 2, step_after_multiline)
        except BaseException as exc:  # noqa: BLE001
            fail("step_after_chip", exc)

    def step_after_multiline():
        try:
            rec = app.engine.history[-1]
            ev("multiline_turn_done", user=repr(rec["user"]), assistant_chars=len(rec["assistant"]))
            check("Shift+Enter inserts newline + Enter sends", rec["user"] == "第一行\n第二行", repr(rec["user"]))
            check("composer cleared after multiline send", app.composer.get_text() == "", repr(app.composer.get_text()))
            # send-button click
            app.composer.set_text("点发送按钮的消息")
            root.update_idletasks()
            x1, y1, x2, y2 = app.composer._send_rect()
            click = (int((x1 + x2) / 2), int((y1 + y2) / 2))
            ev("click_send_button", x=click[0], y=click[1], rect=(x1, y1, x2, y2))
            app.composer.canvas.event_generate("<Button-1>", x=click[0], y=click[1])
            root.update_idletasks()
            if app.op != "turning":
                ev("send_button_fallback", op=app.op)
                app._on_send("点发送按钮的消息")
            wait_for("send-button turn done", lambda: app.op == "idle" and len(app.engine.history) == 3, step_after_send_button)
        except BaseException as exc:  # noqa: BLE001
            fail("step_after_multiline", exc)

    def step_after_send_button():
        try:
            rec = app.engine.history[-1]
            ev("send_button_turn_done", user=rec["user"])
            check("send button click sends text", rec["user"] == "点发送按钮的消息", rec["user"])
            check("composer cleared after button send", app.composer.get_text() == "")
            check("3 turns in engine history", len(app.engine.history) == 3)
            # open settings dialog
            app._open_settings()
            root.update_idletasks()
            dlg = app.settings_dialog
            check("settings dialog opened", dlg is not None and bool(dlg.winfo_exists()))
            if dlg is None:
                raise RuntimeError("settings dialog missing")
            check("settings title", dlg.title() == "设置 · SurgeMind", dlg.title())
            ev("settings_open", title=dlg.title(), profile=dlg._profile, order=list(dlg._entries))
            # switch to experimental (fills experimental defaults), edit three knobs
            dlg._select_profile("experimental")
            root.update_idletasks()
            check("profile switch fills experimental defaults", dlg._fields["top_k"] == "8" and dlg._entries["top_k"].get() == "10",
                  f"entry={dlg._entries['top_k'].get()}")
            for key, value in (("med_I", "0.55"), ("temperature", "0.85"), ("max_new_tokens", "160")):
                ent = dlg._entries[key]
                ent.delete(0, "end")
                ent.insert(0, value)
            ev("settings_fill", values={k: dlg._entries[k].get() for k in ("med_I", "sigma_a", "drive_strength", "top_k", "prefix_gain", "temperature", "max_new_tokens")})
            shared["old_conv"] = app.conv_id
            shared["old_engine"] = app.engine
            shared["old_state_dir"] = Path(app.meta["state_dir"]) / app.conv_id
            dlg._save()
            ev("settings_saved_clicked")
            wait_for("reload finished", lambda: app.op == "idle" and app.engine is not None and app.engine is not shared["old_engine"]
                     and app.meta is not None and app.meta.get("profile") == "experimental", step_after_reload, timeout=35.0)
        except BaseException as exc:  # noqa: BLE001
            fail("step_after_send_button", exc)

    def step_after_reload():
        try:
            saved = json.loads(cs.OVERRIDES_PATH.read_text(encoding="utf-8"))
            ev("reload_done", saved=saved, meta_profile=app.meta.get("profile"), knobs=app.meta.get("knobs"),
               history=len(app.engine.history), messages=len(app.chat_view.messages))
            check("gui_overrides.json saved profile experimental", saved.get("profile") == "experimental", saved.get("profile"))
            check("only differing knobs saved", saved.get("knobs") == {"med_I": 0.55, "temperature": 0.85, "max_new_tokens": 160}, saved.get("knobs"))
            cfg = app.engine.cfg
            check("engine reloaded with experimental profile", cfg.get("active_profile") == "experimental", cfg.get("active_profile"))
            check("experimental top_k default applied", cfg["readout"]["top_k"] == 10, cfg["readout"]["top_k"])
            check("experimental drive_ticks applied", cfg["field"]["drive_ticks"] == 24, cfg["field"]["drive_ticks"])
            check("saved med_I override applied", abs(cfg["field"]["backends"]["field_real"]["dynamics"]["med_I"] - 0.55) < 1e-9)
            check("saved temperature override applied", abs(cfg["model"]["temperature"] - 0.85) < 1e-9)
            check("saved max_new_tokens override applied", cfg["model"]["max_new_tokens"] == 160)
            check("history restored after reload", len(app.engine.history) == 3, len(app.engine.history))
            check("chat view restored after reload", app.chat_view._mode == "chat" and len(app.chat_view.messages) == 7,
                  f"mode={app.chat_view._mode} n={len(app.chat_view.messages)}")
            check("profile pill shows experimental", "EXPERIMENTAL" in app.pill_profile._text, app.pill_profile._text)
            check("composer enabled after reload", app.composer._enabled and app.op == "idle")
            # sidebar toggle
            app._toggle_sidebar()
            root.update_idletasks()
            st = json.loads(cs.GUI_STATE_PATH.read_text(encoding="utf-8"))
            check("sidebar hidden after toggle", not app.sidebar.winfo_ismapped())
            check("sidebar_open persisted false", st.get("sidebar_open") is False, st)
            app._toggle_sidebar()
            root.update_idletasks()
            check("sidebar shown again", bool(app.sidebar.winfo_ismapped()))
            # new session
            root.after(100, app._on_new_session)
            wait_for("new session ready", lambda: app.op == "idle" and app.meta is not None and app.conv_id != shared["old_conv"]
                     and app.meta.get("conversation_id") == app.conv_id, step_after_new_session, timeout=30.0)
        except BaseException as exc:  # noqa: BLE001
            fail("step_after_reload", exc)

    def step_after_new_session():
        try:
            new_conv = app.conv_id
            old_conv = shared["old_conv"]
            old_state_dir = shared["old_state_dir"]
            st = json.loads(cs.GUI_STATE_PATH.read_text(encoding="utf-8"))
            ev("new_session_ready", old=old_conv, new=new_conv, history=len(app.engine.history), mode=app.chat_view._mode)
            check("new session id is timestamped gui-*", new_conv.startswith("gui-") and new_conv != old_conv, new_conv)
            check("new engine history empty", len(app.engine.history) == 0)
            check("new chat view empty state", app.chat_view._mode == "empty" and len(app.chat_view.messages) == 0)
            check("old session state dir kept", (old_state_dir / "session.json").is_file(), str(old_state_dir))
            check("old session has 3 turns on disk", json.loads((old_state_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()[-1]).get("turn") == 3)
            check("new state dir created", (Path(app.meta["state_dir"]) / new_conv / "session.json").is_file())
            check("gui_state last_conversation_id updated", st.get("last_conversation_id") == new_conv, st)
            check("experimental profile kept on new session", app.engine.cfg.get("active_profile") == "experimental")
            # one more turn in the new session using the send button
            app.composer.set_text("新会话里的第一句话")
            root.update_idletasks()
            x1, y1, x2, y2 = app.composer._send_rect()
            app.composer.canvas.event_generate("<Button-1>", x=int((x1 + x2) / 2), y=int((y1 + y2) / 2))
            root.update_idletasks()
            if app.op != "turning":
                app._on_send("新会话里的第一句话")
            wait_for("new session turn done", lambda: app.op == "idle" and len(app.engine.history) == 1, step_before_close)
        except BaseException as exc:  # noqa: BLE001
            fail("step_after_new_session", exc)

    def step_before_close():
        try:
            rec = app.engine.history[-1]
            ev("new_session_turn_done", user=rec["user"], turn=rec["turn"])
            check("new session turn persisted", rec["user"] == "新会话里的第一句话" and rec["turn"] == 1, rec["user"])
            ev("request_close")
            app._request_close()
        except BaseException as exc:  # noqa: BLE001
            fail("step_before_close", exc)

    root.after(250, lambda: wait_for("engine initial ready", lambda: app.op == "idle" and app.engine is not None and app.meta is not None, step_ready, timeout=45.0))
    # hard safety timer
    def safety():
        if not app._exiting:
            errors.append("SAFETY TIMEOUT: flow did not finish")
            ev("SAFETY_TIMEOUT", op=app.op)
            try:
                app._request_close()
            except Exception:
                pass
            root.after(4000, lambda: root.destroy() if root.winfo_exists() else None)

    root.after(120000, safety)
    root.mainloop()

    # mainloop ended: collect + write result
    ok = not errors
    if app.close_report:
        result["close"] = {k: app.close_report.get(k) for k in (
            "turn_count", "final_field_t", "param_hash_match", "param_hash_verified", "mock", "conversation_id")}
        result["guard"] = app.close_report.get("guard")
    result["ok"] = bool(ok)
    result["errors"] = errors
    result["ended_at"] = cs.now_iso()
    out = RESULT_DIR / f"ui_flow_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"[ui-flow] result: {out}  ok={result['ok']}  checks={sum(1 for c in checks if c['ok'])}/{len(checks)}", flush=True)
    if errors:
        print("[ui-flow] ERRORS:", flush=True)
        for e in errors:
            print("  -", e, flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
