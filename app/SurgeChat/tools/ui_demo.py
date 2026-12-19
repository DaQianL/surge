"""QA/demo helper: launch the real 涌澜之心 / SurgeMind window (MOCK), open a state, hold it
for screenshots, then close gracefully.  Not needed for normal app use.

Scenarios:
    settings  -> open the settings dialog and hold it (for a dialog screenshot)
    chat      -> keep a restored conversation open (for a screenshot)

Run with .venv Python:
    python -X utf8 tools\\ui_demo.py --scenario settings --hold-ms 9000 --conversation gui_demo_settings
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import tkinter as tk  # noqa: E402

from surgechat.app import SurgeChatApp  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["settings", "chat"], default="settings")
    ap.add_argument("--hold-ms", type=int, default=9000)
    ap.add_argument("--conversation", default="gui_demo_settings")
    ap.add_argument("--select-profile", choices=["product", "experimental"], default=None)
    ap.add_argument("--nested-dir", default="demo_settings")
    a = ap.parse_args()
    base = APP_ROOT / "data" / a.nested_dir
    args = argparse.Namespace(
        mock=True, profile=None, conversation=a.conversation, new=False, config=None, product_root=None,
        state_dir=str(base / "state"), logs_dir=str(base / "logs"),
        measured_runtime_file=str(base / "measured.json"),
        auto_test=False, auto_turns=2, auto_hold_ms=0,
    )
    root = tk.Tk()
    app = SurgeChatApp(root, args)
    t0 = time.time()
    state = {"opened": False, "closing": False}

    def tick():
        if state["closing"]:
            return
        if app.op == "idle" and app.engine is not None and app.meta is not None and not state["opened"]:
            state["opened"] = True
            app.log.write("demo_ready", scenario=a.scenario, conv=app.conv_id)
            if a.scenario == "settings":
                app._open_settings()
                dlg = app.settings_dialog
                if dlg is not None and a.select_profile:
                    dlg._select_profile(a.select_profile)
                app.log.write("demo_settings_open", title=(dlg.title() if dlg is not None else None),
                              profile=(dlg._profile if dlg is not None else None))
            else:
                app.log.write("demo_chat_open", messages=len(app.chat_view.messages))

            def finish():
                state["closing"] = True
                if app.settings_dialog is not None:
                    try:
                        app.settings_dialog._close()
                    except Exception:
                        pass
                app.log.write("demo_hold_end", held_s=round(time.time() - t0, 2))
                app._request_close()

            root.after(a.hold_ms, finish)
            return
        if time.time() - t0 > 60 and not state["closing"]:
            state["closing"] = True
            app.log.write("demo_timeout", op=app.op)
            try:
                app._request_close()
            except Exception:
                pass
            return
        root.after(150, tick)

    root.after(250, tick)
    root.mainloop()
    return int(app.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
