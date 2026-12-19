"""涌澜之心 / SurgeMind desktop app: window, engine lifecycle, queue-driven updates.

Threading model
---------------
* Tk main thread: all widget access; drains a queue every ~30 ms via `after`.
* lifecycle worker thread: imports the product engine, builds config, constructs
  `ChatEngine` (loads frozen Qwen / mock), closes the old engine on reload or
  new conversation, and runs `engine.close()` on exit.  Never touches Tk.
* turn worker thread: runs exactly one `ChatEngine.chat_turn(...)`; `on_text`
  chunks are posted to the queue and coalesced on the Tk thread.

Only one background operation touches the engine at a time (`self.op`):
    idle | loading | turning | reloading | new_session | closing
"""
from __future__ import annotations

import copy
import contextlib
import json
import os
import queue
import sys
import threading
import time
import tkinter as tk
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from . import APP_BOUNDARY, APP_NAME, APP_NAME_EN, APP_TAGLINE, APP_VERSION, config_store as cs, engine_bridge as eb, theme as T
from .chat_view import ChatView, fmt_clock, meta_from_record, safety_notice_from_record
from .composer import Composer
from .settings_dialog import SettingsDialog
from .sidebar import StatusPanel
from .tray import TrayIcon
from .widgets import Pill, RoundButton

AUTO_PHRASES = [
    "你好，SurgeMind。今天有点累，想随便聊聊。",
    "我叫小周，今天加班到很晚。你还记得我叫什么名字吗？",
    "谢谢你听我说这些，晚安。",
]
# 拟人弦 v2：先给事实（名字/年龄），再普通闲聊，最后问召回（验证 fast 事实召回 + 最近原文）
AUTO_PHRASES_HUMANLIKE = [
    "我叫林见夏，今年33岁。",
    "今天下班有点累，想随便聊聊。",
    "你还记得我叫什么名字、今年多大吗？",
]
HUMANLIKE_CHIPS = [
    "我叫林见夏，今年 33 岁。",
    "今天有点累，想随便聊聊。",
    "你还记得我叫什么名字、今年多大吗？",
]


# --------------------------------------------------------------------- app log
class AppLog:
    """Plain JSONL-ish app log next to the app; never touches product files."""

    def __init__(self, base_dir: Path | None = None):
        self.dir = Path(base_dir or (cs.LOGS_DIR / "gui"))
        self.path: Path | None = None
        self._fh = None
        self._lock = threading.Lock()
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.path = self.dir / f"app_{stamp}_{os.getpid()}.log"
            self._fh = open(self.path, "a", encoding="utf-8", buffering=1)
        except Exception:
            self._fh = None

    def write(self, event: str, **fields: Any) -> None:
        line = json.dumps({"ts": cs.now_iso(), "event": event, **fields}, ensure_ascii=False, default=str)
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.write(line + "\n")
                    self._fh.flush()
                except Exception:
                    pass
        if sys.stdout is not None:
            try:
                print(line, flush=True)
            except Exception:
                pass

    def text(self, message: str) -> None:
        self.write("text", message=str(message))

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.close()
                except Exception:
                    pass
                self._fh = None


# --------------------------------------------------------------------- app
class SurgeChatApp:
    def __init__(self, root: tk.Tk, args: Any):
        self.root = root
        self.args = args
        self.started_at = time.time()
        self.auto_mode = bool(getattr(args, "auto_test", False))
        self.auto_turns = max(1, min(3, int(getattr(args, "auto_turns", 2) or 2)))
        self.auto_hold_ms = max(0, int(getattr(args, "auto_hold_ms", 0) or 0))
        self.exit_code = 0
        self.op = "idle"                  # idle | loading | turning | reloading | new_session | closing
        self.closing = False
        self._exiting = False
        self.engine: Any = None
        self.cfg: dict | None = None
        self.meta: dict | None = None
        self.snapshot: dict | None = None
        self.effective_profile = getattr(args, "profile", None) or "product"
        self.is_mock = bool(getattr(args, "mock", False))
        self._retry_override: str | None = None
        self._retry_conv_id: str | None = None
        self._pending_close = False

        self.settings = cs.load_gui_overrides()
        self.gui_state = cs.load_gui_state()
        self.log = AppLog()
        self._q: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        self._stream_buf = ""
        self._poll_after: str | None = None
        self._toast_after: str | None = None
        self._overlay_after: str | None = None
        self._overlay_phase = 0
        self._overlay: tk.Frame | None = None
        self._overlay_title: tk.Label | None = None
        self._overlay_detail: tk.Label | None = None
        self._overlay_base_title = ""
        self._close_watchdog: str | None = None
        self.close_report: dict | None = None
        # autonomous idle evolution (fixed wall-clock tick; no messages needed)
        self._idle_after: str | None = None
        self._idle_enabled = False
        self._idle_tick_seconds = 0.2
        self._idle_activity = 0.35
        self._idle_ticks = 0
        self._idle_last_log = 0
        self._idle_unsupported = False
        self._idle_hl_logged = False
        # realtime pure-string background ticks (humanlike realtime mode only)
        self._rt_logged = False
        self._rt_tick_ms = 500.0
        self._rt_refresh_every = 2
        self._rt_tick_errors = 0
        self._rt_last_res: dict | None = None
        self._rt_last_tick_at = 0.0
        # realtime tick worker coordination: engine calls are serialized by _rt_lock;
        # ticks pause while a user turn / close / lifecycle operation is in flight.
        self._rt_lock = threading.Lock()
        self._rt_pause_event = threading.Event()
        self._rt_tick_inflight = False
        self._rt_tick_seq = 0
        # 弦·独白 / proactive self-talk (realtime only): generation runs on its own
        # daemon worker under _rt_lock (single Qwen, serialized with chat_turn/close).
        self._st_items: list[dict] = []
        self._st_inflight = False
        self._st_last_at = 0.0
        self._st_logged = False
        self._st_unsupported_logged = False

        # auto-test state
        self._auto_index = 0
        self._auto_pending = False
        self._auto_results: list[dict] = []
        self._auto_events: list[dict] = []
        self._auto_errors: list[str] = []
        self._auto_result_path: Path | None = None
        self._auto_started = False
        self._auto_close_deadline: float | None = None
        self._auto_close_requested = False

        self.settings_dialog: SettingsDialog | None = None
        self._icon_header: tk.PhotoImage | None = None
        # system tray (native Win32; disabled in --auto-test/--no-tray or non-Windows)
        self.tray: TrayIcon | None = None
        self._tray_quit = False
        self._tray_hidden_notice_shown = False
        self._tray_poll_after: str | None = None

        # ---- choose initial conversation id (no engine import needed)
        self.conv_id = self._choose_initial_conversation()
        self.gui_state["last_conversation_id"] = self.conv_id
        cs.save_gui_state(self.gui_state)

        # ---- window + UI
        self._configure_root()
        self._build_ui()
        self._start_tray()
        self._apply_ready_state("loading")
        self._show_loading_ui()
        self.log.write(
            "app_start",
            app_version=APP_VERSION, auto_test=self.auto_mode, auto_turns=self.auto_turns,
            mock=bool(getattr(args, "mock", False)), conversation_id=self.conv_id,
            args={k: v for k, v in vars(args).items() if k not in ("auto_test",)},
            settings=self.settings, gui_state=self.gui_state, app_log=str(self.log.path),
        )
        for w in self.settings.get("warnings") or []:
            self.log.text("settings warning: " + w)
            if not self.auto_mode:
                self.root.after(900, lambda w=w: self.toast(w, kind="warn", ms=4200))

        self.root.after(40, self._poll_queue)
        self.root.after(180, self._begin_initial_load)

    # ================================================================== setup
    def _choose_initial_conversation(self) -> str:
        args = self.args
        if getattr(args, "new", False):
            cid = self._make_new_conv_id()
            return cid
        if getattr(args, "conversation", None):
            return str(args.conversation)
        last = self.gui_state.get("last_conversation_id")
        if cs.valid_conversation_id(last):
            return last
        return "gui_main"

    def _guess_state_root(self) -> Path:
        if getattr(self.args, "state_dir", None):
            return Path(self.args.state_dir).expanduser().resolve()
        try:
            root = eb.resolve_product_root(getattr(self.args, "product_root", None))
            return root / "state"
        except Exception:
            return cs.DATA_DIR / "state"

    def _make_new_conv_id(self) -> str:
        return cs.make_conversation_id("gui", self._guess_state_root())

    def _configure_root(self) -> None:
        root = self.root
        root.title(APP_NAME)
        root.configure(bg=T.BG)
        root.minsize(1060, 700)
        T.set_app_user_model_id("SurgeMind.App")
        # custom-drawn icon (ICO for the title bar / taskbar, PNG for Tk)
        try:
            ico = cs.ASSETS_DIR / "icon_wave.ico"
            if ico.is_file():
                root.iconbitmap(default=str(ico))
                try:
                    root.iconbitmap(str(ico))
                except Exception:
                    pass
        except Exception:
            pass
        try:
            png = cs.ASSETS_DIR / "icon_wave_64.png"
            if png.is_file():
                self._icon_header = tk.PhotoImage(file=str(png))
                root.iconphoto(True, self._icon_header)
        except Exception:
            pass
        T.center_window(root, 1268, 846)
        root.update_idletasks()
        T.set_dark_titlebar(root)
        # best effort: re-apply after the window is mapped (some Windows builds ignore the first call)
        try:
            self.root.after(260, lambda: T.set_dark_titlebar(self.root))
            self.root.after(900, lambda: T.set_dark_titlebar(self.root))
        except Exception:
            pass
        root.protocol("WM_DELETE_WINDOW", self._on_window_close)
        root.report_callback_exception = self._tk_callback_error

    def _build_ui(self) -> None:
        root = self.root
        # ---------------- header
        header = tk.Frame(root, bg=T.BG)
        header.pack(fill="x", padx=26, pady=(16, 2))
        icon_lbl = tk.Label(header, bg=T.BG, bd=0)
        if self._icon_header is not None:
            icon_lbl.configure(image=self._icon_header)
        icon_lbl.pack(side="left", padx=(0, 14))

        title_box = tk.Frame(header, bg=T.BG)
        title_box.pack(side="left", fill="y")
        title_row = tk.Frame(title_box, bg=T.BG)
        title_row.pack(anchor="w", pady=(3, 0))
        tk.Label(title_row, text="Surge", bg=T.BG, fg="#F3F7FF", font=T.brand_font(self.root, 24, "bold")).pack(side="left")
        tk.Label(title_row, text="Mind", bg=T.BG, fg=T.CYAN, font=T.brand_font(self.root, 24, "bold")).pack(side="left")
        tk.Label(title_row, text=f"  v{APP_VERSION}", bg=T.BG, fg=T.FAINT, font=T.mono_font(self.root, 8)).pack(
            side="left", anchor="s", pady=(0, 7))
        tk.Label(title_box, text=APP_TAGLINE, bg=T.BG, fg=T.TEXT_DIM, font=T.ui_font(self.root, 9)).pack(
            anchor="w", pady=(1, 0))

        actions = tk.Frame(header, bg=T.BG)
        actions.pack(side="right", anchor="center")
        self.btn_status = RoundButton(actions, "隐藏状态", command=self._toggle_sidebar, kind="ghost",
                                      width=96, height=36, font=T.ui_font(self.root, 10, "bold"))
        self.btn_status.pack(side="right", padx=(8, 0))
        self.btn_settings = RoundButton(actions, "设置", command=self._open_settings, kind="ghost",
                                        width=76, height=36, font=T.ui_font(self.root, 10, "bold"))
        self.btn_settings.pack(side="right", padx=(8, 0))
        self.btn_new = RoundButton(actions, "＋ 新会话", command=self._on_new_session, kind="ghost",
                                   width=102, height=36, font=T.ui_font(self.root, 10, "bold"))
        self.btn_new.pack(side="right")

        self.wave_strip = T.WaveStrip(root, height=26)
        self.wave_strip.pack(fill="x", padx=0, pady=(0, 0))

        # ---------------- ribbon
        ribbon = tk.Frame(root, bg=T.BG)
        ribbon.pack(fill="x", padx=26, pady=(6, 8))
        self.ribbon_status = tk.Label(ribbon, text="◌ 正在加载…", bg=T.BG, fg=T.CYAN_SOFT,
                                      font=T.ui_font(self.root, 9, "bold"))
        self.ribbon_status.pack(side="left")
        self._ribbon_dot = lambda: tk.Label(ribbon, text="·", bg=T.BG, fg=T.FAINT, font=T.ui_font(self.root, 9))
        self._ribbon_dot().pack(side="left", padx=8)
        self.ribbon_conv = tk.Label(ribbon, text=f"会话 {self.conv_id}", bg=T.BG, fg=T.TEXT_DIM,
                                    font=T.ui_font(self.root, 9))
        self.ribbon_conv.pack(side="left")
        self._ribbon_dot().pack(side="left", padx=8)
        self.ribbon_turns = tk.Label(ribbon, text="— 轮", bg=T.BG, fg=T.TEXT_DIM, font=T.ui_font(self.root, 9))
        self.ribbon_turns.pack(side="left")
        self._ribbon_dot().pack(side="left", padx=8)
        self.ribbon_field = tk.Label(ribbon, text="场 t=—", bg=T.BG, fg=T.TEXT_DIM, font=T.ui_font(self.root, 9))
        self.ribbon_field.pack(side="left")
        self._ribbon_dot().pack(side="left", padx=8)
        self.ribbon_vram = tk.Label(ribbon, text="显存 —", bg=T.BG, fg=T.TEXT_DIM, font=T.ui_font(self.root, 9))
        self.ribbon_vram.pack(side="left")

        self.pill_mode = Pill(ribbon, "真实 Qwen", bg="#0E2A2A", fg="#9DEFD7", border="#1F5950",
                              dot=T.GREEN, height=24, font=T.ui_font(self.root, 9))
        self.pill_mode.pack(side="right")
        self.pill_profile = Pill(ribbon, "SurgeMind · 实时档（无安全限制）", bg="#101C34", fg="#C1D2F2", border="#2A3E67",
                                 dot=T.VIOLET, height=24, font=T.ui_font(self.root, 9))
        self.pill_profile.pack(side="right", padx=(0, 8))

        # ---------------- main area
        self.main = tk.Frame(root, bg=T.BG)
        self.main.pack(fill="both", expand=True)
        self.main.grid_rowconfigure(0, weight=1)
        self.main.grid_columnconfigure(0, weight=1)
        self.main.grid_columnconfigure(1, weight=0)

        self.chat_col = tk.Frame(self.main, bg=T.BG)
        self.chat_col.grid(row=0, column=0, sticky="nsew")
        self.chat_col.grid_rowconfigure(0, weight=1)
        self.chat_col.grid_columnconfigure(0, weight=1)

        self.chat_view = ChatView(self.chat_col, on_suggestion=self._on_suggestion, on_retry=self._retry_initial,
                                  on_copy=self._on_copy_note)
        self.chat_view.grid(row=0, column=0, sticky="nsew")

        self.composer = Composer(self.chat_col, on_send=self._on_send, on_empty=self._on_empty_input,
                                 on_typing=self._on_typing)
        self.composer.grid(row=1, column=0, sticky="ew", pady=(2, 10))

        self.sidebar = StatusPanel(self.main, on_collapse=self._toggle_sidebar, width=338,
                                   mode_kind=self._guess_mode_kind(), realtime=self._guess_realtime())
        self.sidebar.grid(row=0, column=1, sticky="ns", pady=(0, 0))
        self._sidebar_open = bool(self.gui_state.get("sidebar_open", True))
        if not self._sidebar_open:
            self.sidebar.grid_remove()
            self.btn_status.set_text("显示状态")
        else:
            self.btn_status.set_text("隐藏状态")

        # ---------------- toast (floating over chat top)
        self._toast = tk.Label(root, text="", bg="#14284A", fg=T.TEXT, font=T.ui_font(root, 9),
                               padx=16, pady=8, highlightbackground="#31588A", highlightthickness=1)
        self._toast.place_forget()
        # keyboard shortcuts
        root.bind("<Control-n>", lambda _e: self._on_new_session())
        root.bind("<Control-comma>", lambda _e: self._open_settings())

    # ================================================================== UI state helpers
    def _guess_profile(self) -> str:
        if getattr(self.args, "profile", None):
            return self.args.profile
        if self.settings.get("profile"):
            return self.settings["profile"]
        return "product"

    def _guess_meta(self, conv_id: str | None = None) -> dict:
        prof = self._guess_profile()
        try:
            root = eb.resolve_product_root(getattr(self.args, "product_root", None))
            defaults = cs.profile_defaults(prof, root)
            state_dir = str(self.args.state_dir) if getattr(self.args, "state_dir", None) else str(root / "state")
        except Exception:
            defaults = cs.profile_defaults(prof, None)
            state_dir = str(getattr(self.args, "state_dir", "") or (cs.DATA_DIR / "state"))
        mode_kind = self._guess_mode_kind()
        rt_guess = self._guess_realtime()
        rt_meta = {
            "enabled": rt_guess, "requested": rt_guess, "source": "flag" if rt_guess else "none",
            "mode": "realtime_pure_string" if rt_guess else "hybrid_raw_turns",
            "context_mode": "pure_string" if rt_guess else "raw_recent_turns",
            "raw_history_in_prompt": False if rt_guess else None,
            "tick_ms": int(getattr(self.args, "realtime_tick_ms", None) or 500),
        }
        return {
            "profile": prof, "conversation_id": conv_id or self.conv_id,
            "mock": bool(getattr(self.args, "mock", False)), "state_dir": state_dir,
            "knobs": defaults,
            "mode": mode_kind,
            "mode_label": ("拟人弦·实时（纯弦上下文）" if (mode_kind == "humanlike" and rt_guess) else eb.MODE_LABELS.get(mode_kind, mode_kind)),
            "realtime": rt_meta,
            "humanlike": {
                "enabled": mode_kind == "humanlike", "requested": bool(getattr(self.args, "humanlike", False)),
                "source": "flag" if getattr(self.args, "humanlike", False) else "none",
                "mode": "humanlike",
                "mode_label": "拟人弦·实时（纯弦上下文）" if (mode_kind == "humanlike" and rt_guess) else "拟人弦 v2",
                "variant": "realtime_pure_string" if rt_guess else "hybrid_raw_turns",
                "context_mode": "pure_string" if rt_guess else "raw_recent_turns",
                "raw_history_in_prompt": False if rt_guess else None,
                "realtime": rt_meta,
            },
            "string_core": {"enabled": mode_kind == "string"},
        }

    def _guess_mode_kind(self) -> str:
        args = self.args
        if getattr(args, "string", False):
            return "string"
        if (getattr(args, "humanlike", False) or getattr(args, "humanlike_realtime", False)) and not getattr(args, "classic", False):
            return "humanlike"
        return "classic"

    def _guess_realtime(self) -> bool:
        args = self.args
        if getattr(args, "string", False) or getattr(args, "classic", False):
            return False
        return bool(getattr(args, "humanlike_realtime", False))

    def _realtime_on(self, snapshot: dict | None = None) -> bool:
        snap = snapshot if snapshot is not None else (self.snapshot or {})
        if not snap.get("state") and not snap.get("last") and not self.meta:
            return self._guess_realtime()
        rt = eb.extract_realtime(state=snap.get("state"), startup=snap.get("startup"), record=snap.get("last"),
                                 cfg=self.cfg, meta=self.meta)
        return bool(rt.get("enabled"))

    def _realtime_info(self, snapshot: dict | None = None) -> dict:
        snap = snapshot if snapshot is not None else (self.snapshot or {})
        return eb.extract_realtime(state=snap.get("state"), startup=snap.get("startup"), record=snap.get("last"),
                                   cfg=self.cfg, meta=self.meta)

    def _self_talk_info(self, snapshot: dict | None = None, tick: dict | None = None) -> dict:
        snap = snapshot if snapshot is not None else (self.snapshot or {})
        st = eb.extract_self_talk(state=snap.get("state"), startup=snap.get("startup"), record=snap.get("last"),
                                  cfg=self.cfg, meta=self.meta, tick=tick)
        # merge engine-reported recent items with app-side captured items
        merged: list[dict] = []
        seen: set[tuple[str, str]] = set()
        for it in list(st.get("recent") or []) + list(self._st_items or []):
            if not isinstance(it, dict):
                continue
            key = (str(it.get("text") or ""), str(it.get("ts") or ""))
            if key in seen or not key[0]:
                continue
            seen.add(key)
            merged.append(it)
        st["recent"] = merged[-3:]
        st["last"] = merged[-1] if merged else None
        return st

    @staticmethod
    def _selftalk_record_info(rec: dict) -> dict | None:
        """Return self-talk item info if a history record is a 独白/主动开口 record."""
        if not isinstance(rec, dict):
            return None
        st = rec.get("self_talk")
        role = str(rec.get("role") or rec.get("sender") or "").lower()
        kind = str(rec.get("kind") or rec.get("type") or rec.get("source") or "").lower()
        proactive = rec.get("proactive")
        is_st = bool(
            (isinstance(st, dict) and st) or st is True or proactive is True
            or role in ("self", "selftalk", "self_talk", "proactive", "assistant_proactive")
            or kind in ("self_talk", "selftalk", "proactive", "monologue", "inner")
        )
        if not is_st:
            return None
        text = rec.get("assistant") or rec.get("text") or rec.get("content") or rec.get("monologue") or rec.get("reply") or ""
        text = str(text).strip()
        if not text:
            return None
        st_d = st if isinstance(st, dict) else {}
        mode = str(rec.get("mode") or rec.get("channel") or st_d.get("mode") or ("chat" if proactive else "inner")).lower()
        is_chat = bool(proactive if proactive is not None else (rec.get("chat", rec.get("to_chat", mode == "chat"))))
        return {
            "text": text,
            "ts": rec.get("ts") or rec.get("time") or st_d.get("ts"),
            "mode": "chat" if is_chat else "inner",
            "proactive": is_chat,
            "mock": bool(rec.get("mock", st_d.get("mock", False))),
            "p_speak_raw": rec.get("p_speak_raw", rec.get("p_speak", st_d.get("p_speak_raw", st_d.get("p_speak")))),
            "p_speak_eff": rec.get("p_speak_eff", rec.get("p_speak", st_d.get("p_speak_eff", st_d.get("p_speak")))),
            "candidate": rec.get("candidate", rec.get("candidate_id", st_d.get("candidate"))),
            "history_written": True,
            "raw": rec,
        }

    @classmethod
    def _selftalk_items_from_history(cls, history: list[dict]) -> list[dict]:
        items: list[dict] = []
        for rec in history or []:
            it = cls._selftalk_record_info(rec)
            if it:
                items.append(it)
        return items[-8:]

    def _mode_kind(self, snapshot: dict | None = None) -> str:
        """Current runtime mode: humanlike | string | classic (engine state wins)."""
        snap = snapshot if snapshot is not None else (self.snapshot or {})
        if not snap.get("state") and not snap.get("last") and not self.meta:
            return self._guess_mode_kind()
        kind = eb.mode_kind(state=snap.get("state"), startup=snap.get("startup"), record=snap.get("last"),
                            cfg=self.cfg, meta=self.meta)
        if kind == "classic" and not snap.get("state") and self.meta:
            return self.meta.get("mode") or self._guess_mode_kind()
        return kind

    def _humanlike_info(self, snapshot: dict | None = None) -> dict:
        snap = snapshot if snapshot is not None else (self.snapshot or {})
        return eb.extract_humanlike(state=snap.get("state"), startup=snap.get("startup"),
                                    record=snap.get("last"), cfg=self.cfg, meta=self.meta)

    def _auto_phrases(self) -> list[str]:
        return AUTO_PHRASES_HUMANLIKE if self._mode_kind() == "humanlike" else AUTO_PHRASES

    def _apply_mode_ui(self) -> None:
        """Empty-state chips / hint follow the active mode."""
        try:
            if self._mode_kind() == "humanlike":
                self.chat_view.set_suggestions(HUMANLIKE_CHIPS)
                if self._realtime_on():
                    self.chat_view.set_mode_hint(
                        "拟人弦·实时（纯弦上下文）：快慢两根弦后台实时涨落；Qwen 只看到静态系统提示 + 【记忆】召回块 + 当前句（不放最近原文）。"
                        "机制可视化 ≠ 人评/像人；fast 召回实验性、slow+FiLM 仅边界信号；仍可能记错/答非所问，不宣称已记住 / 真实情绪。")
                else:
                    self.chat_view.set_mode_hint(
                        "拟人弦 v2 已启用：fast 事实召回 + slow+FiLM 语气调制 + 最近几轮原文；"
                        "仍可能记错或答非所问，不宣称已记住 / 稳定拟人 / 真实情绪。")
            else:
                self.chat_view.set_suggestions(None)
                self.chat_view.set_mode_hint(None)
        except tk.TclError:
            pass

    def _apply_ready_state(self, mode: str) -> None:
        """mode: loading | ready | busy | error | closing"""
        try:
            if mode == "ready":
                self.composer.set_busy(False)
                self.composer.set_placeholder("说点什么吧…（Enter 发送 · Shift+Enter 换行）")
                self.composer.set_enabled(True)
                enabled = self.op == "idle" and not self.closing
                self.btn_new.set_enabled(enabled)
                self.btn_settings.set_enabled(enabled)
            elif mode == "busy":
                self.composer.set_placeholder("正在组织回复…")
                self.composer.set_busy(True)
                self.composer.set_enabled(False)
                self.btn_new.set_enabled(False)
                self.btn_settings.set_enabled(False)
            elif mode == "loading":
                self.composer.set_busy(False)
                self.composer.set_placeholder("引擎加载中，稍候就能开聊…")
                self.composer.set_enabled(False)
                self.btn_new.set_enabled(False)
                self.btn_settings.set_enabled(False)
            elif mode == "error":
                self.composer.set_busy(False)
                self.composer.set_placeholder("引擎未就绪 · 点击上方「重试加载」")
                self.composer.set_enabled(False)
                self.btn_new.set_enabled(False)
                self.btn_settings.set_enabled(False)
            elif mode == "closing":
                self.btn_new.set_enabled(False)
                self.btn_settings.set_enabled(False)
                self.composer.set_enabled(False)
        except tk.TclError:
            pass

    def _set_profile_pill(self, profile: str) -> None:
        profile = profile if profile in cs.PROFILE_LABELS else "product"
        if profile == "experimental":
            self.pill_profile.set(text=f"EXPERIMENTAL · {cs.PROFILE_LABELS[profile]}", fg="#D9C9FF",
                                  bg="#231A42", border="#514087", dot="#B49CFF")
        else:
            self.pill_profile.set(text=f"SurgeMind · {cs.PROFILE_LABELS[profile]}", fg="#C1D2F2",
                                  bg="#101C34", border="#2A3E67", dot=T.VIOLET)

    def _set_mode_pill(self, mock: bool, known: bool = True, mode_kind: str = "classic",
                       realtime: bool = False) -> None:
        if not known:
            self.pill_mode.set(text="准备中…", fg=T.TEXT_DIM, bg="#111B30", border=T.BORDER, dot=T.FAINT)
        elif mode_kind == "humanlike":
            if realtime:
                if mock:
                    self.pill_mode.set(text="拟人弦·实时 · MOCK 占位", fg="#FFD08A", bg="#2C2212", border="#5C4620", dot=T.AMBER)
                else:
                    self.pill_mode.set(text="拟人弦·实时 · 真实 Qwen", fg="#DCCFFF", bg="#1D1838", border="#4E3E8E", dot="#B49CFF")
            elif mock:
                self.pill_mode.set(text="拟人弦 v2 · MOCK 占位", fg="#FFD08A", bg="#2C2212", border="#5C4620", dot=T.AMBER)
            else:
                self.pill_mode.set(text="拟人弦 v2 · 真实 Qwen", fg="#DCCFFF", bg="#1D1838", border="#4E3E8E", dot="#B49CFF")
        elif mode_kind == "string":
            if mock:
                self.pill_mode.set(text="旧弦实验 · MOCK 占位", fg="#FFD08A", bg="#2C2212", border="#5C4620", dot=T.AMBER)
            else:
                self.pill_mode.set(text="旧弦实验 · 真实 Qwen", fg="#8FEAFF", bg="#0D2638", border="#1E5470", dot=T.CYAN)
        elif mock:
            self.pill_mode.set(text="MOCK 离线演示 · 非真实生成", fg="#FFD08A", bg="#2C2212", border="#5C4620", dot=T.AMBER)
        else:
            self.pill_mode.set(text="真实 Qwen · 本地推理", fg="#9DEFD7", bg="#0E2A2A", border="#1F5950", dot=T.GREEN)

    def _show_loading_ui(self) -> None:
        prof = self._guess_profile()
        mock = bool(getattr(self.args, "mock", False))
        mode_kind = self._guess_mode_kind()
        rt_guess = self._guess_realtime()
        meta = self._guess_meta()
        self._set_profile_pill(prof)
        self._set_mode_pill(mock, mode_kind=mode_kind, realtime=rt_guess)
        self.ribbon_status.configure(text="◌ 正在加载引擎…", fg=T.CYAN_SOFT)
        self.ribbon_conv.configure(text=f"会话 {self.conv_id}")
        self.ribbon_turns.configure(text="— 轮")
        self.ribbon_field.configure(text=("拟人弦·实时 · 准备中" if (mode_kind == "humanlike" and rt_guess) else ("拟人弦 v2 · 准备中" if mode_kind == "humanlike" else ("弦 · 准备中" if mode_kind == "string" else "场 t=—"))))
        self.ribbon_vram.configure(text="显存 —")
        self.sidebar.show_loading(meta, "正在加载引擎…")
        if mode_kind == "humanlike" and rt_guess:
            mock_hint = "MOCK 模式：不加载 Qwen；后台快慢弦 tick 真实演进（纯 CPU），FiLM 不生效（mock_no_qwen）；纯弦上下文不放最近原文；回复为 [mock] 占位，不代表真实生成。"
            real_hint = "首次加载 Qwen + 快慢弦/实时纯弦模块 + 参数哈希约需 15–40 秒；启动后后台按 ~%dms 推进快慢弦（不调 Qwen、不写 history）。" % (int(getattr(self.args, "realtime_tick_ms", None) or 500))
        elif mode_kind == "humanlike":
            mock_hint = "MOCK 模式：不加载 Qwen；fast 有资产则 CPU 跑，slow+FiLM 不生效（mock_no_qwen）；回复为 [mock] 占位，不代表真实生成。"
            real_hint = "首次加载 Qwen + 拟人弦 v2 模块 + 参数哈希约需 20–40 秒；之后每轮生成约数秒（含 fast 召回 / FiLM 调制）。"
        else:
            mock_hint = "MOCK 模式：不加载 Qwen 权重，几秒即可；回复为占位文本，不代表真实生成。"
            real_hint = "首次加载 Qwen + 参数哈希约需 15–35 秒（安静时约 9–12 秒）；之后每轮生成约数秒。"
        detail = (mock_hint if mock else real_hint) + " 加载期间界面仍可响应。"
        self.chat_view.show_loading("正在准备本地引擎…", detail=detail)

    def _update_ribbon_from_snapshot(self, status_text: str | None = None, status_color: str | None = None) -> None:
        try:
            snap = self.snapshot or {}
            state = snap.get("state") or {}
            last = snap.get("last") or {}
            meta = self.meta or {}
            mock = bool(state.get("mock", meta.get("mock", getattr(self.args, "mock", False))))
            sc = state.get("string_core") or {}
            string_on = bool(sc.get("enabled"))
            hl = eb.extract_humanlike(state=state, startup=snap.get("startup"), record=last,
                                      cfg=self.cfg, meta=meta)
            humanlike_on = bool(hl.get("enabled")) or state.get("mode") == "humanlike" or state.get("backend") == "humanlike" \
                or (last or {}).get("mode") == "humanlike" or (last or {}).get("backend") == "humanlike"
            rt_info = eb.extract_realtime(state=state, startup=snap.get("startup"), record=last, cfg=self.cfg, meta=meta)
            realtime_on = bool(rt_info.get("enabled")) and humanlike_on
            mode_kind = "humanlike" if humanlike_on else ("string" if string_on else "classic")
            if status_text is None:
                if humanlike_on and realtime_on:
                    status_text = "● 就绪 · 拟人弦·实时" + (" · MOCK" if mock else "")
                    status_color = T.AMBER if mock else "#C9B8FF"
                elif humanlike_on:
                    status_text = "● 就绪 · 拟人弦 v2" + (" · MOCK" if mock else "")
                    status_color = T.AMBER if mock else "#C9B8FF"
                elif string_on:
                    status_text = "● 就绪 · 弦实验模式" + (" · MOCK" if mock else "")
                    status_color = T.AMBER if mock else T.CYAN_SOFT
                else:
                    status_text = "● 就绪 · MOCK 离线演示" if mock else "● 就绪 · 真实 Qwen"
                    status_color = T.AMBER if mock else T.GREEN
            self.ribbon_status.configure(text=status_text, fg=status_color or T.CYAN_SOFT)
            self.ribbon_conv.configure(text=f"会话 {state.get('conversation_id') or self.conv_id}")
            turns = state.get("turn_count")
            self.ribbon_turns.configure(text=("— 轮" if turns is None else f"{turns} 轮"))
            f = state.get("field") or {}
            if humanlike_on and realtime_on:
                rt_fast = rt_info.get("fast") or {}
                rt_ticks = rt_info.get("ticks") or {}
                total_t = rt_ticks.get("total", rt_info.get("ticks_total"))
                energy = rt_fast.get("energy", rt_fast.get("mean_a"))
                amp_mean = rt_fast.get("amplitude_mean", rt_fast.get("mean_a"))
                parts = ["拟人弦·实时"]
                if total_t is not None:
                    parts.append(f"tick {total_t}")
                if energy is not None:
                    try:
                        parts.append(f"能量 {float(energy):.2f}")
                    except Exception:
                        pass
                elif amp_mean is not None:
                    try:
                        parts.append(f"幅度 {float(amp_mean):.2f}")
                    except Exception:
                        pass
                if rt_info.get("fallback"):
                    parts.append("回落静态召回")
                self.ribbon_field.configure(text=" · ".join(parts))
            elif humanlike_on:
                fast = hl.get("fast") or {}
                facts = fast.get("facts") if isinstance(fast.get("facts"), list) else []
                n = fast.get("n_facts", len(facts))
                try:
                    n_int = int(n) if isinstance(n, (int, float)) else len(facts)
                except Exception:
                    n_int = len(facts)
                if hl.get("fallback"):
                    reason = str(hl.get("fallback_reason") or "fallback")
                    self.ribbon_field.configure(text=f"拟人弦 v2 · 回落 base（{reason[:24]}）")
                elif fast.get("used") or facts:
                    self.ribbon_field.configure(text=f"拟人弦 v2 · 召回 {n_int} 条")
                else:
                    self.ribbon_field.configure(text="拟人弦 v2 · fast 待命/未命中")
            elif string_on:
                ro_sc = sc.get("readout") or {}
                self.ribbon_field.configure(text=f"弦 · {sc.get('mode', 'string')}" + (f" · {ro_sc.get('layout_full')}槽" if ro_sc.get("layout_full") else ""))
            else:
                self.ribbon_field.configure(text=f"场 t={f.get('t', '—')}")
            vram = (last or {}).get("vram") or {}
            if mock:
                vr = "显存 —（MOCK）"
            elif vram.get("cuda"):
                vr = f"显存 {vram.get('used_gb', '—')}/{vram.get('total_gb', '—')}GB"
            else:
                vr = "显存 —"
            self.ribbon_vram.configure(text=vr)
            prof = meta.get("profile") or state.get("profile") or self._guess_profile()
            self._set_profile_pill(prof)
            self._set_mode_pill(mock, mode_kind=mode_kind, realtime=realtime_on)
        except tk.TclError:
            pass

    # ================================================================== autonomous idle evolution
    def _stop_idle_loop(self) -> None:
        """Cancel the pending idle-tick timer (does not touch the engine)."""
        if self._idle_after is not None:
            try:
                self.root.after_cancel(self._idle_after)
            except Exception:
                pass
            self._idle_after = None

    def _start_idle_loop(self) -> None:
        """Start fixed-interval, no-message field evolution (when enabled and idle).

        The field evolves by itself at `field.tick_seconds` (default 0.2s) through
        `engine.autonomous_tick(1)`: no Qwen call, no history turn, no self-talk.
        User messages always pre-empt: `_on_send` cancels the timer and ticks pause
        while `op != 'idle'`; after a turn finishes they resume.
        """
        self._stop_idle_loop()
        if self._exiting or self.closing or self.engine is None:
            return
        # 拟人弦·实时：后台实时涨落（快慢两弦 tick；不调 Qwen、不写 history、不自言自语）。
        if self._mode_kind() == "humanlike" and self._realtime_on():
            rt_meta = (self.meta or {}).get("realtime") or {}
            try:
                tick_ms = int(rt_meta.get("tick_ms") or 500)
            except Exception:
                tick_ms = 500
            tick_ms = max(120, min(2000, tick_ms))
            self._rt_tick_ms = float(tick_ms)
            self._idle_tick_seconds = self._rt_tick_ms / 1000.0
            self._rt_refresh_every = max(1, int(round(1000.0 / self._rt_tick_ms)))
            self._idle_enabled = True
            self._idle_activity = 0.5
            if not hasattr(self.engine, "autonomous_tick"):
                self._idle_enabled = False
                self.log.write("realtime_tick_unsupported", note="engine has no autonomous_tick")
                return
            if not self._rt_logged:
                self._rt_logged = True
                self.log.write("realtime_tick_loop_start", tick_ms=self._rt_tick_ms,
                               refresh_every=self._rt_refresh_every, mode="realtime_pure_string",
                               auto_idle=bool(self.auto_mode),
                               note="background ticks call engine.autonomous_tick(1) on coupled fast/slow strings; no Qwen, no history, no self-talk")
            self._schedule_idle(self._rt_tick_ms / 1000.0)
            return
        # 旧 hybrid：不使用旧手写场，不启动后台 idle tick。
        if self._mode_kind() == "humanlike":
            self._idle_enabled = False
            if not self._idle_hl_logged:
                self._idle_hl_logged = True
                self.log.write("idle_evolution_disabled", reason="humanlike_hybrid_no_idle_tick",
                               note="hybrid humanlike only responds to user messages; no background idle ticks/Qwen calls")
            return
        try:
            fcfg = (self.cfg or {}).get("field") or {}
            self._idle_enabled = bool(fcfg.get("autonomous_evolution", True))
            self._idle_tick_seconds = max(0.05, float(fcfg.get("tick_seconds", 0.2)))
        except Exception:
            self._idle_enabled, self._idle_tick_seconds = True, 0.2
        # Auto-test mode stays deterministic (field_t=120 for 3 turns) unless the
        # dedicated env flag asks to exercise idle evolution too.
        if self.auto_mode and os.environ.get("SURGECHAT_AUTO_IDLE", "0") != "1":
            self._idle_enabled = False
        if not self._idle_enabled or not hasattr(self.engine, "autonomous_tick"):
            if not hasattr(self.engine, "autonomous_tick") and not self._idle_unsupported:
                self._idle_unsupported = True
                self.log.write("idle_evolution_unsupported", note="engine has no autonomous_tick")
            return
        self._idle_unsupported = False
        self._idle_activity = 0.35
        self.log.write("idle_evolution_start", tick_seconds=self._idle_tick_seconds,
                       auto_idle=bool(self.auto_mode),
                       adaptive=bool(((self.cfg or {}).get("field") or {}).get("autonomous_adaptive", True)))
        self._schedule_idle(self._idle_tick_seconds)

    def _schedule_idle(self, delay_s: float | None = None) -> None:
        if self._exiting or self.closing or self._idle_after is not None:
            return
        try:
            delay_ms = max(20, int(round((self._idle_tick_seconds if delay_s is None else delay_s) * 1000)))
            self._idle_after = self.root.after(delay_ms, self._on_idle_tick)
        except tk.TclError:
            self._idle_after = None

    def _on_idle_tick(self) -> None:
        self._idle_after = None
        if self._exiting or self.closing:
            return
        if self._mode_kind() == "humanlike" and self._realtime_on():
            self._on_realtime_tick()
            return
        if self._mode_kind() == "humanlike":
            self._idle_enabled = False
            return
        if not self._idle_enabled or self.engine is None or self.op != "idle":
            self._schedule_idle(0.25)
            return
        if not hasattr(self.engine, "autonomous_tick"):
            return
        try:
            # Tk callbacks run on the main thread where torch grad defaults to
            # enabled; engine.autonomous_tick requires the inference-only guard.
            try:
                import torch  # noqa: PLC0415
                grad_ctx = torch.no_grad()
            except Exception:
                grad_ctx = contextlib.nullcontext()
            with grad_ctx:
                res = self.engine.autonomous_tick(1)
        except Exception as exc:
            self.log.write("idle_tick_error", error=eb.format_exception(exc)[-2000:])
            self._schedule_idle(1.0)
            return
        self._idle_ticks += 1
        # Non-fixed cadence: high field activity -> shorter wall interval, calm ->
        # longer; the per-tick dynamics already have amplitude-dependent speeds.
        # (Adaptive global scheduler; per-token event buckets are a later option.)
        next_delay = self._next_idle_delay(res)
        # Cheap every-tick ribbon update; fuller state/sidebar refresh ~1/s.
        field_info = (res or {}).get("field") or {}
        try:
            ft = field_info.get("t_after", field_info.get("t"))
            if ft is None:
                ft = self.engine._field_t()
            self.ribbon_field.configure(text=f"场 t={ft}")
        except Exception:
            pass
        refresh_every = max(1, int(round(1.0 / self._idle_tick_seconds)))
        if self._idle_ticks % refresh_every == 0:
            try:
                last = self.engine.history[-1] if self.engine.history else None
                self.snapshot = {"state": self.engine.state(), "last": last, "startup": self.engine.startup_info}
                self.sidebar.update(self.snapshot, self.meta,
                                    status_text="● 就绪 · 场自行涨落", status_color=T.CYAN_SOFT)
                self._update_ribbon_from_snapshot(status_text="● 就绪 · 场自行涨落", status_color=T.CYAN_SOFT)
            except Exception as exc:
                self.log.write("idle_refresh_error", error=eb.format_exception(exc)[-1000:])
        if self._idle_ticks - self._idle_last_log >= max(1, int(round(5.0 / self._idle_tick_seconds))):
            self._idle_last_log = self._idle_ticks
            try:
                field_info = (res or {}).get("field") or {}
                self.log.write("idle_ticks", ticks=self._idle_ticks,
                               field_t=field_info.get("t_after"),
                               top=[t.get("token") for t in (field_info.get("top") or [])],
                               speech_p=field_info.get("speech_p"),
                               mean_a=field_info.get("mean_a"),
                               activity=round(self._idle_activity, 3),
                               next_delay_s=round(next_delay, 3),
                               tick_seconds=self._idle_tick_seconds)
            except Exception:
                pass
        self._schedule_idle(next_delay)

    def _on_realtime_tick(self) -> None:
        """Timer callback (Tk thread) for 拟人弦·实时 background ticks.

        Only schedules a short-lived daemon worker; the engine call
        ``autonomous_tick(1)`` plus the read-only ``state()`` snapshot run on
        that worker under ``self._rt_lock``.  Tk never blocks on the engine.
        No Qwen call, no history record, no self-talk.  Ticks pause while a user
        turn is in flight (`_on_send` sets the pause event and stops the timer;
        `_on_turn_done` clears it and restarts the timer).  The worker holds
        ``_rt_lock``, which turn/close workers also take, so engine calls never
        overlap.
        """
        self._idle_after = None
        if self._exiting or self.closing or self.engine is None:
            return
        if not hasattr(self.engine, "autonomous_tick"):
            self._idle_enabled = False
            return
        if self._rt_tick_inflight:
            self._schedule_idle(0.1)
            return
        if self._st_inflight:
            # A self-talk Qwen generation is in flight; defer the next tick.
            self._schedule_idle(0.15)
            return
        if self.op != "idle" or self._rt_pause_event.is_set():
            self._schedule_idle(0.15)
            return
        engine = self.engine
        self._rt_tick_inflight = True
        self._rt_tick_seq += 1
        seq = self._rt_tick_seq

        def work() -> None:
            t0 = time.perf_counter()
            snap_err = None
            try:
                try:
                    import torch  # noqa: PLC0415
                    grad_ctx = torch.no_grad()
                except Exception:
                    grad_ctx = contextlib.nullcontext()
                with grad_ctx:
                    with self._rt_lock:
                        if (self._exiting or self.closing or self._rt_pause_event.is_set()
                                or self.engine is not engine or self.op != "idle"):
                            self._q.put(("rt_tick_skipped", {"seq": seq, "reason": "paused_or_busy"}))
                            return
                        res = engine.autonomous_tick(1)
                        snap = None
                        try:
                            snap = {"state": engine.state(),
                                    "last": engine.history[-1] if engine.history else None,
                                    "startup": engine.startup_info}
                        except Exception as snap_exc:  # tick still counts even if snapshot fails
                            snap = None
                            snap_err = eb.format_exception(snap_exc)[-800:]
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._q.put(("rt_tick", {"seq": seq, "engine": engine,
                                         "result": res if isinstance(res, dict) else {},
                                         "snapshot": snap, "elapsed_ms": elapsed_ms,
                                         "at": time.time(), "snap_error": snap_err}))
            except BaseException as exc:  # noqa: BLE001
                self._q.put(("rt_tick_error", {"seq": seq, "engine": engine,
                                               "error": eb.format_exception(exc)[-1500:],
                                               "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                                               "at": time.time()}))

        threading.Thread(target=work, name=f"surgechat-rt-tick-{seq}", daemon=True).start()

    def _rt_log_tick(self, res: dict, elapsed_ms: Any = None) -> None:
        """Write a periodic realtime tick summary (ticks, strings, closed-loop fields)."""
        try:
            snap = self.snapshot or {}
            rt = eb.extract_realtime(state=snap.get("state"), startup=snap.get("startup"),
                                     record=snap.get("last"), cfg=self.cfg, meta=self.meta)
            fast = rt.get("fast") if isinstance(rt.get("fast"), dict) else {}
            slow = rt.get("slow") if isinstance(rt.get("slow"), dict) else {}
            ticks = rt.get("ticks") if isinstance(rt.get("ticks"), dict) else {}
            loop = eb.extract_loop(rt)
            res_d = res if isinstance(res, dict) else {}
            self.log.write(
                "realtime_ticks", idle_ticks=self._idle_ticks, seq=self._rt_tick_seq,
                performed=res_d.get("performed"), skipped=res_d.get("skipped"),
                skip_reason=res_d.get("skip_reason"), res_ticks_total=res_d.get("ticks_total"),
                res_tick_mode=res_d.get("tick_mode"), res_elapsed_ms=res_d.get("elapsed_ms"),
                app_tick_elapsed_ms=elapsed_ms,
                ticks_total=ticks.get("total"), ticks_cue=ticks.get("cue"),
                ticks_quiet=ticks.get("quiet"), ticks_med=ticks.get("med"),
                fast_energy=fast.get("energy"), fast_trigger=fast.get("trigger", fast.get("p_speak")),
                fast_swaps=fast.get("swaps"), slow_norm=slow.get("norm"),
                slow_mod=slow.get("slow_mod"), loop=loop,
                fallback=rt.get("fallback"), realtime_fallback=res_d.get("fallback"),
                qwen_called=res_d.get("qwen_called"), history_written=res_d.get("history_written"),
                self_talk=res_d.get("self_talk"),
            )
        except Exception:
            pass

    def _on_rt_tick(self, payload: dict) -> None:
        """Tk-thread consumer for a completed background tick (never touches the engine)."""
        self._rt_tick_inflight = False
        if self._exiting or self.closing:
            return
        engine = payload.get("engine")
        if engine is not self.engine:
            if self.op == "idle":
                self._schedule_idle(0.15)
            return
        res = payload.get("result") if isinstance(payload.get("result"), dict) else {}
        snap = payload.get("snapshot")
        self._rt_last_res = res
        self._rt_last_tick_at = payload.get("at") or time.time()
        self._idle_ticks += 1
        if self.op == "idle" and snap:
            self.snapshot = snap
            try:
                loc = " · MOCK" if self.is_mock else ""
                self.sidebar.update(snap, self.meta,
                                    status_text=f"● 就绪 · 拟人弦·实时{loc} · 后台涨落中",
                                    status_color=T.AMBER if self.is_mock else "#C9B8FF",
                                    app_idle_ticks=self._idle_ticks, tick_ms=self._rt_tick_ms,
                                    self_talk_items=self._st_items)
                self._update_ribbon_from_snapshot(status_text=f"● 就绪 · 拟人弦·实时{loc} · 实时涨落",
                                                  status_color=T.AMBER if self.is_mock else "#C9B8FF")
            except Exception as exc:
                self.log.write("realtime_refresh_error", error=eb.format_exception(exc)[-1200:])
        if payload.get("snap_error"):
            self.log.write("realtime_snapshot_error", error=payload.get("snap_error"))
        # 弦·独白 / proactive self-talk: tick only reports due/events; generation
        # runs on its own daemon worker (never inside the tick worker / Tk thread).
        try:
            st_res = res.get("self_talk") if isinstance(res.get("self_talk"), dict) else {}
            st_now = eb.extract_self_talk(state=(snap or {}).get("state"), startup=(snap or {}).get("startup"),
                                          record=(snap or {}).get("last"), cfg=self.cfg, meta=self.meta, tick=res)
            # `due` is the product's authoritative gate (candidate + cooldown + rate limit).
            # events/candidates lists are cumulative/sticky, so never use them as due.
            if st_res.get("due") is not None:
                due_tick = bool(st_res.get("due"))
            else:
                ev_last = st_res.get("last_event") if isinstance(st_res.get("last_event"), dict) else {}
                due_tick = bool(st_res.get("candidate") or ev_last.get("candidate") or st_now.get("due"))
            if due_tick and st_now.get("enabled") is not False and st_now.get("mode") != "off" and self.op == "idle":
                if self._spawn_self_talk(st_res):
                    self.log.write("selftalk_triggered_from_tick",
                                   tick_total=(st_now.get("ticks") if isinstance(st_now.get("ticks"), dict) else None),
                                   res_self_talk={k: st_res.get(k) for k in ("due", "events", "candidates", "candidate", "p_speak", "p_speak_raw", "p_speak_eff") if k in st_res})
        except Exception as exc:
            self.log.write("selftalk_trigger_check_error", error=eb.format_exception(exc)[-1000:])
        every = max(1, int(round(5.0 / max(0.05, self._idle_tick_seconds))))
        if self._idle_ticks == 1 or self._idle_ticks % every == 0:
            self._rt_log_tick(res, payload.get("elapsed_ms"))
        if self.op == "idle" and not self._rt_pause_event.is_set():
            self._schedule_idle(self._idle_tick_seconds)

    def _on_rt_tick_error(self, payload: dict) -> None:
        self._rt_tick_inflight = False
        self._rt_tick_errors += 1
        self.log.write("realtime_tick_error", error=payload.get("error"),
                       elapsed_ms=payload.get("elapsed_ms"), errors=self._rt_tick_errors)
        if self._exiting or self.closing:
            return
        if self.op == "idle" and not self._rt_pause_event.is_set():
            self._schedule_idle(min(2.0, self._idle_tick_seconds * (1 + min(4, self._rt_tick_errors))))

    def _on_rt_tick_skipped(self, payload: dict) -> None:
        self._rt_tick_inflight = False
        if self._exiting or self.closing:
            return
        if self.op == "idle" and not self._rt_pause_event.is_set():
            self._schedule_idle(0.12)

    # ------------------------------------------------------------------ 弦·独白 / self-talk
    def _spawn_self_talk(self, trigger: dict | None = None) -> bool:
        """Spawn a daemon worker to generate one 独白/主动开口 from a tick trigger.

        Tick itself never calls Qwen.  This worker takes ``_rt_lock`` so it is
        serialized with chat_turn / autonomous_tick / close; if a user turn is
        in flight (or starts before we get the lock) it is skipped/deferred.
        """
        if self._exiting or self.closing or self.engine is None:
            return False
        if self._st_inflight or self._rt_pause_event.is_set() or self.op != "idle":
            self.log.write("selftalk_deferred", op=self.op, inflight=self._st_inflight,
                           paused=self._rt_pause_event.is_set())
            return False
        if not hasattr(self.engine, "generate_self_talk"):
            if not self._st_unsupported_logged:
                self._st_unsupported_logged = True
                self.log.write("selftalk_unsupported", note="engine has no generate_self_talk; self-talk not generated")
            return False
        st = self._self_talk_info(tick=trigger if isinstance(trigger, dict) else None)
        if st.get("enabled") is False or st.get("mode") == "off":
            self.log.write("selftalk_skipped_disabled", mode=st.get("mode"), enabled=st.get("enabled"))
            return False
        now = time.time()
        if now - self._st_last_at < 0.6:
            return False
        self._st_last_at = now
        self._st_inflight = True
        engine = self.engine
        trig = trigger if isinstance(trigger, dict) else {"source": "realtime_tick", "due": True}
        self.log.write("selftalk_start", mode=st.get("mode"), mock=self.is_mock,
                       trigger={k: trig.get(k) for k in ("due", "events", "candidates", "candidate", "p_speak", "p_speak_raw", "p_speak_eff", "trigger") if k in trig})

        def work() -> None:
            t0 = time.perf_counter()
            try:
                try:
                    import torch  # noqa: PLC0415
                    grad_ctx = torch.no_grad()
                except Exception:
                    grad_ctx = contextlib.nullcontext()
                with grad_ctx:
                    with self._rt_lock:
                        if (self._exiting or self.closing or self.engine is not engine
                                or self._rt_pause_event.is_set() or self.op != "idle"):
                            self._q.put(("selftalk_error", {"engine": engine, "skipped": True,
                                                            "reason": "busy_or_closing", "op": self.op,
                                                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2)}))
                            return
                        try:
                            res = engine.generate_self_talk(trig)
                        except TypeError as exc:
                            if "argument" not in str(exc).lower() and "positional" not in str(exc).lower():
                                raise
                            res = engine.generate_self_talk()
                        snap = None
                        try:
                            snap = {"state": engine.state(),
                                    "last": engine.history[-1] if engine.history else None,
                                    "startup": engine.startup_info}
                        except Exception:
                            snap = None
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._q.put(("selftalk_done", {"engine": engine,
                                               "result": res if isinstance(res, dict) else {"text": str(res)},
                                               "trigger": trig, "snapshot": snap,
                                               "at": time.time(), "elapsed_ms": elapsed_ms}))
            except BaseException as exc:  # noqa: BLE001
                self._q.put(("selftalk_error", {"engine": engine, "error": eb.format_exception(exc)[-1800:],
                                                "at": time.time(),
                                                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2)}))

        threading.Thread(target=work, name="surgechat-selftalk", daemon=True).start()
        return True

    def _append_proactive_bubble(self, text: str, item: dict) -> bool:
        """Append a proactive monologue as an assistant bubble marked 主动/自言自语."""
        try:
            ts = item.get("ts")
            try:
                ts_f = float(ts) if ts is not None else time.time()
            except Exception:
                ts_f = time.time()
            meta = f"{fmt_clock(ts_f)} · 主动 · 自言自语" + (" · MOCK" if item.get("mock") else "")
            if item.get("p_speak_eff") is not None:
                try:
                    meta += f" · p_speak={float(item.get('p_speak_eff')):.2f}"
                except Exception:
                    pass
            if item.get("candidate") is not None:
                meta += f" · 候选 {item.get('candidate')}"
            self.chat_view.begin_assistant()
            self.chat_view.append_stream(text)
            self.chat_view.finish_assistant(
                text=text, meta=meta, ts=ts_f, was_empty=False,
                notice="主动开口/自言自语：由后台弦状态触发（机制演示/实验），不代表真实意识或情绪；可能不贴题。")
            return True
        except Exception as exc:
            self.log.write("selftalk_bubble_error", error=eb.format_exception(exc)[-1200:])
            return False

    def _on_selftalk_done(self, payload: dict) -> None:
        self._st_inflight = False
        if self._exiting:
            return
        engine = payload.get("engine")
        if engine is not self.engine:
            return
        res = payload.get("result") if isinstance(payload.get("result"), dict) else {}
        snap = payload.get("snapshot")
        text = str(res.get("text") or res.get("assistant") or res.get("content") or res.get("monologue") or "").strip()
        record = res.get("record") or res.get("history_record") or res.get("self_talk_record")
        mode = str(res.get("mode") or res.get("channel") or "").lower()
        proactive = res.get("proactive")
        if proactive is None:
            proactive = res.get("chat", res.get("to_chat", mode == "chat"))
        proactive = bool(proactive)
        mock = bool(res.get("mock", self.is_mock))
        p_raw = res.get("p_speak_raw", res.get("p_speak"))
        p_eff = res.get("p_speak_eff", res.get("p_speak"))
        ts = eb._ts_num(res.get("ts") or res.get("time") or res.get("at") or payload.get("at")) or time.time()
        trig = res.get("trigger") if isinstance(res.get("trigger"), dict) else {}
        pt = payload.get("trigger") if isinstance(payload.get("trigger"), dict) else {}
        pt_ev = pt.get("last_event") if isinstance(pt.get("last_event"), dict) else (
            pt.get("last_candidate") if isinstance(pt.get("last_candidate"), dict) else pt)
        if not trig or trig.get("tick") is None:
            trig = pt_ev if isinstance(pt_ev, dict) else trig
        candidate = res.get("candidate", res.get("candidate_id"))
        if candidate is None:
            candidate = trig.get("tick", trig.get("candidate_id", trig.get("id"))) if isinstance(trig, dict) else None
        chat_flag = bool(res.get("chat", proactive))
        history_written = res.get("history_written", res.get("appended_to_history", bool(chat_flag) and bool(text)))
        item = {
            "text": text, "ts": ts, "mode": "chat" if proactive else "inner", "product_mode": mode or None,
            "proactive": proactive, "mock": mock, "p_speak_raw": p_raw, "p_speak_eff": p_eff,
            "candidate": candidate, "history_written": bool(history_written),
            "self_msgs_fed": res.get("self_msgs_fed"),
        }
        appended = False
        if text:
            self._st_items.append(item)
            self._st_items = self._st_items[-8:]
        if snap:
            self.snapshot = snap
        if (not self.closing) and self.op == "idle":
            if text and proactive:
                appended = self._append_proactive_bubble(text, item)
            try:
                if snap:
                    self.sidebar.update(snap, self.meta, app_idle_ticks=self._idle_ticks,
                                        tick_ms=self._rt_tick_ms, self_talk_items=self._st_items)
                    self._update_ribbon_from_snapshot()
            except Exception as exc:
                self.log.write("selftalk_refresh_error", error=eb.format_exception(exc)[-1000:])
        ev_name = "selftalk_proactive" if proactive else "selftalk_inner"
        self._auto_events.append({"event": ev_name, "text": text[:140], "at": cs.now_iso(), "mock": mock,
                                  "mode": item["mode"], "appended_to_chat": appended})
        self.log.write("selftalk_done", text=text[:240], mode=item["mode"], proactive=proactive, mock=mock,
                       appended_to_chat=appended, history_written=bool(history_written),
                       record_saved=bool(record), p_speak_raw=p_raw, p_speak_eff=p_eff, candidate=candidate,
                       self_msgs_fed=res.get("self_msgs_fed"), elapsed_ms=payload.get("elapsed_ms"),
                       op=self.op, closing=self.closing)
        if self.op == "idle" and not self.closing and self._idle_enabled and self._idle_after is None and not self._rt_tick_inflight:
            self._schedule_idle(self._idle_tick_seconds)

    def _on_selftalk_error(self, payload: dict) -> None:
        self._st_inflight = False
        if payload.get("skipped"):
            self.log.write("selftalk_skipped", reason=payload.get("reason"), op=payload.get("op"),
                           elapsed_ms=payload.get("elapsed_ms"))
        else:
            self.log.write("selftalk_error", error=payload.get("error"), elapsed_ms=payload.get("elapsed_ms"))
            self._auto_errors.append("selftalk_error (generation failed; no bubble shown)")
        if self._exiting or self.closing:
            return
        if self.op == "idle" and self._idle_enabled and self._idle_after is None and not self._rt_tick_inflight:
            self._schedule_idle(self._idle_tick_seconds)

    def _next_idle_delay(self, res: dict | None) -> float:
        """Adaptive wall-clock interval for the next autonomous field tick.

        Default: 0.05s (active) .. 1.0s (calm).  The *dynamics* per tick are
        unchanged; only the scheduler cadence varies with current field activity
        (mean/top amplitude + speech probability).  Set
        field.autonomous_adaptive=false to fall back to fixed field.tick_seconds.
        """
        fcfg = (self.cfg or {}).get("field") or {}
        if not bool(fcfg.get("autonomous_adaptive", True)):
            return self._idle_tick_seconds
        try:
            lo = max(0.02, float(fcfg.get("autonomous_min_tick_seconds", 0.05)))
            hi = max(lo, float(fcfg.get("autonomous_max_tick_seconds", 1.0)))
        except Exception:
            lo, hi = 0.05, 1.0
        field = (res or {}).get("field") or {}
        try:
            mean_a = float(field.get("mean_a", 0.5) or 0.0)
            top_a = float(field.get("top_a_mean", mean_a) or mean_a)
            speech = float(field.get("speech_p", 0.0) or 0.0)
            # normalized activity 0..1 from amplitude (0.35..0.95) and speech_p; EMA smooth.
            act_a = max(0.0, min(1.0, (0.6 * mean_a + 0.4 * top_a - 0.35) / 0.60))
            act_s = max(0.0, min(1.0, speech * 5.0))
            raw = max(act_a, 0.7 * act_a + 0.3 * act_s)
            self._idle_activity = 0.7 * self._idle_activity + 0.3 * raw
            # high activity -> short (lo), calm -> long (hi)
            return max(lo, min(hi, lo + (hi - lo) * (1.0 - self._idle_activity)))
        except Exception:
            return self._idle_tick_seconds

    def toast(self, message: str, kind: str = "info", ms: int = 2800) -> None:
        if self._toast_after is not None:
            try:
                self.root.after_cancel(self._toast_after)
            except Exception:
                pass
            self._toast_after = None
        colors = {
            "info": ("#14284A", T.TEXT, "#31588A"),
            "ok": ("#0F2E2A", "#A9F5DF", "#216458"),
            "warn": ("#2E2412", "#FFD9A0", "#5E4A22"),
            "error": ("#321724", "#FFC4CF", "#6B3446"),
        }
        bg, fg, border = colors.get(kind, colors["info"])
        try:
            self._toast.configure(text=message, bg=bg, fg=fg, highlightbackground=border)
            self._toast.place(relx=0.5, y=148, anchor="n")
            self._toast.lift()
        except tk.TclError:
            return
        if self.auto_mode:
            self.log.write("toast", message=message, kind=kind)

        def hide():
            self._toast_after = None
            try:
                self._toast.place_forget()
            except tk.TclError:
                pass

        try:
            self._toast_after = self.root.after(max(600, int(ms)), hide)
        except tk.TclError:
            self._toast_after = None

    def _on_copy_note(self, note: str) -> None:
        self.toast(note, kind="ok", ms=1500)

    def _on_empty_input(self) -> None:
        self.composer.set_hint("先写点什么吧，再按 Enter 或点「发送」。", tone="warn")

    def _on_typing(self) -> None:
        pass

    def _tk_callback_error(self, exc, val, tb) -> None:
        text = "".join(traceback.format_exception(exc, val, tb))
        self.log.write("tk_callback_error", error=text[-4000:])
        if self.auto_mode:
            self._auto_errors.append(f"tk_callback_error: {val}")
            return
        try:
            from tkinter import messagebox
            messagebox.showerror("界面回调出错", f"已记录到日志：\n{self.log.path}\n\n{type(val).__name__}: {val}", parent=self.root)
        except Exception:
            pass

    # ================================================================== sidebar / settings
    def _toggle_sidebar(self) -> None:
        self._sidebar_open = not self._sidebar_open
        try:
            if self._sidebar_open:
                self.sidebar.grid()
                self.btn_status.set_text("隐藏状态")
            else:
                self.sidebar.grid_remove()
                self.btn_status.set_text("显示状态")
        except tk.TclError:
            pass
        self.gui_state["sidebar_open"] = self._sidebar_open
        cs.save_gui_state(self.gui_state)

    def _open_settings(self) -> None:
        if self.closing or self.op != "idle" or self.engine is None:
            self.toast("引擎空闲时才能修改设置；正在生成时请稍候。", kind="warn")
            return
        meta = self.meta or {}
        try:
            cur_profile = meta.get("profile") or self.effective_profile
            cur_knobs = meta.get("knobs") or cs.profile_defaults(cur_profile, Path(meta["product_root"]) if meta.get("product_root") else None)
            dlg = SettingsDialog(
                self.root, current_profile=cur_profile, current_knobs=cur_knobs,
                product_root=Path(meta["product_root"]) if meta.get("product_root") else None,
                on_saved=self._on_settings_saved, meta=meta,
            )
            self.settings_dialog = dlg
        except Exception as exc:
            self.log.write("settings_dialog_error", error=eb.format_exception(exc))
            self.toast(f"无法打开设置窗口：{type(exc).__name__}: {exc}", kind="error", ms=4000)

    def _on_settings_saved(self, profile: str, knobs: dict, saved: dict) -> None:
        self.settings = {
            "schema": 1, "profile": profile, "knobs": dict(saved.get("knobs") or {}),
            "path": saved.get("path"), "exists": True, "warnings": [],
        }
        self.log.write("settings_saved", profile=profile, override_knobs=saved.get("knobs"),
                       all_knobs=saved.get("all_knobs"), path=saved.get("path"))
        if self.closing:
            return
        if self.op != "idle" or self.engine is None:
            self.toast("设置已保存；当前正忙，重启 SurgeMind 后生效。", kind="warn", ms=3600)
            return
        # Compare rebuilt config to the running one; reload only if something changed.
        try:
            root = Path(self.meta["product_root"]) if self.meta and self.meta.get("product_root") else eb.resolve_product_root(getattr(self.args, "product_root", None))
            env = eb.import_engine_env(root)
            new_cfg, new_meta = eb.build_config(env, self.args, self.settings, self.conv_id,
                                                profile_override=profile, product_root=root)
        except Exception as exc:
            info = eb.describe_error(exc, stage="reload", meta=self.meta or {})
            self.log.write("settings_build_error", error=eb.format_exception(exc))
            if not self.auto_mode:
                from tkinter import messagebox
                messagebox.showerror(info["title"], f"{info['message']}\n\n{info['hint']}\n\n设置已保存到 gui_overrides.json；本次未重载。", parent=self.root)
            return
        if self.cfg is not None and new_cfg == self.cfg:
            self.toast("设置已保存（配置没有变化，无需重载）。", kind="ok")
            self._update_ribbon_from_snapshot()
            return
        # reload with kept history
        self._rt_pause_event.set()
        self._stop_idle_loop()
        self.op = "reloading"
        self._retry_override = profile
        self._retry_conv_id = self.conv_id
        self._apply_ready_state("loading")
        self.sidebar.show_loading(new_meta, "正在应用新设置…")
        self._update_ribbon_from_snapshot(status_text="◌ 正在应用设置并重载引擎…", status_color=T.CYAN_SOFT)
        self.chat_view.set_banner("正在应用新设置并重载引擎（保存会话 + 校验参数哈希 + 重新加载）…")
        self.toast("设置已保存；正在重载引擎…", kind="info", ms=2400)
        self.log.write("reload_start", profile=profile, knobs=new_meta.get("knobs"), conversation_id=self.conv_id)
        old = self.engine
        self._start_lifecycle_worker("reload", old_engine=old, conv_id=self.conv_id,
                                     settings=copy.deepcopy(self.settings), profile_override=profile)

    # ================================================================== engine load / reload / new session
    def _begin_initial_load(self, *, profile_override: str | None = None, conv_id: str | None = None) -> None:
        if self.closing:
            return
        if self.op in ("loading", "reloading", "turning", "closing"):
            return
        self._rt_pause_event.set()
        self._stop_idle_loop()
        if conv_id:
            self.conv_id = conv_id
        self.op = "loading"
        self._retry_override = profile_override
        self._retry_conv_id = self.conv_id
        self._apply_ready_state("loading")
        self._show_loading_ui()
        self.log.write("load_start", conversation_id=self.conv_id, profile_override=profile_override,
                       mock=bool(getattr(self.args, "mock", False)))
        self._start_lifecycle_worker("initial", old_engine=None, conv_id=self.conv_id,
                                     settings=copy.deepcopy(self.settings), profile_override=profile_override)

    def _retry_initial(self) -> None:
        if self.closing or self.op != "idle":
            return
        self._begin_initial_load(profile_override=self._retry_override, conv_id=self._retry_conv_id or self.conv_id)

    def _on_new_session(self) -> None:
        if self.closing or self.op != "idle" or self.engine is None:
            return
        self._rt_pause_event.set()
        self._stop_idle_loop()
        old_id = self.conv_id
        new_id = self._make_new_conv_id()
        self.op = "new_session"
        self.conv_id = new_id
        self._retry_override = self.effective_profile
        self._retry_conv_id = new_id
        self.gui_state["last_conversation_id"] = new_id
        cs.save_gui_state(self.gui_state)
        self._apply_ready_state("loading")
        self.chat_view.clear_messages()
        mock_hint = "MOCK 模式：几秒即可。" if (self.meta or {}).get("mock") else "真实 Qwen：正在关闭旧引擎并校验参数哈希，再加载新会话（约十几秒）。"
        self.chat_view.show_loading("正在新建会话…", detail=f"旧会话 {old_id} 仍保留在状态目录；{mock_hint}")
        meta_guess = dict(self.meta or self._guess_meta(new_id))
        meta_guess["conversation_id"] = new_id
        self.sidebar.show_loading(meta_guess, "正在新建会话…")
        self._update_ribbon_from_snapshot(status_text="◌ 正在新建会话…", status_color=T.CYAN_SOFT)
        try:
            self.ribbon_conv.configure(text=f"会话 {new_id}")
        except tk.TclError:
            pass
        self.log.write("new_session_start", old=old_id, new=new_id)
        old = self.engine
        self._start_lifecycle_worker("new_session", old_engine=old, conv_id=new_id,
                                     settings=copy.deepcopy(self.settings),
                                     profile_override=self.effective_profile)

    def _start_lifecycle_worker(self, mode: str, *, old_engine: Any, conv_id: str, settings: dict,
                                profile_override: str | None) -> None:
        self._rt_pause_event.set()

        def progress(msg: str) -> None:
            self._q.put(("progress", {"mode": mode, "msg": str(msg)}))

        def worker() -> None:
            meta: dict | None = None
            try:
                if old_engine is not None:
                    progress("正在关闭旧引擎并校验参数哈希（后）…")
                    with self._rt_lock:
                        close_report = old_engine.close()
                    self._q.put(("old_closed", {"mode": mode, "close_report": close_report}))
                progress("定位 product/surge_chat_v0 并载入引擎包…")
                root = eb.resolve_product_root(getattr(self.args, "product_root", None))
                env = eb.import_engine_env(root, progress=progress)
                progress("构建引擎配置（默认 → 档位 → --config → GUI 旋钮）…")
                cfg, meta = eb.build_config(env, self.args, settings, conv_id,
                                            profile_override=profile_override, product_root=root)
                if getattr(self.args, "config", None) and meta.get("custom_config"):
                    progress(f"已叠加自定义配置：{Path(meta['custom_config']).name}")
                humanlike_on = bool((meta.get("humanlike") or {}).get("enabled"))
                realtime_on = bool((meta.get("realtime") or {}).get("enabled"))
                rt_tick_ms = int((meta.get("realtime") or {}).get("tick_ms") or 500)
                if realtime_on:
                    progress(f"拟人弦·实时（纯弦上下文）：准备快慢两根弦实时涨落 + fast 门控召回 / slow+FiLM；后台 tick {rt_tick_ms}ms（不调 Qwen）…")
                if humanlike_on:
                    progress("拟人弦 v2：准备 fast 事实召回 / slow+FiLM 语气模块（不加载第二 Qwen）…")
                if meta.get("mock"):
                    if realtime_on:
                        progress("MOCK 模式：不加载 Qwen 权重；快慢弦 tick 真实演进（纯 CPU）；FiLM 不生效（mock_no_qwen）；纯弦上下文不放最近原文；回复为 [mock] 占位…")
                    elif humanlike_on:
                        progress("MOCK 模式：不加载 Qwen 权重；fast 有资产则 CPU 跑，slow+FiLM 不生效（mock_no_qwen）…")
                    else:
                        progress("MOCK 模式：不加载 Qwen 权重，仅准备分词器与场后端…")
                else:
                    if realtime_on:
                        progress("开始加载冻结 Qwen3.5-2B（单模型；首次约 15–40 秒）…")
                    elif not humanlike_on:
                        progress("开始加载冻结 Qwen3.5-2B（单模型；首次约 15–35 秒）…")
                    else:
                        progress("开始加载冻结 Qwen3.5-2B（单模型；首次约 15–40 秒）…")
                engine = env.engine_cls(cfg, progress=progress)
                state = engine.state()
                startup = engine.startup_info
                if humanlike_on and not eb.humanlike_enabled(state, startup):
                    # Never let an engine that ignored --humanlike masquerade as humanlike.
                    try:
                        engine.close()
                    except Exception:
                        pass
                    raise eb.ConfigError(
                        "已请求拟人弦 v2（--humanlike），但当前 product 引擎没有返回 humanlike 运行状态："
                        "product 可能尚未接入 --humanlike 或 humanlike 初始化失败。请更新 product 后重试，"
                        "或先用 start_surgemind_classic.bat 进入旧模式（旧 history+field）。"
                    )
                if realtime_on:
                    rt_state = eb.extract_realtime(state=state, startup=startup, cfg=cfg, meta=meta)
                    if not (rt_state.get("present_in_engine") and rt_state.get("enabled")):
                        # Never silently run hybrid/old paths when realtime was requested.
                        try:
                            engine.close()
                        except Exception:
                            pass
                        raise eb.ConfigError(
                            "已请求实时纯弦模式（--humanlike-realtime），但当前 product 引擎没有返回可用的 realtime 运行状态"
                            "（realtime.enabled 未置位或字段缺失）：product 可能尚未接入实时纯弦。"
                            "请稍后重试，或先用 start_surgemind_hybrid.bat 进入旧 hybrid（--humanlike 不带 realtime）。"
                        )
                last = engine.history[-1] if engine.history else None
                snapshot = {"state": state, "last": last, "startup": startup}
                self._q.put(("ready", {"mode": mode, "engine": engine, "cfg": cfg, "meta": meta, "snapshot": snapshot}))
            except BaseException as exc:  # noqa: BLE001 - report every failure to the UI
                tb = eb.format_exception(exc)
                info = eb.describe_error(exc, stage="startup" if mode == "initial" else "reload", meta=meta or {})
                self._q.put(("engine_error", {"mode": mode, "info": info, "traceback": tb, "meta": meta}))

        t = threading.Thread(target=worker, name=f"surgechat-lifecycle-{mode}", daemon=True)
        t.start()

    # ================================================================== queue polling
    def _poll_queue(self) -> None:
        self._poll_after = None
        if self._exiting:
            return
        try:
            self._drain_tray()
        except Exception:
            pass
        got_any = False
        try:
            while True:
                try:
                    ev, payload = self._q.get_nowait()
                except queue.Empty:
                    break
                got_any = True
                if ev == "chunk":
                    self._stream_buf += str(payload or "")
                    continue
                if self._stream_buf:
                    self._flush_stream()
                self._handle_event(ev, payload)
                if self._exiting:
                    return
        except Exception as exc:  # never let the pump die silently
            self.log.write("poll_error", error=eb.format_exception(exc))
            self._auto_errors.append(f"poll_error: {exc}")
        if self._stream_buf:
            self._flush_stream()
        # Watchdog for --auto-test --auto-hold-ms: close even if the Tk `after`
        # timer was lost/delayed (observed once during a busy-GPU real run).
        if (self.auto_mode and self._auto_started and not self._auto_close_requested
                and self._auto_close_deadline is not None and time.time() >= self._auto_close_deadline
                and not self.closing and self.op == "idle" and not self._st_inflight):
            self._auto_close_requested = True
            self._auto_request_close()
        if not self._exiting:
            try:
                self._poll_after = self.root.after(30, self._poll_queue)
            except tk.TclError:
                self._poll_after = None

    def _flush_stream(self) -> None:
        buf, self._stream_buf = self._stream_buf, ""
        if buf:
            try:
                self.chat_view.append_stream(buf)
            except tk.TclError:
                pass

    def _handle_event(self, ev: str, payload: Any) -> None:
        try:
            if ev == "progress":
                self._on_progress(payload)
            elif ev == "old_closed":
                self.log.write("old_engine_closed", mode=payload.get("mode"), **{
                    k: (payload.get("close_report") or {}).get(k)
                    for k in ("turn_count", "final_field_t", "param_hash_match", "param_hash_verified")
                })
            elif ev == "ready":
                self._on_engine_ready(payload)
            elif ev == "engine_error":
                self._on_engine_error(payload)
            elif ev == "turn_done":
                self._on_turn_done(payload)
            elif ev == "turn_error":
                self._on_turn_error(payload)
            elif ev == "rt_tick":
                self._on_rt_tick(payload)
            elif ev == "rt_tick_error":
                self._on_rt_tick_error(payload)
            elif ev == "rt_tick_skipped":
                self._on_rt_tick_skipped(payload)
            elif ev == "selftalk_done":
                self._on_selftalk_done(payload)
            elif ev == "selftalk_error":
                self._on_selftalk_error(payload)
            elif ev == "closed":
                self._on_closed(payload)
            elif ev == "auto_close":
                if self.auto_mode and not self.closing:
                    self.log.write("auto_close_timer_fired", **payload)
                    self._auto_close_deadline = time.time()  # poll watchdog closes when idle
        except Exception as exc:
            self.log.write("event_handler_error", event=ev, error=eb.format_exception(exc))
            self._auto_errors.append(f"event_handler_error({ev}): {exc}")
            if ev in ("ready", "engine_error", "turn_done", "turn_error", "closed"):
                try:
                    self.op = "idle"
                except Exception:
                    pass

    def _on_progress(self, payload: dict) -> None:
        msg = payload.get("msg") or ""
        mode = payload.get("mode")
        self.log.write("progress", mode=mode, msg=msg)
        if self.closing:
            return
        try:
            if mode == "reload":
                short = msg if len(msg) <= 46 else msg[:46] + "…"
                self.chat_view.set_banner(f"正在重载引擎… {short}")
                if self.meta:
                    m = dict(self.meta)
                    self.sidebar.show_loading(m, "正在重载引擎…")
                if self.op == "reloading":
                    pass
            elif self.op in ("loading", "new_session"):
                self.chat_view.set_loading_text(msg)
                meta_guess = dict(self.meta or self._guess_meta())
                meta_guess["conversation_id"] = self.conv_id
                self.sidebar.show_loading(meta_guess, "正在加载引擎…")
            else:
                self.chat_view.set_loading_text(msg)
        except tk.TclError:
            pass

    def _on_engine_ready(self, payload: dict) -> None:
        mode = payload["mode"]
        engine = payload["engine"]
        cfg = payload["cfg"]
        meta = payload["meta"]
        snapshot = payload["snapshot"]
        self.engine = engine
        self.cfg = cfg
        self.meta = meta
        self.snapshot = snapshot
        self.effective_profile = meta["profile"]
        self.is_mock = bool(meta["mock"])
        self.conv_id = meta["conversation_id"]
        self.gui_state["last_conversation_id"] = self.conv_id
        cs.save_gui_state(self.gui_state)
        self._retry_override = None
        self._retry_conv_id = self.conv_id
        hl_now = eb.extract_humanlike(state=snapshot.get("state"), startup=snapshot.get("startup"),
                                      record=snapshot.get("last"), cfg=cfg, meta=meta)
        rt_now = eb.extract_realtime(state=snapshot.get("state"), startup=snapshot.get("startup"),
                                     record=snapshot.get("last"), cfg=cfg, meta=meta)
        mode_kind = "humanlike" if hl_now.get("enabled") else ("string" if (meta.get("string_core") or {}).get("enabled") else "classic")
        self._idle_hl_logged = False
        self._rt_logged = False
        self._rt_tick_errors = 0
        self._rt_tick_inflight = False
        self._st_inflight = False
        self._st_last_at = 0.0
        self._st_unsupported_logged = False
        self._rt_pause_event.clear()
        self.log.write(
            "engine_ready", mode=mode, profile=meta.get("profile"), mock=meta.get("mock"),
            runtime_mode=mode_kind, humanlike={k: hl_now.get(k) for k in ("enabled", "prompt_style", "recent_turns", "fallback", "fallback_reason")},
            realtime={k: rt_now.get(k) for k in ("enabled", "active", "fallback", "fallback_reason", "raw_history_in_prompt", "context_mode", "variant")},
            conversation_id=self.conv_id, state_dir=meta.get("state_dir"), log_dir=meta.get("logs_dir"),
            resumed_turns=(snapshot.get("startup") or {}).get("resumed_turns"),
            field_t=(snapshot.get("state") or {}).get("field", {}).get("t"),
            param_hash_before=(snapshot.get("startup") or {}).get("param_hash_before"),
            load_s=(snapshot.get("startup") or {}).get("load_s"),
            custom_config=meta.get("custom_config"), knobs=meta.get("knobs"),
            product_root=meta.get("product_root"),
        )
        if rt_now.get("enabled"):
            rt_meta_now = meta.get("realtime") or {}
            st_now = eb.extract_self_talk(state=snapshot.get("state"), startup=snapshot.get("startup"), cfg=cfg, meta=meta)
            self.log.write("realtime_ready", enabled=True, fallback=rt_now.get("fallback"),
                           fallback_reason=rt_now.get("fallback_reason"),
                           raw_history_in_prompt=rt_now.get("raw_history_in_prompt"),
                           context_mode=rt_now.get("context_mode"), variant=rt_now.get("variant"),
                           tick_ms=rt_meta_now.get("tick_ms"), top_k=rt_meta_now.get("top_k"),
                           field_weight=rt_meta_now.get("field_weight"),
                           slow_mod_scale=rt_meta_now.get("slow_mod_scale"),
                           slow_tone_gain=rt_meta_now.get("slow_tone_gain"),
                           coupled=rt_now.get("coupled"), ticks=rt_now.get("ticks"),
                           self_talk={k: st_now.get(k) for k in ("enabled", "mode", "p_speak_raw", "p_speak_eff", "candidates", "triggers", "self_msgs_fed", "proactive_count", "inner_count", "due")})
        self.op = "idle"
        if self.closing:
            self.sidebar.update(snapshot, meta, self_talk_items=self._st_items)
            self._update_ribbon_from_snapshot()
            self._start_close_worker()
            return
        self._apply_ready_state("ready")
        self._update_ribbon_from_snapshot()
        self.sidebar.update(snapshot, meta, app_idle_ticks=0,
                            tick_ms=(meta.get("realtime") or {}).get("tick_ms"),
                            self_talk_items=self._st_items)
        self.chat_view.set_banner(None)
        self._apply_mode_ui()
        history = list(getattr(engine, "history", []) or [])
        self._st_items = self._selftalk_items_from_history(history)
        self._show_history(history, mode, meta, snapshot)
        self._idle_ticks = 0
        self._idle_last_log = 0
        self._start_idle_loop()
        try:
            self.composer.focus_input()
        except Exception:
            pass
        if mode == "new_session":
            self.toast(f"已开始新会话：{self.conv_id}", kind="ok", ms=2600)
        elif mode == "reload":
            self.toast("新设置已生效（引擎已重载，历史已恢复）。", kind="ok", ms=3000)
        elif self.auto_mode:
            self._schedule_auto_start()
        self.log.write("ui_ready", mode=mode, history_turns=len(history))

    def _show_history(self, history: list[dict], mode: str, meta: dict, snapshot: dict) -> None:
        msgs: list[dict] = []
        kind = self._mode_kind(snapshot)
        if history:
            startup = snapshot.get("startup") or {}
            field_t = ((snapshot.get("state") or {}).get("field") or {}).get("t")
            mock_note = "（MOCK 离线记录）" if (snapshot.get("state") or {}).get("mock") else ""
            count = len(history)
            st_count = sum(1 for r in history if self._selftalk_record_info(r))
            dialog_count = count - st_count
            st_note = f" · 含 {st_count} 条独白/主动开口" if st_count else ""
            if kind == "humanlike" and self._realtime_on(snapshot):
                restore_text = (f"已恢复 {dialog_count} 轮对话{st_note} · 拟人弦·实时（纯弦上下文：历史只用于快慢弦/档案，"
                                f"不放最近原文进 Qwen；Qwen 只看系统提示 + 【记忆】召回块 + 当前句；更早的细节不保证全记住）{mock_note}")
            elif kind == "humanlike":
                restore_text = (f"已恢复 {dialog_count} 轮对话{st_note} · 拟人弦 v2（最近几轮原文 + fast 事实召回；"
                                f"更早的细节不保证全记住）{mock_note}")
            elif kind == "string":
                restore_text = f"已恢复 {dialog_count} 轮对话{st_note} · 旧弦实验模式（无原文历史进 Qwen；历史仅存档/回退）{mock_note}"
            else:
                restore_text = f"已恢复 {dialog_count} 轮对话{st_note} · 场 t={field_t} · 同一条弦继续{mock_note}"
            msgs.append({"role": "notice",
                         "text": restore_text})
            for rec in history:
                ts = rec.get("ts")
                st_item = self._selftalk_record_info(rec)
                if st_item:
                    st_meta = f"{fmt_clock(ts)} · 主动 · 自言自语" + (" · MOCK" if st_item.get("mock") else "")
                    if st_item.get("p_speak_eff") is not None:
                        try:
                            st_meta += f" · p_speak={float(st_item.get('p_speak_eff')):.2f}"
                        except Exception:
                            pass
                    msgs.append({"role": "assistant", "text": st_item["text"], "meta": st_meta, "ts": ts, "streaming": False,
                                 "notice": "主动开口/自言自语：由后台弦状态触发（机制演示/实验），不代表真实意识或情绪；可能不贴题。"})
                    continue
                msgs.append({"role": "user", "text": rec.get("user", ""), "ts": ts})
                am = {"role": "assistant", "text": rec.get("assistant", ""), "meta": meta_from_record(rec),
                      "ts": ts, "streaming": False}
                notices: list[str] = []
                if rec.get("empty_generation"):
                    notices.append("本轮模型没有生成有效内容，以上为占位提示；详见日志。")
                sn = safety_notice_from_record(rec)
                if sn:
                    notices.append(sn)
                if notices:
                    am["notice"] = " ".join(notices)
                msgs.append(am)
            self.chat_view.set_banner(None)
            self.chat_view.set_messages(msgs)
        else:
            self.chat_view.set_banner(None)
            self.chat_view.show_empty()
            try:
                self.composer.focus_input()
            except Exception:
                pass

    def _on_engine_error(self, payload: dict) -> None:
        self._stop_idle_loop()
        self._rt_pause_event.set()
        self._rt_tick_inflight = False
        self._st_inflight = False
        mode = payload.get("mode")
        info = payload.get("info") or {}
        tb = payload.get("traceback") or ""
        meta = payload.get("meta") or self.meta or self._guess_meta()
        self.log.write("engine_error", mode=mode, title=info.get("title"), message=info.get("message"),
                       hint=info.get("hint"), raw=info.get("raw"), traceback=tb[-6000:])
        self._auto_errors.append(f"engine_error({mode}): {info.get('message')}")
        self.engine = None
        self.cfg = None
        self.snapshot = None
        self.op = "idle"
        self.meta = {**meta, "conversation_id": self.conv_id}
        self._retry_override = meta.get("profile") or self._retry_override
        self._retry_conv_id = self.conv_id
        if self.closing:
            self.exit_code = 2
            self._finish_exit()
            return
        self._apply_ready_state("error")
        self.chat_view.show_error(info)
        self.sidebar.show_error(self.meta, info)
        self._set_profile_pill(meta.get("profile") or self._guess_profile())
        kind = self._guess_mode_kind()
        rt_guess = self._guess_realtime()
        self._set_mode_pill(bool(meta.get("mock", getattr(self.args, "mock", False))), mode_kind=kind, realtime=rt_guess)
        try:
            self.ribbon_status.configure(text="● 启动失败", fg=T.RED)
            self.ribbon_turns.configure(text="— 轮")
            self.ribbon_field.configure(text=("拟人弦·实时 · 未启动" if (kind == "humanlike" and rt_guess) else ("拟人弦 v2 · 未启动" if kind == "humanlike" else ("弦 · 未启动" if kind == "string" else "场 t=—"))))
            self.ribbon_vram.configure(text="显存 —")
        except tk.TclError:
            pass
        if not self.auto_mode:
            self._show_error_dialog(info)
        else:
            self._auto_finish_on_error()

    def _show_error_dialog(self, info: dict) -> None:
        try:
            from tkinter import messagebox
            title = info.get("title") or "出错了"
            msg = info.get("message") or ""
            hint = info.get("hint") or ""
            body = msg + ("\n\n" + hint if hint else "") + (f"\n\n日志：{self.log.path}" if self.log.path else "")
            messagebox.showerror(title, body, parent=self.root)
        except Exception:
            pass

    # ================================================================== turn handling
    def _on_suggestion(self, text: str) -> None:
        if self.closing or self.op != "idle" or self.engine is None:
            self.toast("引擎还没准备好，稍等一下再试。", kind="warn", ms=1600)
            return
        try:
            self.composer.set_text(text)
            self.composer.focus_input()
        except Exception:
            pass
        self._on_send(text)

    def _on_send(self, text: str) -> None:
        if self.closing:
            return
        if self.op != "idle" or self.engine is None:
            if self.op in ("loading", "reloading", "new_session"):
                self.toast("引擎还在加载，稍等几秒再发送。", kind="warn", ms=1800)
            return
        text = (text or "").strip()
        if not text:
            self._on_empty_input()
            return
        self._rt_pause_event.set()
        self._stop_idle_loop()
        self.op = "turning"
        self._stream_buf = ""
        self._apply_ready_state("busy")
        try:
            self.composer.clear()
        except Exception:
            pass
        self.chat_view.begin_user(text)
        self.chat_view.begin_assistant()
        if self.snapshot:
            self.sidebar.update(self.snapshot, self.meta, status_text="◌ 正在生成回复…", status_color=T.CYAN_SOFT)
        self._update_ribbon_from_snapshot(status_text="◌ 正在生成回复…", status_color=T.CYAN_SOFT)
        self.log.write("turn_send", conversation_id=self.conv_id, chars=len(text), text=text,
                       mock=self.is_mock, profile=self.effective_profile, auto=self._auto_pending)
        threading.Thread(target=self._turn_worker, args=(text,), name="surgechat-turn", daemon=True).start()

    def _turn_worker(self, text: str) -> None:
        def on_text(chunk: str) -> None:
            if chunk:
                self._q.put(("chunk", chunk))

        try:
            # The engine guard's torch.set_grad_enabled(False) is thread-local and
            # was executed in the lifecycle thread.  A worker thread starts with
            # grad enabled by default, so disable grad for this thread too while
            # running the turn (still inference-only; nothing is backpropagated).
            try:
                import torch  # noqa: PLC0415
                grad_ctx = torch.no_grad()
            except Exception:
                grad_ctx = contextlib.nullcontext()
            with grad_ctx:
                # Serialize with the realtime tick worker: an in-flight background
                # tick finishes first; the tick loop is paused for the whole turn.
                with self._rt_lock:
                    rec = self.engine.chat_turn(text, on_text=on_text)
                    snap = {"state": self.engine.state(), "last": rec, "startup": self.engine.startup_info}
            self._q.put(("turn_done", {"record": rec, "snapshot": snap}))
        except BaseException as exc:  # noqa: BLE001
            tb = eb.format_exception(exc)
            info = eb.describe_error(exc, stage="send", meta=self.meta or {})
            self._q.put(("turn_error", {"info": info, "traceback": tb}))

    def _turn_meta(self, rec: dict) -> str:
        try:
            from .chat_view import meta_from_record as _m
            return _m(rec)
        except Exception:
            return ""

    def _on_turn_done(self, payload: dict) -> None:
        rec = payload["record"]
        snapshot = payload["snapshot"]
        self.snapshot = snapshot
        self.last_record = rec
        self._stream_buf = ""
        text = rec.get("assistant") or ""
        was_empty = bool(rec.get("empty_generation"))
        notice_parts: list[str] = []
        if was_empty:
            notice_parts.append("本轮模型没有生成有效内容，以上为占位提示；可再试一次，或查看「状态」/日志。")
        sn = safety_notice_from_record(rec)
        if sn:
            notice_parts.append(sn)
        notice = " ".join(notice_parts) if notice_parts else None
        meta_str = self._turn_meta(rec)
        self.chat_view.finish_assistant(text=text, meta=meta_str, notice=notice, ts=time.time(), was_empty=was_empty)
        hl_rec = rec.get("humanlike") if isinstance(rec.get("humanlike"), dict) else {}
        rt_rec = eb.extract_realtime(state=snapshot.get("state"), startup=snapshot.get("startup"),
                                     record=rec, cfg=self.cfg, meta=self.meta)
        rt_summary = None
        if rt_rec.get("enabled") or rt_rec.get("present_in_engine"):
            rt_fast = rt_rec.get("fast") if isinstance(rt_rec.get("fast"), dict) else {}
            rt_slow = rt_rec.get("slow") if isinstance(rt_rec.get("slow"), dict) else {}
            rt_gate = rt_rec.get("gate") if isinstance(rt_rec.get("gate"), dict) else {}
            rt_ticks = rt_rec.get("ticks") if isinstance(rt_rec.get("ticks"), dict) else {}
            rt_coupled = rt_rec.get("coupled") if isinstance(rt_rec.get("coupled"), dict) else {}
            rt_summary = {
                "enabled": bool(rt_rec.get("enabled")), "active": rt_rec.get("active"),
                "fallback": bool(rt_rec.get("fallback")), "fallback_reason": rt_rec.get("fallback_reason"),
                "raw_history_in_prompt": rt_rec.get("raw_history_in_prompt"),
                "context_mode": rt_rec.get("context_mode"), "variant": rt_rec.get("variant"),
                "recent_turns_used": rt_rec.get("recent_turns_used"),
                "ticks": {k: rt_ticks.get(k) for k in ("total", "cue", "quiet", "med", "idle_total", "message_ticks", "last_mode", "last_n", "last_at", "last_recall_at")},
                "fast": {k: rt_fast.get(k) for k in ("energy", "a_mean", "a_std", "a_top", "attn_peak", "trigger", "trigger_raw", "trigger_eff", "trigger_bias", "p_speak", "swaps", "n_ticks", "tick_n", "field_t", "ticks")},
                "slow": {k: rt_slow.get(k) for k in ("state_norm", "norm", "energy", "change", "p_med", "slow_mod", "slow_mod_named", "tone_gain", "tone_signal", "beta_base", "beta_eff", "c", "z")},
                "gate": {k: rt_gate.get(k) for k in ("used", "passed", "selected_facts", "facts", "block_present", "gate", "field_signal", "field_weight", "gate_center", "gate_temp", "fact_threshold", "top_k", "slow_mod_scale", "reason", "selected", "dropped")},
                "loop": eb.extract_loop(rt_rec),
                "feedback": rt_rec.get("feedback"),
                "coupled": {k: rt_coupled.get(k) for k in ("loaded", "loaded_from_disk", "persisted", "state_path", "state_format", "state_bytes", "n_ticks", "ticks_restored")},
                "slow_film": {k: (hl_rec.get("slow_film") or {}).get(k) if isinstance(hl_rec.get("slow_film"), dict) else None for k in ("film_applied", "beta", "beta_eff", "slow_tone_gain", "slow_tone_signal", "c", "z", "reason")},
                "app_idle_ticks": self._idle_ticks,
            }
        hl_summary = None
        if hl_rec or rec.get("mode") == "humanlike" or rec.get("backend") == "humanlike":
            fast = (hl_rec.get("fast") or {}) if isinstance(hl_rec.get("fast"), dict) else {}
            sf = (hl_rec.get("slow_film") or {}) if isinstance(hl_rec.get("slow_film"), dict) else {}
            hl_summary = {
                "mode": rec.get("mode") or rec.get("backend") or "humanlike",
                "fallback": bool(hl_rec.get("fallback", False)),
                "fallback_reason": hl_rec.get("fallback_reason"),
                "fast_used": fast.get("used"), "fast_n_facts": fast.get("n_facts", len(fast.get("facts") or [])),
                "fast_facts": fast.get("facts") or [], "fast_reason": fast.get("reason"),
                "film_applied": sf.get("film_applied"), "film_reason": sf.get("reason"),
                "c": sf.get("c"), "z": sf.get("z"), "beta": sf.get("beta"),
                "elapsed_ms": hl_rec.get("elapsed_ms") or hl_rec.get("elapsed"),
                "realtime": rt_summary,
            }
        self.log.write(
            "turn_done", turn=rec.get("turn"), conversation_id=self.conv_id, mock=bool(rec.get("mock")),
            runtime_mode=rec.get("mode") or rec.get("backend"), humanlike=hl_summary,
            realtime=rt_summary, app_idle_ticks=self._idle_ticks,
            chars=len(text), empty_generation=was_empty, timing=rec.get("timing"),
            field_t=(rec.get("field") or {}).get("t_after"), top=[t.get("token") for t in (rec.get("field") or {}).get("top", [])],
            matched=(rec.get("field") or {}).get("matched"), speech_p=(rec.get("field") or {}).get("speech_p"),
            safety=rec.get("safety"),
            context={k: (rec.get("context") or {}).get(k) for k in ("prompt_tokens", "gen_tokens", "total_tokens", "limit", "dropped_history_turns", "user_truncated")},
            vram=rec.get("vram"), guard=(snapshot.get("state") or {}).get("guard"),
            assistant=text,
        )
        if self._auto_pending:
            self._auto_pending = False
            self._auto_record_turn(rec)

        if self.closing:
            self.op = "closing"
            self._start_close_worker()
            return
        self.op = "idle"
        self._apply_ready_state("ready")
        self.sidebar.update(snapshot, self.meta, app_idle_ticks=self._idle_ticks,
                            tick_ms=self._rt_tick_ms, self_talk_items=self._st_items)
        self._update_ribbon_from_snapshot()
        self._rt_pause_event.clear()
        self._start_idle_loop()
        try:
            self.composer.focus_input()
        except Exception:
            pass
        if was_empty:
            self.composer.set_hint("本轮没有生成有效内容（空回复），已显示提示；可再试一次。", tone="warn", hold_ms=4200)
        if self._auto_index < self.auto_turns and self._auto_started:
            self.root.after(420, self._auto_step)
        elif self._auto_started and self._auto_index >= self.auto_turns:
            self.log.write("auto_turns_complete", turns=self._auto_index, hold_ms=self.auto_hold_ms)
            delay_s = (420 + self.auto_hold_ms) / 1000.0
            self._auto_close_deadline = time.time() + delay_s
            self.log.write("auto_close_scheduled", delay_s=round(delay_s, 2))
            if self.auto_hold_ms > 0:
                self.log.write("auto_hold_start", hold_ms=self.auto_hold_ms)
            self.root.after(int(delay_s * 1000), self._auto_request_close)
            # Belt-and-suspenders: a Tk `after` timer was lost once during a
            # busy-GPU real run.  A plain daemon thread sleeps and posts a
            # queue event (no Tk calls from the thread); the poll watchdog then
            # closes the app even if the `after` callback never arrives.
            def _auto_close_thread_timer(wait_s: float):
                try:
                    time.sleep(wait_s)
                    if not self._exiting:
                        self._q.put(("auto_close", {"delay_s": round(wait_s, 2)}))
                except Exception:
                    pass

            threading.Thread(target=_auto_close_thread_timer, args=(delay_s + 0.3,),
                             name="surgechat-auto-close-timer", daemon=True).start()

    def _on_turn_error(self, payload: dict) -> None:
        info = payload.get("info") or {}
        tb = payload.get("traceback") or ""
        self.log.write("turn_error", title=info.get("title"), message=info.get("message"), hint=info.get("hint"),
                       raw=info.get("raw"), traceback=tb[-6000:])
        self._stream_buf = ""
        text = "这一轮没有成功：" + str(info.get("message") or "未知错误")
        if info.get("hint"):
            text += "\n" + str(info["hint"])
        text += "\n本轮不会写入历史档案；对话仍在，可以重试。"
        self.chat_view.fail_turn(text, meta=fmt_clock(time.time()) + " · 本轮失败")
        if self._auto_pending:
            self._auto_pending = False
            self._auto_record_error(f"turn_error: {info.get('title')}: {info.get('message')}")
        if self.closing:
            self.op = "closing"
            self._start_close_worker()
            return
        self.op = "idle"
        self._apply_ready_state("ready")
        if self.snapshot:
            self.sidebar.update(self.snapshot, self.meta, self_talk_items=self._st_items)
        self._update_ribbon_from_snapshot()
        self._rt_pause_event.clear()
        self._start_idle_loop()
        self.composer.set_hint("本轮失败，未写入历史档案；可以重试。", tone="error", hold_ms=5000)
        if not self.auto_mode:
            self._show_error_dialog(info)
        else:
            self._auto_finish_on_error()

    # ================================================================== closing
    def _show_overlay(self, title: str, detail: str) -> None:
        try:
            if self._overlay is None:
                self._overlay = tk.Frame(self.root, bg="#050914")
                self._overlay.place(relx=0, rely=0, relwidth=1, relheight=1)
                inner = tk.Frame(self._overlay, bg="#050914")
                inner.place(relx=0.5, rely=0.46, anchor="center")
                self._overlay_title = tk.Label(inner, text=title, bg="#050914", fg=T.TEXT,
                                               font=T.ui_font(self.root, 15, "bold"))
                self._overlay_title.pack()
                tk.Frame(inner, bg=T.CYAN, height=2, width=46).pack(pady=(12, 12))
                self._overlay_detail = tk.Label(inner, text=detail, bg="#050914", fg=T.TEXT_DIM,
                                                font=T.ui_font(self.root, 9), wraplength=560, justify="center")
                self._overlay_detail.pack()
            self._overlay_base_title = title
            self._overlay_title.configure(text=title)
            self._overlay_detail.configure(text=detail)
            self._overlay.place(relx=0, rely=0, relwidth=1, relheight=1)
            self._overlay.lift()
            self._overlay_phase = 0
            self._start_overlay_anim()
        except tk.TclError:
            pass

    def _start_overlay_anim(self) -> None:
        if self._overlay_after is not None:
            try:
                self.root.after_cancel(self._overlay_after)
            except Exception:
                pass
            self._overlay_after = None

        def tick():
            self._overlay_after = None
            if self._exiting or self._overlay is None:
                return
            self._overlay_phase = (self._overlay_phase + 1) % 4
            dots = "." * (1 + self._overlay_phase)
            try:
                if self._overlay.winfo_ismapped():
                    self._overlay_title.configure(text=self._overlay_base_title + dots)
                self._overlay_after = self.root.after(360, tick)
            except tk.TclError:
                self._overlay_after = None

        try:
            self._overlay_after = self.root.after(360, tick)
        except tk.TclError:
            self._overlay_after = None

    def _overlay_detail_text(self, text: str) -> None:
        try:
            if self._overlay_detail is not None:
                self._overlay_detail.configure(text=text)
        except tk.TclError:
            pass

    # ================================================================== system tray
    def _start_tray(self) -> None:
        if self.auto_mode or bool(getattr(self.args, "no_tray", False)):
            return
        if not sys.platform.startswith("win"):
            return
        icon = cs.ASSETS_DIR / "icon_wave.ico"
        if not icon.is_file():
            self.log.write("tray_failed", reason="icon_missing", path=str(icon))
            return
        try:
            t = TrayIcon(icon, tooltip="SurgeMind · 运行中（双击显示，右键菜单）")
            if t.start():
                self.tray = t
                self.log.write("tray_started", icon=str(icon), tooltip="SurgeMind")
            else:
                self.log.write("tray_failed", reason=str(getattr(t, "_error", "unknown")))
        except Exception as exc:
            self.log.write("tray_failed", error=eb.format_exception(exc))

    def _stop_tray(self) -> None:
        t = self.tray
        self.tray = None
        if t is not None:
            try:
                t.stop()
            except Exception:
                pass

    def _on_window_close(self) -> None:
        """Close button: hide to tray while the app keeps ticking; quit via tray menu."""
        if self.closing:
            return
        if self.auto_mode or self.tray is None or self._tray_quit:
            self._request_close()
            return
        self._hide_to_tray()

    def _hide_to_tray(self) -> None:
        if self.closing or self.tray is None:
            return
        try:
            self.root.withdraw()
        except Exception:
            pass
        self.log.write("hide_to_tray", op=self.op, conversation_id=self.conv_id)
        if not self._tray_hidden_notice_shown:
            self._tray_hidden_notice_shown = True
            try:
                self.tray.notify("SurgeMind 仍在后台运行",
                                 "弦还在继续涨落；双击托盘图标恢复窗口，右键可新建会话或退出。")
            except Exception:
                pass

    def _safe_topmost_off(self) -> None:
        try:
            self.root.attributes("-topmost", False)
        except Exception:
            pass

    def _tray_show(self) -> None:
        try:
            self.root.deiconify()
            self.root.state("normal")
            self.root.lift()
            self.root.attributes("-topmost", True)
            self.root.after(180, self._safe_topmost_off)
            self.root.focus_force()
        except Exception:
            pass
        self.log.write("tray_show", op=self.op, conversation_id=self.conv_id)

    def _handle_tray_action(self, action: str) -> None:
        self.log.write("tray_action", action=action, op=self.op)
        if action == "show":
            self._tray_show()
        elif action == "new_session":
            self._tray_show()
            if self.op == "idle" and self.engine is not None:
                self.root.after(140, self._on_new_session)
            else:
                self.toast("当前正忙，等这一轮结束后再新建会话。", kind="warn", ms=2600)
        elif action == "quit":
            self._tray_quit = True
            self._tray_show()
            self.root.after(140, self._request_close)

    def _drain_tray(self) -> None:
        if self.tray is None:
            return
        for action in self.tray.drain():
            self._handle_tray_action(action)

    def _request_close(self) -> None:
        if self.closing:
            return
        self.closing = True
        self._rt_pause_event.set()
        self._stop_idle_loop()
        self.log.write("close_requested", op=self.op, has_engine=self.engine is not None, turn_count=(len(getattr(self.engine, 'history', []) or []) if self.engine else None))
        try:
            self._apply_ready_state("closing")
        except Exception:
            pass
        if self.op == "idle":
            if self.engine is None:
                self._finish_exit()
                return
            self._start_close_worker()
        elif self.op == "turning":
            self._show_overlay("正在等待本轮回复收尾", "生成结束后会保存场状态/会话并校验参数哈希（后），然后安全退出。")
        elif self.op in ("loading", "reloading", "new_session"):
            self._show_overlay("正在完成加载后保存并退出", "引擎就绪后会立即保存会话并校验参数哈希（后），然后退出。")
        elif self.op == "closing":
            return

    def _start_close_worker(self) -> None:
        if self._exiting:
            return
        self.op = "closing"
        engine = self.engine
        if engine is None:
            self._finish_exit()
            return
        self._show_overlay("正在保存会话并校验参数哈希", "退出时会调用 engine.close()：保存场状态与会话、校验参数哈希（后）、关闭无梯度守卫；真实模型约需 5–10 秒。")
        self.log.write("close_start", conversation_id=self.conv_id, mock=self.is_mock)
        self._cancel_watchdog()
        try:
            self._close_watchdog = self.root.after(150000, self._force_exit_watchdog)
        except tk.TclError:
            self._close_watchdog = None

        def worker():
            report = None
            try:
                # Stop/pause the realtime tick loop first; an in-flight tick holds
                # _rt_lock, so close waits for it to finish and no new tick starts.
                with self._rt_lock:
                    report = engine.close()
                self._q.put(("closed", {"report": report, "error": None, "traceback": ""}))
            except BaseException as exc:  # noqa: BLE001
                tb = eb.format_exception(exc)
                info = eb.describe_error(exc, stage="close", meta=self.meta or {})
                report = getattr(engine, "_close_report", None)
                self._q.put(("closed", {"report": report, "error": info, "traceback": tb}))

        threading.Thread(target=worker, name="surgechat-close", daemon=True).start()

    def _cancel_watchdog(self) -> None:
        if self._close_watchdog is not None:
            try:
                self.root.after_cancel(self._close_watchdog)
            except Exception:
                pass
            self._close_watchdog = None

    def _force_exit_watchdog(self) -> None:
        self._close_watchdog = None
        if self._exiting:
            return
        self.log.write("close_watchdog_fired", op=self.op)
        self._auto_errors.append("close watchdog fired: engine.close() did not return in 150s")
        self.exit_code = 3
        self._finish_exit(force=True)

    def _on_closed(self, payload: dict) -> None:
        report = payload.get("report")
        err = payload.get("error")
        tb = payload.get("traceback") or ""
        self.close_report = report
        if err:
            self.exit_code = 1
            self.log.write("close_error", title=err.get("title"), message=err.get("message"), hint=err.get("hint"),
                           raw=err.get("raw"), traceback=tb[-6000:])
            self._auto_errors.append(f"close_error: {err.get('message')}")
            if not self.auto_mode:
                try:
                    from tkinter import messagebox
                    messagebox.showerror(err.get("title") or "退出校验失败",
                                         f"{err.get('message')}\n\n{err.get('hint')}\n\n日志：{self.log.path}", parent=self.root)
                except Exception:
                    pass
        else:
            self.log.write("close_report", **{k: report.get(k) for k in (
                "closed_at", "conversation_id", "turn_count", "mock", "backend", "final_field_t",
                "final_field_state_sha256", "param_hash_verified", "param_hash_before", "param_hash_after",
                "param_hash_match", "state_dir", "log_path", "log_jsonl")},
                guard=report.get("guard"), vram_after=report.get("vram_after"),
                realtime=report.get("realtime"), humanlike=report.get("humanlike"))
        self._finish_exit()

    def _finish_exit(self, force: bool = False) -> None:
        if self._exiting:
            return
        self._exiting = True
        self._cancel_watchdog()
        for attr in ("_poll_after", "_toast_after", "_overlay_after", "_idle_after"):
            tid = getattr(self, attr, None)
            if tid is not None:
                try:
                    self.root.after_cancel(tid)
                except Exception:
                    pass
                setattr(self, attr, None)
        try:
            self.log.write("exit", exit_code=self.exit_code, force=force, auto=self.auto_mode)
            if self.auto_mode:
                self._write_auto_result(force=force)
        except Exception:
            pass
        try:
            self.log.close()
        except Exception:
            pass
        self._stop_tray()
        try:
            self.root.destroy()
        except Exception:
            pass

    # ================================================================== auto-test driver
    def _schedule_auto_start(self) -> None:
        if not self.auto_mode or self._auto_started or self.closing:
            return
        self._auto_started = True
        self._auto_index = 0
        phrases = self._auto_phrases()
        self.log.write("auto_start", phrases=phrases[:self.auto_turns], mock=self.is_mock,
                       runtime_mode=self._mode_kind(),
                       conversation_id=self.conv_id, profile=self.effective_profile)
        try:
            delay_ms = 650
            try:
                delay_ms = max(0, int(getattr(self.args, "auto_start_delay_ms", 650) or 0))
            except Exception:
                delay_ms = 650
            if delay_ms != 650:
                self.log.write("auto_start_delay", delay_ms=delay_ms)
            self.root.after(delay_ms, self._auto_step)
        except tk.TclError:
            pass

    def _auto_step(self) -> None:
        if self.closing or not self.auto_mode:
            return
        if self.op != "idle" or self.engine is None:
            return
        if self._auto_index >= self.auto_turns:
            self._auto_request_close()
            return
        phrases = self._auto_phrases()
        text = phrases[self._auto_index % len(phrases)]
        self._auto_pending = True
        self._auto_events.append({"event": "auto_send_attempt", "index": self._auto_index, "text": text,
                                  "time": cs.now_iso()})
        self.composer.set_text(text)
        sent_via_binding = False
        try:
            # Keyboard events generated through Tk are delivered to the focused
            # widget; in automated mode bring our own window to the foreground
            # so the real <Return> binding is exercised (fallback exists below).
            self.root.deiconify()
            self.root.lift()
            self.root.focus_force()
            self.root.update_idletasks()
            self.composer.focus_input()
            self.root.update_idletasks()
            self.composer.text.event_generate("<Return>", when="now")
            self.root.update_idletasks()
            sent_via_binding = self.op == "turning"
        except Exception as exc:
            self.log.write("auto_event_generate_failed", error=str(exc))
        idx = self._auto_index
        if sent_via_binding:
            self._auto_events.append({"event": "sent_via_enter_binding", "index": idx})
            self.log.write("auto_transport", index=idx, transport="Enter event_generate binding")
            return
        # fall back to the same handler the send button calls
        self._auto_events.append({"event": "fallback_direct_send", "index": idx,
                                  "why": f"op={self.op} after Return event"})
        self.log.write("auto_transport", index=idx, transport="direct _on_send fallback", op=self.op)
        if self.op == "idle":
            self.composer.set_text(text)
            self._on_send(text)

    def _auto_record_turn(self, rec: dict) -> None:
        self._auto_index += 1
        hl = rec.get("humanlike") if isinstance(rec.get("humanlike"), dict) else None
        rt = eb.extract_realtime(record=rec, cfg=self.cfg, meta=self.meta)
        rt_item = None
        if rt.get("enabled") or rt.get("present_in_engine"):
            rt_fast = rt.get("fast") if isinstance(rt.get("fast"), dict) else {}
            rt_slow = rt.get("slow") if isinstance(rt.get("slow"), dict) else {}
            rt_gate = rt.get("gate") if isinstance(rt.get("gate"), dict) else {}
            rt_coupled = rt.get("coupled") if isinstance(rt.get("coupled"), dict) else {}
            rt_ticks = rt.get("ticks") if isinstance(rt.get("ticks"), dict) else {}
            rt_item = {
                "enabled": bool(rt.get("enabled")), "active": rt.get("active"),
                "mode": rt.get("mode"), "variant": rt.get("variant"), "context_mode": rt.get("context_mode"),
                "fallback": bool(rt.get("fallback")), "fallback_reason": rt.get("fallback_reason"),
                "raw_history_in_prompt": rt.get("raw_history_in_prompt"),
                "recent_turns_used": rt.get("recent_turns_used"),
                "ticks": {k: rt_ticks.get(k) for k in ("total", "cue", "quiet", "med", "idle_total", "message_ticks", "last_mode", "last_n", "last_at", "last_recall_at")},
                "fast": {k: rt_fast.get(k) for k in ("energy", "a_mean", "a_std", "a_top", "attn_peak", "trigger", "trigger_raw", "trigger_eff", "trigger_bias", "p_speak", "swaps", "n_ticks", "tick_n", "field_t", "ticks", "top_tokens")},
                "slow": {k: rt_slow.get(k) for k in ("state_norm", "norm", "energy", "change", "p_med", "slow_mod", "slow_mod_named", "tone_gain", "tone_signal", "beta_base", "beta_eff", "c", "z")},
                "gate": {k: rt_gate.get(k) for k in ("used", "passed", "selected_facts", "facts", "block_present", "gate", "field_signal", "field_weight", "gate_center", "gate_temp", "fact_threshold", "top_k", "slow_mod_scale", "reason", "selected", "dropped")},
                "loop": eb.extract_loop(rt),
                "feedback": rt.get("feedback"),
                "coupled": {k: rt_coupled.get(k) for k in ("loaded", "loaded_from_disk", "persisted", "state_path", "state_format", "state_bytes", "n_ticks", "ticks_restored")},
                "app_idle_ticks": self._idle_ticks,
            }
        hl_item = None
        if hl is not None or rec.get("mode") == "humanlike" or rec.get("backend") == "humanlike":
            hl = hl or {}
            fast = hl.get("fast") if isinstance(hl.get("fast"), dict) else {}
            sf = hl.get("slow_film") if isinstance(hl.get("slow_film"), dict) else {}
            hl_item = {
                "mode": rec.get("mode") or rec.get("backend") or "humanlike",
                "fallback": bool(hl.get("fallback", False)),
                "fallback_reason": hl.get("fallback_reason"),
                "fast": {k: fast.get(k) for k in (
                    "enabled", "active", "used", "n_facts", "facts", "block_present", "elapsed_ms", "source", "reason")},
                "slow_film": {k: sf.get(k) for k in (
                    "enabled", "available", "active", "loaded", "film_applied", "c", "z", "beta", "beta_eff",
                    "slow_tone_gain", "slow_tone_signal", "layers", "prepare_ms", "elapsed_ms", "reason")},
                "generation": hl.get("generation") if isinstance(hl.get("generation"), dict) else None,
                "elapsed_ms": hl.get("elapsed_ms") or hl.get("elapsed"),
                "prompt_parts": hl.get("prompt_parts"),
                "recent_turns": hl.get("recent_turns") or hl.get("kept_history_turns"),
                "variant": hl.get("variant"), "context_mode": hl.get("context_mode"),
                "raw_history_in_prompt": hl.get("raw_history_in_prompt"),
                "realtime": rt_item,
            }
        item = {
            "turn": rec.get("turn"), "user": rec.get("user"), "assistant": rec.get("assistant"),
            "mock": rec.get("mock"), "empty_generation": rec.get("empty_generation"),
            "mode": rec.get("mode") or rec.get("backend"), "humanlike": hl_item,
            "realtime": rt_item,
            "timing": rec.get("timing"),
            "context": {k: (rec.get("context") or {}).get(k) for k in (
                "prompt_tokens", "gen_tokens", "total_tokens", "limit", "dropped_history_turns", "user_truncated",
                "kept_history_turns", "history_in_prompt", "raw_history_in_prompt")},
            "field_t": (rec.get("field") or {}).get("t_after"),
            "top": [t.get("token") for t in (rec.get("field") or {}).get("top", [])],
            "matched": (rec.get("field") or {}).get("matched"),
            "speech_p": (rec.get("field") or {}).get("speech_p"),
            "vram": rec.get("vram"),
            "stop_reason": (rec.get("timing") or {}).get("stop_reason"),
            "safety": rec.get("safety"),
        }
        self._auto_results.append(item)
        self._auto_events.append({"event": "turn_done", "index": self._auto_index, "turn": rec.get("turn"),
                                  "time": cs.now_iso()})
        self.log.write("auto_turn_recorded", turn=rec.get("turn"), chars=len(rec.get("assistant") or ""),
                       total_s=(rec.get("timing") or {}).get("total_s"),
                       humanlike=({k: hl_item.get(k) for k in ("fallback", "fallback_reason", "elapsed_ms")} |
                                  {"facts": (hl_item.get("fast") or {}).get("facts"),
                                   "n_facts": (hl_item.get("fast") or {}).get("n_facts"),
                                   "fast_used": (hl_item.get("fast") or {}).get("used"),
                                   "film_applied": (hl_item.get("slow_film") or {}).get("film_applied"),
                                   "slow_reason": (hl_item.get("slow_film") or {}).get("reason")}) if hl_item else None)

    def _auto_record_error(self, message: str) -> None:
        self._auto_errors.append(message)
        self._auto_events.append({"event": "auto_error", "message": message, "time": cs.now_iso()})

    def _auto_request_close(self) -> None:
        if self.closing:
            return
        if self._st_inflight:
            # Let an in-flight 独白/主动开口 finish (single Qwen under _rt_lock); don't
            # cut it off mid-generation in auto-test.  Re-check shortly.
            self.log.write("auto_close_deferred_for_selftalk")
            try:
                self.root.after(400, self._auto_request_close)
            except tk.TclError:
                pass
            return
        self._auto_close_requested = True
        self.log.write("auto_request_close", turns=self._auto_index)
        self._request_close()

    def _auto_finish_on_error(self) -> None:
        if self.closing:
            return
        self.exit_code = 1
        self.log.write("auto_finish_on_error", errors=self._auto_errors)
        try:
            self.root.after(350, self._request_close)
        except tk.TclError:
            self._finish_exit()

    def _write_auto_result(self, force: bool = False) -> None:
        try:
            out_dir = cs.LOGS_DIR / "auto"
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            mode = "mock" if self.is_mock else "real"
            path = out_dir / f"auto_{mode}_{stamp}.json"
            self._auto_result_path = path
            report = self.close_report or {}
            payload = {
                "app": APP_NAME, "app_version": APP_VERSION, "auto_test": True,
                "mock": self.is_mock, "profile": self.effective_profile, "conversation_id": self.conv_id,
                "mode": self._mode_kind(),
                "humanlike": (self._humanlike_info() if self._mode_kind() == "humanlike" else None),
                "realtime": (self._realtime_info() if self._mode_kind() == "humanlike" else None),
                "app_idle_ticks": self._idle_ticks,
                "realtime_loop": {"enabled": bool(self._idle_enabled), "tick_ms": self._rt_tick_ms,
                                  "refresh_every": self._rt_refresh_every, "tick_errors": self._rt_tick_errors,
                                  "mode": "realtime_pure_string" if self._realtime_on() else "disabled"},
                "self_talk": (self._self_talk_info() if self._mode_kind() == "humanlike" else None),
                "self_talk_items": self._st_items[-3:],
                "self_talk_events": [e for e in self._auto_events if str(e.get("event", "")).startswith("selftalk")][-6:],
                "auto_phrases": self._auto_phrases()[:self.auto_turns],
                "product_root": (self.meta or {}).get("product_root"), "state_dir": (self.meta or {}).get("state_dir"),
                "logs_dir": (self.meta or {}).get("logs_dir"), "custom_config": (self.meta or {}).get("custom_config"),
                "knobs": (self.meta or {}).get("knobs"),
                "started_at": datetime.fromtimestamp(self.started_at).astimezone().isoformat(timespec="seconds"),
                "ended_at": cs.now_iso(), "exit_code": self.exit_code, "forced": force,
                "window": self._auto_window_info(),
                "events": self._auto_events, "turns_planned": self.auto_turns, "turns_completed": self._auto_index,
                "auto_hold_ms": self.auto_hold_ms,
                "turns": self._auto_results, "errors": self._auto_errors,
                "close": {k: report.get(k) for k in (
                    "closed_at", "conversation_id", "turn_count", "mock", "backend", "final_field_t",
                    "final_field_state_sha256", "param_hash_verified", "param_hash_before", "param_hash_after",
                    "param_hash_match", "state_dir", "log_path", "log_jsonl", "humanlike", "realtime",
                    "autonomous_ticks", "realtime_ticks", "self_talk", "self_talk_items")},
                "close_guard": report.get("guard"), "close_vram": report.get("vram_after"),
                "close_had_error": bool(self.exit_code),
                "app_log": str(self.log.path) if self.log.path else None,
            }
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
            os.replace(tmp, path)
            self.log.write("auto_result_written", path=str(path), exit_code=self.exit_code,
                           turns_completed=self._auto_index, errors=self._auto_errors)
            if sys.stdout is not None:
                try:
                    print(f"[auto-test] result: {path}", flush=True)
                except Exception:
                    pass
        except Exception as exc:
            self.log.write("auto_result_error", error=str(exc))

    def _auto_window_info(self) -> dict:
        info: dict[str, Any] = {}
        try:
            info = {
                "title": self.root.title(), "geometry": self.root.geometry(),
                "viewable": bool(self.root.winfo_viewable()), "screen": [self.root.winfo_screenwidth(), self.root.winfo_screenheight()],
                "tk_scaling": float(self.root.tk.call("tk", "scaling")),
                "iconbitmap": str(self.root.iconbitmap()) if self.root.iconbitmap() else "",
                "messages_in_view": len(self.chat_view.messages),
            }
        except Exception as exc:
            info["error"] = str(exc)
        return info


# ------------------------------------------------------------------ entry helper
def run_app(args: Any) -> int:
    """Create the Tk root + app, run the main loop, return the exit code."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    root = tk.Tk()
    app = SurgeChatApp(root, args)
    root.mainloop()
    return int(app.exit_code)
