"""Modal settings dialog: profile + seven common knobs -> app-local gui_overrides.json."""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from typing import Callable

from . import config_store as cs
from . import theme as T
from .widgets import RoundButton

DIALOG_BG = "#080D1A"
CARD_BG = "#0C1426"
ENTRY_BG = "#0A1325"
ENTRY_BORDER = "#263A60"


class SettingsDialog(tk.Toplevel):
    def __init__(self, parent: tk.Misc, *, current_profile: str, current_knobs: dict,
                 product_root: Path | None, on_saved: Callable[[str, dict, dict], None],
                 meta: dict | None = None):
        super().__init__(parent)
        self.withdraw()
        self.title("设置 · SurgeMind")
        self.configure(bg=DIALOG_BG)
        self.resizable(False, False)
        self.transient(parent)
        self._parent = parent
        self._product_root = Path(product_root) if product_root else None
        self._on_saved = on_saved
        self._meta = meta or {}
        self._profile = current_profile if current_profile in cs.PROFILE_LABELS else cs.DEFAULT_PROFILE
        self._saved_profile = self._profile
        self._entries: dict[str, tk.Entry] = {}
        self._entry_frames: dict[str, tk.Frame] = {}
        self._fields: dict[str, str] = {}
        self._profile_buttons: dict[str, RoundButton] = {}
        self._error_label: tk.Label | None = None

        # seed fields from the effective config, not just static defaults
        knobs = cs.DEFAULT_KNOBS.copy()
        knobs.update(cs.profile_defaults(self._profile, self._product_root))
        for k in cs.KNOBS:
            if current_knobs and k.key in current_knobs:
                try:
                    knobs[k.key] = k.normalize(current_knobs[k.key])
                except ValueError:
                    pass
        for k in cs.KNOBS:
            self._fields[k.key] = self._fmt_knob(k, knobs[k.key])

        self._build()
        self._apply_profile_ui(reset_fields=False)
        self._wire_keys()

        self.protocol("WM_DELETE_WINDOW", self._close)
        self.update_idletasks()
        w = 800
        h = min(860, max(640, self.winfo_reqheight()))
        try:
            px = parent.winfo_rootx()
            py = parent.winfo_rooty()
            pw = parent.winfo_width()
            ph = parent.winfo_height()
            sw = self.winfo_screenwidth()
            sh = self.winfo_screenheight()
            x = px + (pw - w) // 2
            y = py + (ph - h) // 2
            x = max(10, min(sw - w - 10, x))
            y = max(10, min(sh - h - 50, y))
        except Exception:
            x, y = 80, 60
        self.geometry(f"{w}x{h}+{x}+{y}")
        try:
            icon = cs.ASSETS_DIR / "icon_wave.ico"
            if icon.is_file():
                self.iconbitmap(str(icon))
        except Exception:
            pass
        try:
            T.set_dark_titlebar(self)  # type: ignore[arg-type]
        except Exception:
            pass
        self.deiconify()
        try:
            self.grab_set()
        except tk.TclError:
            pass

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _fmt_knob(knob: cs.Knob, value) -> str:
        if knob.kind == "int":
            return str(int(value))
        try:
            return f"{float(value):.{knob.decimals}f}"
        except Exception:
            return str(value)

    def _range_text(self, knob: cs.Knob) -> str:
        if knob.kind == "int":
            return f"整数 {int(knob.lo)}–{int(knob.hi)}"
        return f"{knob.lo:g}–{knob.hi:g}"

    def _build(self) -> None:
        outer = tk.Frame(self, bg=DIALOG_BG)
        outer.pack(fill="both", expand=True, padx=28, pady=(20, 16))

        # header
        head = tk.Frame(outer, bg=DIALOG_BG)
        head.pack(fill="x")
        left = tk.Frame(head, bg=DIALOG_BG)
        left.pack(side="left", fill="x", expand=True)
        tk.Label(left, text="设置", bg=DIALOG_BG, fg=T.TEXT, font=T.ui_font(self, 17, "bold")).pack(anchor="w")
        tk.Label(left, text="保存到 app/SurgeChat/config/gui_overrides.json；不会改写 product/config/default.json",
                 bg=DIALOG_BG, fg=T.MUTED, font=T.ui_font(self, 9)).pack(anchor="w", pady=(3, 0))
        badge = tk.Label(head, text="空闲时保存后自动重载引擎", bg="#10233F", fg=T.CYAN_SOFT,
                         font=T.ui_font(self, 8), padx=10, pady=4)
        badge.pack(side="right", anchor="n", pady=(4, 0))

        # card
        card = tk.Frame(outer, bg=CARD_BG, highlightbackground="#1C2B4A", highlightthickness=1)
        card.pack(fill="both", expand=True, pady=(14, 10))

        # ---- profile block
        prof = tk.Frame(card, bg=CARD_BG)
        prof.pack(fill="x", padx=20, pady=(14, 8))
        tk.Label(prof, text="档位", bg=CARD_BG, fg=T.TEXT, font=T.ui_font(self, 10, "bold")).pack(anchor="w")
        prow = tk.Frame(prof, bg=CARD_BG)
        prow.pack(fill="x", pady=(8, 0))
        for name in ("product", "experimental"):
            label = f"{name} · {cs.PROFILE_LABELS[name]}"
            btn = RoundButton(prow, label, command=lambda n=name: self._select_profile(n), kind="ghost",
                              height=36, padx=16, font=T.ui_font(self, 10, "bold"))
            btn.pack(side="left", padx=(0, 10))
            self._profile_buttons[name] = btn
        self._profile_desc = tk.Label(prof, text="", bg=CARD_BG, fg=T.TEXT_DIM, font=T.ui_font(self, 9),
                                      justify="left", anchor="w", wraplength=700)
        self._profile_desc.pack(fill="x", pady=(9, 0))
        tk.Frame(card, bg="#18243D", height=1).pack(fill="x", padx=20, pady=(8, 2))

        # ---- knobs
        knobs_wrap = tk.Frame(card, bg=CARD_BG)
        knobs_wrap.pack(fill="both", expand=True, padx=20, pady=(4, 4))
        for i, k in enumerate(cs.KNOBS):
            row = tk.Frame(knobs_wrap, bg=CARD_BG)
            row.pack(fill="x", pady=(6, 5))
            info = tk.Frame(row, bg=CARD_BG)
            info.pack(side="left", fill="x", expand=True)
            title = tk.Frame(info, bg=CARD_BG)
            title.pack(anchor="w")
            tk.Label(title, text=k.label, bg=CARD_BG, fg=T.TEXT, font=T.ui_font(self, 10, "bold")).pack(side="left")
            tk.Label(title, text=k.key, bg=CARD_BG, fg=T.CYAN_SOFT, font=T.mono_font(self, 9)).pack(side="left", padx=(8, 0))
            tk.Label(info, text=f"{self._range_text(k)} · {k.hint}", bg=CARD_BG, fg=T.MUTED,
                     font=T.ui_font(self, 8), justify="left", anchor="w", wraplength=520).pack(anchor="w", pady=(2, 0))

            eframe = tk.Frame(row, bg=ENTRY_BG, highlightbackground=ENTRY_BORDER, highlightthickness=1)
            eframe.pack(side="right", anchor="n", padx=(16, 0), pady=(1, 0))
            ent = tk.Entry(eframe, bg=ENTRY_BG, fg=T.TEXT, insertbackground=T.CYAN, relief="flat", bd=0,
                           highlightthickness=0, justify="center", width=9, font=T.mono_font(self, 10, "bold"))
            ent.pack(padx=8, pady=5)
            ent.insert(0, self._fields[k.key])
            ent.bind("<FocusIn>", lambda _e, f=eframe: f.configure(highlightbackground=T.CYAN))
            ent.bind("<FocusOut>", lambda _e, f=eframe: f.configure(highlightbackground=ENTRY_BORDER))
            ent.bind("<Return>", lambda _e: self._save())
            self._entries[k.key] = ent
            self._entry_frames[k.key] = eframe
            if i < len(cs.KNOBS) - 1:
                tk.Frame(knobs_wrap, bg="#141F36", height=1).pack(fill="x")

        # ---- notes
        notes = tk.Frame(card, bg="#0A1326")
        notes.pack(fill="x", padx=20, pady=(6, 12))
        note_text = (
            "· experimental 档更活跃（冥想念力/噪声/软门略放宽，drive/settle tick 24、top_k 10），仅用于实验观察；"
            "idle_self_talk 在 v0 尚未实现，不会自动自言自语、不会在空闲时调用 Qwen。\n"
            "· 生效顺序（后者覆盖前者）：product 默认 → 档位 → --config 自定义 JSON → 本页保存的旋钮改动。"
            "只有与档位默认值不同的旋钮会写入 gui_overrides.json。\n"
            "· 拟人弦 v2（默认入口 --humanlike）的 fast 召回 / slow+FiLM（β）/ behavior3 拟人 prompt / 生成参数由 product 的 "
            "humanlike 配置控制（可用 --config 覆盖 humanlike.*）；本页 7 个旋钮主要作用于经典 history+field / 旧弦路径，"
            "对 v2 不一定生效。切回旧档用 start_surgemind_classic.bat 或 start_surgemind_string.bat。"
        )
        tk.Label(notes, text=note_text, bg="#0A1326", fg=T.TEXT_DIM, font=T.ui_font(self, 8), justify="left",
                 anchor="w", wraplength=704).pack(fill="x", padx=10, pady=8)

        # ---- error + buttons
        self._error_label = tk.Label(outer, text="", bg=DIALOG_BG, fg=T.RED_SOFT, font=T.ui_font(self, 9),
                                     anchor="w", justify="left", wraplength=740)
        self._error_label.pack(fill="x", pady=(0, 4))
        btns = tk.Frame(outer, bg=DIALOG_BG)
        btns.pack(fill="x", pady=(2, 0))
        RoundButton(btns, "恢复该档位默认值", command=self._reset_profile_defaults, kind="soft", height=38,
                    padx=14, font=T.ui_font(self, 9)).pack(side="left")
        RoundButton(btns, "保存并应用", command=self._save, kind="primary", height=40, width=136,
                    font=T.ui_font(self, 10, "bold")).pack(side="right")
        RoundButton(btns, "取消", command=self._close, kind="ghost", height=40, width=86,
                    font=T.ui_font(self, 10)).pack(side="right", padx=(0, 10))

    def _wire_keys(self) -> None:
        self.bind("<Escape>", lambda _e: self._close())

    # ------------------------------------------------------------------ profile
    def _select_profile(self, name: str) -> None:
        if name == self._profile:
            return
        self._profile = name
        self._apply_profile_ui(reset_fields=True)
        self._set_error("")

    def _apply_profile_ui(self, reset_fields: bool) -> None:
        for name, btn in self._profile_buttons.items():
            btn.set_active(name == self._profile)
        desc = cs.profile_description(self._profile, self._product_root)
        if self._profile == "experimental":
            desc += " 切换到本档位时旋钮已填入 experimental 默认值（med_I 0.58 / sigma_a 0.055 / drive 3.3 / top_k 10 / gain 1.05）。"
        self._profile_desc.configure(text=desc)
        if reset_fields:
            defaults = cs.profile_defaults(self._profile, self._product_root)
            for k in cs.KNOBS:
                self._set_field(k.key, defaults.get(k.key, k.default))

    def _reset_profile_defaults(self) -> None:
        defaults = cs.profile_defaults(self._profile, self._product_root)
        for k in cs.KNOBS:
            self._set_field(k.key, defaults.get(k.key, k.default))
        self._set_error("")

    def _set_field(self, key: str, value) -> None:
        knob = cs.KNOB_BY_KEY[key]
        ent = self._entries.get(key)
        if ent is None:
            return
        try:
            ent.delete(0, "end")
            ent.insert(0, self._fmt_knob(knob, value))
        except tk.TclError:
            pass

    def _set_error(self, text: str) -> None:
        if self._error_label is not None:
            try:
                self._error_label.configure(text=text)
            except tk.TclError:
                pass

    # ------------------------------------------------------------------ saving
    def _collect(self) -> dict:
        knobs: dict = {}
        errors: list[str] = []
        first_bad: str | None = None
        for k in cs.KNOBS:
            ent = self._entries[k.key]
            raw = ent.get()
            try:
                knobs[k.key] = k.normalize(raw)
            except ValueError as exc:
                errors.append(str(exc))
                if first_bad is None:
                    first_bad = k.key
        if errors:
            self._set_error("请检查这些旋钮：\n" + "\n".join("· " + e for e in errors))
            if first_bad is not None:
                ent = self._entries[first_bad]
                try:
                    ent.focus_set()
                    ent.selection_range(0, "end")
                except tk.TclError:
                    pass
            raise ValueError("invalid knob values")
        return knobs

    def _save(self) -> None:
        try:
            knobs = self._collect()
        except ValueError:
            return
        self._set_error("")
        try:
            saved = cs.save_gui_overrides(self._profile, knobs, product_root=self._product_root)
        except Exception as exc:
            self._set_error(f"保存失败：{type(exc).__name__}: {exc}")
            return
        # close first so the app can show its own toast / loading overlay
        self._close()
        try:
            self._on_saved(self._profile, knobs, saved)
        except Exception as exc:  # callback bugs should not be silent
            try:
                from tkinter import messagebox
                messagebox.showerror("设置已保存，但应用时出错", f"{type(exc).__name__}: {exc}", parent=self._parent)
            except Exception:
                pass

    def _close(self) -> None:
        try:
            self.grab_release()
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass
