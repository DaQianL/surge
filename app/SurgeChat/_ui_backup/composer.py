"""Bottom composer: rounded panel, multi-line input, custom send button.

Enter sends, Shift+Enter inserts a newline, Ctrl+Enter also sends.  The send
button is painted on the panel canvas; busy/disabled states are explicit.
"""
from __future__ import annotations

import tkinter as tk
from typing import Callable

from . import theme as T
from .widgets import RoundButton  # noqa: F401  (re-exported for convenience)


class Composer(tk.Frame):
    DEFAULT_HINT = "Enter 发送 · Shift+Enter 换行"

    def __init__(self, parent, on_send: Callable[[str], None], on_empty: Callable[[], None] | None = None,
                 on_typing: Callable[[], None] | None = None):
        super().__init__(parent, bg=T.BG)
        self._on_send = on_send
        self._on_empty = on_empty
        self._on_typing = on_typing
        self._enabled = False
        self._busy = False
        self._hover_send = False
        self._busy_phase = 0
        self._busy_timer: str | None = None
        self._placeholder_text = "引擎加载中，稍候就能开聊…"
        self._hint_restore_timer: str | None = None

        self._font = T.ui_font(self, 11)
        self._font_bold = T.ui_font(self, 10, "bold")
        self._line_h = max(20, int(self._font.metrics("linespace")))
        self._text_h = 3 * self._line_h + 6
        self._canvas_h = self._text_h + 28

        self.wrap = tk.Frame(self, bg=T.BG)
        self.wrap.pack(fill="x", padx=24, pady=(0, 0))
        self.canvas = tk.Canvas(self.wrap, bg=T.BG, highlightthickness=0, bd=0, height=self._canvas_h,
                                takefocus=0)
        self.canvas.pack(fill="x")
        self.canvas.bind("<Configure>", self._on_configure)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Leave>", self._on_leave)
        self.canvas.bind("<MouseWheel>", lambda _e: "break")

        self.text = tk.Text(
            self.canvas, bg="#0E1830", fg=T.TEXT, insertbackground=T.CYAN, insertwidth=2,
            selectbackground="#244A7A", selectforeground="#FFFFFF", relief="flat", bd=0,
            highlightthickness=0, wrap="char", undo=True, maxundo=100, padx=0, pady=0,
            font=self._font, spacing1=2, spacing2=2, spacing3=2, cursor="xterm",
        )
        self._win = self.canvas.create_window(20, 14, window=self.text, anchor="nw",
                                              width=400, height=self._text_h)
        self._text_w = 400
        self._canvas_w = 1

        # Placeholder overlay (sits above the embedded Text; click focuses input).
        self.placeholder = tk.Label(self.canvas, text=self._placeholder_text, bg="#0E1830", fg=T.MUTED,
                                    font=self._font, anchor="nw", justify="left", cursor="xterm")
        self.placeholder.bind("<Button-1>", lambda _e: self.focus_input())
        self.placeholder.place(x=22, y=17)

        self._hint_row = tk.Frame(self, bg=T.BG)
        self._hint_row.pack(fill="x", padx=26, pady=(6, 0))
        self.hint_label = tk.Label(self._hint_row, text=self.DEFAULT_HINT, bg=T.BG, fg=T.MUTED,
                                   font=T.ui_font(self, 8), anchor="w")
        self.hint_label.pack(side="left")
        self.boundary_label = tk.Label(
            self._hint_row, text="本地程序，不是真人 · 场/拟人弦状态仅作软偏置 · 不宣称真实情绪/读出控制/已记住",
            bg=T.BG, fg=T.FAINT, font=T.ui_font(self, 8), anchor="e",
        )
        self.boundary_label.pack(side="right")

        self.text.bind("<Return>", self._on_return)
        self.text.bind("<KP_Enter>", self._on_return)
        self.text.bind("<<Modified>>", self._on_modified)
        self.text.bind("<KeyRelease>", self._on_keyrelease, add="+")
        self.text.bind("<Button-1>", lambda _e: self.after_idle(self._update_placeholder), add="+")
        self.bind("<Destroy>", self._on_destroy, add="+")

        self._apply_state()

    # ------------------------------------------------------------------ API
    def get_text(self) -> str:
        try:
            return self.text.get("1.0", "end-1c")
        except tk.TclError:
            return ""

    def set_text(self, value: str) -> None:
        prev_state = "normal"
        try:
            prev_state = str(self.text.cget("state"))
            if prev_state == "disabled":
                self.text.configure(state="normal")
            self.text.delete("1.0", "end")
            if value:
                self.text.insert("1.0", value)
            self.text.edit_modified(False)
            self.text.mark_set("insert", "end-1c")
            self.text.see("insert")
        except tk.TclError:
            pass
        finally:
            try:
                if prev_state == "disabled":
                    self.text.configure(state="disabled")
            except tk.TclError:
                pass
        self._update_placeholder()

    def clear(self) -> None:
        self.set_text("")

    def focus_input(self) -> None:
        if self._enabled:
            try:
                self.text.focus_set()
            except tk.TclError:
                pass

    def set_placeholder(self, text: str) -> None:
        self._placeholder_text = text
        try:
            self.placeholder.configure(text=text)
        except tk.TclError:
            pass
        self._update_placeholder()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        self._apply_state()

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        if self._busy:
            self._busy_phase = 0
            self._schedule_busy()
        else:
            self._cancel_busy()
        self._apply_state()

    def set_hint(self, text: str | None = None, tone: str = "normal", hold_ms: int = 3600) -> None:
        """Temporarily show a message in the hint row (left of the boundary note)."""
        if self._hint_restore_timer is not None:
            try:
                self.after_cancel(self._hint_restore_timer)
            except Exception:
                pass
            self._hint_restore_timer = None
        if text is None:
            self.hint_label.configure(text=self.DEFAULT_HINT, fg=T.MUTED)
            return
        color = {"normal": T.CYAN_SOFT, "warn": T.AMBER, "error": T.RED_SOFT, "ok": T.GREEN}.get(tone, T.CYAN_SOFT)
        self.hint_label.configure(text=text, fg=color)

        def _restore():
            self._hint_restore_timer = None
            try:
                self.hint_label.configure(text=self.DEFAULT_HINT, fg=T.MUTED)
            except tk.TclError:
                pass

        self._hint_restore_timer = self.after(max(600, int(hold_ms)), _restore)

    @property
    def can_send(self) -> bool:
        return self._enabled and not self._busy

    # ---------------------------------------------------------------- geometry
    def _on_configure(self, event):
        w = int(event.width)
        if w == self._canvas_w:
            return
        self._canvas_w = w
        self._text_w = max(120, w - 20 - 16 - 104 - 14)
        try:
            self.canvas.coords(self._win, 20, 14)
            self.canvas.itemconfigure(self._win, width=self._text_w, height=self._text_h)
        except tk.TclError:
            pass
        self._redraw()

    def _send_rect(self, w: int | None = None):
        w = self._canvas_w if w is None else w
        x2 = w - 16
        x1 = x2 - 104
        y1 = (self._canvas_h - 40) // 2 + 1
        y2 = y1 + 40
        return x1, y1, x2, y2

    def _in_send(self, x: int, y: int) -> bool:
        if self._canvas_w <= 1:
            return False
        x1, y1, x2, y2 = self._send_rect()
        return x1 <= x <= x2 and y1 <= y <= y2

    # ----------------------------------------------------------------- drawing
    def _send_label(self) -> str:
        if self._busy:
            return "思考中" + "." * (1 + (self._busy_phase % 3))
        return "发送"

    def _apply_state(self) -> None:
        normal = self._enabled and not self._busy
        try:
            self.text.configure(state="normal" if self._enabled else "disabled")
        except tk.TclError:
            return
        self._update_placeholder()
        self._redraw()

    def _redraw(self) -> None:
        try:
            self.canvas.delete("deco")
        except tk.TclError:
            return
        w = max(1, self._canvas_w)
        h = self._canvas_h
        focused = False
        try:
            focused = self.focus_get() is self.text
        except Exception:
            focused = False
        border = "#2E6C8A" if focused else T.BORDER_HI
        if self._busy:
            border = "#3A4C78"
        # panel
        T.round_rect(self.canvas, 1, 3, w - 1, h - 1, 24, fill="#070C18", outline="", tags="deco")
        T.round_rect(self.canvas, 0, 1, w - 1, h - 4, 24,
                     fill="#0E1830", outline=border, width=1.3, tags="deco")
        # send button
        x1, y1, x2, y2 = self._send_rect(w)
        if self._enabled and not self._busy:
            fill = "#63E7FA" if self._hover_send else T.CYAN
            fg = "#03151F"
            if self._hover_send:
                T.round_rect(self.canvas, x1 - 2, y1 - 2, x2 + 2, y2 + 2, 22, fill="#113A4C", outline="",
                             tags="deco")
            T.round_rect(self.canvas, x1, y1, x2, y2, 20, fill=fill, outline="", tags="deco")
            T.round_rect(self.canvas, x1 + 4, y1 + 2, x2 - 4, y1 + 17, 13, fill=T.lighten(fill, 0.16), outline="",
                         tags="deco")
            label = "发送"
            # text + little arrow, centred as a group
            tw = self._font_bold.measure(label)
            arrow_w = 14
            gap = 7
            total = tw + gap + arrow_w
            cx = (x1 + x2) / 2 - total / 2
            cy = (y1 + y2) / 2 + 0.5
            self.canvas.create_text(cx, cy, text=label, fill=fg, font=self._font_bold, anchor="w", tags="deco")
            ax = cx + tw + gap
            self.canvas.create_line(ax, cy, ax + arrow_w, cy, fill=fg, width=2.2, capstyle="round", tags="deco")
            self.canvas.create_line(ax + arrow_w - 5.5, cy - 4.5, ax + arrow_w, cy, fill=fg, width=2.2,
                                    capstyle="round", tags="deco")
            self.canvas.create_line(ax + arrow_w - 5.5, cy + 4.5, ax + arrow_w, cy, fill=fg, width=2.2,
                                    capstyle="round", tags="deco")
            try:
                self.canvas.configure(cursor="hand2" if self._hover_send else "xterm")
            except tk.TclError:
                pass
        else:
            fill = "#1A2A48" if self._busy else "#131D33"
            fg = "#9FB4D8" if self._busy else "#5B6C8E"
            T.round_rect(self.canvas, x1, y1, x2, y2, 20, fill=fill, outline="#283A60" if self._busy else "#1D2B47",
                         width=1, tags="deco")
            self.canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2 + 0.5, text=self._send_label(), fill=fg,
                                    font=self._font_bold, anchor="center", tags="deco")
            try:
                self.canvas.configure(cursor="xterm")
            except tk.TclError:
                pass
        # keep decorative layer below the embedded Text / placeholder
        try:
            self.canvas.tag_lower("deco")
        except tk.TclError:
            pass

    # --------------------------------------------------------------- placeholder
    def _update_placeholder(self) -> None:
        try:
            content = self.get_text()
            show = (content == "")
            if show:
                self.placeholder.configure(text=self._placeholder_text,
                                           fg="#8A7A5A" if self._busy else T.MUTED)
                self.placeholder.place(x=22, y=17)
                self.placeholder.lift()
            else:
                self.placeholder.place_forget()
        except tk.TclError:
            pass

    # ---------------------------------------------------------------- handlers
    def _on_modified(self, _e=None):
        try:
            if self.text.edit_modified():
                self.text.edit_modified(False)
                self._update_placeholder()
                if self._on_typing is not None:
                    self._on_typing()
        except tk.TclError:
            pass

    def _on_keyrelease(self, _e=None):
        self._update_placeholder()

    def _on_return(self, e):
        shift = bool(e.state & 0x0001)
        ctrl = bool(e.state & 0x0004)
        if shift and not ctrl:
            try:
                self.text.insert("insert", "\n")
                self.text.see("insert")
            except tk.TclError:
                pass
            return "break"
        self._request_send()
        return "break"

    def _request_send(self):
        if not self.can_send:
            if self._busy:
                return
            return
        text = self.get_text().strip()
        if not text:
            if self._on_empty is not None:
                self._on_empty()
            return
        self._on_send(text)

    def _on_motion(self, e):
        if self._busy or not self._enabled:
            if self._hover_send:
                self._hover_send = False
                self._redraw()
            return
        inside = self._in_send(e.x, e.y)
        if inside != self._hover_send:
            self._hover_send = inside
            self._redraw()

    def _on_leave(self, _e=None):
        if self._hover_send:
            self._hover_send = False
            self._redraw()

    def _on_click(self, e):
        if self._in_send(e.x, e.y):
            self._request_send()
        else:
            self.focus_input()

    # ------------------------------------------------------------------- busy
    def _schedule_busy(self):
        self._cancel_busy()

        def tick():
            self._busy_timer = None
            if not self._busy:
                return
            self._busy_phase = (self._busy_phase + 1) % 3
            self._redraw()
            try:
                self._busy_timer = self.after(380, tick)
            except tk.TclError:
                pass

        try:
            self._busy_timer = self.after(380, tick)
        except tk.TclError:
            pass

    def _cancel_busy(self):
        if self._busy_timer is not None:
            try:
                self.after_cancel(self._busy_timer)
            except Exception:
                pass
            self._busy_timer = None

    def _on_destroy(self, e):
        if e.widget is self:
            self._cancel_busy()
            if self._hint_restore_timer is not None:
                try:
                    self.after_cancel(self._hint_restore_timer)
                except Exception:
                    pass
                self._hint_restore_timer = None
