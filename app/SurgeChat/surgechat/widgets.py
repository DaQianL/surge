"""Custom-painted Tk widgets: rounded buttons, pills, slim scrollbar, scroll frame."""
from __future__ import annotations

import tkinter as tk
from typing import Callable

from . import theme as T


def _parent_bg(parent) -> str:
    try:
        return str(parent.cget("bg"))
    except Exception:
        return T.BG


def scroll_canvas_by_wheel(canvas: tk.Canvas, event, px_per_notch: float = 64.0) -> None:
    """Pixel-accurate mouse-wheel scrolling for a Canvas with a scrollregion."""
    try:
        bbox = canvas.bbox("all")
        if not bbox:
            return
        total = max(1.0, float(bbox[3] - bbox[1]))
        delta = float(getattr(event, "delta", 0) or 0)
        if delta == 0:
            return
        top = canvas.yview()[0]
        frac = (delta / 120.0) * px_per_notch / total
        canvas.yview_moveto(max(0.0, min(1.0, top - frac)))
    except Exception:
        pass


class RoundButton(tk.Canvas):
    """Rounded pill button drawn on a Canvas with hover / pressed / disabled states."""

    STYLES = {
        "primary": dict(bg=T.CYAN, hover=T.CYAN_SOFT, press="#25C3DC", fg="#03151F", border="", hover_fg=None),
        "violet": dict(bg="#7D6BFF", hover="#9787FF", press="#6656E0", fg="#FFFFFF", border="", hover_fg=None),
        "ghost": dict(bg="#111C33", hover="#182847", press="#0C1528", fg=T.TEXT_SOFT, border=T.BORDER_HI, hover_fg=T.TEXT),
        "soft": dict(bg="#0E1830", hover="#15233F", press="#0A1226", fg=T.TEXT_DIM, border=T.BORDER, hover_fg=T.TEXT),
        "chip": dict(bg="#0E1930", hover="#15243F", press="#0A1226", fg="#A9C4EA", border="#22365A", hover_fg="#D7EEFF"),
        "danger": dict(bg="#351824", hover="#472131", press="#29111B", fg=T.RED_SOFT, border="#6A3042", hover_fg="#FFD9E0"),
    }

    def __init__(self, parent, text: str, command: Callable[[], None] | None = None, *,
                 kind: str = "ghost", width: int | None = None, height: int = 34,
                 font: tk.font.Font | None = None, radius: int | None = None,
                 padx: int = 16, enabled: bool = True, bg: str | None = None, cursor: str = "hand2"):
        self._canvas_bg = bg or _parent_bg(parent)
        self._font = font or T.ui_font(parent, 10, "bold" if kind in ("primary", "violet") else "normal")
        super().__init__(parent, width=1, height=height, bg=self._canvas_bg, highlightthickness=0, bd=0,
                         takefocus=0)
        self._kind = kind if kind in self.STYLES else "ghost"
        self._text = str(text)
        self._command = command
        self._height = int(height)
        self._padx = int(padx)
        self._radius = int(radius) if radius is not None else int(height // 2)
        self._enabled = bool(enabled)
        self._hover = False
        self._pressed = False
        self._cursor = cursor
        self._fixed_width: int | None = None
        self._set_width(width)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.configure(cursor=cursor if self._enabled else "arrow")
        self._redraw()

    # ------------------------------------------------------------------ API
    def _measure(self, text: str | None = None) -> int:
        t = self._text if text is None else text
        return max(28, self._font.measure(t) + 2 * self._padx)

    def _set_width(self, width: int | None) -> None:
        self._fixed_width = int(width) if width is not None else None
        w = self._fixed_width if self._fixed_width is not None else self._measure()
        self.configure(width=w)
        self._redraw()

    def set_text(self, text: str, enabled: bool | None = None) -> None:
        changed = text != self._text
        self._text = str(text)
        if enabled is not None:
            self._enabled = bool(enabled)
            self.configure(cursor=self._cursor if self._enabled else "arrow")
        if changed and self._fixed_width is None:
            self.configure(width=self._measure())
        self._redraw()

    def set_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self._enabled:
            return
        self._enabled = enabled
        if not enabled:
            self._hover = False
            self._pressed = False
        self.configure(cursor=self._cursor if enabled else "arrow")
        self._redraw()

    def set_kind(self, kind: str) -> None:
        if kind in self.STYLES:
            self._kind = kind
            self._redraw()

    def set_active(self, active: bool) -> None:
        """For toggle-like buttons: render in the primary style when active."""
        self._kind = "primary" if active else "ghost"
        self._redraw()

    @property
    def enabled(self) -> bool:
        return self._enabled

    # -------------------------------------------------------------- drawing
    def _redraw(self) -> None:
        try:
            self.delete("all")
        except tk.TclError:
            return
        w = int(self.winfo_reqwidth())
        h = self._height
        style = self.STYLES[self._kind]
        if not self._enabled:
            bg = T.mix(style["bg"], T.BG, 0.62) if self._kind in ("primary", "violet") else T.mix(style["bg"], T.BG, 0.42)
            fg = T.mix(style["fg"] if self._kind not in ("ghost", "soft", "chip", "danger") else T.MUTED, T.BG, 0.42)
            border = T.mix(style["border"] or T.BORDER, T.BG, 0.45)
        else:
            bg = style["press"] if self._pressed else (style["hover"] if self._hover else style["bg"])
            fg = style["hover_fg"] if (self._hover and style.get("hover_fg")) else style["fg"]
            border = style["border"]
        r = min(self._radius, h // 2, w // 2)
        if border:
            T.round_rect(self, 1, 1, w - 1, h - 1, r, fill=bg, outline=border, width=1)
        else:
            T.round_rect(self, 0, 0, w, h, r, fill=bg, outline="")
            # subtle inner top highlight for filled buttons
            if self._enabled and self._kind in ("primary", "violet"):
                T.round_rect(self, 3, 2, w - 3, h * 0.45, max(2, r - 2), fill=T.lighten(bg, 0.16), outline="")
        self.create_text(w / 2, h / 2 + (0.5 if self._kind in ("primary", "violet") else 0), text=self._text,
                         fill=fg, font=self._font, anchor="center")

    # ------------------------------------------------------------- handlers
    def _inside(self, x: int, y: int) -> bool:
        return 0 <= x <= self.winfo_width() and 0 <= y <= self.winfo_height()

    def _on_enter(self, _e=None):
        if self._enabled:
            self._hover = True
            self._redraw()

    def _on_leave(self, _e=None):
        self._hover = False
        self._pressed = False
        self._redraw()

    def _on_press(self, e):
        if not self._enabled:
            return
        self._pressed = True
        self._redraw()

    def _on_release(self, e):
        was = self._pressed
        self._pressed = False
        self._hover = self._inside(e.x, e.y) and self._enabled
        self._redraw()
        if was and self._enabled and self._inside(e.x, e.y) and self._command is not None:
            self._command()


class Pill(tk.Canvas):
    """Small rounded label with optional status dot; used for badges and chips."""

    def __init__(self, parent, text: str = "", *, bg: str = T.CARD_HI, fg: str = T.TEXT_DIM,
                 border: str = T.BORDER, dot: str | None = None, height: int = 24,
                 font: tk.font.Font | None = None, padx: int = 10, radius: int | None = None,
                 canvas_bg: str | None = None):
        self._canvas_bg = canvas_bg or _parent_bg(parent)
        self._font = font or T.ui_font(parent, 9)
        super().__init__(parent, width=10, height=height, bg=self._canvas_bg, highlightthickness=0, bd=0,
                         takefocus=0)
        self._text = text
        self._bg = bg
        self._fg = fg
        self._border = border
        self._dot = dot
        self._height = height
        self._padx = padx
        self._radius = radius if radius is not None else height // 2
        self._redraw()

    def set(self, text: str | None = None, *, fg: str | None = None, bg: str | None = None,
            border: str | None = None, dot: str | None | object = ...) -> None:
        if text is not None:
            self._text = text
        if fg is not None:
            self._fg = fg
        if bg is not None:
            self._bg = bg
        if border is not None:
            self._border = border
        if dot is not ...:
            self._dot = dot
        self._redraw()

    def _redraw(self):
        try:
            self.delete("all")
        except tk.TclError:
            return
        dot_r = 3.0
        dot_space = 13 if self._dot else 0
        text_w = self._font.measure(self._text) if self._text else 0
        w = max(self._height, self._padx * 2 + dot_space + text_w)
        h = self._height
        self.configure(width=w)
        if self._border:
            T.round_rect(self, 1, 1, w - 1, h - 1, self._radius, fill=self._bg, outline=self._border, width=1)
        else:
            T.round_rect(self, 0, 0, w, h, self._radius, fill=self._bg, outline="")
        x = self._padx
        if self._dot:
            self.create_oval(x - 0.5, h / 2 - dot_r, x - 0.5 + 2 * dot_r, h / 2 + dot_r, fill=self._dot, outline="")
            x += dot_space
        if self._text:
            self.create_text(x, h / 2 + 0.5, text=self._text, fill=self._fg, font=self._font, anchor="w")


class SlimScrollbar(tk.Canvas):
    """Minimal custom scrollbar (no 1990s arrows), draggable thumb."""

    def __init__(self, parent, command: Callable, *, bg: str = T.BG, width: int = 10, **kw):
        super().__init__(parent, width=width, bg=bg, highlightthickness=0, bd=0, takefocus=0, **kw)
        self._command = command
        self._lo = 0.0
        self._hi = 1.0
        self._drag_off: float | None = None
        self._bg = bg
        self._bar_width = width
        self.bind("<Configure>", lambda _e: self._draw())
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_motion)
        self.bind("<ButtonRelease-1>", self._on_release)

    def set(self, lo, hi) -> None:
        try:
            lo_f, hi_f = float(lo), float(hi)
        except Exception:
            return
        lo_f = max(0.0, min(1.0, lo_f))
        hi_f = max(0.0, min(1.0, hi_f))
        if abs(lo_f - self._lo) < 1e-4 and abs(hi_f - self._hi) < 1e-4:
            return
        self._lo, self._hi = lo_f, hi_f
        self._draw()

    def _geometry(self):
        h = max(1, self.winfo_height())
        pad = 6.0
        track = max(1.0, h - 2 * pad)
        thumb_h = max(26.0, track * (self._hi - self._lo))
        y1 = pad + self._lo * (h - 2 * pad - thumb_h)
        y1 = max(pad, min(h - pad - thumb_h, y1))
        return h, pad, track, thumb_h, y1

    def _draw(self):
        try:
            self.delete("all")
        except tk.TclError:
            return
        if self._hi - self._lo >= 0.999:
            return
        h, pad, track, thumb_h, y1 = self._geometry()
        w = max(4, self.winfo_width() or self._bar_width)
        T.round_rect(self, w / 2 - 2.0, pad, w / 2 + 2.0, h - pad, 2.0, fill="#17233E", outline="")
        T.round_rect(self, w / 2 - 3.0, y1, w / 2 + 3.0, y1 + thumb_h, 3.0, fill="#2C4268", outline="")

    def _on_press(self, e):
        if self._hi - self._lo >= 0.999:
            return
        h, pad, track, thumb_h, y1 = self._geometry()
        if y1 <= e.y <= y1 + thumb_h:
            self._drag_off = e.y - y1
        else:
            self._drag_off = thumb_h / 2.0
            self._on_motion(e)

    def _on_motion(self, e):
        if self._drag_off is None:
            return
        h, pad, track, thumb_h, _y1 = self._geometry()
        y1 = e.y - self._drag_off
        y1 = max(pad, min(h - pad - thumb_h, y1))
        denom = max(1.0, h - 2 * pad - thumb_h)
        frac = (y1 - pad) / denom
        self._command("moveto", frac)

    def _on_release(self, _e):
        self._drag_off = None


class ScrollFrame(tk.Frame):
    """Vertically scrollable container: Canvas + inner Frame + SlimScrollbar."""

    def __init__(self, parent, *, bg: str = T.BG, **kw):
        super().__init__(parent, bg=bg, **kw)
        self._bg = bg
        # Keep the canvas's requested width small and pack the scrollbar first:
        # otherwise, inside a fixed-width sidebar, the canvas' default requested
        # width can consume the whole cavity and the scrollbar gets clipped out.
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0, takefocus=0, width=10)
        self.vbar = SlimScrollbar(self, command=self.canvas.yview, bg=bg, width=10)
        self.canvas.configure(yscrollcommand=self.vbar.set)
        self.vbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", self._on_inner_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<MouseWheel>", lambda e: scroll_canvas_by_wheel(self.canvas, e))
        self.inner.bind("<Enter>", self._bind_wheel)
        self.inner.bind("<Leave>", self._unbind_wheel)
        self.bind("<Destroy>", self._on_destroy, add="+")

    def _on_inner_configure(self, _e=None):
        try:
            self.canvas.configure(scrollregion=self.canvas.bbox("all") or (0, 0, 0, 0))
        except tk.TclError:
            pass

    def _on_canvas_configure(self, e):
        try:
            self.canvas.itemconfigure(self._win, width=e.width)
        except tk.TclError:
            pass
        self._on_inner_configure()

    def _bind_wheel(self, _e=None):
        try:
            self.bind_all("<MouseWheel>", self._on_wheel)
        except tk.TclError:
            pass

    def _unbind_wheel(self, _e=None):
        try:
            self.unbind_all("<MouseWheel>")
        except tk.TclError:
            pass

    def _on_wheel(self, e):
        # Do not steal wheel events from nested scrollable widgets.
        try:
            w = self.winfo_containing(e.x_root, e.y_root)
            if w is not None and not str(w).startswith(str(self)):
                return
        except Exception:
            pass
        scroll_canvas_by_wheel(self.canvas, e)

    def _on_destroy(self, e):
        if e.widget is self:
            self._unbind_wheel()

    def scroll_to_top(self):
        self.canvas.yview_moveto(0.0)
