"""SurgeMind new visual skin — 深海极光 / 双弦观测仪.

Drop-in replacements for ChatView / StatusPanel / Composer.  All public APIs
used by app.py are preserved exactly; the engine/lifecycle is untouched.

Design: Canvas self-drawn glass bubbles, a live dual-string instrument driven
by REAL engine state, closed-loop pulses, rising particles and breathing glow.
Animations use Tk `after()` on the UI thread; they never touch the engine.
"""
from __future__ import annotations

import math
import random
import time
import tkinter as tk
from typing import Callable

from . import theme as T
from .widgets import SlimScrollbar

BG = T.BG
PANEL = T.PANEL
TEXT = T.TEXT
TEXT_DIM = T.TEXT_DIM
FAINT = T.FAINT
CYAN = T.CYAN
CYAN_SOFT = T.CYAN_SOFT
VIOLET = T.VIOLET
VIOLET_SOFT = T.VIOLET_SOFT
GREEN = T.GREEN
AMBER = T.AMBER

try:
    from .chat_view import fmt_clock, meta_from_record, safety_notice_from_record
except Exception:  # pragma: no cover
    def fmt_clock(ts):
        try:
            return time.strftime("%H:%M", time.localtime(float(ts)))
        except Exception:
            return ""
    def meta_from_record(rec):
        return ""
    def safety_notice_from_record(rec):
        return ""


def _lerp(a, b, t):
    return a + (b - a) * t


def _clamp01(v):
    try:
        v = float(v)
    except Exception:
        return 0.0
    return max(0.0, min(1.0, v))


# =====================================================================
#  AuroraBackground — animated twin waves + drifting particles on a Canvas
# =====================================================================
class AuroraBackground(tk.Canvas):
    """Animated deep-sea background. Purely decorative, low power when hidden."""

    def __init__(self, parent, **kw):
        super().__init__(parent, bg=BG, highlightthickness=0, bd=0, **kw)
        self._vw = 0
        self._vh = 0
        self._phase = 0.0
        self._energy = 0.0
        self._norm = 0.0
        self._paused = False
        self._timer = None
        self._particles = []
        self._alive = True
        self.bind("<Configure>", self._on_configure)
        self.bind("<Destroy>", lambda e: setattr(self, "_alive", False), add="+")

    def set_state(self, energy, norm):
        self._energy = _clamp01(energy)
        self._norm = _clamp01(norm)

    def set_paused(self, paused):
        self._paused = bool(paused)
        if not self._paused and self._timer is None and self._alive:
            self._tick()

    def _on_configure(self, e):
        w, h = int(e.width), int(e.height)
        if w == self._vw and h == self._vh:
            return
        self._vw, self._vh = w, h
        self._particles = [
            {"x": random.random() * max(1, w), "y": random.random() * max(1, h),
             "r": random.uniform(0.6, 1.8), "sp": random.uniform(0.12, 0.42),
             "a": random.uniform(0.10, 0.42), "ph": random.random() * 6.28,
             "warm": random.random() > 0.87}
            for _ in range(min(40, max(12, w // 34)))
        ]

    def _tick(self):
        if not self._alive:
            return
        if self._paused:
            self._timer = None
            return
        self._phase += 0.016
        self._draw()
        self._timer = self.after(45, self._tick)

    def _draw(self):
        w, h = self._vw, self._vh
        if w < 10 or h < 10:
            return
        self.delete("all")
        # two flowing bands at the bottom
        bands = [
            (h * 0.82, 16 + self._energy * 26, "#123A52", 0.00019, 1.0),
            (h * 0.90, 20 + self._norm * 30, "#2A1F52", 0.00013, 0.7),
        ]
        for base, amp, col, sp, alpha in bands:
            pts = []
            for x in range(0, w + 12, 12):
                y = base + math.sin(x * 0.006 + self._phase * sp * 100) * amp \
                    + math.sin(x * 0.013 - self._phase * sp * 160) * amp * 0.35
                pts.extend([x, y])
            pts.extend([w, h, 0, h])
            try:
                self.create_polygon(pts, fill=col, outline="", smooth=True)
            except Exception:
                pass
        # rising particles
        for p in self._particles:
            p["y"] -= p["sp"]
            if p["y"] < -4:
                p["y"] = h + 4
                p["x"] = random.random() * w
            tw = 0.6 + 0.4 * math.sin(self._phase * 1.3 + p["ph"])
            col = "#FFE0AA" if p["warm"] else "#78EAFB"
            a = p["a"] * tw
            try:
                shade = T.mix(BG, col, min(1.0, a * 2.2))
                self.create_oval(p["x"] - p["r"], p["y"] - p["r"],
                                 p["x"] + p["r"], p["y"] + p["r"],
                                 fill=shade, outline="")
            except Exception:
                pass

    start = _tick


# =====================================================================
#  DualStringInstrument — the live "双弦观测仪" (fast cyan + slow violet)
# =====================================================================
class DualStringInstrument(tk.Canvas):
    """Two flowing glow strings; amplitude/brightness follow real engine state."""

    def __init__(self, parent, height=150, **kw):
        super().__init__(parent, height=height, bg=T.PANEL, highlightthickness=0, bd=0, **kw)
        self._vh = height
        self._vw = 0
        self._phase = 0.0
        self._t_fast = 0.0
        self._t_slow = 0.0
        self._t_trig = 0.0
        self._fast = 0.0
        self._slow = 0.0
        self._trig = 0.0
        self._pulse = 0.0
        self._paused = False
        self._timer = None
        self._alive = True
        self.bind("<Configure>", self._on_configure)
        self.bind("<Destroy>", lambda e: setattr(self, "_alive", False), add="+")

    def set_state(self, fast_energy, slow_norm, trigger, pulse=0.0):
        self._t_fast = _clamp01(fast_energy)
        self._t_slow = _clamp01(slow_norm)
        self._t_trig = _clamp01(trigger)
        self._pulse = max(self._pulse, _clamp01(pulse))

    def set_paused(self, paused):
        self._paused = bool(paused)
        if not self._paused and self._timer is None and self._alive:
            self._tick()

    def _on_configure(self, e):
        w = int(e.width)
        if w != self._vw:
            self._vw = w
            self._draw()

    def _tick(self):
        if not self._alive:
            return
        if self._paused:
            self._timer = None
            return
        self._fast = _lerp(self._fast, self._t_fast, 0.08)
        self._slow = _lerp(self._slow, self._t_slow, 0.07)
        self._trig = _lerp(self._trig, self._t_trig, 0.10)
        self._phase += 0.05
        self._pulse *= 0.94
        self._draw()
        self._timer = self.after(40, self._tick)

    def _string(self, mid, amp, freq, phase, c1, c2, glow):
        w, h = self._vw, self._vh
        pts = []
        for x in range(0, w + 3, 3):
            env = 0.35 + 0.65 * math.sin(math.pi * x / max(1, w)) ** 0.7
            y = mid + math.sin(x * freq + phase) * amp * env \
                + math.sin(x * freq * 2.3 - phase * 1.4) * amp * 0.28 * env
            pts.extend([x, y])
        try:
            self.create_line(pts, fill=c1, width=3, smooth=True, capstyle="round")
            self.create_line(pts, fill=c2, width=1, smooth=True, capstyle="round")
        except Exception:
            pass

    def _draw(self):
        w, h = self._vw, self._vh
        if w < 10:
            return
        self.delete("all")
        mid = h / 2
        # baseline
        self.create_line(10, mid, w - 10, mid, fill=T.BORDER_SOFT, width=1)
        # slow (violet) — broad and slow
        self._string(mid + 16, 7 + self._slow * 30, 0.011, self._phase * 0.55,
                     T.VIOLET_DEEP, VIOLET_SOFT, 0.5 + self._slow)
        # fast (cyan) — tight and energetic
        self._string(mid - 16, 5 + self._fast * 32, 0.021,
                     self._phase * 1.3 + self._trig * 2,
                     "#1F7C96", CYAN_SOFT, 0.5 + self._fast)
        # node dots
        for cx, cy, col in ((w * 0.28, mid - 16 + math.sin(self._phase * 1.3) * (5 + self._fast * 32), CYAN),
                            (w * 0.72, mid + 16 + math.sin(self._phase * 0.55 + 2) * (7 + self._slow * 30), VIOLET)):
            self.create_oval(cx - 4, cy - 4, cx + 4, cy + 4, fill=T.mix(BG, col, 0.5), outline="")
            self.create_oval(cx - 1.6, cy - 1.6, cx + 1.6, cy + 1.6, fill=col, outline="")
        # coupling pulse along the middle
        if self._pulse > 0.02:
            px = (self._phase * 22) % w
            shade = T.mix(BG, "#FFE9C2", min(1.0, self._pulse * 0.8))
            self.create_oval(px - 12, mid - 12, px + 12, mid + 12, fill=shade, outline="")
            self.create_oval(px - 2, mid - 2, px + 2, mid + 2, fill="#FFE9C2", outline="")

    start = _tick


def _wrap_text(text, font, max_px):
    """Word-wrap CJK/ASCII text to a pixel width using the given tk font."""
    out, line = [], ""
    for ch in str(text):
        if ch == "\n":
            out.append(line)
            line = ""
            continue
        trial = line + ch
        try:
            w = font.measure(trial)
        except Exception:
            w = len(trial) * 7
        if w > max_px and line:
            out.append(line)
            line = ch
        else:
            line = trial
    if line:
        out.append(line)
    return out or [""]


# =====================================================================
#  ChatView — glass bubbles, flowing empty state, live dual-string logo
# =====================================================================
class ChatView(tk.Frame):
    ALLOWED = {"set_suggestions", "set_mode_hint", "show_loading", "set_loading_text",
               "show_empty", "show_chat", "show_error", "set_banner", "clear_messages",
               "set_messages", "add_notice", "begin_user", "begin_assistant",
               "append_stream", "finish_assistant", "fail_turn", "add_error_message",
               "scroll_to_bottom", "transcript"}

    def __init__(self, parent, on_suggestion=None, on_retry=None, on_copy=None):
        super().__init__(parent, bg=BG)
        self._on_suggestion = on_suggestion
        self._on_retry = on_retry
        self._on_copy = on_copy
        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0, bd=0, takefocus=0)
        self.vbar = SlimScrollbar(self, command=self.canvas.yview, bg=BG, width=9)
        self.canvas.configure(yscrollcommand=self.vbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.vbar.pack(side="right", fill="y")

        self.f_body = T.ui_font(self, 11)
        self.f_bold = T.ui_font(self, 11, "bold")
        self.f_title = T.brand_font(self, 22, "bold")
        self.f_sub = T.ui_font(self, 10)
        self.f_small = T.ui_font(self, 9)
        self.f_meta = T.mono_font(self, 9)
        self.f_chip = T.ui_font(self, 10)
        self.line_h = self.f_body.metrics("linespace") + 6
        self.meta_lh = self.f_meta.metrics("linespace") + 4

        self.messages = []
        self._mode = "loading"
        self._loading_text = "正在唤醒 SurgeMind…"
        self._loading_detail = ""
        self._error = None
        self._banner = None
        self._force_bottom = True
        self._anim = 0.0
        self._timer = None
        self._render_after = None
        self._hits = []
        self._chips = []
        self._suggestions = None
        self._mode_hint = None
        self._alive = True
        self._paused = False
        self._stream = None
        self._particles = []
        self._bg_w = 0
        self._bg_h = 0
        try:
            self._icon_big = tk.PhotoImage(file=str(T.APP_ROOT / "assets" / "icon_wave_128.png")) \
                if hasattr(T, "APP_ROOT") else None
        except Exception:
            self._icon_big = None

        self.canvas.bind("<Configure>", self._on_configure)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Button-1>", self._on_click)
        self.bind("<Destroy>", self._on_destroy, add="+")
        self._tick()

    # -------- state API (app.py contract)
    def set_suggestions(self, suggestions=None):
        self._suggestions = [str(s) for s in suggestions] if suggestions else None
        if self._mode == "empty":
            self._render()

    def set_mode_hint(self, text=None):
        self._mode_hint = str(text) if text else None
        if self._mode == "empty":
            self._render()

    def show_loading(self, text=None, detail=None):
        self._mode = "loading"
        if text:
            self._loading_text = text
        if detail is not None:
            self._loading_detail = detail
        self._render()

    def set_loading_text(self, text):
        self._loading_text = str(text)
        if self._mode == "loading":
            self._render()

    def show_empty(self):
        self._mode = "empty"
        self._render()

    def show_chat(self):
        self._mode = "chat"
        self._render()

    def show_error(self, info):
        self._mode = "error"
        self._error = info if isinstance(info, dict) else {"message": str(info)}
        self._render()

    def set_banner(self, text=None):
        self._banner = str(text) if text else None
        self._render()

    def clear_messages(self):
        self.messages = []
        self._stream = None
        self._render()

    def set_messages(self, messages):
        self.messages = list(messages or [])
        self._mode = "chat" if self.messages else "empty"
        self._render()

    def add_notice(self, text):
        self.messages.append({"kind": "notice", "text": str(text), "ts": time.time()})
        self._render()

    def begin_user(self, text, ts=None):
        self.messages.append({"kind": "user", "text": str(text), "ts": ts or time.time()})
        self._mode = "chat"
        self._force_bottom = True
        self._render()

    def begin_assistant(self):
        self._stream = {"kind": "assistant", "text": "", "ts": time.time(), "stream": True}
        self.messages.append(self._stream)
        self._render()

    def append_stream(self, chunk):
        if self._stream is not None:
            self._stream["text"] += str(chunk)
            self._deferred_render()

    def finish_assistant(self, text, meta="", notice=None, ts=None, was_empty=False):
        if self._stream is not None:
            self._stream["text"] = str(text)
            self._stream["stream"] = False
            self._stream["meta"] = meta
            self._stream["notice"] = notice
            if ts is not None:
                self._stream["ts"] = ts
            self._stream = None
        else:
            self.messages.append({"kind": "assistant", "text": str(text), "meta": meta,
                                  "notice": notice, "ts": ts or time.time()})
        self._render()

    def fail_turn(self, text, meta=""):
        self.messages.append({"kind": "error", "text": str(text), "meta": meta, "ts": time.time()})
        self._render()

    def add_error_message(self, text, meta=""):
        self.fail_turn(text, meta)

    def scroll_to_bottom(self):
        if self._mode in ("empty", "loading", "error"):
            return
        self._force_bottom = True
        try:
            self.canvas.yview_moveto(1.0)
        except Exception:
            pass

    @property
    def transcript(self):
        lines = []
        for m in self.messages:
            if m.get("kind") == "user":
                lines.append("你: " + str(m.get("text", "")))
            elif m.get("kind") == "assistant":
                lines.append("她: " + str(m.get("text", "")))
        return "\n".join(lines)

    # -------- animation loop (decorative only; never touches engine)
    def set_paused(self, paused):
        self._paused = bool(paused)

    def _tick(self):
        if not self._alive:
            return
        if not self._paused:
            self._anim += 0.03
            # always repaint so the living background (waves + particles) flows;
            # this only redraws a Canvas, never touches the engine.
            self._render()
        self._timer = self.after(70, self._tick)

    def _on_destroy(self, _e=None):
        self._alive = False
        for t in (self._timer, self._render_after):
            if t:
                try:
                    self.after_cancel(t)
                except Exception:
                    pass

    def _on_configure(self, _e=None):
        self._render()

    def _on_wheel(self, e):
        # 空状态/加载/错误是固定舞台，不允许滚动
        if self._mode in ("empty", "loading", "error"):
            return
        self.canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")
        self._force_bottom = False

    def _deferred_render(self):
        if self._render_after:
            return
        self._render_after = self.after(45, self._do_deferred)

    def _do_deferred(self):
        self._render_after = None
        self._render()

    # -------- rendering
    def _draw_background(self, w, h):
        """Living deep-sea backdrop: two slow glow bands + drifting motes."""
        c = self.canvas
        if (w, h) != (self._bg_w, self._bg_h):
            self._bg_w, self._bg_h = w, h
            random.seed(7)
            self._particles = [
                {"x": random.random() * w, "y": random.random() * h,
                 "r": random.uniform(0.5, 1.6), "sp": random.uniform(0.06, 0.20),
                 "a": random.uniform(0.06, 0.20), "ph": random.random() * 6.28,
                 "warm": random.random() > 0.88}
                for _ in range(min(26, max(10, w // 42)))
            ]
        t = self._anim
        # aurora glows: three slow-drifting soft halos near the top
        try:
            for ci, (cx, cy, r, col, sp) in enumerate((
                (w * 0.22, h * 0.05, 150, "#123A52", 0.7),
                (w * 0.62, h * 0.02, 180, "#1B2450", 0.5),
                (w * 0.85, h * 0.10, 120, "#0E3A4E", 0.9),
            )):
                ox = cx + math.sin(t * 0.12 * sp + ci) * 40
                for k in range(3):
                    rr = r * (1 - k * 0.28)
                    shade = T.mix(BG, col, 0.08 + k * 0.04)
                    c.create_oval(ox - rr, cy - rr * 0.6, ox + rr, cy + rr * 0.6,
                                  fill=shade, outline="", tags=("bg",))
        except Exception:
            pass
        # two soft glow bands rising from the bottom
        for base, amp, freq, col in (
            (h * 0.90, 12, 0.0060, "#0B2233"),
            (h * 0.97, 16, 0.0042, "#150F2E"),
        ):
            pts = []
            for x in range(0, w + 14, 14):
                y = base + math.sin(x * freq + t * 0.5) * amp \
                    + math.sin(x * freq * 2.1 - t * 0.7) * amp * 0.4
                pts.extend([x, y])
            pts.extend([w, h, 0, h])
            try:
                c.create_polygon(pts, fill=col, outline="", smooth=True, tags=("bg",))
            except Exception:
                pass
        # drifting motes (very faint, behind text)
        for p in self._particles:
            p["y"] -= p["sp"]
            if p["y"] < -4:
                p["y"] = h + 4
                p["x"] = random.random() * w
            tw = 0.6 + 0.4 * math.sin(t * 1.2 + p["ph"])
            col = "#FFE0AA" if p["warm"] else "#5FCFE8"
            shade = T.mix(BG, col, min(0.5, p["a"] * tw * 2.0))
            try:
                c.create_oval(p["x"] - p["r"], p["y"] - p["r"],
                              p["x"] + p["r"], p["y"] + p["r"],
                              fill=shade, outline="", tags=("bg",))
            except Exception:
                pass
        c.tag_lower("bg")

    def _render(self):
        c = self.canvas
        c.delete("all")
        self._hits = []
        self._chips = []
        w = max(200, c.winfo_width())
        h = max(200, c.winfo_height())
        self._draw_background(w, h)
        if self._mode in ("empty", "loading", "error"):
            # 空状态/加载/错误：固定舞台，不可滚动（scrollregion = 画布尺寸）
            c.configure(scrollregion=(0, 0, w, h))
            c.yview_moveto(0.0)
            self._force_bottom = False
            try:
                if self.vbar.winfo_ismapped():
                    self.vbar.pack_forget()
            except Exception:
                pass
            self._draw_center(w, h)
            return
        try:
            if not self.vbar.winfo_ismapped():
                self.vbar.pack(side="right", fill="y")
        except Exception:
            pass
        y = 18.0
        pad_x = 26.0
        max_text = min(660, w - 150)
        if self._banner:
            self._draw_banner(w, y, self._banner)
            y += 42
        for m in self.messages:
            k = m.get("kind")
            if k == "user":
                y = self._draw_user(m, w, y, pad_x, max_text)
            elif k == "assistant":
                y = self._draw_assistant(m, w, y, pad_x, max_text)
            elif k == "notice":
                y = self._draw_notice(m, w, y, max_text)
            elif k == "error":
                y = self._draw_error(m, w, y, pad_x, max_text)
            y += 16
        total = y + 20
        c.configure(scrollregion=(0, 0, w, max(total, h)))
        if self._force_bottom:
            c.yview_moveto(1.0)

    def _draw_center(self, w, h):
        c = self.canvas
        cx, cy = w / 2, h / 2 - 20
        if self._mode == "empty":
            # twin-wave logo
            base = cy - 42
            for idx, (col, amp, freq, sp) in enumerate((
                (CYAN_SOFT, 14, 0.055, 1.0), (VIOLET_SOFT, 11, 0.042, 0.6))):
                pts = []
                for x in range(-110, 111, 3):
                    env = math.sin(math.pi * (x + 110) / 220) ** 0.7
                    yy = base + idx * 18 + math.sin(x * freq + self._anim * sp) * amp * env \
                        + math.sin(x * freq * 2 - self._anim * sp) * 3 * env
                    pts.extend([cx + x, yy])
                c.create_line(pts, fill=col, width=3, smooth=True, capstyle="round")
                c.create_line(pts, fill=T.mix(BG, col, 0.25), width=8, smooth=True, capstyle="round")
            c.create_text(cx, base + 62, text="SurgeMind", fill="#F2F8FF",
                          font=T.brand_font(self, 26, "bold"))
            c.create_text(cx, base + 100, text="涌澜之心", fill=TEXT_DIM,
                          font=T.ui_font(self, 10))
            c.create_text(cx, base + 136, text="说句话，让弦动起来。", fill=T.MUTED,
                          font=T.ui_font(self, 11))
            chips_raw = (self._suggestions or ["你好呀", "今天有点累", "还记得我吗"])[:3]
            # 短化过长文本，限制每条最多 12 字，避免胶囊互相重叠
            def short(s, n=12):
                s = str(s)
                return s if len(s) <= n else s[:n] + "…"
            chips = [short(s) for s in chips_raw]
            gap = 10
            # 胶囊宽度按文字实测宽度计算，整体居中
            widths = [min(190, self.f_chip.measure(s) + 30) for s in chips]
            total = sum(widths) + gap * (len(chips) - 1)
            avail = w - 40
            if total > avail:  # 超宽则改用更小的字体重新算
                chip_font = T.ui_font(self, 9)
                widths = [min(150, chip_font.measure(s) + 24) for s in chips]
                total = sum(widths) + gap * (len(chips) - 1)
            else:
                chip_font = self.f_chip
            x = cx - total / 2
            y1, y2 = base + 162, base + 198
            for s, cw, raw in zip(chips, widths, chips_raw):
                c.create_polygon(T.round_rect_points(x, y1, x + cw, y2, 18, 6),
                                 fill=T.CARD_HI, outline=T.BORDER_HI, smooth=False)
                c.create_text(x + cw / 2, (y1 + y2) / 2, text=s, fill=TEXT_DIM,
                              font=chip_font)
                self._chips.append({"x1": x, "y1": y1, "x2": x + cw, "y2": y2, "text": raw})
                x += cw + gap
            if self._mode_hint:
                # 只显示一行极简提示，避免长文溢出/与背景重叠
                hint = "纯弦上下文 · 不放最近原文 · 可能记错"
                c.create_text(cx, h - 24, text=hint, fill=FAINT, font=self.f_small)
        elif self._mode == "loading":
            # breathing twin waves + dots
            base = cy - 10
            for idx, col in enumerate((CYAN, VIOLET)):
                pts = []
                for x in range(-90, 91, 3):
                    env = math.sin(math.pi * (x + 90) / 180) ** 0.7
                    yy = base + idx * 14 + math.sin(x * 0.06 + self._anim * 2) * 12 * env
                    pts.extend([cx + x, yy])
                c.create_line(pts, fill=col, width=2.6, smooth=True, capstyle="round")
            c.create_text(cx, base + 58, text=self._loading_text, fill=TEXT, font=T.ui_font(self, 12, "bold"))
            if self._loading_detail:
                detail = self._loading_detail
                if len(detail) > 60:
                    detail = detail[:60] + "…"
                c.create_text(cx, base + 82, text=detail, fill=TEXT_DIM, font=self.f_small)
            dots = "." * (1 + int(self._anim * 2) % 3)
            c.create_text(cx, base + 104, text="正在加载" + dots, fill=FAINT, font=self.f_meta)
        else:  # error
            c.create_oval(cx - 26, cy - 76, cx + 26, cy - 24, outline=T.RED, width=2)
            c.create_text(cx, cy - 50, text="!", fill=T.RED, font=T.brand_font(self, 22, "bold"))
            title = (self._error or {}).get("title", "出了点问题")
            msg = (self._error or {}).get("message", "")
            c.create_text(cx, cy + 10, text=title, fill=TEXT, font=T.ui_font(self, 14, "bold"))
            if msg:
                segs = _wrap_text(msg, self.f_sub, min(560, w - 80))[:4]
                for i, seg in enumerate(segs):
                    c.create_text(cx, cy + 40 + i * 18, text=seg, fill=TEXT_DIM, font=self.f_sub)
            c.create_polygon(T.round_rect_points(cx - 60, cy + 118, cx + 60, cy + 154, 16, 6),
                             fill=T.CARD_HI, outline=T.BORDER_HI, smooth=False)
            c.create_text(cx, cy + 136, text="重试", fill=CYAN_SOFT, font=self.f_chip)
            self._chips.append({"x1": cx - 60, "y1": cy + 118, "x2": cx + 60,
                                "y2": cy + 154, "text": "__retry__"})

    def _avatar(self, x, y, kind="ai"):
        c = self.canvas
        r = 15
        if kind == "self":
            c.create_oval(x - r, y - r, x + r, y + r, fill=T.AMBER_DARK, outline=T.AMBER, width=1)
            pts = []
            for dx in range(-9, 10, 2):
                pts.extend([x + dx, y + math.sin(dx * 0.4) * 3])
            c.create_line(pts, fill=T.AMBER, width=1.6, smooth=True)
        else:
            c.create_oval(x - r, y - r, x + r, y + r, fill="#10233F", outline="#2A8FB0", width=1)
            pts = []
            for dx in range(-9, 10, 2):
                pts.extend([x + dx, y + math.sin(dx * 0.4) * 3])
            c.create_line(pts, fill=CYAN_SOFT, width=1.6, smooth=True)

    def _draw_user(self, m, w, y, pad_x, max_text):
        c = self.canvas
        lines = _wrap_text(m.get("text", ""), self.f_body, max_text)
        bh = max(34, len(lines) * self.line_h + 20)
        bw = min(max_text + 24, max(90, max((self.f_body.measure(ln) for ln in lines), default=90) + 30))
        x2 = w - pad_x
        x1 = x2 - bw
        c.create_polygon(T.round_rect_points(x1 + 2, y + 3, x2 + 2, y + bh + 3, 14, 6),
                         fill="#04070E", outline="", smooth=False)
        c.create_polygon(T.round_rect_points(x1, y, x2, y + bh, 14, 6),
                         fill="#16324F", outline="#2E6E96", smooth=False)
        for i, ln in enumerate(lines):
            c.create_text(x1 + 14, y + 12 + i * self.line_h, text=ln, fill="#EAF6FF",
                          font=self.f_body, anchor="nw")
        return y + bh

    def _draw_assistant(self, m, w, y, pad_x, max_text):
        c = self.canvas
        self._avatar(pad_x + 14, y + 20, "self" if m.get("self_talk") else "ai")
        bxl = pad_x + 40
        lines = _wrap_text(m.get("text", ""), self.f_body, max_text)
        bh = max(36, len(lines) * self.line_h + 22)
        bxr = min(w - pad_x, bxl + max(100, max((self.f_body.measure(ln) for ln in lines), default=100) + 30))
        fill = T.AMBER_DARK if m.get("self_talk") else T.CARD
        border = "#8A6B3A" if m.get("self_talk") else T.BORDER_HI
        c.create_polygon(T.round_rect_points(bxl + 2, y + 3, bxr + 2, y + bh + 3, 14, 6),
                         fill="#04070E", outline="", smooth=False)
        c.create_polygon(T.round_rect_points(bxl, y, bxr, y + bh, 14, 6),
                         fill=fill, outline=border, smooth=False)
        if m.get("self_talk"):
            c.create_text(bxl + 12, y + 11, text="✦ 独白", fill=T.PEARL, font=self.f_small, anchor="nw")
            ty = y + 26
        else:
            ty = y + 12
        for i, ln in enumerate(lines):
            c.create_text(bxl + 12, ty + i * self.line_h, text=ln, fill=TEXT,
                          font=self.f_body, anchor="nw")
        if m.get("stream"):
            endx = bxl + 14 + self.f_body.measure(lines[-1] if lines else "")
            c.create_rectangle(endx, ty + (len(lines) - 1) * self.line_h,
                               endx + 7, ty + (len(lines) - 1) * self.line_h + self.line_h - 6,
                               fill=CYAN)
        meta = m.get("meta") or ""
        if meta:
            c.create_text(bxl + 4, y + bh + 8, text=meta, fill=FAINT, font=self.f_meta, anchor="nw")
            return y + bh + 20
        return y + bh

    def _draw_notice(self, m, w, y, max_text):
        c = self.canvas
        lines = _wrap_text(m.get("text", ""), self.f_small, max_text)
        bh = len(lines) * 16 + 12
        c.create_polygon(T.round_rect_points(24, y, w - 24, y + bh, 10, 5),
                         fill=T.NOTICE_BG, outline=T.NOTICE_BORDER, smooth=False)
        for i, ln in enumerate(lines):
            c.create_text(36, y + 8 + i * 16, text=ln, fill=TEXT_DIM, font=self.f_small, anchor="nw")
        return y + bh

    def _draw_error(self, m, w, y, pad_x, max_text):
        c = self.canvas
        lines = _wrap_text(m.get("text", ""), self.f_body, max_text)
        bh = len(lines) * self.line_h + 20
        c.create_polygon(T.round_rect_points(pad_x, y, w - pad_x, y + bh, 14, 6),
                         fill=T.ERROR_BUBBLE, outline=T.ERROR_BORDER, smooth=False)
        for i, ln in enumerate(lines):
            c.create_text(pad_x + 14, y + 10 + i * self.line_h, text=ln, fill=T.RED_SOFT,
                          font=self.f_body, anchor="nw")
        return y + bh

    def _draw_banner(self, w, y, text):
        c = self.canvas
        c.create_polygon(T.round_rect_points(24, y, w - 24, y + 32, 10, 5),
                         fill="#12283F", outline=T.BORDER_HI, smooth=False)
        c.create_text(w / 2, y + 16, text=text, fill=CYAN_SOFT, font=self.f_sub)

    # chips / retry hit-testing (wired through canvas click by app? fallback here)
    def _on_click(self, e):
        for ch in self._chips:
            if ch["x1"] <= e.x <= ch["x2"] and ch["y1"] <= e.y <= ch["y2"]:
                if ch["text"] == "__retry__":
                    if self._on_retry:
                        self._on_retry()
                elif self._on_suggestion:
                    self._on_suggestion(ch["text"])
                return True
        return False


# =====================================================================
#  StatusPanel — 双弦观测仪 (live instrument driven by real engine state)
# =====================================================================
class StatusPanel(tk.Frame):
    MOD_LABELS = [("gain_a", "增益"), ("noise_amp", "噪声"), ("med_I", "冥想"),
                  ("attention_temp", "注意"), ("swap_rate", "换相"), ("trigger_bias", "触发")]

    def __init__(self, parent, on_collapse=None, *, width=338, mode_kind="classic", realtime=False):
        super().__init__(parent, bg=BG, width=width)
        self._on_collapse = on_collapse
        self._width = width
        self._alive = True
        self._paused = False
        self._anim = 0.0
        self._timer = None
        self._data = {"fast": 0.0, "slow": 0.0, "trig": 0.0, "gate": 0.0,
                      "beta": 0.25, "swaps": 0, "mods": [0.0] * 6,
                      "facts": [], "st": 0.0, "st_state": "静默", "pulse": 0.0,
                      "user": 0, "self": 0, "assistant": 0, "feedback": 0,
                      "ticks": 0, "context": "—", "recent": 0, "mock": False}
        self._status_text = ""
        self._status_color = CYAN_SOFT

        # header
        head = tk.Frame(self, bg=BG)
        head.pack(fill="x", padx=14, pady=(12, 6))
        tk.Label(head, text="弦仪", bg=BG, fg=TEXT_DIM, font=T.ui_font(self, 11, "bold")).pack(side="left")
        if on_collapse:
            btn = tk.Label(head, text="›", bg=BG, fg=TEXT_DIM, font=T.brand_font(self, 15), cursor="hand2")
            btn.pack(side="right")
            btn.bind("<Button-1>", lambda e: on_collapse())

        # live dual-string instrument
        self.wave = DualStringInstrument(self, height=140)
        self.wave.pack(fill="x", padx=12, pady=(2, 4))

        # status line
        self.status_lbl = tk.Label(self, text="◌ 待机", bg=BG, fg=CYAN_SOFT,
                                   font=T.ui_font(self, 9), anchor="w")
        self.status_lbl.pack(fill="x", padx=14, pady=(0, 6))

        # fast/slow readout row
        self.readout = tk.Canvas(self, bg=T.PANEL, highlightthickness=0, bd=0, height=54)
        self.readout.pack(fill="x", padx=12, pady=(0, 8))

        # slow_mod six meters
        self.mods = tk.Canvas(self, bg=T.PANEL, highlightthickness=0, bd=0, height=128)
        self.mods.pack(fill="x", padx=12, pady=(0, 8))

        # mini meters (trigger / gate / beta / swaps)
        self.mini = tk.Canvas(self, bg=T.PANEL, highlightthickness=0, bd=0, height=104)
        self.mini.pack(fill="x", padx=12, pady=(0, 8))

        # closed loop strip
        self.loop = tk.Canvas(self, bg=T.PANEL, highlightthickness=0, bd=0, height=58)
        self.loop.pack(fill="x", padx=12, pady=(0, 8))

        # facts + self-talk
        self.mem = tk.Canvas(self, bg=T.PANEL, highlightthickness=0, bd=0, height=92)
        self.mem.pack(fill="x", padx=12, pady=(0, 8))

        self.f_small = T.ui_font(self, 9)
        self.f_mono = T.mono_font(self, 9)
        self.bind("<Destroy>", self._on_destroy, add="+")
        self._tick()

    # -------- app.py contract
    def show_loading(self, meta=None, text="正在加载引擎…"):
        self._status_text = text
        self._status_color = AMBER
        self._render_status()

    def show_error(self, meta=None, info=None):
        self._status_text = "● 引擎错误"
        self._status_color = T.RED
        self._render_status()

    def update(self, snapshot=None, meta=None, *, status_text=None, status_color=None,
               app_idle_ticks=None, tick_ms=None, self_talk_items=None):
        try:
            from . import engine_bridge as eb
            snap = snapshot or {}
            st = snap.get("state") or {}
            startup = snap.get("startup") or {}
            last = snap.get("last")
            rt = eb.extract_realtime(state=st, startup=startup, record=last, cfg=None, meta=meta)
            loop = eb.extract_loop(rt)
            stt = eb.extract_self_talk(state=st, startup=startup, record=last, cfg=None, meta=meta)
            fast = rt.get("fast") or {}
            slow = rt.get("slow") or {}
            gate = rt.get("gate") or {}

            def n(v, d=0.0):
                try:
                    f = float(v)
                    return f if math.isfinite(f) else d
                except Exception:
                    return d

            self._data["fast"] = _clamp01(n(fast.get("energy")) / 1.2)
            self._data["slow"] = _clamp01(n(slow.get("state_norm", slow.get("norm"))) / 1.2)
            self._data["trig"] = _clamp01(n(fast.get("trigger_eff", fast.get("trigger", fast.get("trigger_raw")))))
            self._data["gate"] = _clamp01(n(gate.get("gate", gate.get("field_signal"))))
            self._data["beta"] = n(loop.get("beta_eff", (rt.get("slow_tone") or {}).get("beta_eff")), 0.25)
            self._data["swaps"] = max(0, int(n(fast.get("swaps"))))
            self._data["pulse"] = 1.0 if n(loop.get("feedback_events")) > 0 else self._data["pulse"]

            named = slow.get("slow_mod_named") or {}
            arr = slow.get("slow_mod") or []
            self._data["mods"] = [_clamp01(n(named.get(k, arr[i] if i < len(arr) else 0)))
                                  for i, (k, _lbl) in enumerate(self.MOD_LABELS)]

            facts = gate.get("selected_facts") or gate.get("facts") or []
            if isinstance(facts, dict):
                facts = []
            self._data["facts"] = [str(f.get("text", f.get("fact", f.get("token", ""))))[:14]
                                   for f in facts[:6] if isinstance(f, dict)] or \
                                  [str(f)[:14] for f in facts[:6]]

            ps = n(stt.get("p_speak_eff", stt.get("p_speak_raw")))
            self._data["st"] = _clamp01(ps)
            if stt.get("blocked_reason") == "cold_start_waiting_for_first_user_message":
                self._data["st_state"] = "待首句"
            elif stt.get("due"):
                self._data["st_state"] = "欲言"
            elif stt.get("candidate"):
                self._data["st_state"] = "候选"
            else:
                self._data["st_state"] = "静默"

            self._data["user"] = max(0, int(n(loop.get("user_msgs"))))
            self._data["self"] = max(0, int(n(loop.get("self_msgs_fed"))))
            self._data["assistant"] = max(0, int(n(loop.get("assistant_msgs"))))
            self._data["feedback"] = max(0, int(n(loop.get("feedback_events"))))
            self._data["ticks"] = int(n((rt.get("ticks") or {}).get("total")))
            self._data["context"] = rt.get("context_mode") or "—"
            self._data["recent"] = max(0, int(n(rt.get("recent_turns_used"))))
            self._data["mock"] = bool(st.get("mock"))

            self.wave.set_state(self._data["fast"], self._data["slow"],
                                self._data["trig"], self._data["pulse"])

            if status_text:
                self._status_text = status_text
            if status_color:
                self._status_color = status_color
            self._render_status()
            self._render_all()
        except Exception:
            pass

    def set_paused(self, paused):
        self._paused = bool(paused)
        self.wave.set_paused(paused)

    def _render_status(self):
        self.status_lbl.configure(text=self._status_text or "● 就绪", fg=self._status_color)

    def _on_destroy(self, _e=None):
        self._alive = False
        if self._timer:
            try:
                self.after_cancel(self._timer)
            except Exception:
                pass

    def _tick(self):
        if not self._alive:
            return
        if not self._paused:
            self._anim += 0.04
            self._render_readout()
            self._render_loop()
        self._timer = self.after(50, self._tick)

    def _render_all(self):
        self._render_readout()
        self._render_mods()
        self._render_mini()
        self._render_loop()
        self._render_mem()

    def _bar(self, c, x, y, w, h, ratio, col):
        c.create_rectangle(x, y, x + w, y + h, fill="#162744", outline="")
        fw = max(0, min(w, w * ratio))
        if fw > 1:
            c.create_rectangle(x, y, x + fw, y + h, fill=col, outline="")

    def _render_readout(self):
        c = self.readout
        c.delete("all")
        w = max(200, c.winfo_width())
        d = self._data
        mid = w / 2
        c.create_text(12, 16, text="快弦", fill=TEXT_DIM, font=self.f_small, anchor="w")
        c.create_text(12, 36, text=f"E {d['fast']:.2f}  ·  {d['swaps']}", fill=CYAN_SOFT,
                      font=self.f_mono, anchor="w")
        c.create_line(mid, 8, mid, 46, fill=T.BORDER_SOFT)
        c.create_text(mid + 14, 16, text="慢弦", fill=TEXT_DIM, font=self.f_small, anchor="w")
        c.create_text(mid + 14, 36, text=f"S {d['slow']:.2f}  ·  β{d['beta']:.2f}", fill=VIOLET_SOFT,
                      font=self.f_mono, anchor="w")

    def _render_mods(self):
        c = self.mods
        c.delete("all")
        w = max(200, c.winfo_width())
        c.create_text(12, 14, text="慢弦调制", fill=TEXT_DIM, font=self.f_small, anchor="w")
        vals = self._data["mods"]
        colw = (w - 24) / 2
        for i, (key, label) in enumerate(self.MOD_LABELS):
            col = i % 2
            row = i // 2
            x = 12 + col * colw
            y = 32 + row * 24
            c.create_text(x, y, text=label, fill=TEXT_DIM, font=self.f_small, anchor="w")
            c.create_text(x + colw - 16, y, text=f"{vals[i]:.2f}", fill=TEXT, font=self.f_mono, anchor="e")
            self._bar(c, x, y + 10, colw - 20, 4, vals[i], VIOLET)

    def _render_mini(self):
        c = self.mini
        c.delete("all")
        w = max(200, c.winfo_width())
        d = self._data
        rows = [("触发", d["trig"], CYAN), ("门控", d["gate"], GREEN),
                ("β_eff", _clamp01(d["beta"] / 1), AMBER),
                ("换相", _clamp01(d["swaps"] / 12), VIOLET)]
        for i, (label, val, col) in enumerate(rows):
            y = 14 + i * 24
            c.create_text(12, y, text=label, fill=TEXT_DIM, font=self.f_small, anchor="w")
            self._bar(c, 58, y - 5, w - 120, 8, val, col)
            txt = f"{val:.2f}" if label != "换相" else str(d["swaps"])
            c.create_text(w - 12, y, text=txt, fill=TEXT, font=self.f_mono, anchor="e")

    def _render_loop(self):
        c = self.loop
        c.delete("all")
        w = max(200, c.winfo_width())
        d = self._data
        c.create_text(12, 14, text="闭环", fill=TEXT_DIM, font=self.f_small, anchor="w")
        y = 38
        nodes = [(w * 0.18, "你", d["user"], CYAN),
                 (w * 0.5, "弦", d["self"], VIOLET),
                 (w * 0.82, "她", d["assistant"], GREEN)]
        for x, label, val, col in nodes:
            c.create_oval(x - 4, y - 4, x + 4, y + 4, fill=T.mix(BG, col, 0.6), outline="")
            c.create_text(x, y - 14, text=label, fill=TEXT_DIM, font=self.f_small)
            c.create_text(x, y + 12, text=str(val), fill=col, font=self.f_mono)
        # flowing pulse dot
        if d["feedback"] > 0 or d["swaps"] > 0:
            px = w * (0.18 + 0.64 * ((self._anim * 0.25) % 1.0))
            c.create_oval(px - 3, y - 3, px + 3, y + 3, fill="#FFE9C2", outline="")

    def _render_mem(self):
        c = self.mem
        c.delete("all")
        w = max(200, c.winfo_width())
        d = self._data
        ctx = "纯弦" if d["context"] == "pure_string" else (d["context"] or "—")
        c.create_text(12, 14, text=f"记忆 · {ctx} · {d['recent']} 原文", fill=TEXT_DIM,
                      font=self.f_small, anchor="w")
        facts = d["facts"]
        if facts:
            x, y = 12, 34
            for f in facts:
                tw = self.f_small.measure(f) + 14
                if x + tw > w - 12:
                    x, y = 12, y + 22
                if y > 56:
                    break
                c.create_rectangle(x, y, x + tw, y + 18, fill="#0E2A3A", outline="#2E6E8A")
                c.create_text(x + 7, y + 9, text=f, fill=CYAN_SOFT, font=self.f_small, anchor="w")
                x += tw + 6
        else:
            c.create_text(12, 38, text="纯弦 · 无原文", fill=FAINT, font=self.f_small, anchor="w")
        # self-talk dial
        c.create_text(12, 76, text="独白", fill=TEXT_DIM, font=self.f_small, anchor="w")
        self._bar(c, 44, 71, w - 130, 8, d["st"], AMBER)
        c.create_text(w - 12, 76, text=d["st_state"], fill=T.PEARL, font=self.f_small, anchor="e")


# =====================================================================
#  Composer — glowing capsule input (same API as original)
# =====================================================================
class Composer(tk.Frame):
    def __init__(self, parent, on_send, on_empty=None, on_typing=None):
        super().__init__(parent, bg=BG)
        self._on_send = on_send
        self._on_empty = on_empty
        self._on_typing = on_typing
        self._enabled = True
        self._busy = False
        self._placeholder = ""
        self._hint = "Enter 发送 · Shift+Enter 换行"
        self._hint_timer = None
        self._alive = True

        outer = tk.Canvas(self, bg=BG, highlightthickness=0, bd=0, height=58)
        outer.pack(fill="x", padx=18, pady=(0, 2))
        self._outer = outer
        self._rect = outer.create_polygon(0, 0, 1, 1, 1, 1, fill=T.PANEL, outline=T.BORDER_HI, tags=("bg",))
        self.text = tk.Text(outer, bg=T.PANEL, fg=TEXT, insertbackground=CYAN,
                            font=T.ui_font(self, 11), height=1, bd=0, highlightthickness=0,
                            wrap="word", padx=16, pady=12)
        self._win = outer.create_window(14, 8, anchor="nw", window=self.text)
        self._glow = outer.create_oval(0, 0, 1, 1, fill="", outline="")
        self._send_id = outer.create_oval(0, 0, 1, 1, fill=CYAN, outline="")
        self._send_arrow = outer.create_text(0, 0, text="➤", fill="#04121E",
                                             font=T.ui_font(self, 12, "bold"))
        # placeholder is drawn inside the Text widget (canvas items sit under
        # embedded windows, so a canvas text here would be hidden).
        self._ph_active = False
        self.text.tag_configure("ph", foreground=FAINT)
        self._show_placeholder()
        # hint label under the capsule
        self._hint_lbl = tk.Label(self, text=self._hint, bg=BG, fg=FAINT, font=T.ui_font(self, 8))
        self._hint_lbl.pack(pady=(0, 6))
        outer.tag_lower("bg")
        self.text.bind("<KeyPress>", self._on_key)
        self.text.bind("<KeyRelease>", self._on_modified)
        self.text.bind("<Button-1>", lambda e: self._clear_placeholder())
        outer.bind("<Button-1>", self._on_click)
        outer.bind("<Configure>", self._on_configure)
        self._on_configure(None)

    def _show_placeholder(self):
        if self._ph_active or not self._placeholder:
            return
        try:
            if not self.text.get("1.0", "end-1c").strip():
                self.text.insert("1.0", self._placeholder, "ph")
                self._ph_active = True
        except Exception:
            pass

    def _clear_placeholder(self):
        if not self._ph_active:
            return
        try:
            self.text.delete("1.0", "end")
        except Exception:
            pass
        self._ph_active = False

    def get_text(self):
        if self._ph_active:
            return ""
        return self.text.get("1.0", "end-1c")

    def set_text(self, value):
        self._ph_active = False
        self.text.delete("1.0", "end")
        if value:
            self.text.insert("1.0", str(value))
        else:
            self._show_placeholder()
        self._on_modified()

    def clear(self):
        self.set_text("")

    def focus_input(self):
        try:
            self.text.focus_set()
        except Exception:
            pass

    def set_placeholder(self, text):
        # 输入框不显示占位文字（空框保持干净）
        self._placeholder = ""
        self._clear_placeholder()
        self._on_configure(None)

    def set_enabled(self, enabled):
        self._enabled = bool(enabled)
        try:
            self.text.configure(state="normal" if self._enabled else "disabled")
        except Exception:
            pass
        self._on_configure(None)

    def set_busy(self, busy):
        self._busy = bool(busy)
        self._on_configure(None)

    def set_hint(self, text=None, tone="normal", hold_ms=3600):
        self._hint = str(text) if text else "Enter 发送 · Shift+Enter 换行"
        try:
            self._hint_lbl.configure(text=self._hint,
                                     fg=T.AMBER if tone in ("warn", "error") else FAINT)
        except Exception:
            pass

    def can_send(self):
        return self._enabled and not self._busy and bool(self.get_text().strip())

    def _on_configure(self, _e=None):
        c = self._outer
        w = max(200, c.winfo_width())
        h = 58
        # glass capsule background
        pts = T.round_rect_points(2, 2, w - 2, 52, 15, 8)
        c.coords(self._rect, pts)
        active = self.can_send()
        c.itemconfigure(self._rect, fill=T.PANEL,
                        outline=T.CYAN_DEEP if active else T.BORDER_HI)
        c.coords(self._win, 16, 10)
        try:
            self.text.configure(width=max(20, int((w - 96) / 7)))
        except Exception:
            pass
        # glowing send button
        bx = w - 40
        c.coords(self._send_id, bx - 17, 10, bx + 17, 44)
        c.coords(self._glow, bx - 21, 6, bx + 21, 48)
        c.coords(self._send_arrow, bx, 27)
        col = CYAN if active else "#1B2C44"
        c.itemconfigure(self._send_id, fill=col)
        c.itemconfigure(self._glow, outline=T.mix(BG, CYAN, 0.35) if active else "", width=2)
        c.itemconfigure(self._send_arrow, fill="#04121E" if active else "#4E6484")

    def _on_modified(self, _e=None):
        self._on_configure(None)
        if self._on_typing:
            self._on_typing()

    def _on_key(self, e):
        if self._ph_active and e.keysym not in ("Shift_L", "Shift_R", "Control_L", "Control_R"):
            self._clear_placeholder()
        if e.keysym == "Return" and not (e.state & 0x1):
            self._request_send()
            return "break"

    def _request_send(self):
        if not self.can_send():
            if self._on_empty and not self.get_text().strip():
                self._on_empty()
            return
        txt = self.get_text().strip()
        self.clear()
        if self._on_send:
            self._on_send(txt)

    def _on_click(self, e):
        w = self._outer.winfo_width()
        if e.x >= w - 60:
            self._request_send()
