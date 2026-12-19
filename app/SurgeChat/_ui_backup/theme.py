"""Visual language for 涌澜之心 / SurgeMind: night-ink palette, fonts, canvas primitives."""
from __future__ import annotations

import math
import tkinter as tk
import tkinter.font as tkfont
from typing import Iterable

# ------------------------------------------------------------------ palette
BG = "#070B16"
BG_SOFT = "#090F1E"
PANEL = "#0C1426"
PANEL_2 = "#0F1930"
CARD = "#0E172C"
CARD_HI = "#121E38"
BORDER = "#1E2B4B"
BORDER_SOFT = "#16213A"
BORDER_HI = "#2A3E69"

TEXT = "#EAF0FF"
TEXT_SOFT = "#C6D2EC"
TEXT_DIM = "#9DABC9"
MUTED = "#7C8BAD"
FAINT = "#586787"

CYAN = "#3BDDF6"
CYAN_SOFT = "#78EAFB"
CYAN_DEEP = "#1593B8"
CYAN_DARK = "#0E3A4E"
VIOLET = "#9B84FF"
VIOLET_SOFT = "#BCAEFF"
VIOLET_DEEP = "#6C57D6"
GREEN = "#5BE3B9"
GREEN_DARK = "#0F3A33"
AMBER = "#FFC66B"
AMBER_DARK = "#3E2E12"
RED = "#FF7E95"
RED_SOFT = "#FFB3C0"
RED_DARK = "#3A1723"
PINK = "#FF8FB3"

USER_BUBBLE = "#1A3A63"
USER_BORDER = "#2F6098"
USER_TEXT = "#F3F8FF"
AI_BUBBLE = "#101B32"
AI_BORDER = "#24375C"
AI_TEXT = "#EAF0FF"
ERROR_BUBBLE = "#2A1622"
ERROR_BORDER = "#6E3648"
NOTICE_BG = "#0F1930"
NOTICE_BORDER = "#1D2B4B"

AVATAR_BG = "#10233F"
AVATAR_BORDER = "#2A8FB0"

FONT_UI_CANDIDATES = ["Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", "TkDefaultFont"]
FONT_BRAND_CANDIDATES = ["Bahnschrift", "Segoe UI Semibold", "Segoe UI", "Microsoft YaHei UI"]
FONT_MONO_CANDIDATES = ["Cascadia Mono", "Consolas", "Courier New", "TkFixedFont"]


# -------------------------------------------------------------------- colors
def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def _rgb_to_hex(rgb: Iterable[int]) -> str:
    r, g, b = (max(0, min(255, int(round(v)))) for v in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def mix(c1: str, c2: str, t: float) -> str:
    """Mix two hex colours; t=0 -> c1, t=1 -> c2."""
    a = _hex_to_rgb(c1)
    b = _hex_to_rgb(c2)
    t = max(0.0, min(1.0, float(t)))
    return _rgb_to_hex(a[i] + (b[i] - a[i]) * t for i in range(3))


def lighten(color: str, t: float) -> str:
    return mix(color, "#FFFFFF", t)


def darken(color: str, t: float) -> str:
    return mix(color, "#000000", t)


# --------------------------------------------------------------------- fonts
_FONT_CACHE: dict[tuple, tkfont.Font] = {}
_FAMILY_CACHE: dict[int, dict[str, str]] = {}


def _families(root: tk.Misc) -> dict[str, str]:
    key = id(root)
    cached = _FAMILY_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        fams = set(tkfont.families(root))
    except Exception:
        fams = set()

    def pick(cands):
        for c in cands:
            if c in fams:
                return c
        return cands[-1]

    out = {
        "ui": pick(FONT_UI_CANDIDATES),
        "brand": pick(FONT_BRAND_CANDIDATES),
        "mono": pick(FONT_MONO_CANDIDATES),
    }
    _FAMILY_CACHE[key] = out
    return out


def _font(root: tk.Misc, kind: str, size: int, weight: str = "normal", slant: str = "roman") -> tkfont.Font:
    key = (id(root), kind, int(size), weight, slant)
    f = _FONT_CACHE.get(key)
    if f is None:
        fam = _families(root)[kind]
        f = tkfont.Font(root=root, family=fam, size=int(size), weight=weight, slant=slant)
        _FONT_CACHE[key] = f
    return f


def ui_font(root: tk.Misc, size: int = 10, weight: str = "normal") -> tkfont.Font:
    return _font(root, "ui", size, weight)


def brand_font(root: tk.Misc, size: int = 24, weight: str = "bold") -> tkfont.Font:
    return _font(root, "brand", size, weight)


def mono_font(root: tk.Misc, size: int = 9, weight: str = "normal") -> tkfont.Font:
    return _font(root, "mono", size, weight)


# ------------------------------------------------------------ canvas helpers
def round_rect_points(x1: float, y1: float, x2: float, y2: float, radius: float, steps: int = 8) -> list[float]:
    """Polygon points approximating a rounded rectangle (crisp, no smooth flag)."""
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        return [x1, y1, x2, y1, x2, y2, x1, y2]
    r = max(0.0, min(float(radius), w / 2.0, h / 2.0))
    if r <= 0.5:
        return [x1, y1, x2, y1, x2, y2, x1, y2]
    pts: list[float] = []
    # corners: (center x, center y, start angle degrees); canvas y grows down
    corners = [
        (x2 - r, y1 + r, -90.0),   # top-right
        (x2 - r, y2 - r, 0.0),     # bottom-right
        (x1 + r, y2 - r, 90.0),    # bottom-left
        (x1 + r, y1 + r, 180.0),   # top-left
    ]
    for cx, cy, start in corners:
        for i in range(steps + 1):
            ang = math.radians(start + 90.0 * i / steps)
            pts.extend([cx + r * math.cos(ang), cy + r * math.sin(ang)])
    return pts


def round_rect(canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float, radius: float,
               steps: int = 8, **kwargs):
    pts = round_rect_points(x1, y1, x2, y2, radius, steps)
    return canvas.create_polygon(pts, smooth=False, **kwargs)


def shadow_round_rect(canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float, radius: float,
                      fill: str = "#04070E", offset: float = 2.0, **kwargs):
    """A soft offset silhouette behind a bubble/card for a little depth."""
    return round_rect(canvas, x1 + 1.0, y1 + offset, x2 + 1.0, y2 + offset, radius,
                      fill=fill, outline="", **kwargs)


def draw_dot(canvas: tk.Canvas, x: float, y: float, r: float, fill: str, outline: str = "", width: float = 1.0, **kwargs):
    return canvas.create_oval(x - r, y - r, x + r, y + r, fill=fill, outline=outline, width=width, **kwargs)


def set_dark_titlebar(root: tk.Tk) -> bool:
    """Ask DWM for a dark title bar on Windows 10/11 (best effort, never fatal)."""
    try:
        import ctypes
        from ctypes import wintypes

        root.update_idletasks()
        hwnd = root.winfo_id()
        user32 = ctypes.windll.user32
        parent = user32.GetParent(hwnd)
        if parent:
            hwnd = parent
        dwm = ctypes.windll.dwmapi
        value = ctypes.c_int(1)
        ok = False
        for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE (20/19 depending on build)
            try:
                res = dwm.DwmSetWindowAttribute(wintypes.HWND(hwnd), ctypes.c_uint(attr), ctypes.byref(value), ctypes.sizeof(value))
                if res == 0:
                    ok = True
                    break
            except Exception:
                continue
        # Windows 11: force a night-ink caption/text colour even when the system uses
        # the light theme (otherwise some machines show a bright accent title bar).
        for attr, color in ((35, 0x0022120B), (36, 0x00FFF0EA)):  # caption COLORREF #0B1222, text #EAF0FF
            try:
                cval = ctypes.c_uint(color)
                res = dwm.DwmSetWindowAttribute(wintypes.HWND(hwnd), ctypes.c_uint(attr), ctypes.byref(cval), ctypes.sizeof(cval))
                ok = ok or (res == 0)
            except Exception:
                continue
        return ok
    except Exception:
        pass
    return False


def set_app_user_model_id(app_id: str = "SurgeMind.App") -> None:
    """Give Windows a stable taskbar identity so the custom icon is used."""
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(ctypes.c_wchar_p(app_id))
    except Exception:
        pass


def center_window(root: tk.Tk, width: int, height: int) -> None:
    root.update_idletasks()
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    w = min(width, max(900, sw - 80))
    h = min(height, max(640, sh - 90))
    x = max(0, (sw - w) // 2)
    y = max(0, (sh - h) // 2 - 16)
    root.geometry(f"{w}x{h}+{x}+{y}")


# ------------------------------------------------------------------ WaveStrip
class WaveStrip(tk.Canvas):
    """A quiet twin-wave divider echoing the app icon; purely decorative."""

    def __init__(self, parent, height: int = 26, bg: str = BG, **kw):
        super().__init__(parent, height=height, bg=bg, highlightthickness=0, bd=0, **kw)
        self._wave_h = height
        self._wave_w = 0
        self.bind("<Configure>", self._on_configure)

    def _on_configure(self, event):
        if event.width != self._wave_w:
            self._wave_w = int(event.width)
            self._draw()

    def _draw(self):
        self.delete("all")
        w, h = self._wave_w, self._wave_h
        if w <= 10:
            return
        base = h - 11.0
        # thin separator
        self.create_line(18, h - 1, w - 18, h - 1, fill=BORDER_SOFT, width=1)
        # two soft strings
        for (color, amp, phase, width, y_shift) in (
            ("#1C5C78", 6.5, 0.0, 1.7, 0.0),
            ("#3B3382", 5.0, math.pi, 1.6, 0.0),
        ):
            pts = []
            n = max(60, w // 8)
            x0, x1 = 18.0, w - 18.0
            for i in range(n + 1):
                x = x0 + (x1 - x0) * i / n
                t = (x - x0) / max(1.0, (x1 - x0))
                env = math.sin(math.pi * t) ** 0.6  # fade at both ends
                y = base + y_shift + amp * env * math.sin(t * math.pi * 4.0 + phase)
                pts.extend([x, y])
            self.create_line(pts, fill=color, width=width, smooth=True, capstyle="round")
        # a single tiny peak dot near the right crest
        px = 18.0 + (w - 36.0) * 0.625
        py = base - 0.0 + 6.5 * math.sin(0.625 * math.pi * 4.0)
        self.create_oval(px - 5, py - 5, px + 5, py + 5, fill="#0C2F40", outline="")
        self.create_oval(px - 2.4, py - 2.4, px + 2.4, py + 2.4, fill="#8AEEFF", outline="")
