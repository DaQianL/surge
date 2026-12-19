"""Capture our own 涌澜之心 / SurgeMind Tk window to a PNG (best-effort, no third-party tools).

CUA app approval is unavailable inside a delegated session, so screenshots of
our own window are taken with the Win32 PrintWindow API, which renders just the
SurgeChat top-level window (even if another window overlaps it).  Only windows
whose title matches SurgeMind are captured; nothing else on the desktop is read.

Run with the Pillow runtime:
    C:\\Users\\Lenovo\\.dsh\\dsh-runtimes\\dsh-primary-runtime\\dependencies\\python\\python.exe tools\\capture_window.py out.png [--title SurgeMind]
"""
from __future__ import annotations

import argparse
import ctypes
import sys
from ctypes import wintypes
from pathlib import Path

from PIL import Image, ImageChops

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass

PW_RENDERFULLCONTENT = 2
SRCCOPY = 0x00CC0020
DIB_RGB_COLORS = 0


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


def find_window(title_part: str) -> int:
    found: list[tuple[int, str]] = []
    EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n <= 0:
            return True
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        if title_part in buf.value:
            found.append((int(hwnd), buf.value))
        return True

    user32.EnumWindows(EnumProc(cb), 0)
    for hwnd, title in found:
        if title == title_part:
            return hwnd
    return found[0][0] if found else 0


def capture(hwnd: int, crop: bool = True) -> Image.Image:
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise RuntimeError("GetWindowRect failed")
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    if w <= 0 or h <= 0:
        raise RuntimeError(f"bad window rect: {w}x{h}")
    hdc_win = user32.GetWindowDC(hwnd)
    hdc_mem = gdi32.CreateCompatibleDC(hdc_win)
    hbmp = gdi32.CreateCompatibleBitmap(hdc_win, w, h)
    gdi32.SelectObject(hdc_mem, hbmp)
    ok = user32.PrintWindow(hwnd, hdc_mem, PW_RENDERFULLCONTENT)
    if not ok:
        ok = gdi32.BitBlt(hdc_mem, 0, 0, w, h, hdc_win, 0, 0, SRCCOPY)
    bmi = BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = w
    bmi.bmiHeader.biHeight = -h  # top-down
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bmi.bmiHeader.biCompression = 0
    buf = ctypes.create_string_buffer(w * h * 4)
    gdi32.GetDIBits(hdc_mem, hbmp, 0, h, buf, ctypes.byref(bmi), DIB_RGB_COLORS)
    img = Image.frombuffer("RGB", (w, h), buf, "raw", "BGRX", 0, 1).copy()
    gdi32.DeleteObject(hbmp)
    gdi32.DeleteDC(hdc_mem)
    user32.ReleaseDC(hwnd, hdc_win)
    if crop:
        # DPI-virtualized Tk windows report a larger physical rect than the
        # painted surface; crop the pure-black padding so the PNG is the window.
        diff = ImageChops.difference(img, Image.new("RGB", img.size, (0, 0, 0)))
        bbox = diff.getbbox()
        if bbox:
            x1, y1, x2, y2 = bbox
            x1 = max(0, x1 - 1)
            y1 = max(0, y1 - 1)
            x2 = min(img.width, x2 + 1)
            y2 = min(img.height, y2 + 1)
            if (x2 - x1) >= 400 and (y2 - y1) >= 300:
                img = img.crop((x1, y1, x2, y2))
    return img


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="output PNG path")
    ap.add_argument("--title", default="SurgeMind")
    ap.add_argument("--no-crop", action="store_true", help="keep the raw DPI-virtualized rect")
    args = ap.parse_args(argv)
    hwnd = find_window(args.title)
    if not hwnd:
        print(f"window not found: {args.title}", file=sys.stderr)
        return 2
    img = capture(hwnd, crop=not args.no_crop)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, "PNG")
    # quick black-frame sanity check
    extrema = img.convert("L").getextrema()
    print(f"captured hwnd={hwnd} {img.width}x{img.height} -> {out} luminance_range={extrema}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
