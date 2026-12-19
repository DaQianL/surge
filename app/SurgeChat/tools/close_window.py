"""QA helper: send WM_CLOSE to our own 涌澜之心 / SurgeMind window (graceful close path).

Only used by the build/verification scripts when a mock demo window is left
open; normal users just click the window's X.  Requires .venv or system Python
(no third-party packages).
"""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

WM_CLOSE = 0x0010


def main() -> int:
    title = sys.argv[1] if len(sys.argv) > 1 else "SurgeMind"
    user32 = ctypes.windll.user32
    found: list[int] = []
    EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def cb(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n > 0:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                if buf.value == title:
                    found.append(int(hwnd))
        return True

    user32.EnumWindows(EnumProc(cb), 0)
    for hwnd in found:
        user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
    print(f"WM_CLOSE sent to {len(found)} window(s) titled {title!r}")
    return 0 if found else 2


if __name__ == "__main__":
    raise SystemExit(main())
