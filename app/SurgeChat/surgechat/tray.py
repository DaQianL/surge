"""Lightweight native Windows notification-area (system tray) icon for SurgeMind.

No third-party dependency: uses ctypes + Win32 Shell_NotifyIconW on a dedicated
message-only-ish hidden window in a daemon thread. Tk owns the UI; the tray
thread only enqueues plain action strings, which the Tk thread drains safely.

Actions returned by ``drain()``: "show" | "new_session" | "quit".
"""
from __future__ import annotations

import ctypes
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

_IS_WIN = sys.platform.startswith("win")

WM_USER = 0x0400
WM_TRAY = WM_USER + 20
WM_TRAY_NOTIFY = WM_USER + 21
WM_COMMAND = 0x0111
WM_CLOSE = 0x0010
WM_DESTROY = 0x0002
WM_NULL = 0x0000
WM_LBUTTONDBLCLK = 0x0203
WM_RBUTTONUP = 0x0205
WM_CONTEXTMENU = 0x007B

NIM_ADD = 0
NIM_MODIFY = 1
NIM_DELETE = 2
NIF_MESSAGE = 0x1
NIF_ICON = 0x2
NIF_TIP = 0x4
NIF_INFO = 0x10
NIIF_INFO = 0x1

IMAGE_ICON = 1
LR_LOADFROMFILE = 0x10
LR_DEFAULTSIZE = 0x40

MF_STRING = 0x0
MF_SEPARATOR = 0x800
TPM_RIGHTBUTTON = 0x2
TPM_RETURNCMD = 0x100
TPM_NONOTIFY = 0x80

CMD_SHOW = 1001
CMD_NEW = 1002
CMD_QUIT = 1003


class TrayIcon:
    """Native tray icon; call ``start()``, ``drain()``, ``stop()``."""

    def __init__(self, icon_path: str | Path, tooltip: str = "SurgeMind · 运行中",
                 on_action: Any = None):
        self.icon_path = str(icon_path)
        self.tooltip = str(tooltip)[:127]
        self.on_action = on_action
        self.actions: "queue.Queue[str]" = queue.Queue()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._hwnd: int | None = None
        self._hicon: int | None = None
        self._nid: Any = None
        self._error: str | None = None
        self._started = False
        self._pending_notify: tuple[str, str] | None = None
        self._notify_lock = threading.Lock()

    # ------------------------------------------------------------ public API
    def start(self) -> bool:
        if not _IS_WIN:
            self._error = "not windows"
            return False
        if self._started:
            return self._error is None
        self._started = True
        self._thread = threading.Thread(target=self._run, name="surgechat-tray", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=4.0)
        return self._error is None and self._hwnd is not None

    def drain(self) -> list[str]:
        out: list[str] = []
        while True:
            try:
                out.append(self.actions.get_nowait())
            except queue.Empty:
                break
        return out

    def notify(self, title: str, text: str) -> None:
        if not _IS_WIN or not self._hwnd:
            return
        with self._notify_lock:
            self._pending_notify = (str(title)[:63], str(text)[:255])
        try:
            ctypes.windll.user32.PostMessageW(self._hwnd, WM_TRAY_NOTIFY, 0, 0)
        except Exception:
            pass

    def stop(self) -> None:
        hwnd = self._hwnd
        if hwnd:
            try:
                ctypes.windll.user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
            except Exception:
                pass
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=2.0)
        self._thread = None
        self._started = False

    # ------------------------------------------------------------ internals
    def _enqueue(self, action: str) -> None:
        try:
            self.actions.put(action)
        except Exception:
            pass
        if callable(self.on_action):
            try:
                self.on_action(action)
            except Exception:
                pass

    def _run(self) -> None:
        try:
            self._run_win32()
        except BaseException as exc:  # noqa: BLE001
            self._error = f"{type(exc).__name__}: {exc}"
            self._ready.set()
        finally:
            self._cleanup()

    def _run_win32(self) -> None:
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        shell32 = ctypes.windll.shell32

        LRESULT = ctypes.c_ssize_t
        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

        class GUID(ctypes.Structure):
            _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD),
                        ("Data3", wintypes.WORD), ("Data4", ctypes.c_ubyte * 8)]

        class NOTIFYICONDATAW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("hWnd", wintypes.HWND),
                ("uID", wintypes.UINT),
                ("uFlags", wintypes.UINT),
                ("uCallbackMessage", wintypes.UINT),
                ("hIcon", wintypes.HANDLE),
                ("szTip", wintypes.WCHAR * 128),
                ("dwState", wintypes.DWORD),
                ("dwStateMask", wintypes.DWORD),
                ("szInfo", wintypes.WCHAR * 256),
                ("uVersion", wintypes.UINT),
                ("szInfoTitle", wintypes.WCHAR * 64),
                ("dwInfoFlags", wintypes.DWORD),
                ("guidItem", GUID),
                ("hBalloonIcon", wintypes.HANDLE),
            ]

        class WNDCLASSW(ctypes.Structure):
            _fields_ = [
                ("style", wintypes.UINT),
                ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HANDLE),
                ("hCursor", wintypes.HANDLE),
                ("hbrBackground", wintypes.HANDLE),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR),
            ]

        # signatures
        user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.DefWindowProcW.restype = LRESULT
        user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
        user32.RegisterClassW.restype = wintypes.ATOM
        user32.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                                           ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                           wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.DestroyWindow.argtypes = [wintypes.HWND]
        user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        user32.GetMessageW.restype = ctypes.c_int
        user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.DispatchMessageW.restype = LRESULT
        user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.PostMessageW.restype = wintypes.BOOL
        user32.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT, ctypes.c_int, ctypes.c_int, wintypes.UINT]
        user32.LoadImageW.restype = wintypes.HANDLE
        user32.DestroyIcon.argtypes = [wintypes.HANDLE]
        user32.CreatePopupMenu.restype = wintypes.HMENU
        user32.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
        user32.AppendMenuW.restype = wintypes.BOOL
        user32.TrackPopupMenu.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                          wintypes.HWND, wintypes.LPVOID]
        user32.TrackPopupMenu.restype = wintypes.UINT
        user32.DestroyMenu.argtypes = [wintypes.HMENU]
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        user32.RegisterWindowMessageW.argtypes = [wintypes.LPCWSTR]
        user32.RegisterWindowMessageW.restype = wintypes.UINT
        user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wintypes.HINSTANCE
        shell32.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.POINTER(NOTIFYICONDATAW)]
        shell32.Shell_NotifyIconW.restype = wintypes.BOOL

        self._user32 = user32
        self._kernel32 = kernel32
        self._shell32 = shell32
        self._NOTIFYICONDATAW = NOTIFYICONDATAW

        hinst = kernel32.GetModuleHandleW(None)
        cls_name = "SurgeMindTrayWindow"
        self._taskbar_created = user32.RegisterWindowMessageW("TaskbarCreated")

        def wndproc(hwnd, msg, wparam, lparam):
            try:
                if msg == WM_TRAY:
                    if lparam == WM_LBUTTONDBLCLK:
                        self._enqueue("show")
                    elif lparam in (WM_RBUTTONUP, WM_CONTEXTMENU):
                        self._menu(hwnd)
                    return 0
                if msg == WM_COMMAND:
                    cmd = int(wparam) & 0xFFFF
                    self._handle_cmd(cmd)
                    return 0
                if msg == WM_TRAY_NOTIFY:
                    self._balloon()
                    return 0
                if msg == self._taskbar_created and self._taskbar_created:
                    # Explorer restarted: re-add the icon.
                    try:
                        self._add_icon()
                    except Exception:
                        pass
                    return 0
                if msg == WM_CLOSE:
                    try:
                        self._remove_icon()
                    except Exception:
                        pass
                    user32.DestroyWindow(hwnd)
                    return 0
                if msg == WM_DESTROY:
                    user32.PostQuitMessage(0)
                    return 0
            except Exception:
                pass
            return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        self._wndproc = WNDPROC(wndproc)
        wc = WNDCLASSW()
        wc.style = 0
        wc.lpfnWndProc = self._wndproc
        wc.cbClsExtra = 0
        wc.cbWndExtra = 0
        wc.hInstance = hinst
        wc.hIcon = None
        wc.hCursor = None
        wc.hbrBackground = None
        wc.lpszMenuName = None
        wc.lpszClassName = cls_name
        atom = user32.RegisterClassW(ctypes.byref(wc))
        if not atom:
            err = kernel32.GetLastError()
            if err not in (1410,):  # ERROR_CLASS_ALREADY_EXISTS
                self._error = f"RegisterClassW failed: {err}"
                self._ready.set()
                return
        hwnd = user32.CreateWindowExW(0, cls_name, "SurgeMindTrayWindow", 0, 0, 0, 0, 0,
                                      None, None, hinst, None)
        if not hwnd:
            self._error = f"CreateWindowExW failed: {kernel32.GetLastError()}"
            self._ready.set()
            return
        self._hwnd = int(hwnd)
        # icon
        size = int(user32.GetSystemMetrics(49)) if hasattr(user32, "GetSystemMetrics") else 16
        if size <= 0:
            size = 16
        hicon = user32.LoadImageW(None, self.icon_path, IMAGE_ICON, size, size, LR_LOADFROMFILE)
        if not hicon:
            hicon = user32.LoadImageW(None, self.icon_path, IMAGE_ICON, 0, 0, LR_LOADFROMFILE | LR_DEFAULTSIZE)
        self._hicon = int(hicon) if hicon else None
        ok = self._add_icon()
        if not ok:
            self._error = "Shell_NotifyIconW(NIM_ADD) failed"
            self._ready.set()
            # keep message loop alive? no icon -> stop
            try:
                user32.PostMessageW(self._hwnd, WM_CLOSE, 0, 0)
            except Exception:
                pass
            return
        self._ready.set()
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    def _nid_struct(self):
        wintypes = __import__("ctypes.wintypes", fromlist=["wintypes"])
        nid = self._NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(self._NOTIFYICONDATAW)
        nid.hWnd = self._hwnd
        nid.uID = 1
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP
        nid.uCallbackMessage = WM_TRAY
        nid.hIcon = self._hicon
        nid.szTip = self.tooltip
        return nid

    def _add_icon(self) -> bool:
        nid = self._nid_struct()
        self._nid = nid
        ok = bool(self._shell32.Shell_NotifyIconW(NIM_ADD, ctypes.byref(nid)))
        if not ok:
            # Explorer may be slow at logon; retry a few times.
            for _ in range(6):
                time.sleep(0.15)
                nid = self._nid_struct()
                self._nid = nid
                if self._shell32.Shell_NotifyIconW(NIM_ADD, ctypes.byref(nid)):
                    return True
        return ok

    def _remove_icon(self) -> None:
        if getattr(self, "_shell32", None) is not None and getattr(self, "_nid", None) is not None:
            try:
                self._shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(self._nid))
            except Exception:
                pass
            self._nid = None

    def _handle_cmd(self, cmd: int) -> None:
        if cmd == CMD_SHOW:
            self._enqueue("show")
        elif cmd == CMD_NEW:
            self._enqueue("new_session")
        elif cmd == CMD_QUIT:
            self._enqueue("quit")

    def _menu(self, hwnd) -> None:
        from ctypes import wintypes
        u = self._user32
        menu = u.CreatePopupMenu()
        if not menu:
            return
        try:
            u.AppendMenuW(menu, MF_STRING, CMD_SHOW, "显示 SurgeMind")
            u.AppendMenuW(menu, MF_STRING, CMD_NEW, "新建会话")
            u.AppendMenuW(menu, MF_SEPARATOR, 0, None)
            u.AppendMenuW(menu, MF_STRING, CMD_QUIT, "退出 SurgeMind")
            pt = wintypes.POINT()
            u.GetCursorPos(ctypes.byref(pt))
            u.SetForegroundWindow(hwnd)
            cmd = int(u.TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_RETURNCMD | TPM_NONOTIFY,
                                       pt.x, pt.y, 0, hwnd, None))
            u.PostMessageW(hwnd, WM_NULL, 0, 0)
            self._handle_cmd(cmd)
        finally:
            try:
                u.DestroyMenu(menu)
            except Exception:
                pass

    def _balloon(self) -> None:
        with self._notify_lock:
            item = self._pending_notify
            self._pending_notify = None
        if not item or getattr(self, "_shell32", None) is None:
            return
        title, text = item
        try:
            nid = self._nid_struct()
            nid.uFlags = NIF_INFO
            nid.szInfoTitle = title
            nid.szInfo = text
            nid.dwInfoFlags = NIIF_INFO
            self._shell32.Shell_NotifyIconW(NIM_MODIFY, ctypes.byref(nid))
        except Exception:
            pass

    def _cleanup(self) -> None:
        try:
            self._remove_icon()
        except Exception:
            pass
        if getattr(self, "_hicon", None):
            try:
                self._user32.DestroyIcon(self._hicon)
            except Exception:
                pass
            self._hicon = None
        self._hwnd = None
        self._ready.set()
