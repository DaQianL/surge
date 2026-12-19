"""Canvas chat transcript: rounded bubbles, avatars, streaming, empty/loading/error states.

One Canvas is cleared and redrawn on each change.  For a local chat of a few
dozen turns that is cheap, gives exact control over the visual style (rounded
bubbles, peak dot, typing caret) and makes auto-scroll / resize straightforward.
"""
from __future__ import annotations

import re
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import theme as T
from .config_store import ASSETS_DIR
from .widgets import SlimScrollbar, scroll_canvas_by_wheel

_TOKEN_RE = re.compile(r"[A-Za-z0-9_@#$%&*+\-/\\=<>~^`]+|\s+|.", re.S)

PAD_X = 16.0
PAD_Y = 11.0
AVATAR = 30.0
AVATAR_GAP = 12.0
PAD_TOP = 18.0


def wrap_text(text: str, font: tk.font.Font, max_width: float) -> list[str]:
    """Greedy pixel-accurate wrap that handles CJK (per char) and Latin words."""
    max_width = max(24.0, float(max_width))
    normalized = str(text).replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    paragraphs = normalized.split("\n")
    while len(paragraphs) > 1 and paragraphs[-1] == "":
        paragraphs.pop()
    if not paragraphs:
        return [""]
    out: list[str] = []
    for para in paragraphs:
        if para == "":
            out.append("")
            continue
        lines: list[str] = []
        cur = ""
        for tok in _TOKEN_RE.findall(para):
            if tok.isspace():
                if cur:
                    cur += " "
                continue
            trial = cur + tok
            if font.measure(trial) <= max_width:
                cur = trial
                continue
            if cur.strip():
                lines.append(cur.rstrip())
                cur = ""
            # A single token wider than the line: split it by measured prefix.
            while len(tok) > 1 and font.measure(tok) > max_width:
                lo, hi, best = 1, len(tok), 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    if font.measure(tok[:mid]) <= max_width:
                        best = mid
                        lo = mid + 1
                    else:
                        hi = mid - 1
                lines.append(tok[:best])
                tok = tok[best:]
            cur = tok
        if cur.strip() or not lines:
            lines.append(cur.rstrip())
        out.extend(lines)
    return out or [""]


def fmt_clock(ts: float | str | None, with_date: bool = False) -> str:
    if ts is None:
        return ""
    try:
        if isinstance(ts, str):
            dt = datetime.fromisoformat(ts)
            ts_f = dt.timestamp()
        else:
            ts_f = float(ts)
            dt = datetime.fromtimestamp(ts_f)
    except Exception:
        return ""
    now = datetime.now()
    if with_date or dt.date() != now.date():
        return dt.strftime("%m-%d %H:%M")
    return dt.strftime("%H:%M")


def meta_from_record(record: dict) -> str:
    """Compact one-line timing/meta string for an assistant bubble."""
    parts: list[str] = []
    t = fmt_clock(record.get("ts"))
    if t:
        parts.append(t)
    timing = record.get("timing") or {}
    first = timing.get("time_to_first_text_s")
    if first is not None:
        parts.append(f"首字 {float(first):.2f}s")
    total = timing.get("total_s")
    if total is not None:
        parts.append(f"总 {float(total):.2f}s")
    ctx = record.get("context") or {}
    tokens = ctx.get("gen_tokens")
    if tokens is not None:
        parts.append(f"{int(tokens)} tok")
    hl = record.get("humanlike") if isinstance(record.get("humanlike"), dict) else {}
    is_humanlike = bool(hl) or record.get("mode") == "humanlike" or record.get("backend") == "humanlike"
    field = record.get("field") or {}
    if field.get("t_after") is not None and not is_humanlike:
        parts.append(f"场 t={field.get('t_after')}")
    if is_humanlike:
        parts.append("拟人弦 v2")
        fast = hl.get("fast") if isinstance(hl.get("fast"), dict) else {}
        facts = fast.get("facts") if isinstance(fast.get("facts"), list) else []
        try:
            n_facts = int(fast.get("n_facts", len(facts)))
        except Exception:
            n_facts = len(facts)
        if fast.get("used") or facts:
            parts.append(f"召回 {n_facts} 条")
        elif fast:
            parts.append("fast 未命中")
        if hl.get("fallback"):
            parts.append("fallback")
    if record.get("mock"):
        parts.append("MOCK 离线占位")
    if (record.get("safety") or {}).get("crisis"):
        parts.append("安全回复模式")
    return " · ".join(parts)


def safety_notice_from_record(record: dict) -> str | None:
    """Chinese in-bubble notice when the engine's deterministic crisis guard fired."""
    s = record.get("safety") or {}
    if not s.get("crisis"):
        return None
    msg = ("安全回复模式：检测到可能的危机信号，本轮已关闭场前缀/文本提示，优先给出安全回复"
           "（确定性规则，非临床评估）。")
    if s.get("fallback_used"):
        msg += "模型回复未通过安全检查，已改用固定安全兜底。"
    msg += "如你或他人正处于危险中，请立即联系身边信任的人，或拨打 120 / 110。"
    return msg


class ChatView(tk.Frame):
    def __init__(self, parent, on_suggestion: Callable[[str], None] | None = None,
                 on_retry: Callable[[], None] | None = None,
                 on_copy: Callable[[str], None] | None = None):
        super().__init__(parent, bg=T.BG)
        self._on_suggestion = on_suggestion
        self._on_retry = on_retry
        self._on_copy = on_copy

        self.canvas = tk.Canvas(self, bg=T.BG, highlightthickness=0, bd=0, takefocus=0)
        self.vbar = SlimScrollbar(self, command=self.canvas.yview, bg=T.BG, width=10)
        self.canvas.configure(yscrollcommand=self.vbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.vbar.pack(side="right", fill="y")

        self.f_body = T.ui_font(self, 11)
        self.f_bold = T.ui_font(self, 11, "bold")
        self.f_title = T.ui_font(self, 17, "bold")
        self.f_card_title = T.ui_font(self, 14, "bold")
        self.f_sub = T.ui_font(self, 10)
        self.f_small = T.ui_font(self, 9)
        self.f_meta = T.ui_font(self, 9)
        self.f_chip = T.ui_font(self, 10)
        self.f_avatar = T.brand_font(self, 12, "bold")
        self.f_mono = T.mono_font(self, 9)
        self.line_h = self.f_body.metrics("linespace") + 5
        self.small_lh = self.f_small.metrics("linespace") + 4
        self.meta_lh = self.f_meta.metrics("linespace") + 3

        self.messages: list[dict] = []
        self._mode = "loading"            # loading | empty | chat | error
        self._loading_text = "正在准备本地引擎…"
        self._loading_detail = "首次加载 Qwen + 参数哈希约需 15–35 秒；MOCK 模式只需几秒。"
        self._error: dict | None = None
        self._banner: str | None = None
        self._force_bottom = True
        self._anim_phase = 0
        self._anim_timer: str | None = None
        self._render_after: str | None = None
        self._hits: list[tuple[float, float, str, str]] = []
        self._chips: list[dict] = []
        self._menu: tk.Menu | None = None
        self._suggestions: list[str] | None = None
        self._mode_hint: str | None = None

        self._icon_big: tk.PhotoImage | None = None
        self._icon_small: tk.PhotoImage | None = None
        for attr, name in (("_icon_big", "icon_wave_128.png"), ("_icon_small", "icon_wave_64.png")):
            try:
                p = ASSETS_DIR / name
                if p.is_file():
                    setattr(self, attr, tk.PhotoImage(file=str(p)))
            except Exception:
                pass

        self.canvas.bind("<Configure>", self._on_configure)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.bind("<Destroy>", self._on_destroy, add="+")

    # ------------------------------------------------------------------ state API
    def set_suggestions(self, suggestions: list[str] | None) -> None:
        """Empty-state chips (None restores the classic defaults)."""
        self._suggestions = [str(s) for s in suggestions] if suggestions else None
        if self._mode == "empty":
            self._render()

    def set_mode_hint(self, text: str | None) -> None:
        """One-line boundary/mode note for the empty state (None clears it)."""
        self._mode_hint = str(text) if text else None
        if self._mode == "empty":
            self._render()

    def show_loading(self, text: str | None = None, detail: str | None = None) -> None:
        self._mode = "loading"
        if text is not None:
            self._loading_text = text
        if detail is not None:
            self._loading_detail = detail
        self._force_bottom = True
        self._render()
        self._sync_anim()

    def set_loading_text(self, text: str) -> None:
        self._loading_text = text
        if self._mode == "loading":
            self._render()

    def show_empty(self) -> None:
        self._mode = "empty"
        self.messages = []
        self._force_bottom = True
        self._render()
        self._sync_anim()

    def show_chat(self) -> None:
        self._mode = "chat"
        self._render()
        self._sync_anim()

    def show_error(self, info: dict) -> None:
        self._mode = "error"
        self._error = dict(info or {})
        self._force_bottom = True
        self._render()
        self._sync_anim()

    def set_banner(self, text: str | None) -> None:
        self._banner = text
        self._render()

    def clear_messages(self) -> None:
        self.messages = []
        self._mode = "empty"
        self._force_bottom = True
        self._render()

    def set_messages(self, messages: list[dict]) -> None:
        self.messages = list(messages)
        self._mode = "chat" if self.messages else "empty"
        self._force_bottom = True
        self._render()
        self._sync_anim()

    def add_notice(self, text: str) -> None:
        self.messages.append({"role": "notice", "text": str(text)})
        self._mode = "chat"
        self._render()
        self._sync_anim()

    def begin_user(self, text: str, ts: float | None = None) -> None:
        self.messages.append({"role": "user", "text": str(text), "ts": time.time() if ts is None else ts})
        self._mode = "chat"
        self._force_bottom = True
        self._render()
        self._sync_anim()

    def begin_assistant(self) -> None:
        self.messages.append({"role": "assistant", "text": "", "ts": None, "meta": "", "streaming": True})
        self._mode = "chat"
        self._force_bottom = True
        self._render()
        self._sync_anim()

    def append_stream(self, chunk: str) -> None:
        if not chunk:
            return
        msg = self._streaming_message()
        if msg is None:
            return
        msg["text"] = (msg.get("text") or "") + chunk
        self._render(stream=True)
        self._sync_anim()

    def finish_assistant(self, text: str, meta: str, notice: str | None = None, ts: float | None = None,
                         was_empty: bool = False) -> None:
        msg = self._streaming_message()
        final_text = (text or "").strip()
        if not final_text:
            notice = notice or "这次没有收到有效回复；可以再试一次，或点右上角「状态」查看运行状态。"
            was_empty = True
        if msg is None:
            msg = {"role": "assistant", "text": final_text, "meta": meta, "ts": ts or time.time(), "streaming": False}
            self.messages.append(msg)
        else:
            msg.update({"text": final_text, "meta": meta, "ts": ts or time.time(), "streaming": False})
        if notice:
            msg["notice"] = notice
        self._mode = "chat"
        self._render()
        self._sync_anim()

    def fail_turn(self, text: str, meta: str = "") -> None:
        msg = self._streaming_message()
        if msg is None:
            msg = {"role": "error", "text": text, "meta": meta, "ts": time.time()}
            self.messages.append(msg)
        else:
            msg.pop("streaming", None)
            msg.update({"role": "error", "text": text, "meta": meta or fmt_clock(time.time()), "ts": time.time()})
        self._mode = "chat"
        self._render()
        self._sync_anim()

    def add_error_message(self, text: str, meta: str = "") -> None:
        self.messages.append({"role": "error", "text": text, "meta": meta, "ts": time.time()})
        self._mode = "chat"
        self._force_bottom = True
        self._render()
        self._sync_anim()

    def scroll_to_bottom(self) -> None:
        self._force_bottom = True
        self._render()

    def _streaming_message(self) -> dict | None:
        for msg in reversed(self.messages):
            if msg.get("role") == "assistant" and msg.get("streaming"):
                return msg
        return None

    # ------------------------------------------------------------------ animation
    def _anim_needed(self) -> bool:
        return self._mode == "loading" or any(m.get("streaming") for m in self.messages)

    def _sync_anim(self) -> None:
        if self._anim_needed():
            if self._anim_timer is None:
                try:
                    self._anim_timer = self.after(110, self._on_anim)
                except tk.TclError:
                    self._anim_timer = None
        elif self._anim_timer is not None:
            try:
                self.after_cancel(self._anim_timer)
            except Exception:
                pass
            self._anim_timer = None

    def _on_anim(self) -> None:
        self._anim_timer = None
        self._anim_phase += 1
        if not self._anim_needed():
            return
        try:
            self._render()
        except tk.TclError:
            return
        try:
            self._anim_timer = self.after(110, self._on_anim)
        except tk.TclError:
            self._anim_timer = None

    def _on_destroy(self, e) -> None:
        if e.widget is self:
            for attr in ("_anim_timer", "_render_after"):
                tid = getattr(self, attr, None)
                if tid is not None:
                    try:
                        self.after_cancel(tid)
                    except Exception:
                        pass
                    setattr(self, attr, None)

    # ------------------------------------------------------------------ events
    def _on_configure(self, _e=None) -> None:
        self._render()

    def _on_wheel(self, e):
        scroll_canvas_by_wheel(self.canvas, e, 64.0)
        return "break"

    def _on_right_click(self, e):
        if self._mode != "chat":
            return
        y = float(self.canvas.canvasy(e.y))
        text = None
        for (y1, y2, mt, role) in self._hits:
            if y1 <= y <= y2 and role in ("user", "assistant", "error"):
                text = mt
                break
        menu = tk.Menu(self, tearoff=0, bg="#121D35", fg=T.TEXT, activebackground="#23436B",
                       activeforeground="#FFFFFF", bd=0, relief="flat", activeborderwidth=0,
                       font=T.ui_font(self, 9))
        if text:
            menu.add_command(label="复制这条消息", command=lambda: self._copy(text, "已复制这条消息"))
            menu.add_separator()
        menu.add_command(label="复制全部对话", command=lambda: self._copy(self.transcript(), "已复制全部对话"))
        try:
            menu.tk_popup(e.x_root, e.y_root)
        finally:
            try:
                menu.grab_release()
            except Exception:
                pass

    def _copy(self, text: str, note: str) -> None:
        try:
            self.clipboard_clear()
            self.clipboard_append(text or "")
        except tk.TclError:
            note = "复制失败：剪贴板不可用"
        if self._on_copy is not None:
            self._on_copy(note)

    def transcript(self) -> str:
        lines: list[str] = []
        for m in self.messages:
            role = m.get("role")
            if role == "user":
                lines.append(f"你：{m.get('text', '')}")
            elif role == "assistant":
                lines.append(f"SurgeMind：{m.get('text', '')}")
            elif role == "error":
                lines.append(f"（错误）{m.get('text', '')}")
            elif role == "notice":
                lines.append(f"—— {m.get('text', '')} ——")
        return "\n\n".join(lines)

    # ------------------------------------------------------------------ render
    def _render(self, stream: bool = False) -> None:
        try:
            self.canvas.winfo_width()
        except tk.TclError:
            return
        W = int(self.canvas.winfo_width() or 0)
        H = int(self.canvas.winfo_height() or 0)
        if W < 40 or H < 40:
            if self._render_after is None:
                try:
                    self._render_after = self.after(60, self._deferred_render)
                except tk.TclError:
                    self._render_after = None
            return
        try:
            yv = self.canvas.yview()
            was_bottom = (yv[1] >= 0.985) or (yv[0] <= 0.0 and yv[1] >= 0.999)
        except tk.TclError:
            was_bottom = True
        force = self._force_bottom
        self._force_bottom = False

        self.canvas.delete("all")
        self._hits = []
        self._chips = []
        try:
            self.canvas.configure(scrollregion=(0, 0, W, H))
        except tk.TclError:
            pass

        if self._mode == "loading":
            self._draw_loading(W, H)
            return
        if self._mode == "error":
            self._draw_error(W, H)
            return
        if self._mode == "empty" or (not self.messages and self._mode != "chat"):
            self._draw_empty(W, H)
            return
        if not self.messages:
            self._draw_empty(W, H)
            return

        self._draw_messages(W)
        if self._banner:
            self._draw_banner(W, self._banner)
        self._finish_scroll(W, H, force or was_bottom)

    def _deferred_render(self) -> None:
        self._render_after = None
        try:
            if self.winfo_exists():
                self._render()
        except tk.TclError:
            pass

    def _finish_scroll(self, W: int, H: int, to_bottom: bool) -> None:
        bbox = self.canvas.bbox("all")
        content_h = float(bbox[3] - bbox[1]) if bbox else float(H)
        total = max(float(H), content_h + 4.0)
        try:
            self.canvas.configure(scrollregion=(0, 0, W, total))
            if to_bottom and content_h > H:
                self.canvas.yview_moveto(1.0)
            elif to_bottom:
                self.canvas.yview_moveto(0.0)
        except tk.TclError:
            pass

    # ------------------------------------------------------------- message draw
    def _draw_messages(self, W: int) -> None:
        pad_x = 26.0
        y = PAD_TOP
        user_max_text = max(150.0, min(540.0, (W - 2 * pad_x) * 0.72 - 2 * PAD_X))
        ai_area = max(180.0, W - 2 * pad_x - AVATAR - AVATAR_GAP)
        ai_max_text = max(150.0, min(600.0, ai_area * 0.86 - 2 * PAD_X))

        for idx, msg in enumerate(self.messages):
            role = msg.get("role", "assistant")
            if role == "notice":
                y = self._draw_notice(msg, W, y)
            elif role == "user":
                y = self._draw_user(msg, W, y, pad_x, user_max_text)
            elif role == "assistant":
                y = self._draw_assistant(msg, W, y, pad_x, ai_max_text)
            elif role == "error":
                y = self._draw_error_msg(msg, W, y, pad_x, ai_max_text)
            else:
                y = self._draw_notice(msg, W, y)
        # bottom breathing room is applied by _finish_scroll (content_h + 4)

    def _draw_notice(self, msg: dict, W: float, y: float) -> float:
        text = str(msg.get("text", ""))
        max_text_w = max(120.0, W - 2 * 40.0 - 50.0)
        lines = wrap_text(text, self.f_small, max_text_w)
        tw = max((self.f_small.measure(ln) for ln in lines), default=10.0)
        bw = min(W - 40.0, tw + 30.0)
        bh = len(lines) * self.small_lh + 12.0
        x1 = (W - bw) / 2.0
        y1 = y + 4.0
        T.round_rect(self.canvas, x1, y1, x1 + bw, y1 + bh, bh / 2.0, fill=T.NOTICE_BG, outline=T.NOTICE_BORDER, width=1)
        ty = y1 + 6.0
        for ln in lines:
            self.canvas.create_text(W / 2.0, ty + self.small_lh / 2.0 - 1, text=ln, fill=T.TEXT_DIM,
                                    font=self.f_small, anchor="center")
            ty += self.small_lh
        return y1 + bh + 16.0

    def _draw_user(self, msg: dict, W: float, y: float, pad_x: float, max_text: float) -> float:
        lines = wrap_text(str(msg.get("text", "")), self.f_body, max_text)
        tw = max((self.f_body.measure(ln) for ln in lines), default=20.0)
        bw = max(54.0, tw + 2 * PAD_X)
        bh = len(lines) * self.line_h + 2 * PAD_Y
        x2 = W - pad_x
        x1 = x2 - bw
        y1 = y
        y2 = y1 + bh
        T.shadow_round_rect(self.canvas, x1, y1, x2, y2, 18.0, fill="#040810", offset=2.0)
        T.round_rect(self.canvas, x1, y1, x2, y2, 18.0, fill=T.USER_BUBBLE, outline=T.USER_BORDER, width=1.2)
        ly = y1 + PAD_Y
        for ln in lines:
            self.canvas.create_text(x1 + PAD_X, ly, text=ln, fill=T.USER_TEXT, font=self.f_body, anchor="nw")
            ly += self.line_h
        meta = fmt_clock(msg.get("ts"))
        if meta:
            self.canvas.create_text(x2 - 2, y2 + 8, text=meta, fill=T.FAINT, font=self.f_small, anchor="ne")
        self._hits.append((y1 - 2, y2 + self.meta_lh + 6, str(msg.get("text", "")), "user"))
        return y2 + 8 + self.meta_lh + 14.0

    def _draw_avatar(self, pad_x: float, y1: float, kind: str = "ai") -> None:
        x1 = pad_x
        cy = y1 + AVATAR / 2.0 + 1
        cx = x1 + AVATAR / 2.0
        if kind == "error":
            T.draw_dot(self.canvas, cx, cy, AVATAR / 2.0, T.ERROR_BUBBLE, T.ERROR_BORDER, 1.3)
            self.canvas.create_text(cx, cy, text="!", fill=T.RED_SOFT, font=self.f_avatar, anchor="center")
        else:
            T.draw_dot(self.canvas, cx, cy, AVATAR / 2.0 + 1.5, "#0A1B33", "")
            T.draw_dot(self.canvas, cx, cy, AVATAR / 2.0, T.AVATAR_BG, T.AVATAR_BORDER, 1.4)
            self.canvas.create_text(cx, cy + 0.5, text="S", fill=T.CYAN, font=self.f_avatar, anchor="center")

    def _draw_assistant(self, msg: dict, W: float, y: float, pad_x: float, max_text: float) -> float:
        streaming = bool(msg.get("streaming"))
        raw_text = str(msg.get("text", ""))
        bx1 = pad_x + AVATAR + AVATAR_GAP
        y1 = y
        self._draw_avatar(pad_x, y1, "ai")
        if streaming and not raw_text.strip():
            dots = "." * (1 + (self._anim_phase % 3))
            placeholder = f"正在组织语言{dots}"
            lines = [placeholder]
            text_color = T.TEXT_DIM
            tw = self.f_body.measure(placeholder)
            bw = tw + 2 * PAD_X
            bh = self.line_h + 2 * PAD_Y
        else:
            lines = wrap_text(raw_text, self.f_body, max_text)
            tw = max((self.f_body.measure(ln) for ln in lines), default=20.0)
            bw = max(56.0, tw + 2 * PAD_X)
            bh = len(lines) * self.line_h + 2 * PAD_Y
            text_color = T.AI_TEXT
        x1 = bx1
        x2 = bx1 + bw
        y2 = y1 + bh
        border = T.mix(T.AI_BORDER, T.CYAN, 0.34) if streaming else T.AI_BORDER
        T.shadow_round_rect(self.canvas, x1, y1, x2, y2, 18.0, fill="#040810", offset=2.0)
        T.round_rect(self.canvas, x1, y1, x2, y2, 18.0, fill=T.AI_BUBBLE, outline=border, width=1.2)
        ly = y1 + PAD_Y
        for ii, ln in enumerate(lines):
            self.canvas.create_text(x1 + PAD_X, ly, text=ln, fill=text_color, font=self.f_body, anchor="nw")
            if streaming and raw_text.strip() and ii == len(lines) - 1:
                cx = x1 + PAD_X + self.f_body.measure(ln) + 3.0
                self.canvas.create_rectangle(cx, ly + 3, cx + 2.2, ly + self.line_h - 6, fill=T.CYAN, outline="")
            ly += self.line_h

        cursor_y = y2
        notice = msg.get("notice")
        if notice:
            nlines = wrap_text(str(notice), self.f_small, max(160.0, min(560.0, ai_area_w := (W - 2 * pad_x - AVATAR - AVATAR_GAP) - 8)))
            cursor_y += 8.0
            for ln in nlines:
                self.canvas.create_text(x1 + 4, cursor_y, text=ln, fill=T.AMBER, font=self.f_small, anchor="nw")
                cursor_y += self.small_lh
            cursor_y -= 2

        meta = str(msg.get("meta") or "")
        if streaming:
            meta = "正在生成…"
        if meta:
            my = cursor_y + 8.0
            mcolor = T.CYAN_SOFT if streaming else T.FAINT
            self.canvas.create_text(x1 + 4, my, text=meta, fill=mcolor, font=self.f_small, anchor="nw")
            cursor_y = my + self.meta_lh - 2

        self._hits.append((y1 - 2, max(y2 + 26, cursor_y + 8), raw_text, "assistant"))
        return cursor_y + 14.0

    def _draw_error_msg(self, msg: dict, W: float, y: float, pad_x: float, max_text: float) -> float:
        bx1 = pad_x + AVATAR + AVATAR_GAP
        y1 = y
        self._draw_avatar(pad_x, y1, "error")
        lines = wrap_text(str(msg.get("text", "")), self.f_body, max_text)
        tw = max((self.f_body.measure(ln) for ln in lines), default=20.0)
        bw = max(56.0, tw + 2 * PAD_X)
        bh = len(lines) * self.line_h + 2 * PAD_Y
        x1, x2, y2 = bx1, bx1 + bw, y1 + bh
        T.shadow_round_rect(self.canvas, x1, y1, x2, y2, 18.0, fill="#040810", offset=2.0)
        T.round_rect(self.canvas, x1, y1, x2, y2, 18.0, fill=T.ERROR_BUBBLE, outline=T.ERROR_BORDER, width=1.2)
        ly = y1 + PAD_Y
        for ln in lines:
            self.canvas.create_text(x1 + PAD_X, ly, text=ln, fill=T.RED_SOFT, font=self.f_body, anchor="nw")
            ly += self.line_h
        meta = str(msg.get("meta") or "")
        if meta:
            self.canvas.create_text(x1 + 4, y2 + 8, text=meta, fill=T.FAINT, font=self.f_small, anchor="nw")
        self._hits.append((y1 - 2, y2 + 26, str(msg.get("text", "")), "error"))
        return y2 + 8 + self.meta_lh + 14.0

    def _draw_banner(self, W: float, text: str) -> None:
        tw = self.f_small.measure(text)
        bw = min(W - 40.0, tw + 44.0)
        bh = 28.0
        x1 = (W - bw) / 2.0
        y1 = 10.0
        T.round_rect(self.canvas, x1, y1, x1 + bw, y1 + bh, 14.0, fill="#10233F", outline="#2B5780", width=1)
        T.draw_dot(self.canvas, x1 + 16, y1 + bh / 2, 3.2, T.CYAN, "")
        self.canvas.create_text(x1 + 26, y1 + bh / 2 + 0.5, text=text, fill=T.CYAN_SOFT, font=self.f_small, anchor="w")

    # ------------------------------------------------------------- full states
    def _draw_empty(self, W: int, H: int) -> None:
        cx = W / 2.0
        avail_h = H
        # vertical composition: icon(112) + gap + title + sub-lines + chips
        top = max(34.0, avail_h * 0.5 - 190.0)
        icon_y = top
        if self._icon_big is not None:
            self.canvas.create_image(cx, icon_y + 64, image=self._icon_big, anchor="center")
        else:
            T.draw_dot(self.canvas, cx, icon_y + 64, 54, "#10233F", T.CYAN, 2)
            self.canvas.create_text(cx, icon_y + 64, text="S", fill=T.CYAN, font=T.brand_font(self, 30, "bold"))
        y = icon_y + 128 + 18
        self.canvas.create_text(cx, y, text="你好，我是 SurgeMind", fill=T.TEXT, font=self.f_title, anchor="n")
        y += 34
        self.canvas.create_text(cx, y, text="涌澜之心", fill=T.CYAN, font=T.ui_font(self, 10, "bold"), anchor="n")
        y += 24
        humanlike_hint = bool(self._mode_hint)
        if humanlike_hint:
            sub1 = "一个在本机运行的对话小搭档：冻结 Qwen3.5-2B + 拟人弦 v2（fast 事实召回 + slow+FiLM + behavior3 prompt），总参数 <3B。"
            sub2 = "我是本地程序，不是真人；拟人弦状态只作软偏置/调制，不代表真实情绪或意识；拟人效果未被证明（未人评），仍可能记错或答非所问。当前自用实验版未启用安全护栏/内容限制，后续开发者可按需加回。"
            sub3 = "对话与拟人弦状态保存在本机；关闭窗口时会保存并校验参数哈希。"
        else:
            sub1 = "一个在本机运行的对话小搭档：冻结 Qwen3.5-2B + 128-token 涨落场，总参数 <3B。"
            sub2 = "我是本地程序，不是真人；场状态只作 soft-prefix 软偏置，不代表真实情绪或意识，也不宣称读出控制已成功。当前自用实验版未启用安全护栏/内容限制。"
            sub3 = "对话与场状态保存在本机；关闭窗口时会保存并校验参数哈希。"
        for s, color in ((sub1, T.TEXT_DIM), (sub2, T.MUTED), (sub3, T.MUTED)):
            for ln in wrap_text(s, self.f_sub, min(600.0, W - 96.0)):
                self.canvas.create_text(cx, y, text=ln, fill=color, font=self.f_sub, anchor="n")
                y += self.f_sub.metrics("linespace") + 5
            y += 2
        if self._mode_hint:
            y += 4
            for ln in wrap_text(self._mode_hint, self.f_small, min(620.0, W - 90.0)):
                self.canvas.create_text(cx, y, text=ln, fill="#BCA9FF", font=self.f_small, anchor="n")
                y += self.small_lh
        y += 12
        self.canvas.create_text(cx, y, text="试试这样开场", fill=T.FAINT, font=self.f_small, anchor="n")
        y += 24
        chips = self._suggestions or [
            "今天有点累，想随便聊聊",
            "帮我把今天的思绪理一理",
            "讲个轻松的小故事吧",
        ]
        # lay out chips in centred rows
        rows: list[list[tuple[str, float]]] = []
        cur_row: list[tuple[str, float]] = []
        cur_w = 0.0
        max_row_w = min(640.0, W - 80.0)
        gap = 10.0
        for text in chips:
            w = self.f_chip.measure(text) + 32.0
            if cur_row and cur_w + gap + w > max_row_w:
                rows.append(cur_row)
                cur_row, cur_w = [], 0.0
            cur_w += (gap if cur_row else 0.0) + w
            cur_row.append((text, w))
        if cur_row:
            rows.append(cur_row)
        for row in rows:
            row_w = sum(w for _, w in row) + gap * (len(row) - 1)
            x = cx - row_w / 2.0
            for (text, w) in row:
                y1 = y
                tag = f"chip{len(self._chips)}"
                rect = T.round_rect(self.canvas, x, y1, x + w, y1 + 34, 17.0, fill="#0E1B34", outline="#263C64",
                                    width=1, tags=(tag,))
                txt = self.canvas.create_text(x + w / 2.0, y1 + 17.5, text=text, fill="#C3D5F4", font=self.f_chip,
                                              anchor="center", tags=(tag,))
                self._chips.append({"tag": tag, "text": text, "rect": rect, "txt": txt, "w": w, "x": x, "y1": y1})
                x += w + gap
            y += 34 + 12
        self._bind_chips()
        sub_hint = "也可以直接在下方输入；Enter 发送，Shift+Enter 换行。"
        self.canvas.create_text(cx, min(H - 22.0, y + 6), text=sub_hint, fill=T.FAINT, font=self.f_small, anchor="n")

    def _bind_chips(self) -> None:
        for chip in self._chips:
            tag = chip["tag"]
            text = chip["text"]

            def _click(_e, t=text):
                if self._on_suggestion is not None:
                    self._on_suggestion(t)
                return "break"

            def _enter(_e, c=chip):
                try:
                    self.canvas.itemconfigure(c["rect"], fill="#162B4B", outline="#3C6E96")
                    self.canvas.itemconfigure(c["txt"], fill="#E4F4FF")
                except tk.TclError:
                    pass

            def _leave(_e, c=chip):
                try:
                    self.canvas.itemconfigure(c["rect"], fill="#0E1B34", outline="#263C64")
                    self.canvas.itemconfigure(c["txt"], fill="#C3D5F4")
                except tk.TclError:
                    pass

            self.canvas.tag_bind(tag, "<Button-1>", _click)
            self.canvas.tag_bind(tag, "<Enter>", _enter)
            self.canvas.tag_bind(tag, "<Leave>", _leave)

    def _draw_loading(self, W: int, H: int) -> None:
        cw = min(620.0, W - 48.0)
        ch = 252.0
        x0 = (W - cw) / 2.0
        y0 = max(26.0, (H - ch) / 2.0 - 26.0)
        T.shadow_round_rect(self.canvas, x0, y0, x0 + cw, y0 + ch, 26.0, fill="#040810", offset=3.0)
        T.round_rect(self.canvas, x0, y0, x0 + cw, y0 + ch, 26.0, fill="#0B1529", outline="#22345A", width=1.2)
        cx = W / 2.0
        ring_cy = y0 + 66.0
        # ring track + rotating arc around the app icon
        rr = 44.0
        self.canvas.create_oval(cx - rr, ring_cy - rr, cx + rr, ring_cy + rr, outline="#1A2C4C", width=3)
        start = (self._anim_phase * 26) % 360
        self.canvas.create_arc(cx - rr, ring_cy - rr, cx + rr, ring_cy + rr, start=start, extent=86,
                               style="arc", outline=T.CYAN, width=3.4)
        if self._icon_small is not None:
            self.canvas.create_image(cx, ring_cy, image=self._icon_small, anchor="center")
        else:
            T.draw_dot(self.canvas, cx, ring_cy, 26, "#10233F", T.CYAN, 2)
            self.canvas.create_text(cx, ring_cy, text="S", fill=T.CYAN, font=T.brand_font(self, 18, "bold"))
        self.canvas.create_text(cx, y0 + 128, text="正在唤醒本地引擎…", fill=T.TEXT, font=self.f_card_title, anchor="n")
        # latest engine progress line (up to 2 lines)
        plines = wrap_text(self._loading_text, self.f_small, cw - 76.0)[:2]
        py = y0 + 162.0
        for ln in plines:
            self.canvas.create_text(cx, py, text=ln, fill=T.CYAN_SOFT, font=self.f_small, anchor="n")
            py += self.small_lh
        # indeterminate bar
        bw = cw - 100.0
        bx1 = cx - bw / 2.0
        by = y0 + 198.0
        T.round_rect(self.canvas, bx1, by, bx1 + bw, by + 5.0, 2.5, fill="#152540", outline="")
        seg = 76.0
        travel = max(1.0, bw - seg)
        phase = (self._anim_phase % 36) / 36.0
        # ping-pong motion
        pos = phase * 2.0 if phase < 0.5 else (1.0 - phase) * 2.0
        T.round_rect(self.canvas, bx1 + pos * travel, by, bx1 + pos * travel + seg, by + 5.0, 2.5, fill=T.CYAN, outline="")
        self.canvas.create_text(cx, y0 + 218.0, text=self._loading_detail, fill=T.MUTED, font=self.f_small, anchor="n")

    def _draw_error(self, W: int, H: int) -> None:
        info = self._error or {}
        title = str(info.get("title") or "引擎没有启动成功")
        message = str(info.get("message") or "未知错误")
        hint = str(info.get("hint") or "")
        raw = str(info.get("raw") or "")
        cw = min(660.0, W - 48.0)
        inner = cw - 64.0
        mlines = wrap_text(message, self.f_sub, inner)[:5]
        hlines = wrap_text(hint, self.f_small, inner)[:4] if hint else []
        rlines = wrap_text(raw, self.f_mono, inner)[:3] if raw else []
        ch = 108.0 + len(mlines) * (self.f_sub.metrics("linespace") + 5) + 12.0
        if hlines:
            ch += len(hlines) * self.small_lh + 12.0
        if rlines:
            ch += len(rlines) * (self.f_mono.metrics("linespace") + 3) + 16.0
        ch += 62.0
        x0 = (W - cw) / 2.0
        y0 = max(22.0, (H - ch) / 2.0 - 20.0)
        T.shadow_round_rect(self.canvas, x0, y0, x0 + cw, y0 + ch, 26.0, fill="#040810", offset=3.0)
        T.round_rect(self.canvas, x0, y0, x0 + cw, y0 + ch, 26.0, fill="#100F1D", outline="#4A2A3B", width=1.2)
        # warning badge
        bx, by = x0 + 36.0, y0 + 38.0
        T.draw_dot(self.canvas, bx, by, 15.0, "#331824", "#7A3A4C", 1.4)
        self.canvas.create_text(bx, by + 0.5, text="!", fill=T.RED_SOFT, font=T.ui_font(self, 13, "bold"), anchor="center")
        self.canvas.create_text(x0 + 62.0, y0 + 28.0, text=title, fill=T.TEXT, font=self.f_card_title, anchor="nw")
        y = y0 + 62.0
        for ln in mlines:
            self.canvas.create_text(x0 + 32.0, y, text=ln, fill="#FFDDE4", font=self.f_sub, anchor="nw")
            y += self.f_sub.metrics("linespace") + 5
        y += 10.0
        for ln in hlines:
            self.canvas.create_text(x0 + 32.0, y, text=ln, fill=T.TEXT_DIM, font=self.f_small, anchor="nw")
            y += self.small_lh
        if rlines:
            y += 6.0
            for ln in rlines:
                self.canvas.create_text(x0 + 32.0, y, text=ln, fill=T.FAINT, font=self.f_mono, anchor="nw")
                y += self.f_mono.metrics("linespace") + 3
        # retry button
        bw, bh = 132.0, 38.0
        bx1 = (W - bw) / 2.0
        by1 = y0 + ch - bh - 18.0
        retry_tag = "retry_btn"
        T.round_rect(self.canvas, bx1, by1, bx1 + bw, by1 + bh, 19.0, fill=T.CYAN, outline="", tags=(retry_tag,))
        self.canvas.create_text(bx1 + bw / 2.0, by1 + bh / 2.0 + 0.5, text="重试加载", fill="#03151F",
                                font=T.ui_font(self, 10, "bold"), tags=(retry_tag,))

        def _click(_e):
            if self._on_retry is not None:
                self._on_retry()
            return "break"

        def _enter(_e):
            try:
                self.canvas.itemconfigure(retry_tag, fill=T.CYAN_SOFT)
            except tk.TclError:
                pass

        def _leave(_e):
            try:
                self.canvas.itemconfigure(retry_tag, fill=T.CYAN)
            except tk.TclError:
                pass

        self.canvas.tag_bind(retry_tag, "<Button-1>", _click)
        self.canvas.tag_bind(retry_tag, "<Enter>", _enter)
        self.canvas.tag_bind(retry_tag, "<Leave>", _leave)
        try:
            self.canvas.configure(cursor="hand2")
        except tk.TclError:
            pass
