"""Collapsible right-hand status panel: profile, conversation, field, budget, guard, latency."""
from __future__ import annotations

import tkinter as tk
from datetime import datetime
from typing import Any

from . import engine_bridge as eb
from . import theme as T
from .config_store import PROFILE_LABELS
from .widgets import RoundButton, ScrollFrame

TENDENCY_ZH = [
    ("approach", "靠近"), ("avoid", "回避"), ("proactive", "主动"),
    ("quiet", "安静"), ("close", "亲近"), ("alert", "警觉"),
]
STOP_REASON_ZH = {
    "sentence_boundary": "句界软停",
    "max_new_tokens": "达到上限",
    "eos": "自然结束",
    "mock": "MOCK 占位",
}
CARD_BG = "#0D1629"
CARD_BORDER = "#1B2947"
PANEL_BG = "#090F1E"


def _fmt_int(n: Any) -> str:
    try:
        return f"{int(n):,}"
    except Exception:
        return "—"


def _fmt_billion(n: Any) -> str:
    try:
        return f"{float(n) / 1e9:.3f}B"
    except Exception:
        return "—"


def _short_hex(value: Any, n: int = 16) -> str:
    if not value:
        return "—"
    s = str(value)
    return s if len(s) <= n else s[:n] + "…"


def _fmt_num(value: Any, digits: int = 2) -> str:
    try:
        if value is None:
            return "—"
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


class StatusPanel(tk.Frame):
    def __init__(self, parent, on_collapse=None, *, width: int = 338, mode_kind: str = "classic",
                 realtime: bool = False):
        super().__init__(parent, bg=PANEL_BG, width=width)
        self.pack_propagate(False)
        self._on_collapse = on_collapse
        self._v: dict[str, tk.Label] = {}
        self._titles: dict[str, tk.Label] = {}
        self._bar: tk.Canvas | None = None
        self._bar_frac = 0.0
        self._bar_over = False
        self._rt_app_ticks = 0
        self._rt_tick_ms = 0.0

        # divider on the left edge
        tk.Frame(self, bg=T.BORDER_SOFT, width=1).pack(side="left", fill="y")
        body = tk.Frame(self, bg=PANEL_BG)
        body.pack(side="left", fill="both", expand=True)

        header = tk.Frame(body, bg=PANEL_BG)
        header.pack(fill="x", padx=16, pady=(14, 6))
        tk.Label(header, text="运行状态", bg=PANEL_BG, fg=T.TEXT, font=T.ui_font(self, 11, "bold")).pack(side="left")
        tk.Label(header, text="  · 实时", bg=PANEL_BG, fg=T.FAINT, font=T.ui_font(self, 8)).pack(side="left", pady=(2, 0))
        if on_collapse is not None:
            RoundButton(header, "收起 ›", command=on_collapse, kind="soft", width=72, height=26,
                        font=T.ui_font(self, 9), padx=8).pack(side="right")

        self.scroll = ScrollFrame(body, bg=PANEL_BG)
        self.scroll.pack(fill="both", expand=True)
        inner = self.scroll.inner
        inner.configure(padx=0, pady=0)

        if mode_kind == "humanlike":
            # Humanlike v2 is the default product mode: put its status card first so
            # mode / fallback / fast recall / c / FiLM / timing are visible without scrolling.
            self._build_humanlike_card(inner, realtime=bool(realtime))
            if realtime:
                self._build_selftalk_card(inner)
            self._build_engine_card(inner)
        else:
            self._build_engine_card(inner)
            self._build_humanlike_card(inner)
        self._build_field_card(inner)
        self._build_readout_card(inner)
        self._build_budget_card(inner)
        self._build_guard_card(inner)
        self._build_last_card(inner)
        self._build_files_card(inner)
        tk.Frame(inner, bg=PANEL_BG, height=16).pack(fill="x")

    # ------------------------------------------------------------------ building
    def _card(self, parent, title: str, key: str | None = None):
        card = tk.Frame(parent, bg=CARD_BG, highlightbackground=CARD_BORDER, highlightthickness=1,
                        padx=13, pady=10)
        card.pack(fill="x", padx=12, pady=(8, 0))
        head = tk.Frame(card, bg=CARD_BG)
        head.pack(fill="x", pady=(0, 5))
        tk.Label(head, text="▎", bg=CARD_BG, fg=T.CYAN, font=T.ui_font(self, 9, "bold")).pack(side="left")
        lbl = tk.Label(head, text=title, bg=CARD_BG, fg="#9FB4D8", font=T.ui_font(self, 9, "bold"))
        lbl.pack(side="left")
        if key:
            self._titles[key] = lbl
        return card

    def _kv(self, card, label: str, key: str, *, color: str = T.TEXT, mono: bool = False,
            wrap: int | None = None, small: bool = False):
        font = (T.mono_font(self, 8) if mono else T.ui_font(self, 8 if small else 9))
        if wrap is None:
            row = tk.Frame(card, bg=CARD_BG)
            row.pack(fill="x", pady=1.5)
            tk.Label(row, text=label, bg=CARD_BG, fg=T.MUTED, font=T.ui_font(self, 9), anchor="w").pack(side="left")
            val = tk.Label(row, text="—", bg=CARD_BG, fg=color, font=font, anchor="e", justify="right")
            val.pack(side="right", padx=(8, 0))
            self._v[key] = val
            return val
        tk.Label(card, text=label, bg=CARD_BG, fg=T.MUTED, font=T.ui_font(self, 8), anchor="w").pack(
            fill="x", pady=(4, 0))
        val = tk.Label(card, text="—", bg=CARD_BG, fg=color, font=font, anchor="w", justify="left",
                       wraplength=wrap)
        val.pack(fill="x", pady=(1, 0))
        self._v[key] = val
        return val

    def _build_engine_card(self, parent):
        card = self._card(parent, "会话与引擎")
        self._kv(card, "状态", "status", color=T.CYAN)
        self._kv(card, "档位", "profile", color=T.VIOLET_SOFT)
        self._kv(card, "会话", "conv", mono=True)
        self._kv(card, "轮数", "turns")
        self._kv(card, "运行模式", "mode", wrap=272, small=True)
        self._kv(card, "启动", "startup", wrap=272, small=True)
        self._kv(card, "参数哈希（前）", "hash_before", mono=True, wrap=272, small=True)

    def _build_selftalk_card(self, parent):
        card = self._card(parent, "弦·独白（自言自语 / 主动开口）", key="selftalk")
        self._kv(card, "self_talk 状态", "st_status", color="#9DF2C8", wrap=272, small=True)
        self._kv(card, "最近独白（1–3 条）", "st_recent", color="#C9F2FF", wrap=272, small=True)
        self._kv(card, "独白计数 / 回写", "st_count", color=T.TEXT_SOFT, wrap=272, small=True)
        self._kv(card, "边界", "st_note", color=T.FAINT, wrap=272, small=True)

    def _build_field_card(self, parent):
        card = self._card(parent, "涨落场", key="field")
        self._kv(card, "后端", "field_backend", wrap=272, small=True)
        self._kv(card, "场 t / 状态 SHA", "field_t", mono=True)
        self._kv(card, "最近 top tokens", "top_tokens", color="#8FEAFF", wrap=272)
        self._kv(card, "最近命中", "matches", color=T.TEXT_SOFT, wrap=272, small=True)
        self._kv(card, "软 p_speak（仅参考）", "speak_p", color=T.TEXT_SOFT, wrap=272, small=True)
        self._kv(card, "行为倾向读数", "tendencies", color=T.TEXT_SOFT, wrap=272, small=True)
        self._kv(card, "备注", "field_note", color=T.FAINT, wrap=272, small=True)

    def _build_humanlike_card(self, parent, realtime: bool = False):
        if realtime:
            card = self._card(parent, "拟人弦·实时（纯弦上下文）", key="humanlike")
            self._kv(card, "模式 / 纯弦上下文", "hl_mode", color="#D7C8FF", wrap=272, small=True)
            self._kv(card, "是否回退", "hl_fallback", color=T.TEXT_SOFT, wrap=272, small=True)
            self._kv(card, "快弦（P1 涨落）", "hl_rt_fast", color="#A9E8FF", wrap=272, small=True)
            self._kv(card, "慢弦（slow 状态 / β_eff）", "hl_rt_slow", color="#D7C8FF", wrap=272, small=True)
            self._kv(card, "slow_mod（6 值）", "hl_rt_mod", color=T.TEXT_SOFT, wrap=272, small=True)
            self._kv(card, "闭环 / 回写", "hl_rt_loop", color="#9DF2C8", wrap=272, small=True)
            self._kv(card, "实时 tick", "hl_rt_ticks", color=T.TEXT_SOFT, wrap=272, small=True)
            self._kv(card, "fast 召回 / 门控", "hl_rt_gate", color=T.TEXT_SOFT, wrap=272, small=True)
            self._kv(card, "FiLM 语气 / c·z", "hl_film", color=T.TEXT_SOFT, wrap=272, small=True)
            self._kv(card, "耗时拆分", "hl_timing", color=T.TEXT_SOFT, wrap=272, small=True)
            self._kv(card, "独白 / 主动开口", "hl_st_brief", color="#9DF2C8", wrap=272, small=True)
            self._kv(card, "边界", "hl_note", color=T.FAINT, wrap=272, small=True)
            return
        card = self._card(parent, "拟人弦 v2（拟人模式）", key="humanlike")
        self._kv(card, "模式", "hl_mode", color="#D7C8FF", wrap=272, small=True)
        self._kv(card, "是否回退", "hl_fallback", color=T.TEXT_SOFT, wrap=272, small=True)
        self._kv(card, "fast 召回", "hl_fast", color=T.TEXT_SOFT, wrap=272, small=True)
        self._kv(card, "召回事实", "hl_facts", color="#8FEAFF", wrap=272, small=True)
        self._kv(card, "slow c / z", "hl_slow", color=T.TEXT_SOFT, wrap=272, small=True)
        self._kv(card, "FiLM 语气调制", "hl_film", color=T.TEXT_SOFT, wrap=272, small=True)
        self._kv(card, "生成参数", "hl_gen", color=T.TEXT_SOFT, wrap=272, small=True)
        self._kv(card, "耗时拆分", "hl_timing", color=T.TEXT_SOFT, wrap=272, small=True)
        self._kv(card, "边界", "hl_note", color=T.FAINT, wrap=272, small=True)

    def _build_readout_card(self, parent):
        card = self._card(parent, "读出与当前旋钮", key="readout")
        self._kv(card, "读出", "readout_mode", wrap=272, small=True)
        self._kv(card, "最近 soft-prefix 场词", "prefix_tokens", color="#B9C9FF", wrap=272, small=True)
        self._kv(card, "当前生效旋钮", "knobs", color=T.TEXT_SOFT, wrap=272, small=True)
        self._kv(card, "备注", "readout_note", color=T.FAINT, wrap=272, small=True)

    def _build_budget_card(self, parent):
        card = self._card(parent, "参数预算 < 3B")
        self._kv(card, "保守总参数 / 上限", "budget_total", color=T.CYAN_SOFT)
        self._bar = tk.Canvas(card, height=10, bg=CARD_BG, highlightthickness=0, bd=0, takefocus=0)
        self._bar.pack(fill="x", pady=(4, 4))
        self._bar.bind("<Configure>", lambda _e: self._draw_bar())
        self._kv(card, "明细", "budget_detail", color=T.TEXT_SOFT, wrap=272, small=True)
        self._kv(card, "余量", "budget_headroom", color=T.TEXT_SOFT, small=True)
        self._kv(card, "结论", "budget_status", color=T.GREEN)
        self._kv(card, "备注", "budget_note", color=T.FAINT, wrap=272, small=True)

    def _build_guard_card(self, parent):
        card = self._card(parent, "无梯度守卫")
        self._kv(card, "状态", "guard_status", color=T.GREEN)
        self._kv(card, "被拦截的禁用调用", "guard_blocks", wrap=272, small=True)
        self._kv(card, "模型调用跟踪", "guard_calls", wrap=272, small=True)
        self._kv(card, "备注", "guard_note", color=T.FAINT, wrap=272, small=True)

    def _build_last_card(self, parent):
        card = self._card(parent, "最近一轮")
        self._kv(card, "首字 / 总耗时", "lat_first")
        self._kv(card, "生成", "lat_tokens", wrap=272, small=True)
        self._kv(card, "上下文", "lat_context", wrap=272, small=True)
        self._kv(card, "停止原因 / 耗时拆分", "lat_stop", wrap=272, small=True)
        self._kv(card, "显存", "lat_vram", color=T.TEXT_SOFT, wrap=272, small=True)
        self._kv(card, "安全守卫", "safety", color=T.TEXT_SOFT, wrap=272, small=True)

    def _build_files_card(self, parent):
        card = self._card(parent, "文件与边界")
        self._kv(card, "状态目录", "state_dir", mono=True, wrap=272, small=True)
        self._kv(card, "运行日志", "log_path", mono=True, wrap=272, small=True)
        self._kv(card, "边界说明", "boundary", color=T.TEXT_DIM, wrap=272, small=True)

    def _draw_bar(self):
        if self._bar is None:
            return
        try:
            self._bar.delete("all")
            w = int(self._bar.winfo_width() or 0)
            h = 10
            if w < 10:
                return
            T.round_rect(self._bar, 0, 2, w, h - 1, 4.0, fill="#17243E", outline="")
            frac = max(0.0, min(1.0, self._bar_frac))
            fill_w = max(6.0, (w - 2) * frac)
            color = T.RED if self._bar_over else T.CYAN
            T.round_rect(self._bar, 0, 2, fill_w, h - 1, 4.0, fill=color, outline="")
        except tk.TclError:
            pass

    # ------------------------------------------------------------------ updater
    def _set(self, key: str, text: str, color: str | None = None) -> None:
        w = self._v.get(key)
        if w is None:
            return
        try:
            w.configure(text=text)
            if color is not None:
                w.configure(fg=color)
        except tk.TclError:
            pass

    def show_loading(self, meta: dict | None, text: str = "正在加载引擎…") -> None:
        meta = meta or {}
        hl_meta = meta.get("humanlike") if isinstance(meta.get("humanlike"), dict) else {}
        mode_kind = "humanlike" if hl_meta.get("enabled") else ("string" if (meta.get("string_core") or {}).get("enabled") else "classic")
        rt_meta = meta.get("realtime") if isinstance(meta.get("realtime"), dict) else (hl_meta.get("realtime") if isinstance(hl_meta.get("realtime"), dict) else {})
        realtime = bool(rt_meta.get("enabled")) and mode_kind == "humanlike"
        self._set("status", f"◌ {text}", T.CYAN_SOFT)
        prof = meta.get("profile") or "product"
        self._set("profile", f"{prof} · {PROFILE_LABELS.get(prof, prof)}", T.VIOLET_SOFT)
        self._set("conv", str(meta.get("conversation_id") or "—"))
        self._set("turns", "—")
        if realtime:
            mode = ("拟人弦·实时（纯弦上下文）· MOCK 占位（不加载 Qwen；快慢弦 tick 真实演进；FiLM 不生效）" if meta.get("mock")
                    else "拟人弦·实时（纯弦上下文）· 真实 Qwen + 快慢弦实时涨落 + fast 门控 + slow+FiLM")
        elif mode_kind == "humanlike":
            mode = ("拟人弦 v2 · MOCK 占位（不加载 Qwen；fast 尽力召回，FiLM 不生效）" if meta.get("mock")
                    else "拟人弦 v2 · 真实 Qwen + fast 召回 + slow+FiLM（单实例冻结）")
        else:
            mode = "MOCK 离线演示（不加载 Qwen）" if meta.get("mock") else "真实 Qwen 生成（冻结权重）"
        self._set("mode", mode, T.AMBER if meta.get("mock") else T.TEXT)
        self._set("startup", "等待引擎就绪…")
        for key in ("hash_before", "field_backend", "field_t", "top_tokens", "matches", "speak_p", "tendencies",
                    "readout_mode", "prefix_tokens", "knobs", "budget_total", "budget_detail", "budget_headroom",
                    "budget_status", "guard_status", "guard_blocks", "guard_calls", "lat_first", "lat_tokens",
                    "lat_context", "lat_stop", "lat_vram", "safety", "log_path",
                    "hl_fallback", "hl_fast", "hl_facts", "hl_slow", "hl_film", "hl_gen", "hl_timing",
                    "hl_rt_fast", "hl_rt_slow", "hl_rt_mod", "hl_rt_loop", "hl_rt_ticks", "hl_rt_gate", "hl_rt_ctx",
                    "st_status", "st_recent", "st_count", "hl_st_brief"):
            self._set(key, "—")
        self._bar_frac = 0.0
        self._bar_over = False
        self._draw_bar()
        self._set("state_dir", str(meta.get("state_dir") or "—"))
        self._set("boundary", self._boundary_text())
        self._set("field_note", "p_speak 只写日志/展示，不决定是否回复；倾向为手工特征读数，不是真实情绪。")
        self._set("readout_note", "零训练 soft-prefix baseline；控制效果未被证明。")
        self._set("budget_note", "按完整官方 checkpoint 保守计；MOCK 不加载权重。")
        self._set("guard_note", "运行时只推理：禁止 backward / autograd.grad / optimizer.step；退出时校验参数哈希。")
        self._set("knobs", self._format_knobs(meta.get("knobs") or {}), T.TEXT_SOFT)
        self._set_titles(mode_kind, realtime=realtime)
        if realtime:
            tick_ms = rt_meta.get("tick_ms") or 500
            self._set("hl_mode", f"拟人弦·实时（纯弦上下文）· 正在加载快慢弦 / 实时调度 {tick_ms}ms…", "#D7C8FF")
            self._set("hl_fallback", "—（引擎就绪后显示）", T.MUTED)
            for k in ("hl_rt_fast", "hl_rt_slow", "hl_rt_mod", "hl_rt_loop", "hl_rt_ticks", "hl_rt_gate", "hl_film", "hl_timing"):
                self._set(k, "等待引擎就绪…" if k == "hl_rt_fast" else "—", T.MUTED)
            self._set("st_status", "正在加载弦·独白（self_talk 默认 both：独白区 + 按概率主动开口）…", T.MUTED)
            self._set("st_recent", "—（引擎就绪后显示）", T.MUTED)
            self._set("st_count", "—", T.MUTED)
            self._set("st_note", "弦·独白/主动开口是机制演示与实验（后台弦触发→候选→单 Qwen 生成，不加载第二 Qwen）；不代表真实意识/情绪/真人，可能不贴题或重复；不宣称稳定拟人。独白命中 chat 时作为助手气泡并写历史，inner 只进独白区；--self-talk-mode off 可关闭。", T.FAINT)
            self._set("hl_note", "拟人弦·实时：快慢两根弦后台实时涨落（不调 Qwen、不写 history、不自言自语）；纯弦上下文 = 仅静态 system + 【记忆】召回块 + 当前句（不放最近原文）。机制可视化 ≠ 人评/像人；slow+FiLM 仅边界信号、未人评；fast 召回实验性；不宣称已记住/真实情绪。", T.FAINT)
        elif mode_kind == "humanlike":
            self._set("hl_mode", "拟人弦 v2 · 正在加载模块（fast 召回 / slow+FiLM / 拟人 prompt）…", "#D7C8FF")
            self._set("hl_fallback", "—（引擎就绪后显示）", T.MUTED)
            self._set("hl_fast", "等待引擎就绪…", T.MUTED)
            self._set("hl_facts", "—")
            self._set("hl_slow", "—", T.MUTED)
            self._set("hl_film", "—", T.MUTED)
            self._set("hl_gen", "—", T.MUTED)
            self._set("hl_timing", "—", T.MUTED)
            self._set("hl_note", "拟人弦 v2 = fast 事实召回（实验性）+ slow+FiLM 语气调制（仅边界信号、未人评）+ behavior3 系拟人 prompt；不宣称已记住/稳定拟人/真实情绪。", T.FAINT)
        else:
            self._set_humanlike_inactive(mode_kind)

    def show_error(self, meta: dict | None, info: dict | None = None) -> None:
        meta = meta or {}
        info = info or {}
        hl_meta = meta.get("humanlike") if isinstance(meta.get("humanlike"), dict) else {}
        mode_kind = "humanlike" if hl_meta.get("enabled") else ("string" if (meta.get("string_core") or {}).get("enabled") else "classic")
        rt_meta = meta.get("realtime") if isinstance(meta.get("realtime"), dict) else (hl_meta.get("realtime") if isinstance(hl_meta.get("realtime"), dict) else {})
        realtime = bool(rt_meta.get("enabled")) and mode_kind == "humanlike"
        self._set("status", "● 启动失败", T.RED)
        prof = (meta.get("profile") or "product")
        self._set("profile", f"{prof} · {PROFILE_LABELS.get(prof, prof)}", T.VIOLET_SOFT)
        self._set("conv", str(meta.get("conversation_id") or "—"))
        self._set("mode", ("未启动（拟人弦·实时加载失败）" if realtime else "未启动（拟人弦 v2 加载失败）") if mode_kind == "humanlike" else "未启动", T.RED_SOFT)
        self._set("startup", str(info.get("title") or "引擎启动失败"), T.RED_SOFT)
        self._set("state_dir", str(meta.get("state_dir") or "—"))
        self._set("boundary", self._boundary_text())
        self._set_titles(mode_kind, realtime=realtime)
        if realtime:
            self._set("hl_mode", "未启动（拟人弦·实时加载失败；详见错误卡片/日志）", T.RED_SOFT)
            for k in ("hl_fallback", "hl_rt_fast", "hl_rt_slow", "hl_rt_mod", "hl_rt_loop", "hl_rt_ticks", "hl_rt_gate",
                      "hl_film", "hl_timing", "st_status", "st_recent", "st_count", "hl_st_brief"):
                self._set(k, "—", T.MUTED)
            self._set("hl_note", "拟人弦·实时需要 product 引擎支持 --humanlike-realtime；可先用 start_surgemind_hybrid.bat（旧 hybrid）、start_surgemind_classic.bat 或 start_surgemind_string.bat。", T.FAINT)
            return
        if mode_kind == "humanlike":
            self._set("hl_mode", "未启动（拟人弦 v2 加载失败；详见错误卡片/日志）", T.RED_SOFT)
            for k in ("hl_fallback", "hl_fast", "hl_facts", "hl_slow", "hl_film", "hl_gen", "hl_timing"):
                self._set(k, "—", T.MUTED)
            self._set("hl_note", "拟人弦 v2 需要 product 引擎支持 --humanlike；可先用经典入口 start_surgemind_classic.bat 或 start_surgemind_string.bat。", T.FAINT)
        else:
            self._set_humanlike_inactive(mode_kind)

    # ------------------------------------------------------------------ humanlike v2 helpers
    def _set_titles(self, mode_kind: str, realtime: bool = False) -> None:
        try:
            if "humanlike" in self._titles:
                self._titles["humanlike"].configure(
                    text="拟人弦·实时（纯弦上下文）" if (mode_kind == "humanlike" and realtime) else "拟人弦 v2（拟人模式）")
            if "field" in self._titles:
                self._titles["field"].configure(text=("拟人弦·实时 · 快弦 / 门控" if realtime else "拟人弦 v2 · fast 召回") if mode_kind == "humanlike" else "涨落场")
            if "readout" in self._titles:
                self._titles["readout"].configure(text=("拟人弦·实时 · 慢弦 / 闭环 / 耗时" if realtime else "拟人弦 v2 · slow+FiLM 与耗时") if mode_kind == "humanlike" else "读出与当前旋钮")
        except tk.TclError:
            pass

    def _set_humanlike_inactive(self, mode_kind: str) -> None:
        if mode_kind == "string":
            self._set("hl_mode", "未启用（当前：旧弦实验模式；fast/slow/behavior 走旧 soft-prefix 路径）", T.TEXT_SOFT)
        else:
            self._set("hl_mode", "未启用（当前：经典模式 history+field，128-token 涨落场）", T.TEXT_SOFT)
        for k in ("hl_fallback", "hl_fast", "hl_facts", "hl_slow", "hl_film", "hl_gen", "hl_timing",
                  "hl_rt_fast", "hl_rt_slow", "hl_rt_mod", "hl_rt_loop", "hl_rt_ticks", "hl_rt_gate", "hl_rt_ctx"):
            self._set(k, "—（仅拟人弦 v2 启用时显示）", T.MUTED)
        self._set("hl_note", "拟人弦 v2 是默认新档；旧模式仍保留：经典 start_surgemind_classic.bat，旧弦 start_surgemind_string.bat。", T.FAINT)

    def _update_realtime_card(self, hl: dict, rt: dict, state: dict, startup: dict, last: dict | None,
                              mock: bool) -> None:
        """Render 拟人弦·实时（纯弦上下文）: fast/slow strings, slow_mod, closed loop, gate, FiLM, ticks."""
        last = last or {}
        fast = rt.get("fast") if isinstance(rt.get("fast"), dict) else {}
        slow = rt.get("slow") if isinstance(rt.get("slow"), dict) else {}
        ticks = rt.get("ticks") if isinstance(rt.get("ticks"), dict) else {}
        gate = rt.get("gate") if isinstance(rt.get("gate"), dict) else {}
        coupled = rt.get("coupled") if isinstance(rt.get("coupled"), dict) else {}
        loop = eb.extract_loop(rt)
        sf = hl.get("slow_film") if isinstance(hl.get("slow_film"), dict) else {}
        gen = hl.get("generation") if isinstance(hl.get("generation"), dict) else {}
        fast_hl = hl.get("fast") if isinstance(hl.get("fast"), dict) else {}
        ctx = last.get("context") or {}
        hl_state = state.get("humanlike") if isinstance(state.get("humanlike"), dict) else {}

        profile = hl.get("profile") or hl_state.get("profile") or "balanced"
        prompt_style = hl.get("prompt_style") or "behavior3"
        raw_hist = rt.get("raw_history_in_prompt")
        if raw_hist is None:
            raw_hist = hl.get("raw_history_in_prompt")
        if raw_hist is None:
            raw_hist = ctx.get("raw_history_in_prompt")
        recent_used = rt.get("recent_turns_used")
        if recent_used is None:
            recent_used = hl.get("recent_turns_used")
        raw_s = "false" if raw_hist is False else ("true" if raw_hist is True else "—")

        # --- mode / pure-string context
        mbits = ["拟人弦·实时（纯弦上下文）", f"profile {profile}", f"{prompt_style} prompt",
                 f"raw_history_in_prompt={raw_s}"]
        if recent_used is not None:
            mbits.append(f"最近原文进 prompt {recent_used} 轮")
        mbits.append("纯弦上下文：只静态 system + 【记忆】+ 当前句（不放最近原文）")
        if gen:
            gshort = []
            for k, lab in (("temperature", "temp"), ("top_p", "top_p"), ("repetition_penalty", "rep"), ("max_new_tokens", "max_new")):
                if gen.get(k) is not None:
                    gshort.append(f"{lab} {_fmt_num(gen.get(k), 2) if isinstance(gen.get(k), float) else gen.get(k)}")
            if gshort:
                mbits.append(" · ".join(gshort))
        self._set("hl_mode", " · ".join(mbits), "#D7C8FF")

        # --- fallback
        rt_fb = bool(rt.get("fallback"))
        hl_fb = bool(hl.get("fallback"))
        if rt_fb or hl_fb:
            why = rt.get("fallback_reason") or hl.get("fallback_reason") or loop.get("fast_to_slow", {}).get("status") or "fallback"
            txt = f"是 · 实时回落静态 FastRecall（{why}）"
            self._set("hl_fallback", txt, T.AMBER)
        else:
            bits = ["否（快慢弦实时正常）"]
            if coupled:
                bits.append("coupled " + ("已加载" if coupled.get("loaded") else ("已从盘恢复" if coupled.get("loaded_from_disk") else "未加载")))
                if coupled.get("ticks_restored") is not None:
                    bits.append(f"恢复 tick {coupled.get('ticks_restored')}")
                if coupled.get("persisted") is not None:
                    bits.append("持久化 " + ("是" if coupled.get("persisted") else "否"))
            self._set("hl_fallback", " · ".join(bits), T.GREEN)

        # --- fast string (P1 fluctuation)
        def fn(v: Any, nd: int = 3) -> str:
            return _fmt_num(v, nd) if v is not None else "—"

        if fast:
            fbits = [f"energy={fn(fast.get('energy'))}"]
            a_mean = fast.get("a_mean", fast.get("amplitude_mean", fast.get("mean_a")))
            a_std = fast.get("a_std", fast.get("amplitude_std", fast.get("std_a")))
            if a_mean is not None or a_std is not None:
                fbits.append(f"幅度 mean/std={fn(a_mean)}/{fn(a_std)}")
            trig = fast.get("trigger")
            trig_eff = fast.get("trigger_eff")
            if trig is not None or trig_eff is not None:
                fbits.append(f"trigger={fn(trig)}" + (f" → eff {fn(trig_eff)}" if trig_eff is not None else ""))
            if fast.get("p_speak") is not None:
                fbits.append(f"p_speak={fn(fast.get('p_speak'))}")
            if fast.get("swaps") is not None:
                fbits.append(f"换手 swaps={fast.get('swaps')}")
            nt = fast.get("n_ticks", fast.get("ticks"))
            if nt is not None:
                fbits.append(f"快弦 tick={nt}")
            if fast.get("attn_peak") is not None:
                fbits.append(f"attn_peak={fn(fast.get('attn_peak'), 2)}")
            self._set("hl_rt_fast", " · ".join(fbits), "#A9E8FF")
        else:
            self._set("hl_rt_fast", "—（引擎未返回 realtime.fast；等待 tick/首轮）", T.MUTED)

        # --- slow string (norm / tone_signal / beta_eff)
        if slow:
            norm = slow.get("state_norm", slow.get("norm"))
            sbits = [f"state_norm={fn(norm)}"]
            for k, lab in (("energy", "energy"), ("change", "change"), ("p_med", "p_med")):
                if slow.get(k) is not None:
                    sbits.append(f"{lab}={fn(slow.get(k), 4 if k == 'change' else 3)}")
            gain = slow.get("tone_gain", slow.get("slow_tone_gain", loop.get("slow_tone_gain")))
            sig = slow.get("tone_signal", loop.get("slow_tone_signal"))
            bbase = slow.get("beta_base", loop.get("beta_base"))
            beff = slow.get("beta_eff", loop.get("beta_eff"))
            if sig is not None:
                sbits.append(f"tone_signal={fn(sig)}")
            if gain is not None:
                sbits.append(f"slow_tone_gain={fn(gain, 2)}")
            if beff is not None or bbase is not None:
                sbits.append(f"β_eff={fn(beff)}" + (f"（base {fn(bbase, 2)}）" if bbase is not None else ""))
            self._set("hl_rt_slow", " · ".join(sbits), "#D7C8FF")
        else:
            self._set("hl_rt_slow", "—（引擎未返回 realtime.slow；等待 tick/首轮）", T.MUTED)

        # --- slow_mod 6 values
        named = slow.get("slow_mod_named") if isinstance(slow.get("slow_mod_named"), dict) else {}
        arr = slow.get("slow_mod") if isinstance(slow.get("slow_mod"), list) else []
        order = ["gain_a", "noise_amp", "med_I", "attention_temp", "swap_rate", "trigger_bias"]
        if named or arr:
            mb = []
            for i, k in enumerate(order):
                v = named.get(k) if named.get(k) is not None else (arr[i] if i < len(arr) else None)
                mb.append(f"{k}={fn(v)}")
            self._set("hl_rt_mod", " · ".join(mb), T.TEXT_SOFT)
        else:
            self._set("hl_rt_mod", "—（引擎未返回 slow_mod；tick/首轮后显示）", T.MUTED)

        # --- closed loop / writeback
        lbits: list[str] = []
        closed = loop.get("closed_loop")
        if closed is not None:
            lbits.append("closed_loop=" + ("true" if closed else "false"))
        s2f = loop.get("slow_to_fast") if isinstance(loop.get("slow_to_fast"), dict) else {}
        f2s = loop.get("fast_to_slow") if isinstance(loop.get("fast_to_slow"), dict) else {}
        if s2f:
            sb = f"慢→快 {s2f.get('status', '—')}"
            if s2f.get("applied_count") is not None or loop.get("s2f_applied") is not None:
                sb += f"（applied {s2f.get('applied_count', loop.get('s2f_applied'))}）"
            if s2f.get("applied_every_tick") is not None:
                sb += f" every_tick={s2f.get('applied_every_tick')}"
            if s2f.get("slow_mod_scale") is not None:
                sb += f" · scale {fn(s2f.get('slow_mod_scale'), 2)}"
            lbits.append(sb)
        if f2s:
            fb = f"快→慢 {f2s.get('status', '—')}"
            ev = loop.get("feedback_events", f2s.get("events"))
            if ev is not None:
                fb += f"（feedback_events {ev}）"
            if f2s.get("applied_count") is not None or loop.get("f2s_applied") is not None:
                fb += f" · applied={f2s.get('applied_count', loop.get('f2s_applied'))}"
            trig = f2s.get("trigger", loop.get("last_trigger"))
            teff = f2s.get("trigger_eff", loop.get("last_trigger_eff"))
            trig_s = ""
            if trig is not None:
                trig_s += f"trigger={fn(trig)}"
            if teff is not None:
                trig_s += ("→" if trig_s else "") + f"eff {fn(teff)}"
            if trig_s:
                fb += " · " + trig_s
            sw = f2s.get("swaps", loop.get("last_swaps"))
            sd = f2s.get("swaps_delta", loop.get("swaps_delta"))
            if sw is not None:
                fb += f" · swaps={sw}" + (f"（Δ{fn(sd, 2)}）" if sd is not None else "")
            sdelta = f2s.get("slow_delta", loop.get("slow_delta"))
            if sdelta is not None:
                fb += f" · Δslow={fn(sdelta, 4)}"
            role = f2s.get("last_role", loop.get("last_role"))
            if role:
                fb += f" · last_role={role}"
            lbits.append(fb)
        um = loop.get("user_msgs_fed")
        am = loop.get("assistant_msgs_fed")
        if um is not None or am is not None:
            lbits.append(f"回写 user×{um if um is not None else '—'} / assistant×{am if am is not None else '—'}")
        elif loop.get("user_msgs") is not None or loop.get("assistant_msgs") is not None:
            lbits.append(f"消息 user×{loop.get('user_msgs', '—')} / assistant×{loop.get('assistant_msgs', '—')}")
        if loop.get("turns_fed") is not None:
            lbits.append(f"turns_fed={loop.get('turns_fed')}")
        if loop.get("ticks_since_last_msg") is not None:
            lbits.append(f"ticks_since_msg={loop.get('ticks_since_last_msg')}")
        if loop.get("n_ticks") is not None:
            lbits.append(f"n_ticks={loop.get('n_ticks')}")
        if loop.get("self_msgs_fed") is not None:
            lbits.append(f"self_msgs_fed={loop.get('self_msgs_fed')}")
        wb_at = loop.get("last_writeback_at")
        if wb_at:
            lbits.append(f"last_writeback={str(wb_at)[-8:]}")
        if loop.get("writeback_saved") is not None:
            lbits.append("回写落盘=" + ("是" if loop.get("writeback_saved") else "否"))
        if loop.get("raw"):
            last_mod = loop["raw"].get("last_mod")
            if isinstance(last_mod, list) and last_mod:
                lbits.append("last_mod=" + "/".join(fn(x, 2) for x in last_mod[:6]))
            elif isinstance(last_mod, dict) and last_mod:
                lbits.append("last_mod=" + "/".join(f"{k}={fn(v, 2)}" for k, v in list(last_mod.items())[:6]))
            chain = loop["raw"].get("chain")
            if isinstance(chain, list) and chain:
                lbits.append("chain: " + " → ".join(str(x) for x in chain[:7]))
            if loop["raw"].get("last_feedback") is not None and not lbits:
                lbits.append(f"last_feedback={loop['raw'].get('last_feedback')}")
        if not lbits:
            lbits.append("—（引擎未返回 loop 闭环字段；首轮/回写后显示）")
        loop_color = T.GREEN if closed is True else (T.AMBER if closed is False else T.TEXT_SOFT)
        self._set("hl_rt_loop", " · ".join(lbits), loop_color)

        # --- ticks
        total = ticks.get("total")
        tbits: list[str] = []
        if total is not None or any(ticks.get(k) is not None for k in ("cue", "quiet", "med")):
            tbits.append(f"total {total if total is not None else '—'}")
            tbits.append("cue {} / quiet {} / med {}".format(
                ticks.get("cue", "—"), ticks.get("quiet", "—"), ticks.get("med", "—")))
        if ticks.get("idle_total") is not None:
            tbits.append(f"idle_total={ticks.get('idle_total')}")
        if ticks.get("last_mode"):
            tbits.append(f"last={ticks.get('last_mode')}×{ticks.get('last_n', '—')}")
        if ticks.get("last_recall_at"):
            tbits.append(f"last_recall={str(ticks.get('last_recall_at'))[-8:]}")
        tbits.append(f"APP 后台 tick 次数 {self._rt_app_ticks}")
        tbits.append(f"调度 ~{_fmt_num(self._rt_tick_ms or (rt.get('tick_interval_ms') or 500), 0)}ms")
        self._set("hl_rt_ticks", " · ".join(tbits), T.TEXT_SOFT)

        # --- gate / fast recall
        facts = gate.get("facts", gate.get("selected_facts")) if gate else None
        if not isinstance(facts, list):
            facts = fast_hl.get("facts") if isinstance(fast_hl.get("facts"), list) else []
        gbits: list[str] = []
        if gate:
            gbits.append("passed=" + ("true" if gate.get("passed") else ("false" if gate.get("passed") is not None else "—")))
            gbits.append("used=" + ("true" if gate.get("used") else ("false" if gate.get("used") is not None else "—")))
            for k, lab in (("gate", "gate"), ("field_signal", "field_signal")):
                if gate.get(k) is not None:
                    gbits.append(f"{lab}={fn(gate.get(k))}")
            if gate.get("top_k") is not None:
                gbits.append(f"top_k={gate.get('top_k')}")
            if gate.get("field_weight") is not None:
                gbits.append(f"field_weight={fn(gate.get('field_weight'), 2)}")
            if gate.get("block_present") is not None:
                gbits.append("block=" + ("已注入" if gate.get("block_present") else "未注入"))
            if gate.get("reason"):
                gbits.append(f"reason={gate.get('reason')}")
        else:
            gbits.append("—（引擎未返回 realtime.gate）")
        gbits.append("facts: " + (" · ".join(str(x) for x in facts) if facts else "—（本轮未召回事实）"))
        self._set("hl_rt_gate", " · ".join(gbits), T.TEXT_SOFT)
        self._set("hl_facts", " · ".join(str(x) for x in facts) if facts else "—（本轮未召回事实）", "#8FEAFF" if facts else T.MUTED)

        # --- FiLM / c / z / beta_eff
        c, z = sf.get("c"), sf.get("z")
        beta = sf.get("beta", hl.get("beta"))
        beta_eff = sf.get("beta_eff")
        layers = sf.get("layers") or [12, 16]
        try:
            layers_s = "+".join(f"L{int(x)}" for x in layers)
        except Exception:
            layers_s = "L12+L16"
        fbits2: list[str] = []
        if sf.get("film_applied"):
            fbits2.append(f"已生效 · β={_fmt_num(beta, 2)}" + (f" → β_eff={_fmt_num(beta_eff, 3)}" if beta_eff is not None else "") + f" · {layers_s}")
            fbits2.append(f"c={fn(c)} · z={fn(z, 2)}")
        elif sf.get("reason") == "mock_no_qwen":
            fbits2.append(f"未生效 · MOCK 不加载 Qwen（mock_no_qwen）· β={_fmt_num(beta, 2)}" + (f" / β_eff={_fmt_num(beta_eff, 3)}" if beta_eff is not None else ""))
            fbits2.append(f"c={fn(c)} · z={fn(z, 2)}")
        elif sf.get("reason"):
            fbits2.append(f"未生效 · {sf.get('reason')} · β={_fmt_num(beta, 2)}" + (f" → β_eff={_fmt_num(beta_eff, 3)}" if beta_eff is not None else ""))
        elif sf:
            fbits2.append(f"待命 · β={_fmt_num(beta, 2)}" + (f" → β_eff={_fmt_num(beta_eff, 3)}" if beta_eff is not None else ""))
        else:
            fbits2.append("—（引擎未返回 slow_film）")
        prep_ms = sf.get("prepare_ms") if sf.get("prepare_ms") is not None else hl.get("tone_prepare_ms")
        if prep_ms is not None:
            fbits2.append(f"准备 {_fmt_num(prep_ms, 0)}ms")
        tg = sf.get("slow_tone_gain", slow.get("tone_gain"))
        tsig = sf.get("slow_tone_signal", slow.get("tone_signal"))
        if tg is not None or tsig is not None:
            fbits2.append(f"tone_gain={fn(tg, 2)} · signal={fn(tsig)}")
        self._set("hl_film", " · ".join(fbits2), T.GREEN if sf.get("film_applied") else T.TEXT_SOFT)

        # --- timing
        tbits2: list[str] = []
        tot_ms = hl.get("elapsed_ms", hl.get("elapsed"))
        if tot_ms is not None:
            tbits2.append(f"总 {_fmt_num(tot_ms, 0)}ms")
        if fast_hl.get("elapsed_ms") is not None:
            tbits2.append(f"fast 召回 {_fmt_num(fast_hl.get('elapsed_ms'), 0)}ms")
        if prep_ms is not None:
            tbits2.append(f"tone 准备 {_fmt_num(prep_ms, 0)}ms")
        if hl.get("gen_wall_ms") is not None:
            tbits2.append(f"生成 {_fmt_num(hl.get('gen_wall_ms'), 0)}ms")
        self._set("hl_timing", " · ".join(tbits2) if tbits2 else "—（首轮后显示）", T.TEXT_SOFT if tbits2 else T.MUTED)

        self._set("hl_note",
                  "边界：实时涨落/机制可视化 ≠ 人评/像人；快弦能量/触发与慢弦 norm/slow_mod 是内部状态（P1 场数值不是真实情绪）；"
                  "slow+FiLM 仅边界信号、未人评；fast 召回实验性（可能漏/错/串），不宣称已记住/真实情绪；安全护栏仍为确定性规则（非临床评估）。",
                  T.FAINT)

        # --- startup row
        if startup:
            load_s = startup.get("load_s")
            resumed = state.get("resumed_turns_at_start", startup.get("resumed_turns", 0))
            restored = coupled.get("ticks_restored") if coupled else None
            self._set("startup", f"加载 {load_s}s · 拟人弦·实时模块已加载（快慢弦 + fast 门控 + slow+FiLM）· 恢复 {resumed} 轮历史"
                      + (f" · 弦 tick 恢复 {restored}" if restored is not None else "") + (" · MOCK" if mock else ""))

        # --- repurpose old field/readout cards (clear & unambiguous)
        self._set("field_backend", "humanlike·实时纯弦：快弦 P1 场（涨落/换手）→ 慢弦 slow_mod 调制；快弦能量+慢弦 → fast 门控召回；无旧手写 128-token soft-prefix 场")
        ft_bits = []
        if fast:
            nt = fast.get("n_ticks", fast.get("ticks"))
            if nt is not None:
                ft_bits.append(f"快弦 tick {nt}")
            if fast.get("field_t") is not None:
                ft_bits.append(f"field_t {fast.get('field_t')}")
            if fast.get("energy") is not None:
                ft_bits.append(f"energy {fn(fast.get('energy'))}")
        self._set("field_t", " · ".join(ft_bits) if ft_bits else "—（引擎未返回 fast.field_t；tick 后显示）", T.TEXT_SOFT)
        top = fast.get("top_tokens") if isinstance(fast.get("top_tokens"), list) else []
        if top:
            self._set("top_tokens", " · ".join(str(x.get("token") if isinstance(x, dict) else x) for x in top[:8]), "#8FEAFF")
        else:
            self._set("top_tokens", " · ".join(str(x) for x in facts) if facts else "—（无 top_tokens / 本轮未召回事实）", "#8FEAFF" if facts else T.MUTED)
        gbits2 = []
        if gate:
            gbits2.append("门控 passed=" + ("true" if gate.get("passed") else "false"))
            if gate.get("gate") is not None:
                gbits2.append(f"gate={fn(gate.get('gate'))}")
            if gate.get("field_signal") is not None:
                gbits2.append(f"field_signal={fn(gate.get('field_signal'))}")
            if gate.get("field_weight") is not None:
                gbits2.append(f"field_weight={fn(gate.get('field_weight'), 2)}")
            if gate.get("selected") is not None:
                gbits2.append(f"selected={gate.get('selected')}")
            if gate.get("dropped") is not None:
                gbits2.append(f"dropped={gate.get('dropped')}")
        self._set("matches", " · ".join(gbits2) if gbits2 else "—（引擎未返回 gate；首轮后显示）", T.TEXT_SOFT)
        self._set("speak_p", "不适用（旧手写场不参与实时纯弦；快弦 trigger/p_speak 见拟人卡）", T.MUTED)
        if not ((last.get("tendencies") or {}).get("tendencies")):
            self._set("tendencies", "—（实时纯弦不使用旧倾向读数）", T.MUTED)
        self._set("field_note", "拟人弦·实时：快弦 P1 场持续涨落；慢弦 slow_mod 6 值调快弦（慢→快）；快弦触发/换手回写慢弦（快→慢）；交互回合后 user/assistant 回写；回写/持久化字段见 loop。")
        self._set("readout_mode", "实时纯弦（fast/slow 持久弦；无旧 soft-prefix/读出；纯弦上下文只 system+【记忆】+当前句）", T.TEXT_SOFT)
        self._set("prefix_tokens", "纯弦上下文：无连续 soft-prefix；【记忆】块：" + (" · ".join(str(x) for x in facts) if facts else "—（本轮无召回，未注入）"), "#B9C9FF" if facts else T.MUTED)
        if gen:
            self._set("knobs", "（实时拟人档生成参数）" + " · ".join(
                f"{k}={gen.get(k)}" for k in ("temperature", "top_p", "repetition_penalty", "max_new_tokens") if k in gen
            ) if any(k in gen for k in ("temperature", "top_p", "repetition_penalty", "max_new_tokens")) else "—（见 product humanlike 配置）", T.TEXT_SOFT)
        else:
            self._set("knobs", "—（见 product humanlike 配置；--config 可改）", T.MUTED)
        self._set("readout_note", "闭环：慢弦 state_norm→slow_mod（慢→快）与 fast trigger/swaps→慢弦（快→慢）；每轮 user/assistant 回写计 loop.user_msgs_fed / assistant_msgs_fed；β_eff=base×clip(1+slow_tone_gain×tone_signal,0.75,1.25) 仅调 FiLM 强度（方向仍 run6 c）；不宣称稳定拟人/真实情绪。", T.TEXT_DIM)
        # last turn context wording: pure string has no recent raw turns in prompt
        if last:
            ctx = last.get("context") or {}
            tm = last.get("timing") or {}
            lctx = [f"{ctx.get('total_tokens', '—')} / {ctx.get('limit', '—')} tokens"]
            lctx.append("纯弦上下文：最近原文 0 轮进 Qwen" + (f"（raw_history_in_prompt={raw_s}）" if raw_hist is not None else ""))
            if ctx.get("dropped_history_turns"):
                lctx.append(f"丢弃历史 {ctx.get('dropped_history_turns')} 轮")
            if ctx.get("user_truncated"):
                lctx.append("当前消息被截断")
            self._set("lat_context", " · ".join(lctx))
            stop = STOP_REASON_ZH.get(str(tm.get("stop_reason")), str(tm.get("stop_reason") or "—"))
            lstop = [stop] if stop != "—" else []
            if tbits2:
                lstop += tbits2
            self._set("lat_stop", " · ".join(lstop) if lstop else "—")
            if hl.get("realtime") or rt.get("ticks"):
                self._set("lat_vram", self._v["lat_vram"].cget("text") if "lat_vram" in self._v else "—")

    def _update_humanlike(self, hl: dict, kind: str, state: dict, startup: dict, last: dict | None,
                          mock: bool, rt: dict | None = None) -> None:
        rt = rt if isinstance(rt, dict) else {}
        realtime_on = bool(rt.get("enabled")) and kind == "humanlike"
        self._set_titles(kind, realtime=realtime_on)
        if kind != "humanlike":
            self._set_humanlike_inactive(kind)
            return
        if realtime_on:
            self._update_realtime_card(hl, rt, state, startup, last, mock)
            return
        fast = hl.get("fast") if isinstance(hl.get("fast"), dict) else {}
        sf = hl.get("slow_film") if isinstance(hl.get("slow_film"), dict) else {}
        gen = hl.get("generation") if isinstance(hl.get("generation"), dict) else {}
        last = last or {}
        last_ctx = last.get("context") or {}
        prompt_style = hl.get("prompt_style") or "behavior3"
        recent = hl.get("recent_turns") or hl.get("recent_history_turns")
        if recent is None:
            recent = last_ctx.get("kept_history_turns", last_ctx.get("history_turns"))
        if recent is None and isinstance(state.get("humanlike"), dict):
            recent = state["humanlike"].get("recent_turns")
        profile_name = hl.get("profile") or ((state.get("humanlike") or {}).get("profile") if isinstance(state.get("humanlike"), dict) else None)
        mode_text = "拟人弦 v2"
        if profile_name:
            mode_text += f" · profile {profile_name}"
        mode_text += f" · {prompt_style} 拟人 prompt"
        if recent is not None:
            mode_text += f" · 最近原文 {recent} 轮"
        mode_text += " · 不启动后台 idle tick"
        self._set("hl_mode", mode_text, "#D7C8FF")

        facts = fast.get("facts") if isinstance(fast.get("facts"), list) else []
        try:
            n_facts = int(fast.get("n_facts", len(facts)))
        except Exception:
            n_facts = len(facts)
        reason = hl.get("fallback_reason") or fast.get("reason") or sf.get("reason")
        if hl.get("fallback"):
            self._set("hl_fallback", f"是 · {reason or 'fallback（已回落 base/无 fast）'}", T.AMBER)
        else:
            self._set("hl_fallback", "否（正常走拟人弦 v2）", T.GREEN)

        if not fast:
            self._set("hl_fast", "—（引擎未返回 fast 字段；首轮后显示）", T.MUTED)
            self._set("hl_facts", "—", T.MUTED)
        else:
            bits: list[str] = []
            if fast.get("enabled") is False:
                bits.append("未启用")
            else:
                bits.append("已启用")
            if fast.get("active") is False:
                bits.append("未激活")
            if fast.get("used") or facts:
                bits.append(f"本轮命中 {n_facts} 条")
            else:
                bits.append("本轮未命中")
            if fast.get("block_present") is not None:
                bits.append("记忆块已注入 prompt" if fast.get("block_present") else "无记忆块")
            if fast.get("elapsed_ms") is not None:
                bits.append(f"{_fmt_num(fast.get('elapsed_ms'), 0)}ms")
            if fast.get("source"):
                bits.append(f"来源 {fast.get('source')}")
            if fast.get("reason"):
                bits.append(f"reason {fast.get('reason')}")
            self._set("hl_fast", " · ".join(bits), T.AMBER if (fast.get("reason") or fast.get("enabled") is False) else T.TEXT_SOFT)
            self._set("hl_facts", " · ".join(str(x) for x in facts) if facts else "—（本轮未召回事实）", "#8FEAFF" if facts else T.MUTED)

        if not sf:
            self._set("hl_slow", "—（引擎未返回 slow_film 字段）", T.MUTED)
            self._set("hl_film", "—", T.MUTED)
        else:
            c, z = sf.get("c"), sf.get("z")
            if c is not None or z is not None:
                self._set("hl_slow", f"c={_fmt_num(c, 3)} · z={_fmt_num(z, 2)}（slow 状态标量；非真实情绪）", T.TEXT_SOFT)
            elif sf.get("reason") == "mock_no_qwen":
                self._set("hl_slow", "—（MOCK 不加载 Qwen；slow c / z 不计算，mock_no_qwen）", T.MUTED)
            else:
                self._set("hl_slow", "—（本轮未返回 slow c / z）", T.MUTED)
            beta = sf.get("beta", hl.get("beta"))
            layers = sf.get("layers") or hl.get("layers") or [12, 16]
            try:
                layers_s = "+".join(f"L{int(x)}" for x in layers)
            except Exception:
                layers_s = "L12+L16"
            if sf.get("film_applied"):
                txt = f"已生效 · β={_fmt_num(beta, 2)} · {layers_s}"
            elif sf.get("reason") == "mock_no_qwen":
                txt = f"未生效 · β={_fmt_num(beta, 2)} · MOCK 不加载 Qwen（mock_no_qwen）"
            elif sf.get("reason"):
                txt = f"未生效 · {sf.get('reason')}"
            elif sf.get("enabled") is False:
                txt = "未启用（配置关闭）"
            elif sf.get("loaded") is False or sf.get("available") is False:
                txt = "未加载/不可用（回落 base 生成）"
            else:
                txt = "待命（首轮后显示是否生效）"
            prep_ms = sf.get("prepare_ms") if sf.get("prepare_ms") is not None else hl.get("tone_prepare_ms")
            if prep_ms is not None:
                txt += f" · 准备 {_fmt_num(prep_ms, 0)}ms"
            color = T.GREEN if sf.get("film_applied") else (T.AMBER if sf.get("reason") and sf.get("reason") != "mock_no_qwen" else T.TEXT_SOFT)
            self._set("hl_film", txt, color)

        if gen:
            gbits: list[str] = []
            for key, label in (("temperature", "temp"), ("top_p", "top_p"), ("repetition_penalty", "rep"),
                               ("max_new_tokens", "max_new"), ("sentence_stop", "句界软停")):
                if key in gen and gen.get(key) is not None:
                    val = gen.get(key)
                    gbits.append(f"{label} {_fmt_num(val, 2) if isinstance(val, float) else val}")
            self._set("hl_gen", " · ".join(gbits) if gbits else "—", T.TEXT_SOFT)
        else:
            self._set("hl_gen", "—（引擎未返回 generation 参数）", T.MUTED)

        tbits: list[str] = []
        tot = hl.get("elapsed_ms", hl.get("elapsed"))
        if tot is not None:
            tbits.append(f"总 {_fmt_num(tot, 0)}ms")
        if fast.get("elapsed_ms") is not None:
            tbits.append(f"fast 召回 {_fmt_num(fast.get('elapsed_ms'), 0)}ms")
        tone_ms = sf.get("prepare_ms") if sf.get("prepare_ms") is not None else hl.get("tone_prepare_ms")
        if tone_ms is not None:
            tbits.append(f"tone 准备 {_fmt_num(tone_ms, 0)}ms")
        self._set("hl_timing", " · ".join(tbits) if tbits else "—（首轮后显示）", T.TEXT_SOFT if tbits else T.MUTED)
        self._set("hl_note", "边界：fast 召回实验性（可能漏/错/串；更早细节不保证全记住）；slow+FiLM 仅边界信号、未人评，不宣称稳定拟人/真实情绪；安全护栏仍为确定性规则（非临床评估）。", T.FAINT)
        # startup row: in humanlike mode the legacy "场 全新/恢复" wording is misleading
        if startup:
            load_s = startup.get("load_s")
            resumed = state.get("resumed_turns_at_start", startup.get("resumed_turns", 0))
            self._set("startup", f"加载 {load_s}s · 拟人弦 v2 模块已加载（fast 召回 + slow+FiLM）· 恢复 {resumed} 轮历史"
                      + (" · MOCK" if mock else ""))

        # Repurpose the old field/readout cards so the sidebar stays compact & unambiguous.
        self._set("field_backend", "humanlike · fast 事实召回 + slow+FiLM 语气 + behavior3 prompt（单 Qwen；不用旧手写场）")
        self._set("field_t", "—（拟人弦 v2 不使用旧场 t / 旧状态 SHA）", T.MUTED)
        self._set("top_tokens", " · ".join(str(x) for x in facts) if facts else "—（本轮无召回事实）", "#8FEAFF" if facts else T.MUTED)
        kept_s = f" · 最近原文 {recent} 轮" if recent is not None else ""
        self._set("matches", ("fallback：是 · " + str(reason or "fallback") if hl.get("fallback") else "fallback：否") + kept_s,
                  T.AMBER if hl.get("fallback") else T.TEXT_SOFT)
        self._set("speak_p", "—（拟人模式不读 p_speak；见 slow c / FiLM）", T.MUTED)
        if not ((last.get("tendencies") or {}).get("tendencies")):
            self._set("tendencies", "—（拟人模式不使用旧倾向读数）", T.MUTED)
        self._set("field_note", "拟人弦 v2：fast 事实召回（实验性）+ slow+FiLM 语气调制（边界信号）+ scenario/behavior3 prompt；旧手写场不参与该模式。")
        self._set("readout_mode", "fast 事实召回（F1d/F2a + hybrid/v5/direct；实验性；从对话历史筛选事实）", T.TEXT_SOFT)
        self._set("prefix_tokens", " · ".join(str(x) for x in facts) if facts else "—（本轮未召回事实）", "#B9C9FF" if facts else T.MUTED)
        if gen:
            self._set("knobs", "（拟人模式生成参数）" + " · ".join(
                f"{k}={gen.get(k)}" for k in ("temperature", "top_p", "repetition_penalty", "max_new_tokens") if k in gen
            ) if any(k in gen for k in ("temperature", "top_p", "repetition_penalty", "max_new_tokens")) else "—（见 product humanlike 配置）", T.TEXT_SOFT)
        else:
            self._set("knobs", "—（见 product humanlike 配置；--config 可改）", T.MUTED)
        self._set("readout_note", "slow+FiLM v3a 目前只有边界信号、未人评；β/融合/召回参数在 product 的 humanlike 配置（--config 可覆盖）；不宣称稳定拟人/真实情绪。")

        if last:
            tm = last.get("timing") or {}
            ctx = last.get("context") or {}
            lctx = [f"{ctx.get('total_tokens', '—')} / {ctx.get('limit', '—')} tokens"]
            kept = ctx.get("kept_history_turns", ctx.get("history_turns"))
            if kept is not None:
                lctx.append(f"最近原文 {kept} 轮")
            if ctx.get("dropped_history_turns"):
                lctx.append(f"丢弃历史 {ctx.get('dropped_history_turns')} 轮")
            if ctx.get("user_truncated"):
                lctx.append("当前消息被截断")
            self._set("lat_context", " · ".join(lctx))
            stop = STOP_REASON_ZH.get(str(tm.get("stop_reason")), str(tm.get("stop_reason") or "—"))
            lstop = [stop] if stop != "—" else []
            lstop += tbits if tbits else []
            self._set("lat_stop", " · ".join(lstop) if lstop else "—")

    def update(self, snapshot: dict | None, meta: dict | None = None, *,
               status_text: str | None = None, status_color: str | None = None,
               app_idle_ticks: int | None = None, tick_ms: float | None = None,
               self_talk_items: list[dict] | None = None) -> None:
        meta = meta or {}
        snap = snapshot or {}
        state = snap.get("state") or {}
        startup = snap.get("startup") or {}
        last = snap.get("last") or None
        mock = bool(state.get("mock", startup.get("mock", meta.get("mock"))))
        hl = eb.extract_humanlike(state=state, startup=startup, record=last, meta=meta)
        rt_info = eb.extract_realtime(state=state, startup=startup, record=last, meta=meta)
        st_info = eb.extract_self_talk(state=state, startup=startup, record=last, meta=meta)
        if app_idle_ticks is not None:
            self._rt_app_ticks = int(app_idle_ticks)
        if tick_ms is not None:
            try:
                self._rt_tick_ms = float(tick_ms)
            except Exception:
                pass
        elif not getattr(self, "_rt_tick_ms", None):
            try:
                self._rt_tick_ms = float((meta.get("realtime") or {}).get("tick_ms") or 500)
            except Exception:
                self._rt_tick_ms = 500.0
        sc_top = state.get("string_core") or {}
        string_on = bool(sc_top.get("enabled"))
        humanlike_on = bool(hl.get("enabled")) or state.get("mode") == "humanlike" or state.get("backend") == "humanlike" \
            or (last or {}).get("mode") == "humanlike" or (last or {}).get("backend") == "humanlike"
        realtime_on = bool(rt_info.get("enabled")) and humanlike_on
        kind = "humanlike" if humanlike_on else ("string" if string_on else "classic")

        # --- engine
        if status_text:
            self._set("status", status_text, status_color or T.CYAN_SOFT)
        elif state:
            if humanlike_on and realtime_on:
                self._set("status", "● 就绪 · 拟人弦·实时" + (" · MOCK" if mock else ""),
                          T.AMBER if mock else "#C9B8FF")
            elif humanlike_on:
                self._set("status", "● 就绪 · 拟人弦 v2" + (" · MOCK" if mock else ""),
                          T.AMBER if mock else "#C9B8FF")
            else:
                self._set("status", "● 就绪 · MOCK 离线演示" if mock else "● 就绪 · 真实 Qwen",
                          T.AMBER if mock else T.GREEN)
        prof = startup.get("profile") or meta.get("profile") or "product"
        self._set("profile", f"{prof} · {PROFILE_LABELS.get(prof, prof)}", T.VIOLET_SOFT)
        self._set("conv", str(state.get("conversation_id") or startup.get("conversation_id") or meta.get("conversation_id") or "—"))
        turns = state.get("turn_count")
        if turns is None:
            turns = startup.get("resumed_turns")
        resumed = state.get("resumed_turns_at_start", startup.get("resumed_turns", 0))
        self._set("turns", "—" if turns is None else f"{turns} 轮（启动时恢复 {resumed} 轮）")
        if humanlike_on and realtime_on:
            self._set("mode", "拟人弦·实时（纯弦上下文）· MOCK 占位（不加载 Qwen；快慢弦 tick 真实演进；FiLM 不生效）" if mock
                      else "拟人弦·实时（纯弦上下文）· 真实 Qwen + 快慢弦实时涨落 + fast 门控召回 + slow+FiLM（单实例冻结）",
                      T.AMBER if mock else "#D7C8FF")
        elif humanlike_on:
            self._set("mode", "拟人弦 v2 · MOCK 占位（不加载 Qwen；fast 尽力召回；FiLM 不生效）" if mock
                      else "拟人弦 v2 · 真实 Qwen + fast 召回 + slow+FiLM（单实例冻结）",
                      T.AMBER if mock else "#D7C8FF")
        else:
            self._set("mode", "MOCK 占位回复：不加载 Qwen，不代表真实生成" if mock else "真实 Qwen 生成（冻结权重，推理-only）",
                      T.AMBER if mock else T.TEXT_SOFT)
        if startup:
            load_s = startup.get("load_s")
            restored = "已恢复场状态" if startup.get("field_restored") else "全新场状态"
            self._set("startup", f"加载 {load_s}s · 场 {restored} · 后端 {startup.get('backend', '—')}")
        elif state:
            self._set("startup", "—")
        hb = state.get("param_hash_before") or startup.get("param_hash_before")
        self._set("hash_before", _short_hex(hb, 24))

        # --- field
        f = state.get("field") or {}
        if f:
            backend = f.get("backend", "—")
            self._set("field_backend", f"{backend} · {f.get('n_tokens', '—')} token · {_fmt_int(f.get('param_count'))} 参数（{f.get('kind', '—')}）")
            t_now = f.get("t")
            sha = f.get("state_sha256")
            self._set("field_t", f"t={t_now if t_now is not None else '—'} · SHA {_short_hex(sha, 12)}")
        last_field = (last or {}).get("field") or {}
        top = last_field.get("top") or []
        if top:
            top_s = " · ".join(str(t.get("token", "?")) for t in top[:10])
            self._set("top_tokens", top_s, "#8FEAFF")
            matched = last_field.get("matched") or []
            self._set("matches", " / ".join(str(x) for x in matched) if matched else "无（场仍按自身动力学演化）")
            sp = last_field.get("speech_p")
            self._set("speak_p", f"{float(sp):.4f}（仅记录，不门控回复）" if sp is not None else "—")
        else:
            self._set("top_tokens", "—（还没有对话；首轮后显示场 top tokens）", T.MUTED)
            self._set("matches", "—")
            sp = f.get("last_speech_p_info")
            self._set("speak_p", f"{float(sp):.4f}（仅记录，不门控回复）" if sp is not None else "—")
        tend = (last or {}).get("tendencies") or {}
        td = tend.get("tendencies") or {}
        if td:
            parts = [f"{zh} {float(td[k]):.2f}" for k, zh in TENDENCY_ZH if k in td]
            self._set("tendencies", " · ".join(parts))
        else:
            self._set("tendencies", "—（尚无读数）")
        self._set("field_note", "p_speak 只写日志/展示，不决定是否回复；倾向为手工特征读数，不是真实情绪。")

        # --- readout / knobs
        ro = state.get("readout") or {}
        knobs = meta.get("knobs") or {}
        if ro:
            self._set("readout_mode", f"{ro.get('mode', '—')} · k={ro.get('top_k', knobs.get('top_k', '—'))} · gain={ro.get('prefix_gain', knobs.get('prefix_gain', '—'))} · 读出头 {'已加载' if ro.get('head_loaded') else '未加载'}")
        last_ro = (last or {}).get("readout") or {}
        pt = last_ro.get("prefix_tokens") or []
        last_safety = (last or {}).get("safety") or {}
        if pt:
            self._set("prefix_tokens", " · ".join(str(x) for x in pt))
        elif last_safety.get("crisis"):
            self._set("prefix_tokens", "（安全回复模式：本轮已关闭场前缀/文本提示）", T.AMBER)
        elif ro.get("mode") == "none":
            self._set("prefix_tokens", "（当前读出模式为 none，无 soft-prefix）")
        else:
            self._set("prefix_tokens", "—（首轮后显示）")
        self._set("knobs", self._format_knobs(knobs))
        self._set("readout_note", "零训练 soft-prefix baseline；控制效果未被证明，不宣称场控制内容/语气。")

        # --- string-core experimental mode overrides (fast+slow+behavior → soft-prefix)
        sc = state.get("string_core") or {}
        if sc.get("enabled"):
            mods = sc.get("modules") or []
            mod_s = " · ".join(
                f"{m.get('label', m.get('id', '?'))}{'✓' if m.get('trained') else '○未训'}"
                for m in mods
            )
            ro_sc = sc.get("readout") or {}
            if not status_text:
                self._set("status", "● 就绪 · 弦实验模式" + (" · MOCK" if mock else ""),
                          T.AMBER if mock else T.CYAN_SOFT)
            self._set("field_backend", "string 弦核心（fast+slow+behavior → 连续 soft-prefix；无原文历史进 Qwen）")
            self._set("field_t", f"槽 {ro_sc.get('layout_full', '—')} · 状态 {_short_hex(sc.get('state_sha256'), 12)}")
            self._set("top_tokens", mod_s or "—", "#8FEAFF")
            self._set("matches", "弦模式不读历史原文；历史仅存档/回退")
            self._set("speak_p", f"turns {sc.get('turns_completed', '—')} · mode {sc.get('mode', '—')} · 不调 Qwen 的自言自语未开")
            self._set("readout_mode", f"连续 soft-prefix · {ro_sc.get('layout_full', '—')} 槽 · readout trained={ro_sc.get('trained')}")
            self._set("readout_note", "弦实验模式：fast/slow/behavior；能力边界见 README §10.6；不宣称弦即上下文已实现。")
            self._set("field_note", "弦实验模式下无消息自主演化暂为 no-op；后台 tick 仅手写场模式生效。")

        # --- budget
        budget = state.get("budget") or startup.get("param_budget")
        if budget:
            total = budget.get("conservative_total_params")
            limit = budget.get("limit_total_params")
            qwen = (budget.get("qwen") or {}).get("checkpoint_params")
            ours = (budget.get("ours") or {}).get("total_params")
            headroom = budget.get("headroom_params")
            within = bool(budget.get("within_budget"))
            self._set("budget_total", f"{_fmt_billion(total)} / {_fmt_billion(limit)}（{_fmt_int(total)}）",
                      T.CYAN_SOFT)
            self._bar_frac = float(total) / float(limit) if total and limit else 0.0
            self._bar_over = not within
            self._draw_bar()
            self._set("budget_detail", f"官方 Qwen 完整 checkpoint {_fmt_int(qwen)}（冻结）+ 本产品 {_fmt_int(ours)}")
            self._set("budget_headroom", f"{_fmt_int(headroom)}（{_fmt_billion(headroom)}）")
            self._set("budget_status", "✓ 在 3B 内" if within else "✗ 超出预算，引擎应拒绝启动", T.GREEN if within else T.RED)
            note = "按完整官方 checkpoint 保守计（含未加载的 vision/MTP）；运行时只加载文本解码器。"
            if mock:
                note = "MOCK：不加载 Qwen 权重；预算按完整官方 checkpoint 保守口径计算。"
            self._set("budget_note", note)

        # --- guard
        guard = state.get("guard") or startup.get("guard")
        if guard:
            ok = bool(guard.get("ok"))
            enabled = bool(guard.get("guard_enabled", True))
            self._set("guard_status", ("正常 ✓（启用）" if enabled else "未启用（仅调试）") if ok else "异常 ✗：有被拦截或梯度开启调用",
                      T.GREEN if (ok and enabled) else (T.AMBER if ok else T.RED))
            self._set("guard_blocks", f"backward {guard.get('backward_calls_blocked', 0)} · autograd.grad {guard.get('autograd_grad_calls_blocked', 0)} · optimizer.step {guard.get('optimizer_steps_blocked', 0)}")
            self._set("guard_calls", f"跟踪模型调用 {guard.get('tracked_model_calls', 0)} 次 · 梯度开启下调用 {guard.get('grad_enabled_model_calls', 0)} 次")
            self._set("guard_note", "运行时只推理：禁止 backward / autograd.grad / optimizer.step；退出时校验参数哈希（后）。")

        # --- last turn
        if last:
            tm = last.get("timing") or {}
            ctx = last.get("context") or {}
            vram = last.get("vram") or {}
            first = tm.get("time_to_first_text_s")
            total = tm.get("total_s")
            self._set("lat_first", f"{'—' if first is None else f'{float(first):.2f}s'} / {'—' if total is None else f'{float(total):.2f}s'}")
            gen = ctx.get("gen_tokens")
            tps = tm.get("tok_per_s")
            if last.get("mock"):
                self._set("lat_tokens", f"{gen if gen is not None else '—'} tok（MOCK 占位，不计速度）")
            else:
                self._set("lat_tokens", f"{gen if gen is not None else '—'} tok · {tps if tps is not None else '—'} tok/s")
            txtra = ""
            if ctx.get("dropped_history_turns"):
                txtra += f" · 丢弃历史 {ctx.get('dropped_history_turns')} 轮"
            if ctx.get("user_truncated"):
                txtra += " · 当前消息被截断"
            self._set("lat_context", f"{ctx.get('total_tokens', '—')} / {ctx.get('limit', '—')} tokens{txtra}")
            stop = STOP_REASON_ZH.get(str(tm.get("stop_reason")), str(tm.get("stop_reason") or "—"))
            self._set("lat_stop", f"{stop} · 场 {tm.get('field_ms', '—')}ms · 构建 {tm.get('prompt_build_ms', '—')}ms")
            if last.get("mock"):
                self._set("lat_vram", "MOCK：不加载 Qwen 权重（无真实显存数据）", T.MUTED)
            elif vram.get("cuda"):
                self._set("lat_vram", f"本进程 {vram.get('allocated_gb', '—')}GB · 峰值 {vram.get('peak_allocated_gb', '—')}GB · 全卡 {vram.get('used_gb', '—')}/{vram.get('total_gb', '—')}GB（含其他程序）")
            elif vram:
                self._set("lat_vram", f"未使用 CUDA（device={vram.get('device', '—')}）")
            else:
                self._set("lat_vram", "—")
            s = last.get("safety")
            if isinstance(s, dict):
                if not s.get("enabled", True):
                    self._set("safety", "未启用（safety.enabled=false；不建议产品默认关闭）", T.AMBER)
                elif s.get("crisis"):
                    extra = "固定安全兜底已用" if s.get("fallback_used") else "模型安全回复通过检查"
                    self._set("safety", f"危机安全模式：场前缀/文本提示已关闭 · {extra}。确定性规则，非临床评估；紧急情况请拨 120 / 110。",
                              "#FFC48A")
                else:
                    self._set("safety", "未触发（确定性规则检查通过；非临床评估）", T.TEXT_SOFT)
            else:
                self._set("safety", "—（旧记录无此字段）", T.MUTED)
        else:
            for key in ("lat_first", "lat_tokens", "lat_context", "lat_stop", "lat_vram"):
                self._set(key, "—（还没有对话）" if key == "lat_first" else "—")
            self._set("safety", "—（还没有对话）")

        # --- 拟人弦 v2 (humanlike) overrides: dedicated card + repurposed field/readout cards
        self._update_humanlike(hl, kind, state, startup, last, mock, rt=rt_info)
        if realtime_on:
            st_merged = self._merge_selftalk_items(st_info, self_talk_items)
            self._update_selftalk(st_info, st_merged)

        # --- files
        self._set("state_dir", str(meta.get("state_dir") or "—"))
        logp = startup.get("log_path") or state.get("log_path") or "—"
        self._set("log_path", str(logp))
        self._set("boundary", self._boundary_text())

    @staticmethod
    def _merge_selftalk_items(st: dict, app_items: list[dict] | None) -> list[dict]:
        merged: list[dict] = []
        seen: set[tuple[str, str]] = set()
        for it in list((st or {}).get("recent") or []) + list(app_items or []):
            if not isinstance(it, dict):
                continue
            key = (str(it.get("text") or ""), str(it.get("ts") or ""))
            if not key[0] or key in seen:
                continue
            seen.add(key)
            merged.append(it)

        def _ts_key(x: dict) -> float:
            try:
                v = eb._ts_num(x.get("ts"))
                return float(v) if isinstance(v, (int, float)) else 0.0
            except Exception:
                return 0.0

        merged.sort(key=_ts_key)
        return merged[-3:]

    def _update_selftalk(self, st: dict, items: list[dict]) -> None:
        if "st_status" not in self._v:
            return
        # compact monologue line inside the top realtime card (so it is visible without scrolling)
        if "hl_st_brief" in self._v:
            if items:
                last_it = items[-1]
                txt_b = " ".join(str(last_it.get("text") or "").split())
                if len(txt_b) > 64:
                    txt_b = txt_b[:64] + "…"
                tag_b = "chat·主动" if last_it.get("proactive") else "inner"
                st_en = st.get("enabled")
                cnt = st.get("total_count") if st.get("total_count") is not None else (st.get("self_msgs_fed") or len(items))
                brief = f"已生成 {cnt if cnt is not None else '—'} 条 · 最近 [{tag_b}{'·MOCK' if last_it.get('mock') else ''}] 「{txt_b}」"
                if st_en is not None and not st_en:
                    brief = "已关闭（mode off）· 最近 " + brief
                self._set("hl_st_brief", brief, "#9DF2C8")
            elif st.get("enabled") is False or st.get("mode") == "off":
                self._set("hl_st_brief", "未启用（mode off）", T.MUTED)
            elif st.get("enabled") is None:
                self._set("hl_st_brief", "—（引擎未返回 self_talk 状态）", T.MUTED)
            else:
                self._set("hl_st_brief", f"已启用 · mode {st.get('mode') or 'both'} · 暂无独白（候选命中后生成；默认频率下可能数十分钟不出现）", T.TEXT_SOFT)
        enabled = st.get("enabled")
        mode = st.get("mode")
        due = st.get("due")
        ev = st.get("events")
        ev_n = len(ev) if isinstance(ev, list) else ev
        if enabled is None:
            self._set("st_status", "—（引擎未返回 self_talk 状态；可能 product 尚未接入独白）", T.MUTED)
        elif not enabled or mode == "off":
            self._set("st_status", f"未启用（mode={mode or 'off'}；--self-talk-mode both/inner/chat 可启用；仅实时纯弦）", T.AMBER)
        else:
            bits = [f"已启用 · mode {mode or 'both'}"]
            if st.get("active") is False:
                bits.append("未激活")
            if st.get("mock"):
                bits.append("MOCK")
            pr, pe = st.get("p_speak_raw"), st.get("p_speak_eff")
            if pr is not None or pe is not None:
                bits.append(f"p_speak raw={_fmt_num(pr, 2) if pr is not None else '—'} → eff={_fmt_num(pe, 2) if pe is not None else '—'}")
            cand = st.get("candidates")
            cand_n = len(cand) if isinstance(cand, list) else cand
            trig = st.get("triggers")
            trig_n = len(trig) if isinstance(trig, list) else trig
            if cand_n is not None:
                bits.append(f"候选 {cand_n}")
            if trig_n is not None:
                bits.append(f"触发 {trig_n}")
            if ev_n is not None:
                bits.append(f"events {ev_n}")
            if due:
                bits.append("本轮 due")
            if st.get("min_interval_s") is not None:
                bits.append(f"min_interval {_fmt_num(st.get('min_interval_s'), 1)}s")
            if st.get("cooldown_s") is not None:
                bits.append(f"冷却 {_fmt_num(st.get('cooldown_s'), 1)}s")
            na = st.get("next_allowed_at")
            if na is not None:
                try:
                    if isinstance(na, (int, float)):
                        bits.append("下次允许 " + datetime.fromtimestamp(float(na)).strftime("%H:%M:%S"))
                    else:
                        bits.append(f"下次允许 {na}")
                except Exception:
                    bits.append(f"下次允许 {na}")
            if st.get("proactive_prob") is not None:
                bits.append(f"主动概率 {_fmt_num(st.get('proactive_prob'), 2)}")
            if st.get("self_msgs_fed") is not None:
                bits.append(f"self_msgs_fed={st.get('self_msgs_fed')}")
            self._set("st_status", " · ".join(bits), T.GREEN if (due or ev_n) else T.TEXT_SOFT)
        inner = st.get("inner_count")
        chat = st.get("proactive_count")
        total = st.get("total_count") if st.get("total_count") is not None else st.get("self_msgs_fed")
        n_items = len(items or [])
        cbits: list[str] = []
        if total is not None:
            cbits.append(f"独白 {total} 条")
        elif n_items:
            cbits.append(f"界面显示独白 {n_items} 条")
        else:
            cbits.append("尚无独白记录")
        if inner is not None:
            cbits.append(f"inner {inner}")
        if chat is not None:
            cbits.append(f"chat/主动 {chat}")
        if n_items:
            cbits.append(f"近 {n_items} 条已显示")
        if st.get("self_msgs_fed") is not None:
            cbits.append(f"self_msgs_fed={st.get('self_msgs_fed')}")
        if st.get("last_writeback_at"):
            cbits.append(f"last_writeback={str(st.get('last_writeback_at'))[-8:]}")
        self._set("st_count", " · ".join(cbits), T.TEXT_SOFT if (n_items or total) else T.MUTED)
        if items:
            lines: list[str] = []
            for it in items[-3:]:
                ts = eb._ts_num(it.get("ts"))
                tstr = ""
                try:
                    if isinstance(ts, (int, float)):
                        tstr = datetime.fromtimestamp(float(ts)).strftime("%H:%M:%S")
                    elif ts:
                        tstr = str(ts)[-8:]
                except Exception:
                    tstr = ""
                mode_i = str(it.get("mode") or "")
                tag = "chat·主动" if it.get("proactive") else ("inner" if mode_i in ("inner", "") else mode_i)
                tag = f"[{tag}{'·MOCK' if it.get('mock') else ''}]"
                txt = " ".join(str(it.get("text") or "").split())
                if len(txt) > 96:
                    txt = txt[:96] + "…"
                extra: list[str] = []
                if it.get("p_speak_eff") is not None:
                    extra.append(f"p={_fmt_num(it.get('p_speak_eff'), 2)}")
                if it.get("candidate") is not None:
                    extra.append(f"候选{it.get('candidate')}")
                lines.append(f"{tstr} {tag} 「{txt}」" + (" · " + " ".join(extra) if extra else ""))
            self._set("st_recent", "\n".join(lines), "#C9F2FF")
        else:
            self._set("st_recent", "—（暂无独白；self_talk 候选命中后生成；inner 只进此区，chat 命中时同时作为助手气泡）", T.MUTED)
        self._set("st_note", "边界：自言自语/主动开口是机制演示与实验（后台弦→候选→单 Qwen 生成；tick 本身不调 Qwen），不代表真实意识/情绪/真人；可能不贴题/重复；不宣称稳定拟人。默认 both：独白区显示 + 按概率主动开口并写历史；inner 只显示独白区；--self-talk-mode off 可关。安全护栏仍确定性规则（非临床）。", T.FAINT)

    @staticmethod
    def _boundary_text() -> str:
        return ("本地程序，不是真人；场/拟人弦状态仅作 soft-prefix 与语气调制，不代表真实情绪或意识；"
                "读出控制与拟人效果未被证明；fast 召回为实验性（可能漏/错/串），不宣称已记住。"
                "运行时只推理：无 backward / optimizer.step / 在线反传。")

    @staticmethod
    def _format_knobs(knobs: dict) -> str:
        if not knobs:
            return "—"
        try:
            return (
                f"med_I {float(knobs.get('med_I', 0)):.2f} · sigma_a {float(knobs.get('sigma_a', 0)):.3f} · "
                f"drive {float(knobs.get('drive_strength', 0)):.1f} · top_k {int(knobs.get('top_k', 0))} · "
                f"gain {float(knobs.get('prefix_gain', 0)):.2f} · temp {float(knobs.get('temperature', 0)):.2f} · "
                f"max_new {int(knobs.get('max_new_tokens', 0))}"
            )
        except Exception:
            return "—"
