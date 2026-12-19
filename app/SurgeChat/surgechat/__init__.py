"""涌澜之心 / SurgeMind desktop shell (Tkinter) built on the verified `surge_chat` engine.

The GUI never re-implements the model or the fluctuation field: it imports the
product package from `product/surge_chat_v0` and drives `ChatEngine.chat_turn`.
Everything in this package is presentation, configuration overlay and process
lifecycle glue.
"""
from __future__ import annotations

APP_NAME = "SurgeMind"
APP_NAME_ZH = "涌澜之心"
APP_NAME_EN = "SurgeMind"
APP_VERSION = "0.4.0"
APP_TAGLINE = "涌澜之心 · 本地小型对话伙伴 · 总参数 <3B · 运行时无梯度"
APP_BOUNDARY = "本地程序，不是真人；快慢弦状态只作内部状态与调制，不代表真实情绪或意识。当前自用实验版未启用安全护栏/内容限制；后续开发者可按需加回。"
