#!/usr/bin/env python
"""涌澜之心 / SurgeMind desktop entry point.

    D:\\SurgeMind\\.venv\\Scripts\\python.exe -X utf8 main.py [--mock] [--profile ...] ...

Normally launched via start_surgemind.bat (which sets PYTHONUTF8=1, clears
ELECTRON_RUN_AS_NODE, cd's to this directory and uses .venv's Python).
"""
from __future__ import annotations

import argparse
import ctypes
import sys
import traceback
from datetime import datetime
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from surgechat import APP_NAME, APP_VERSION  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="SurgeMind",
        description="SurgeMind（涌澜之心）桌面端：冻结 Qwen3.5-2B 本地对话壳（Tkinter）；双击默认进入拟人弦·实时（--humanlike --humanlike-realtime，纯弦上下文）；保留旧 hybrid（--humanlike）、经典 history+field 与旧 --string 入口。",
        epilog="说明：本地程序，不是真人；快慢弦涨落/拟人弦状态只作内部状态与调制，不代表真实情绪或意识；实时涨落与机制可视化≠人评/像人；fast 召回为实验性；安全护栏是确定性规则，非临床评估。",
    )
    ap.add_argument("--mock", action="store_true",
                    help="离线集成 mock：不加载 Qwen 权重，回复带 [mock] 占位文本（不代表真实生成）")
    ap.add_argument("--profile", choices=["product", "experimental"], default=None,
                    help="启动档位：product（默认保守档）/ experimental（实验探索档）")
    ap.add_argument("--conversation", default=None,
                    help="会话 id（默认 gui_main，或上次使用的会话；与 CLI 的 main 分开）")
    ap.add_argument("--new", action="store_true", help="启动时新开一个带时间戳的 GUI 会话（gui-YYYYMMDD-HHMMSS）")
    ap.add_argument("--config", default=None,
                    help="额外引擎配置 JSON（与 CLI --config 同义；覆盖 default.json/档位）")
    ap.add_argument("--humanlike", action="store_true",
                    help="启用拟人弦 v2（hybrid：fast 事实召回 + slow+FiLM 语气调制 + behavior3 系拟人 prompt + 最近几轮原文；与旧 --string 互斥；实时纯弦需再加 --humanlike-realtime；默认入口自动带两者）")
    ap.add_argument("--humanlike-realtime", action="store_true",
                    help="实时纯弦模式（升级拟人弦 v2；隐含 --humanlike）：快慢两根弦实时涨落 + 纯弦当上下文（Qwen prompt 只含静态 behavior3 system + 【记忆】+ 当前句，不放最近原文）；默认入口 bat/lnk 自动加；与 --string/--classic/--humanlike-hybrid 互斥")
    ap.add_argument("--humanlike-hybrid", action="store_true",
                    help="强制旧 hybrid（--humanlike 不带 realtime；用于 --config 里 realtime 被打开时切回 hybrid；与 --humanlike-realtime 互斥）")
    ap.add_argument("--realtime-tick-ms", type=int, default=None,
                    help="实时纯弦：APP 后台 tick 调度间隔毫秒（product 默认 500，后台建议 250–500；仅 --humanlike-realtime）")
    ap.add_argument("--realtime-top-k", type=int, default=None,
                    help="实时纯弦：覆盖实时弦 top-k（product 默认 2；仅 --humanlike-realtime）")
    ap.add_argument("--realtime-field-weight", type=float, default=None,
                    help="实时纯弦：覆盖实时快弦场权重 / gate 锐度（product 默认 3.0；仅 --humanlike-realtime）")
    ap.add_argument("--realtime-slow-mod-scale", type=float, default=None,
                    help="实时纯弦：覆盖实时慢弦 slow_mod 调制强度（product 默认 1.0；仅 --humanlike-realtime）")
    ap.add_argument("--realtime-slow-tone-gain", type=float, default=None,
                    help="实时纯弦：覆盖慢弦→FiLM 强度调制增益 slow_tone_gain（product 默认 0.2；0=严格 β=.25；仅 --humanlike-realtime）")
    ap.add_argument("--self-talk-mode", choices=["inner", "chat", "both", "off"], default=None,
                    help="弦·独白/主动开口：inner=只进独白区；chat=命中时作为助手气泡并写历史；both=独白 + 按概率主动开口（product 默认 both）；off=关闭；仅实时纯弦生效")
    ap.add_argument("--self-talk-min-interval", type=float, default=None,
                    help="弦·独白最短间隔（秒；product 默认见配置；真实 smoke 可临时调短如 4–6s 验证机制，会记录配置）")
    ap.add_argument("--self-talk-proactive-prob", type=float, default=None,
                    help="弦·独白命中时主动开口（chat 气泡）的概率（0–1；product 默认见配置）")
    ap.add_argument("--self-talk-trigger-boost", type=float, default=None,
                    help="弦·独白触发候选 boost（实验/自测用，若 product 支持；会记录配置）")
    ap.add_argument("--self-talk-max-per-minute", type=int, default=None,
                    help="弦·独白每分钟最多生成次数（product 默认 2）")
    ap.add_argument("--classic", action="store_true",
                    help="强制经典模式（旧 history+field 路径；start_surgemind.bat 检测到它时不再自动加 --humanlike；与 --humanlike 不能同时显式给）")
    ap.add_argument("--humanlike-profile", choices=["balanced", "calm", "warm"], default=None,
                    help="拟人弦 v2 参数预设：balanced（默认）/ calm（更平静短句）/ warm（更温和，仍禁套话）；仅 --humanlike 生效")
    ap.add_argument("--humanlike-beta", type=float, default=None,
                    help="覆盖 slow+FiLM 的 β（默认 0.25；产品范围 0–2；仅 --humanlike 生效）")
    ap.add_argument("--humanlike-recent-turns", type=int, default=None,
                    help="覆盖最近原文轮数（默认 4；产品范围 1–8；仅 --humanlike 生效）")
    ap.add_argument("--humanlike-temperature", type=float, default=None,
                    help="覆盖拟人档 temperature（默认 0.75；仅 --humanlike 生效）")
    ap.add_argument("--humanlike-max-new-tokens", type=int, default=None,
                    help="覆盖拟人档单轮生成上限（默认 160；仅 --humanlike 生效）")
    ap.add_argument("--string", action="store_true",
                    help="启用旧弦实验模式（fast 快读出 + slow 黑盒 L3 + behavior 连续 soft-prefix；无历史原文进 Qwen；与 --humanlike 互斥；旧默认仍走旧场+history 路径）")
    ap.add_argument("--string-mode", choices=["string", "history", "none"], default=None,
                    help="弦模式（仅 --string 生效）：string=D 弦读出 / history=A 历史回退 / none=C 无状态对照")
    ap.add_argument("--fast-ckpt", default=None, help="覆盖弦快读出 ckpt（相对产品根或绝对路径）")
    ap.add_argument("--slow-ckpt", default=None, help="覆盖慢 L3 ckpt（默认产品 checkpoints/slow_l3_*）")
    ap.add_argument("--behavior-ckpt", default=None, help="覆盖行为/本能头 ckpt")
    ap.add_argument("--behavior-mode", choices=["ckpt", "rule", "off"], default=None,
                    help="覆盖行为头模式：ckpt 正式模型 / rule 占位规则 / off 关闭")
    ap.add_argument("--no-adaptive", action="store_true",
                    help="关闭后台场自主演化的自适应步长（退回固定 field.tick_seconds）")
    ap.add_argument("--product-root", default=None,
                    help="product/surge_chat_v0 路径（默认自动按 app 相对位置解析，或环境变量 SURGECHAT_PRODUCT_ROOT）")
    ap.add_argument("--state-dir", default=None,
                    help="覆盖引擎状态目录（默认与 CLI 相同：product/surge_chat_v0/state；测试建议指向 app/data 下隔离目录）")
    ap.add_argument("--logs-dir", default=None,
                    help="覆盖引擎日志目录（默认 product/surge_chat_v0/logs；测试建议指向 app/data 下隔离目录）")
    ap.add_argument("--measured-runtime-file", default=None,
                    help="覆盖 measured_runtime.json 写入路径（避免改动 product/config/measured_runtime.json）")
    ap.add_argument("--no-tray", action="store_true",
                    help="不创建右下角系统托盘图标（默认创建；--auto-test 自动不创建；关闭窗口=退出而不是隐藏到托盘）")
    ap.add_argument("--auto-test", action="store_true",
                    help="自测：就绪后按顺序自动发送 1–3 条内置消息并保存/关闭，结果写入 logs/auto/（用于验收，无人工操作）")
    ap.add_argument("--auto-turns", type=int, default=2, choices=[1, 2, 3],
                    help="--auto-test 发送的消息条数（默认 2；mock 验证可用 3）")
    ap.add_argument("--auto-hold-ms", type=int, default=0,
                    help="--auto-test 发完消息后保持窗口打开的时间（毫秒，供外部截图/人工观察；默认立即关闭）")
    ap.add_argument("--auto-start-delay-ms", type=int, default=650,
                    help="自动测试：引擎就绪后等待多少毫秒再发第一条（默认 650；真实 realtime+self-talk smoke 可调大，让首条独白/后台 tick 先发生）")
    ap.add_argument("--version", action="version", version=f"{APP_NAME} 桌面壳 {APP_VERSION}（Tkinter shell over product/surge_chat_v0）")
    return ap


def _crash_log(tb: str) -> Path:
    try:
        d = APP_ROOT / "logs" / "gui"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"crash_{datetime.now().strftime('%Y%m%d-%H%M%S')}_{__import__('os').getpid()}.log"
        p.write_text(tb, encoding="utf-8")
        return p
    except Exception:
        return APP_ROOT / "logs"


def _native_error(title: str, text: str) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(0, text, title, 0x10 | 0x4000)
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        from surgechat.app import run_app
        return run_app(args)
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - last-resort diagnostics
        tb = traceback.format_exc()
        path = _crash_log(tb)
        msg = f"{APP_NAME} 启动失败：{type(exc).__name__}: {exc}\n\n详细日志：{path}"
        try:
            if sys.stderr is not None:
                print(msg, file=sys.stderr, flush=True)
        except Exception:
            pass
        if not args.auto_test:
            _native_error(f"{APP_NAME} 启动失败", msg + "\n\n可先尝试 --mock 判断是否为模型/显存问题。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
