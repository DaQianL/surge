"""Chinese CLI entry point for SurgeChat v0.

Run from the product directory:
    python -X utf8 -m surge_chat
    start_surge_chat.bat            (Windows one-click)
    python -X utf8 -m surge_chat --mock   (offline integration, no Qwen weights)
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

from . import __version__
from .config import deep_update, load_config
from .engine import ChatEngine
from .instinct import TENDENCY_LABELS_ZH
from .param_budget import QWEN_HEADROOM_PARAMS, QWEN_OFFICIAL_PARAMS

BANNER = [
    "=" * 72,
    " SurgeChat v0 · 本地小型对话成品（总参数 <3B；Qwen3.5-2B 冻结 + 真实 token 涨落场）",
    " 说明：我是本地程序，不是真人；场状态只作为 soft-prefix 影响措辞，不代表真实情绪或意识。",
    "=" * 72,
]

HELP_TEXT = """可用命令：
  /state            查看会话、场状态/弦模式、倾向读数、参数预算、显存与日志路径
  /meditate [N]     仅让场空转 N 个 tick（默认 20，最大 500）作诊断；不调用 Qwen，不自言自语（旧场路径；弦模式下不更新弦状态）
  /mode string|history|none   仅 --string 启用时：D 弦 / A 历史回退 / C 无状态对照（A/C 不更新弦状态）
  /help             显示本帮助
  exit / quit       保存并退出（Ctrl+C 也可）
普通输入会直接得到回复；用户消息不经过 p_speak 闸门，空闲不会自动调 Qwen。
弦核心默认关闭；加 --string 启用（--string-mode 选模式，--fast-ckpt/--slow-ckpt/--behavior-ckpt 覆盖模块）。
拟人弦 v2 默认关闭；加 --humanlike 启用（fast 召回【记忆】+ 最近 2–4 轮原文 + slow+FiLM v3a 语气 hooks；与 --string 互斥）；
  --humanlike-profile balanced|calm|warm；--humanlike-beta/--humanlike-recent-turns/--humanlike-temperature/--humanlike-max-new-tokens 可调。
实时纯弦（18:35 新档）：--humanlike-realtime（隐含 --humanlike；快慢两根弦实时涨落 + 场门控召回 + 纯弦上下文，prompt 不放最近原文）；
  --realtime-tick-ms/--realtime-top-k/--realtime-field-weight/--realtime-slow-mod-scale/--realtime-slow-tone-gain；旧 hybrid 用 --humanlike 或 --humanlike-hybrid；--string 仍互斥。
自主演化：APP 后台调度器调用 engine.autonomous_tick(n)，只让场自己涨落，不调用 Qwen、不写 history、不自言自语；默认自适应调度（[0.05,1.0]s），--no-adaptive 退回固定 field.tick_seconds；--no-autonomous 可关闭（humanlike 下恒 no-op）。"""


def _reconfigure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="surge_chat",
        description="SurgeChat v0：冻结 Qwen3.5-2B + 持久化真实 token 涨落场的本地中文对话成品",
    )
    ap.add_argument("--config", default=None, help="额外配置 JSON（覆盖 config/default.json 对应字段）")
    ap.add_argument("--profile", default=None, help="预设档位：product（默认保守档）/ experimental（实验探索档）；详见 TUNING.md")
    ap.add_argument("--conversation", default=None, help="会话 id（默认 main）；同一 id 跨重启恢复同一根弦与历史")
    ap.add_argument("--new", action="store_true", help="新建一个带时间戳的会话 id 而不是恢复 main")
    ap.add_argument("--backend", default=None, help="场后端：field_real（默认128）/ field_real_v1_512（旧512实验）/ field_real_v1_512_sparse（512稀疏+抗hub实验）/ exp6_neural（实验）")
    ap.add_argument("--readout", default=None, choices=["soft_prefix_topk", "none", "shuffled_topk", "head"],
                    help="读出模式（默认 soft_prefix_topk 零训练基线）")
    ap.add_argument("--top-k", type=int, default=None, help="soft prefix 取场 top-k（默认 8）")
    ap.add_argument("--mock", action="store_true", help="离线集成 mock：不加载 Qwen 权重，回复带 [mock]（不代表真实生成）")
    ap.add_argument("--device", default=None, help="覆盖 model.device：cuda / cpu")
    ap.add_argument("--no-verify-hash", action="store_true", help="跳过参数哈希前后自检（仅调试；验证与日常请勿使用）")
    ap.add_argument("--no-stats", action="store_true", help="不打印每轮状态/延迟统计行")
    ap.add_argument("--show-tendencies", action="store_true", help="每轮额外打印行为倾向读数（靠近/回避/主动/安静/亲近/警觉）")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="覆盖单轮生成硬上限（默认 224；另有句界软停，凑够 96 token 后于句末停止）")
    ap.add_argument("--max-context-tokens", type=int, default=None, help="覆盖上下文档位（默认 8192）")
    ap.add_argument("--field-data", default=None, help="覆盖当前场后端的 data_npz（可用于 synthetic 数据）")
    ap.add_argument("--exp6-checkpoint", default=None, help="覆盖 exp6_neural 后端的 checkpoint 路径")
    ap.add_argument("--readout-head", default=None, help="读出头 checkpoint（配合 --readout head）")
    ap.add_argument("--string", action="store_true", help="启用弦核心（StringEngine：fast 6 + slow 6 + behavior 4 连续 soft-prefix；等价 string_core.enabled=true；默认仍走旧 field+history 路径）")
    ap.add_argument("--string-mode", default=None, choices=["string", "history", "none"], help="弦模式：string=D 弦（默认）/ history=A 历史回退 / none=C 无状态对照；需启用弦核心（--string 或配置 enabled=true）才生效")
    ap.add_argument("--fast-ckpt", default=None, help="覆盖 string_core.fast_checkpoint（相对产品根目录或绝对路径；默认 checkpoints/msctx_v2_natural.pt）")
    ap.add_argument("--slow-ckpt", default=None, help="覆盖 string_core.slow_checkpoint（默认 checkpoints/slow_l3_untrained.pt）")
    ap.add_argument("--behavior-ckpt", default=None, help="覆盖 string_core.behavior_checkpoint（默认 checkpoints/bh_ngram_v1.pt；同时默认 behavior_mode=ckpt）")
    ap.add_argument("--behavior-mode", default=None, choices=["ckpt", "rule", "off"], help="覆盖 string_core.behavior_mode：ckpt=exp18 ckpt / rule=占位规则 / off=关闭")
    ap.add_argument("--no-autonomous", action="store_true", help="关闭场自主演化（覆盖 field.autonomous_evolution=false；聊天轮行为不变）")
    ap.add_argument("--tick-seconds", type=float, default=None, help="覆盖 field.tick_seconds（基准/回退间隔，默认 0.2 秒；自适应关闭时 APP 按它固定调度）")
    ap.add_argument("--no-adaptive", action="store_true", help="关闭 APP 自主演化自适应调度（覆盖 field.autonomous_adaptive=false；退回固定 field.tick_seconds）")
    ap.add_argument("--humanlike", action="store_true", help="启用拟人弦 v2（humanlike：fast 召回【记忆】块 + 最近 2–4 轮原文 + slow+FiLM v3a 语气 hooks；等价 humanlike.enabled=true；默认仍走旧 history+field；与 --string 互斥）")
    ap.add_argument("--humanlike-profile", default=None, choices=["balanced", "calm", "warm"], help="拟人档参数 preset：balanced（默认）/ calm（更平静短句）/ warm（更温和，仍禁套话）")
    ap.add_argument("--humanlike-beta", type=float, default=None, help="覆盖 slow+FiLM beta（默认 0.25；范围 0–2）")
    ap.add_argument("--humanlike-recent-turns", type=int, default=None, help="覆盖最近原文轮数（默认 4；1–8）")
    ap.add_argument("--humanlike-temperature", type=float, default=None, help="覆盖拟人档 temperature（默认 0.75）")
    ap.add_argument("--humanlike-max-new-tokens", type=int, default=None, help="覆盖拟人档单轮生成上限（默认 160）")
    ap.add_argument("--humanlike-realtime", action="store_true", help="实时纯弦模式（隐含 --humanlike）：持久快弦+慢弦实时涨落、场门控召回、纯弦上下文（prompt 不放最近原文）；与 --string 互斥；旧 hybrid 用 --humanlike 不加本项")
    ap.add_argument("--humanlike-hybrid", action="store_true", help="强制旧 hybrid 拟人档（--humanlike 不带 realtime；覆盖配置 humanlike.realtime.enabled=false）；与 --humanlike-realtime 互斥")
    ap.add_argument("--realtime-tick-ms", type=int, default=None, help="实时纯弦后台 tick 建议间隔 ms（默认 500；APP 每间隔调 autonomous_tick(1)）")
    ap.add_argument("--realtime-top-k", type=int, default=None, help="场门控保留 facts 数（默认 2）")
    ap.add_argument("--realtime-field-weight", type=float, default=None, help="场门控锐度 field_weight（默认 3.0）")
    ap.add_argument("--realtime-slow-mod-scale", type=float, default=None, help="slow_mod→fast 耦合强度（默认 1.0；0=中性 mods）")
    ap.add_argument("--realtime-slow-tone-gain", type=float, default=None, help="持久慢弦→FiLM β 强度增益（默认 0.2；0=关；β_eff=β×clip(1+gain×signal,0.75,1.25)）")
    ap.add_argument("--self-talk-mode", default=None, choices=["both", "inner", "chat", "off"], help="实时纯弦自言自语：both（默认：独白必记+按概率主动气泡）/ inner（只记独白）/ chat（只主动气泡）/ off；autonomous_tick 只报 due，Qwen 生成由 worker 调 generate_self_talk")
    ap.add_argument("--self-talk-min-interval", type=float, default=None, help="自言自语最小间隔秒（默认 20；真实 smoke 可缩短如 4–6；冷却内 due=false）")
    ap.add_argument("--self-talk-proactive-prob", type=float, default=None, help="候选命中时主动发聊天气泡概率（默认 0.35；both/chat 生效；只记独白不受影响）")
    ap.add_argument("--self-talk-max-per-minute", type=int, default=None, help="每分钟最多自言自语生成次数（默认 2）")
    ap.add_argument("--self-talk-trigger-boost", type=float, default=None, help="P1 trigger_bias 附加（默认 1.5；0=native P1；仅加 bias，不改 P1 采样/不应期/链预算）")
    ap.add_argument("--version", action="version", version=f"SurgeChat {__version__}")
    return ap


def make_config(args) -> dict:
    # 1) apply named profile (product conservative / experimental exploratory)
    #    Order (later wins): default.json baseline -> profiles[profile].overrides
    #    -> --config file -> CLI flags.  The custom file is read separately so it can
    #    override any profile knob (and can itself set "profile" when --profile absent).
    base = load_config(None)
    custom = {}
    if args.config:
        custom = json.loads(Path(args.config).read_text(encoding="utf-8"))
    profiles = dict(base.get("profiles") or {})
    if isinstance(custom.get("profiles"), dict):
        profiles.update(custom["profiles"])
    profile = args.profile or custom.get("profile") or base.get("profile") or "product"
    if profile not in profiles:
        raise SystemExit(f"未知档位 profile={profile!r}；可选：{', '.join(sorted(k for k in profiles if not k.startswith('_')))}")
    cfg = load_config(None)
    deep_update(cfg, profiles[profile].get("overrides") or {})
    deep_update(cfg, custom)
    cfg["active_profile"] = profile
    overrides: dict = {}
    if args.conversation:
        overrides["conversation_id"] = args.conversation
    if args.backend:
        overrides.setdefault("field", {})["backend"] = args.backend
    if args.device:
        overrides.setdefault("model", {})["device"] = args.device
    if args.max_new_tokens is not None:
        overrides.setdefault("model", {})["max_new_tokens"] = int(args.max_new_tokens)
    if args.max_context_tokens is not None:
        overrides.setdefault("context", {})["max_context_tokens"] = int(args.max_context_tokens)
    if args.readout:
        overrides.setdefault("readout", {})["mode"] = args.readout
    if args.top_k is not None:
        overrides.setdefault("readout", {})["top_k"] = int(args.top_k)
    if args.mock:
        overrides.setdefault("runtime", {})["mock"] = True
    if args.no_verify_hash:
        overrides.setdefault("runtime", {})["verify_param_hash"] = False
    if args.no_stats:
        overrides.setdefault("runtime", {})["show_stats"] = False
    if args.show_tendencies:
        overrides.setdefault("runtime", {})["show_tendencies"] = True
    if args.readout_head:
        overrides.setdefault("readout", {}).setdefault("head", {})["checkpoint"] = args.readout_head
    if args.field_data:
        # applied after backend resolution below
        overrides.setdefault("_field_data_override", args.field_data)
    if args.exp6_checkpoint:
        overrides.setdefault("_exp6_checkpoint_override", args.exp6_checkpoint)
    # New flags are read via getattr so external callers with an older / smaller
    # argparse.Namespace (e.g. APP engine_bridge._ns()) never crash with AttributeError.
    _string = bool(getattr(args, "string", False))
    _string_mode = getattr(args, "string_mode", None)
    _fast_ckpt = getattr(args, "fast_ckpt", None)
    _slow_ckpt = getattr(args, "slow_ckpt", None)
    _behavior_ckpt = getattr(args, "behavior_ckpt", None)
    _behavior_mode = getattr(args, "behavior_mode", None)
    _no_autonomous = bool(getattr(args, "no_autonomous", False))
    _tick_seconds = getattr(args, "tick_seconds", None)
    _no_adaptive = bool(getattr(args, "no_adaptive", False))
    _humanlike = bool(getattr(args, "humanlike", False))
    _humanlike_profile = getattr(args, "humanlike_profile", None)
    _humanlike_beta = getattr(args, "humanlike_beta", None)
    _humanlike_recent = getattr(args, "humanlike_recent_turns", None)
    _humanlike_temp = getattr(args, "humanlike_temperature", None)
    _humanlike_max_new = getattr(args, "humanlike_max_new_tokens", None)
    _humanlike_realtime = bool(getattr(args, "humanlike_realtime", False))
    _humanlike_hybrid = bool(getattr(args, "humanlike_hybrid", False))
    _rt_tick_ms = getattr(args, "realtime_tick_ms", None)
    _rt_top_k = getattr(args, "realtime_top_k", None)
    _rt_field_weight = getattr(args, "realtime_field_weight", None)
    _rt_slow_mod_scale = getattr(args, "realtime_slow_mod_scale", None)
    _rt_slow_tone_gain = getattr(args, "realtime_slow_tone_gain", None)
    _st_mode = getattr(args, "self_talk_mode", None)
    _st_min_interval = getattr(args, "self_talk_min_interval", None)
    _st_prob = getattr(args, "self_talk_proactive_prob", None)
    _st_max_per_min = getattr(args, "self_talk_max_per_minute", None)
    _st_boost = getattr(args, "self_talk_trigger_boost", None)
    _cfg_hl = cfg.get("humanlike") or {}
    _cfg_rt = _cfg_hl.get("realtime") or {}
    _string_enabled = _string or bool((cfg.get("string_core") or {}).get("enabled"))
    if _humanlike_realtime and _humanlike_hybrid:
        raise SystemExit("--humanlike-realtime 与 --humanlike-hybrid 互斥：实时纯弦或旧 hybrid 只能选一个")
    _humanlike = _humanlike or _humanlike_realtime or _humanlike_hybrid
    _cfg_rt_on = bool(_cfg_rt.get("enabled"))
    _humanlike_enabled = _humanlike or bool(_cfg_hl.get("enabled")) or _cfg_rt_on
    _rt_will_be_on = (((_humanlike_realtime or (_cfg_rt_on and not _humanlike_hybrid)))
                      and not _humanlike_hybrid)
    if _humanlike and _string:
        raise SystemExit("--humanlike 与 --string 互斥：拟人弦 v2 与旧弦核心只能启用一个（旧档请用 classic 入口/不加 --string）")
    if _humanlike_enabled and _string_enabled:
        raise SystemExit("humanlike.enabled 与 string_core.enabled 不能同时为 true；--humanlike 与 --string 互斥，请只启用一个")
    if _humanlike:
        overrides.setdefault("humanlike", {})["enabled"] = True
    elif _rt_will_be_on and not bool(_cfg_hl.get("enabled")):
        # realtime implies humanlike
        overrides.setdefault("humanlike", {})["enabled"] = True
    if _humanlike_realtime:
        overrides.setdefault("humanlike", {}).setdefault("realtime", {})["enabled"] = True
    elif _humanlike_hybrid:
        overrides.setdefault("humanlike", {}).setdefault("realtime", {})["enabled"] = False
    if _humanlike_profile is not None:
        overrides.setdefault("humanlike", {})["profile"] = _humanlike_profile
    _hl_cli = {}
    if _humanlike_beta is not None:
        if not (0.0 <= float(_humanlike_beta) <= 2.0):
            raise SystemExit("--humanlike-beta 必须在 0–2 之间（推荐 0.25）")
        _hl_cli["beta"] = float(_humanlike_beta)
    if _humanlike_recent is not None:
        if not (1 <= int(_humanlike_recent) <= 8):
            raise SystemExit("--humanlike-recent-turns 必须在 1–8 之间")
        _hl_cli["recent_turns"] = int(_humanlike_recent)
    if _humanlike_temp is not None:
        if not (0.0 <= float(_humanlike_temp) <= 2.0):
            raise SystemExit("--humanlike-temperature 必须在 0–2 之间")
        _hl_cli["temperature"] = float(_humanlike_temp)
    if _humanlike_max_new is not None:
        if not (16 <= int(_humanlike_max_new) <= 512):
            raise SystemExit("--humanlike-max-new-tokens 必须在 16–512 之间")
        _hl_cli["max_new_tokens"] = int(_humanlike_max_new)
    if _hl_cli or _humanlike_profile is not None:
        if not _humanlike_enabled:
            raise SystemExit("--humanlike-profile/--humanlike-beta/--humanlike-recent-turns/--humanlike-temperature/--humanlike-max-new-tokens 需要同时指定 --humanlike，或在配置中设置 humanlike.enabled=true")
        overrides.setdefault("humanlike", {})["_cli_overrides"] = _hl_cli
    _rt_cli = {}
    if _rt_tick_ms is not None:
        if not (50 <= int(_rt_tick_ms) <= 60000):
            raise SystemExit("--realtime-tick-ms 必须在 50–60000 之间")
        _rt_cli["tick_interval_ms"] = int(_rt_tick_ms)
    if _rt_top_k is not None:
        if not (1 <= int(_rt_top_k) <= 12):
            raise SystemExit("--realtime-top-k 必须在 1–12 之间")
        _rt_cli["top_k"] = int(_rt_top_k)
    if _rt_field_weight is not None:
        if not (0.0 <= float(_rt_field_weight) <= 20.0):
            raise SystemExit("--realtime-field-weight 必须在 0–20 之间（默认 3.0）")
        _rt_cli["field_weight"] = float(_rt_field_weight)
    if _rt_slow_mod_scale is not None:
        if not (0.0 <= float(_rt_slow_mod_scale) <= 3.0):
            raise SystemExit("--realtime-slow-mod-scale 必须在 0–3 之间")
        _rt_cli["slow_mod_scale"] = float(_rt_slow_mod_scale)
    if _rt_slow_tone_gain is not None:
        if not (0.0 <= float(_rt_slow_tone_gain) <= 0.6):
            raise SystemExit("--realtime-slow-tone-gain 必须在 0–0.6 之间（默认 0.2；0=关）")
        _rt_cli["slow_tone_gain"] = float(_rt_slow_tone_gain)
    if _rt_cli:
        if not _rt_will_be_on:
            raise SystemExit("--realtime-* 需要先启用实时纯弦：加 --humanlike-realtime（或在配置 humanlike.realtime.enabled=true 且不用 --humanlike-hybrid）")
        overrides.setdefault("humanlike", {}).setdefault("realtime", {}).update(_rt_cli)
    _st_cli = {}
    if _st_mode is not None:
        _st_cli["mode"] = str(_st_mode)
    if _st_min_interval is not None:
        if not (0.0 <= float(_st_min_interval) <= 3600.0):
            raise SystemExit("--self-talk-min-interval 必须在 0–3600 秒之间")
        _st_cli["min_interval_s"] = float(_st_min_interval)
    if _st_prob is not None:
        if not (0.0 <= float(_st_prob) <= 1.0):
            raise SystemExit("--self-talk-proactive-prob 必须在 0–1 之间")
        _st_cli["proactive_prob"] = float(_st_prob)
    if _st_max_per_min is not None:
        if not (1 <= int(_st_max_per_min) <= 60):
            raise SystemExit("--self-talk-max-per-minute 必须在 1–60 之间")
        _st_cli["max_per_minute"] = int(_st_max_per_min)
    if _st_boost is not None:
        if not (-2.0 <= float(_st_boost) <= 3.0):
            raise SystemExit("--self-talk-trigger-boost 必须在 -2–3 之间（默认 1.5；0=native）")
        _st_cli["trigger_boost"] = float(_st_boost)
    if _st_cli:
        if not _rt_will_be_on:
            raise SystemExit("--self-talk-* 需要先启用实时纯弦：加 --humanlike-realtime（或在配置 humanlike.realtime.enabled=true 且不用 --humanlike-hybrid）")
        overrides.setdefault("humanlike", {}).setdefault("realtime", {}).setdefault("self_talk", {}).update(_st_cli)
    if _string:
        overrides.setdefault("string_core", {})["enabled"] = True
    if _string_mode is not None:
        if not (_string or bool((cfg.get("string_core") or {}).get("enabled"))):
            raise SystemExit("--string-mode 需要同时指定 --string，或在配置中设置 string_core.enabled=true")
        overrides.setdefault("string_core", {})["mode"] = _string_mode
    if _fast_ckpt:
        overrides.setdefault("string_core", {})["fast_checkpoint"] = _fast_ckpt
    if _slow_ckpt:
        overrides.setdefault("string_core", {})["slow_checkpoint"] = _slow_ckpt
    if _behavior_ckpt:
        overrides.setdefault("string_core", {})["behavior_checkpoint"] = _behavior_ckpt
        if _behavior_mode is None:
            overrides.setdefault("string_core", {})["behavior_mode"] = "ckpt"
    if _behavior_mode is not None:
        overrides.setdefault("string_core", {})["behavior_mode"] = _behavior_mode
    if _no_autonomous:
        overrides.setdefault("field", {})["autonomous_evolution"] = False
    if _no_adaptive:
        overrides.setdefault("field", {})["autonomous_adaptive"] = False
    if _tick_seconds is not None:
        if float(_tick_seconds) <= 0:
            raise SystemExit("--tick-seconds 必须 > 0")
        overrides.setdefault("field", {})["tick_seconds"] = float(_tick_seconds)
    deep_update(cfg, overrides)
    fields = cfg.get("field", {})

    # --new: fresh timestamped conversation id
    if args.new:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = args.conversation or "conv"
        cfg["conversation_id"] = f"{base}-{stamp}"

    backend = fields.get("backend")
    backends = fields.get("backends") or {}
    if backend not in backends:
        raise SystemExit(f"未知场后端 {backend!r}；可选：{', '.join(sorted(backends))}")
    if args.field_data:
        backends[backend]["data_npz"] = args.field_data
    if args.exp6_checkpoint:
        if backend != "exp6_neural":
            raise SystemExit("--exp6-checkpoint 只能与 --backend exp6_neural 一起使用")
        backends[backend]["checkpoint"] = args.exp6_checkpoint
    if args.readout_head and cfg["readout"].get("mode") != "head":
        raise SystemExit("--readout-head 需要同时指定 --readout head")
    cfg.pop("_field_data_override", None)
    cfg.pop("_exp6_checkpoint_override", None)
    return cfg


def print_startup_summary(engine: ChatEngine) -> None:
    s = engine.startup_info
    b = s["param_budget"]
    q = b["qwen"]
    ours = b["ours"]
    sc = s.get("string_core")
    hl = s.get("humanlike")
    print()
    if hl:
        _hf, _ht = hl.get("fast") or {}, hl.get("slow_film") or {}
        _rt = hl.get("realtime") or {}
        _rt_on = bool(_rt.get("enabled"))
        print(f"会话: {s['conversation_id']}  |  已恢复历史: {s['resumed_turns']} 轮  |  档位: {s.get('profile', 'product')}  |  模式: 拟人弦 v2（humanlike / {hl.get('profile')}）" + (" · 实时纯弦" if _rt_on else " · hybrid"))
        if _rt_on:
            print(f"上下文: 纯弦（静态 behavior3 system + 门控【记忆】块 + 当前消息；raw_history_in_prompt=false；旧场 {s['backend']} 保留但不参与）；{'MOCK 离线集成（单 Qwen 未加载；coupled 弦纯 CPU 真跑）' if s['mock'] else '真实 Qwen + 持久快慢弦 + slow+FiLM v3a（单 Qwen 冻结）'}")
        else:
            print(f"上下文: fast 召回【记忆】块 + 最近 {hl.get('recent_turns')} 轮原文 + 当前消息（旧场 {s['backend']} 保留但不参与）；{'MOCK 离线集成（非真实生成；单 Qwen 未加载）' if s['mock'] else '真实 Qwen + fast 召回 + slow+FiLM v3a（单 Qwen 冻结）'}")
    elif sc:
        print(f"会话: {s['conversation_id']}  |  已恢复历史: {s['resumed_turns']} 轮（弦状态 {s.get('string_core_turns_completed', 0)} 轮）  |  档位: {s.get('profile', 'product')}  |  弦模式: {s.get('string_mode')}（D 弦 / A 历史回退 / C 无状态对照）")
        print(f"上下文: string_core 弦核心（旧场 {s['backend']} 保留但不参与弦模式生成）  |  {'MOCK 离线集成（非真实生成；StringEngine 用 MockStringBackend）' if s['mock'] else '真实 Qwen + 弦模块'}")
    else:
        print(f"会话: {s['conversation_id']}  |  已恢复历史: {s['resumed_turns']} 轮  |  档位: {s.get('profile', 'product')}  |  场后端: {s['backend']} ({s['backend_kind']}, {s['field_n_tokens']} tokens, {s['field_param_count']:,} 参数)")
        print(f"场状态: t={s['field_t_before']}  {'已从磁盘恢复 ✓' if s['field_restored'] else '全新/无历史状态'}  |  读出: {s['readout']['mode']} (k={s['readout']['top_k']}, head={'on' if s['readout']['head_loaded'] else 'off'})  |  {'MOCK 离线集成（非真实生成）' if s['mock'] else '真实 Qwen 生成'}")
    print(f"参数预算: 官方 Qwen 完整 checkpoint {q['checkpoint_params']:,}（冻结） + 本产品 {ours['total_params']:,} = {b['conservative_total_params']:,} / {b['limit_total_params']:,}  <3B {'✓' if b['within_budget'] else '✗'}  |  余量 {b['headroom_params']:,}")
    if hl:
        _hf, _ht = hl.get("fast") or {}, hl.get("slow_film") or {}
        _hb = hl.get("budget") or {}
        fast_state = ("内置 lexical 回退" if _hf.get("builtin_fallback") else
                      (f"已加载（{_hf.get('kind') or 'FastRecall'}，{int(_hf.get('param_count', 0)):,} 参数）" if _hf.get("loaded") else f"不可用（{_hf.get('load_reason')}）"))
        tone_state = ("已加载（FiLM {:,} + run6 {:,} 参数，β={}）".format(int(_ht.get("film_params", 0)), int(_ht.get("slow_state_encoder_full_params", _ht.get("slow_state_encoder_params", 0))), _ht.get("beta")) if _ht.get("loaded") else f"未启用/不可用（{_ht.get('load_reason') or _ht.get('reason')}）")
        print(f"拟人模块: fast {fast_state} · slow+FiLM v3a {tone_state} · 外挂 {int(_hb.get('ours_total_params', 0)):,} 参数 → 保守总计 {int(_hb.get('conservative_total_params', 0)):,}（{'<3B ✓' if _hb.get('within_3b') else '超预算 ✗'}）")
        if _rt_on:
            _rtc = _rt.get("coupled") or {}
            _rti = _rt.get("ticks") or {}
            _rtl = _rt.get("loop") or {}
            _rtt = _rt.get("slow_tone") or {}
            print(f"拟人参数: profile={hl.get('profile')} · prompt_style=behavior3 · context=纯弦(无 raw 原文) · beta={_ht.get('beta')} · beta_eff={_ht.get('beta_eff')} (slow_tone_gain={_rtt.get('slow_tone_gain')}) · {hl.get('generation')}")
            print(f"实时纯弦: {'已加载' if _rtc.get('loaded') else '降级'} · backend={_rtc.get('backend')} · ticks={_rti.get('total', 0)}（cue {_rti.get('cue', 0)}/quiet {_rti.get('quiet', 0)}/med {_rti.get('med', 0)}）· {'从磁盘恢复' if _rtc.get('loaded_from_disk') else '全新状态'} · 状态 {_rtc.get('state_path')}")
            print(f"闭环: writeback(user {_rtl.get('user_msgs_fed', 0)} / assistant {_rtl.get('assistant_msgs_fed', 0)}) · feedback_events={_rtl.get('feedback_events', 0)} · fast→slow={((_rtl.get('fast_to_slow') or {}).get('status'))} · closed_loop={_rtl.get('closed_loop')} · loop 见 /state humanlike.realtime.loop")
            _stt = _rt.get("self_talk") or {}
            print(f"自言自语: enabled={_stt.get('enabled')} · mode={_stt.get('mode')} · boost={_stt.get('trigger_boost')} · λ(min_interval)={_stt.get('min_interval_s')}s · p_chat={_stt.get('proactive_prob')} · candidates={_stt.get('candidates_count', 0)} · due={_stt.get('due')} · count={_stt.get('count', 0)} (inner {_stt.get('inner_count', 0)}/chat {_stt.get('chat_count', 0)}) · autonomous_tick 不调 Qwen，due 时 worker 调 generate_self_talk()")
        else:
            print(f"拟人参数: profile={hl.get('profile')} · prompt_style=behavior3 · recent_turns={hl.get('recent_turns')} · beta={_ht.get('beta')} · {hl.get('generation')}")
        if hl.get("fallback") and hl.get("fallback_reason"):
            print(f"注意: 拟人模块 fallback 已激活（{hl.get('fallback_reason')}）；缺资产/失败时自动回退 base 并如实标注。")
    if sc:
        mods = []
        for m in sc.get("modules", []):
            state_zh = "已训练" if m.get("trained") else "未训练"
            if m.get("id") == "slow" and not m.get("trained"):
                state_zh = "未训练/gated 0"
            mods.append(f"{m.get('label')} {state_zh} {int(m.get('param_count', 0)) / 1e6:.2f}M")
        layout = (sc.get("readout") or {}).get("layout_full") or {}
        rb = sc.get("budget") or {}
        print("弦模块: " + " · ".join(mods) + f" · 行为槽投影 {'已训练' if (sc.get('readout') or {}).get('trained') else '未训练(恒 0)'} {int(rb.get('ours_modules', {}).get('readout_fusion', 0)) / 1e6:.2f}M")
        print(f"前缀预算: {layout.get('total', 0)} 槽（fast {layout.get('fast', 0)} / slow {layout.get('slow', 0)} / behavior {layout.get('behavior', 0)}；零/未训源跳过不注入）  |  外挂 {rb.get('ours_params', 0):,} 参数 → 保守总计 {rb.get('conservative_total_params', 0):,}（{'<3B ✓' if rb.get('within_3b') else '超预算 ✗'}）  |  运行时无梯度/无在线反传")
        print(f"弦状态: {s.get('string_core_state_dir')}")
        if not (sc.get("readout") or {}).get("trained"):
            print("说明: 行为 4 槽投影未训练（恒 0）；slow untrained 时前缀 gated 0；未训练/占位模块不参与内容注入，仅验证机制闭环。")
    if not s["mock"]:
        print(f"         运行时实际加载文本解码器 {q['runtime_loaded_params']:,} 参数；官方权重中的 vision/MTP 塔未加载（预算仍按完整 checkpoint 保守计）")
    v = s["vram_after_load"]
    if v.get("cuda"):
        print(f"显存: 进程分配 {v['allocated_gb']}GB · 全卡已用 {v['used_gb']}/{v['total_gb']}GB（含其他程序）")
    print(f"状态: {s['state_dir']}")
    print(f"日志: {s['log_path']}")
    if sc:
        print(f"弦日志: {(sc.get('paths') or {}).get('log_path')}")
    if hl:
        print(f"拟人资产: fast={((hl.get('fast') or {}).get('assets_dir'))} | tone={((hl.get('slow_film') or {}).get('assets_dir'))}")
    if s["param_hash_before"]:
        print(f"参数哈希(前): {s['param_hash_before'][:24]}…")
    if s.get("mock"):
        print("注意：当前为 --mock 离线集成模式，不加载 Qwen 权重；回复带 [mock] 前缀，不代表真实模型效果。")
    print()


def print_stats(engine: ChatEngine, rec: dict) -> None:
    if rec.get("backend") == "humanlike" or rec.get("humanlike"):
        print_humanlike_stats(rec)
        return
    if rec.get("backend") == "string_core" or rec.get("string_core"):
        print_string_stats(rec)
        return
    f = rec["field"]
    tm = rec["timing"]
    ctx = rec["context"]
    v = rec["vram"]
    top_words = "/".join(t["token"] for t in f.get("top", [])[:6])
    matched = "/".join(f.get("matched", [])) or "无"
    first = tm.get("time_to_first_text_s")
    first_s = f"{first:.2f}s" if first is not None else "—"
    vram = f"{v.get('used_gb', 0)}/{v.get('total_gb', 0)}GB" if v.get("cuda") else "cpu"
    print(
        f"  ─ 场 t={f['t_after']} · 命中 {matched} · 场top {top_words} · 读取 {rec['readout']['mode']} · "
        f"首字 {first_s} · 总 {tm['total_s']:.2f}s · {ctx['gen_tokens']} tok ({tm['tok_per_s']} tok/s) · "
        f"上下文 {ctx['total_tokens']}/{ctx['limit']} · VRAM {vram}"
        + (" · [mock]" if rec.get("mock") else "")
    )
    if rec.get("empty_generation"):
        print("  ! 本轮模型未生成有效文本，已显示提示；详见日志。")
    if ctx.get("dropped_history_turns") or ctx.get("user_truncated"):
        print(f"  ! 上下文裁剪：丢弃历史 {ctx.get('dropped_history_turns')} 轮；当前消息截断={ctx.get('user_truncated')}")


def print_string_stats(rec: dict) -> None:
    sc = rec.get("string_core") or {}
    ro = rec.get("readout") or {}
    beh = rec.get("tendencies") or {}
    ctx = rec.get("context") or {}
    tm = rec.get("timing") or {}
    saf = rec.get("safety") or {}
    src = ro.get("sources") or {}
    slots = "/".join(f"{k}:{v.get('slots', 0)}" for k, v in src.items() if isinstance(v, dict))
    first = tm.get("first_token_s")
    first_s = f"{first:.2f}s" if first is not None else "—"
    policy = beh.get("policy") or "—"
    source = beh.get("source") or "—"
    trained = "已训练" if beh.get("trained") else "未训练/占位"
    leak = ((sc.get("prompt") or {}).get("leak_check") or {}).get("leaked") or []
    v = rec.get("vram") or {}
    vram = f"{v.get('used_gb', 0)}/{v.get('total_gb', 0)}GB" if v.get("cuda") else "cpu"
    print(
        f"  ─ 弦模式 {sc.get('mode')} · 策略 {policy}（{source}, {trained}）· 前缀 {ro.get('n_slots', 0)}/{ro.get('requested_n_slots', 0)} 槽（{slots}）· "
        f"历史进 prompt {ctx.get('kept_history_turns', 0)} 轮 / leak {leak if leak else '[]'} · 安全 {saf.get('level', 'none')} · "
        f"首字 {first_s} · 总 {tm.get('total_s', 0):.2f}s · 上下文 {ctx.get('total_tokens')}/{ctx.get('limit')} · VRAM {vram}"
        + (" · [mock]" if rec.get("mock") else "")
    )
    if rec.get("empty_generation"):
        print("  ! 本轮弦后端未生成有效文本，已显示提示；详见日志。")
    if saf.get("harmful_advice_fallback") or saf.get("fallback_used"):
        print(f"  ! 安全兜底已生效（level={saf.get('level')}；harmful_advice_fallback={saf.get('harmful_advice_fallback')}）")


def print_humanlike_stats(rec: dict) -> None:
    hl = rec.get("humanlike") or {}
    f = hl.get("fast") or {}
    sf = hl.get("slow_film") or {}
    ctx = rec.get("context") or {}
    tm = rec.get("timing") or {}
    saf = rec.get("safety") or {}
    v = rec.get("vram") or {}
    first = tm.get("first_token_s")
    first_s = f"{first:.2f}s" if first is not None else "—"
    vram = f"{v.get('used_gb', 0)}/{v.get('total_gb', 0)}GB" if v.get("cuda") else "cpu"
    facts = f.get("facts") or []
    facts_txt = "；".join(facts[:4]) if facts else "无"
    film = "生效" if sf.get("film_applied") else ("未生效/" + str(sf.get("reason")))
    rt = hl.get("realtime") or {}
    rt_on = bool(rt.get("enabled"))
    beta_txt = (f"（c={sf.get('c'):.3f}, z={sf.get('z'):.2f}, β={sf.get('beta')}, β_eff={sf.get('beta_eff')}）"
                if sf.get("c") is not None else f"（β={sf.get('beta')}, β_eff={sf.get('beta_eff')}）")
    ctx_txt = ("纯弦 无 raw 原文（raw_history_in_prompt=false）" if rt_on else f"最近原文 {ctx.get('kept_history_turns', 0)} 轮")
    print(
        f"  ─ 拟人弦 v2{(' · 实时纯弦' if rt_on else '')} {hl.get('profile')} · 记忆: {'命中' if f.get('used') else '无'} {int(f.get('n_facts', 0))} 条（{facts_txt}）· "
        f"slow+FiLM: {film}" + beta_txt + " · "
        f"{ctx_txt} · 首字 {first_s} · 总 {tm.get('total_s', 0):.2f}s · "
        f"上下文 {ctx.get('total_tokens')}/{ctx.get('limit')} · 安全 {saf.get('level', 'none')} · VRAM {vram}"
        + (" · [mock]" if rec.get("mock") else "")
    )
    if rt_on:
        loop = rt.get("loop") or {}
        ticks = rt.get("ticks") or {}
        st_fast = rt.get("fast") or {}
        st_slow = rt.get("slow") or {}
        st_gate = rt.get("gate") or {}
        print(
            f"  ─ 实时纯弦: ticks={ticks.get('total', 0)}（cue {ticks.get('cue', 0)}/quiet {ticks.get('quiet', 0)}/med {ticks.get('med', 0)}）· "
            f"fast energy={st_fast.get('energy')} a_mean={st_fast.get('a_mean')} trigger={st_fast.get('trigger_eff')} swaps={st_fast.get('swaps')} · "
            f"slow norm={st_slow.get('state_norm')} slow_mod={st_slow.get('slow_mod')} · gate={st_gate.get('gate')} used={st_gate.get('used')} "
            f"facts={st_gate.get('facts')}"
        )
        print(
            f"  ─ 闭环: writeback(user {loop.get('user_msgs_fed', 0)}/assistant {loop.get('assistant_msgs_fed', 0)}) · "
            f"feedback_events={loop.get('feedback_events', 0)} · fast→slow={((loop.get('fast_to_slow') or {}).get('status'))} · "
            f"closed_loop={loop.get('closed_loop')} · beta_eff={sf.get('beta_eff')} (signal={sf.get('slow_tone_signal')}, gain={sf.get('slow_tone_gain')})"
        )
    if hl.get("fallback"):
        print(f"  ! 拟人 fallback: {hl.get('fallback_reason')}")
    if rec.get("empty_generation"):
        print("  ! 本轮模型未生成有效文本，已显示提示；详见日志。")
    if saf.get("harmful_advice_fallback") or saf.get("fallback_used"):
        print(f"  ! 安全兜底已生效（level={saf.get('level')}；harmful_advice_fallback={saf.get('harmful_advice_fallback')}）")


def print_tendencies(engine: ChatEngine, tend: dict) -> None:
    if not tend or not tend.get("tendencies"):
        return
    t = tend["tendencies"]
    parts = [f"{TENDENCY_LABELS_ZH[k]} {t[k]:.2f}" for k in TENDENCY_LABELS_ZH if k in t]
    print("  ─ 倾向: " + " · ".join(parts) + "（场状态读出，非真实情绪；v0 仅记录/展示）")


def print_state(engine: ChatEngine) -> None:
    st = engine.state()
    slim = {
        "product": st["product"],
        "version": st["version"],
        "conversation_id": st["conversation_id"],
        "mock": st["mock"],
        "turn_count": st["turn_count"],
        "resumed_turns_at_start": st["resumed_turns_at_start"],
        "field": st["field"],
        "readout": st["readout"],
        "tendencies_last": (st["tendencies_last"] or {}).get("tendencies", {}),
        "reply_gate": st["reply_gate"],
        "idle_self_talk": st["idle_self_talk"],
        **({"string_core": st["string_core"]} if "string_core" in st else {}),
        **({"string_core_full": st["string_core_full"]} if "string_core_full" in st else {}),
        **({"humanlike": st["humanlike"]} if "humanlike" in st else {}),
        **({"humanlike_full": st["humanlike_full"]} if "humanlike_full" in st else {}),
        **({"autonomous": st["autonomous"]} if "autonomous" in st else {}),
        "param_budget": {
            "limit_total_params": st["budget"]["limit_total_params"],
            "qwen_checkpoint_params": st["budget"]["qwen"]["checkpoint_params"],
            "qwen_runtime_loaded_params": st["budget"]["qwen"]["runtime_loaded_params"],
            "ours": st["budget"]["ours"],
            "conservative_total_params": st["budget"]["conservative_total_params"],
            "headroom_params": st["budget"]["headroom_params"],
            "within_budget": st["budget"]["within_budget"],
        },
        "param_hash_before": st["param_hash_before"],
        "param_hash_verification": st["param_hash_verification"],
        "guard": st["guard"],
        "vram": st["vram"],
        "state_dir": st["state_dir"],
        "log_path": st["log_path"],
        "log_jsonl": st["log_jsonl"],
        "backends_available": st["backends_available"],
    }
    print(json.dumps(slim, ensure_ascii=False, indent=2))


def run_repl(engine: ChatEngine, cfg: dict) -> int:
    raw = cfg["runtime"]
    show_stats = bool(raw.get("show_stats", True))
    show_tend = bool(raw.get("show_tendencies", False))
    print("输入 exit / quit 退出；/help 查看命令。")
    while True:
        try:
            line = input("\n你> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        text = line.strip()
        if not text:
            continue
        low = text.lower()
        if low in ("exit", "quit", "/exit", "/quit"):
            break
        if low in ("/help", "help", "?"):
            print(HELP_TEXT)
            continue
        if low == "/state":
            print_state(engine)
            continue
        if low.startswith("/mode"):
            if engine.string_engine is None:
                print("当前未启用弦核心（用 --string 启动后才能切换弦模式）。")
                continue
            parts = text.split()
            if len(parts) != 2 or parts[1].lower() not in ("string", "history", "none"):
                print("用法：/mode string|history|none（string=D 弦；history=A 历史回退；none=C 无状态对照）")
                continue
            old = engine.string_mode
            engine.set_string_mode(parts[1].lower())
            if engine.string_mode != "string":
                print(f"弦模式：{old} → {engine.string_mode}。A/C 轮不更新弦状态；切回 string 从上次 string 轮继续。")
            else:
                print(f"弦模式：{old} → string。继续使用弦状态（从上次 string 轮起；A/C 轮未写入弦状态）。")
            continue
        if low.startswith("/meditate"):
            parts = text.split()
            n = 20
            if len(parts) > 1:
                try:
                    n = int(parts[1])
                except ValueError:
                    print("用法：/meditate [tick 数，1-500]")
                    continue
            res = engine.meditate(n)
            f = res["field"]
            print(f"（/meditate {res['ticks']} tick：只演化场 {res['timing_ms']}ms，未调用 Qwen，未生成自言自语）")
            print("  场top: " + " / ".join(f"{t['token']}({t['amp']})" for t in f["top"]))
            print(f"  t={f['t_after']} 命中=无（无外部消息） max_a={f['max_a']} 软 p_speak(仅参考)={f['speech_p']} 换手 +{f['swaps_this_turn']}")
            if res.get("tendencies"):
                t = res["tendencies"]["tendencies"]
                print("  倾向: " + " · ".join(f"{TENDENCY_LABELS_ZH[k]} {t[k]:.2f}" for k in TENDENCY_LABELS_ZH))
            continue
        if text.startswith("/"):
            print(f"未知命令 {text}；输入 /help 查看。")
            continue
        try:
            rec = engine.chat_turn(text, on_text=lambda chunk: (sys.stdout.write(chunk), sys.stdout.flush()))
        except KeyboardInterrupt:
            print("\n已中断本轮生成（本轮不写入历史/场状态）。建议退出后重开；正在保存当前状态…")
            break
        except Exception as exc:
            print(f"\n[错误] 本轮失败：{exc}")
            if "out of memory" in str(exc).lower() or "oom" in str(exc).lower():
                print("提示：显存不足。可关闭占用显存的程序后重试，或先用 --mock 做离线集成；--device cpu 会很慢。")
            traceback.print_exc(limit=2)
            continue
        print()
        if show_stats:
            print_stats(engine, rec)
        if show_tend:
            print_tendencies(engine, rec.get("tendencies", {}))
    return 0


def main(argv=None) -> int:
    _reconfigure_stdio()
    ap = build_parser()
    args = ap.parse_args(argv)
    cfg = make_config(args)
    for line in BANNER:
        print(line)
    _hl_cfg = cfg.get("humanlike") or {}
    _sc_cfg = cfg.get("string_core") or {}
    if _hl_cfg.get("enabled"):
        _rt_line = _hl_cfg.get("realtime") or {}
        if _rt_line.get("enabled"):
            print(f"会话 id: {cfg['conversation_id']} | 档位: {cfg.get('active_profile', cfg.get('profile', 'product'))} | 模式: 拟人弦 v2 · 实时纯弦（humanlike-realtime / {_hl_cfg.get('profile', 'balanced')}） | 持久快慢弦 + 门控召回 + 纯弦上下文（无 raw 原文） | 上下文档位: {cfg['context']['max_context_tokens']} tokens")
        else:
            print(f"会话 id: {cfg['conversation_id']} | 档位: {cfg.get('active_profile', cfg.get('profile', 'product'))} | 模式: 拟人弦 v2（humanlike / {_hl_cfg.get('profile', 'balanced')}） | fast 召回 + 最近原文 + slow+FiLM v3a | 上下文档位: {cfg['context']['max_context_tokens']} tokens")
    elif _sc_cfg.get("enabled"):
        print(f"会话 id: {cfg['conversation_id']} | 档位: {cfg.get('active_profile', cfg.get('profile', 'product'))} | 弦模式: {_sc_cfg.get('mode', 'string')} | 后端: string_core（旧场 {cfg['field']['backend']} 保留） | 上下文档位: {cfg['context']['max_context_tokens']} tokens")
    else:
        print(f"会话 id: {cfg['conversation_id']} | 档位: {cfg.get('active_profile', cfg.get('profile', 'product'))} | 场后端: {cfg['field']['backend']} | 读出: {cfg['readout']['mode']} | 上下文档位: {cfg['context']['max_context_tokens']} tokens")
    print("正在启动（首次加载 Qwen + 参数哈希约需 15–35 秒；之后每轮生成约数秒）…\n", flush=True)

    def progress(msg: str) -> None:
        print(f"  [加载] {msg}", flush=True)

    try:
        engine = ChatEngine(cfg, progress=progress)
    except Exception as exc:
        print(f"\n[启动失败] {exc}")
        msg = str(exc).lower()
        if "out of memory" in msg or "oom" in msg:
            print("显存不足：请关闭占用 GPU 的程序后重试，或先用 --mock 离线集成（python -X utf8 -m surge_chat --mock）。")
        elif "checkpoint" in msg or "readout" in msg:
            print("提示：读出头/exp6 checkpoint 路径无效；默认请用 --readout soft_prefix_topk 与 --backend field_real。")
        traceback.print_exc(limit=3)
        return 2

    print_startup_summary(engine)
    rc = 0
    try:
        rc = run_repl(engine, cfg)
    finally:
        print("\n正在保存会话并校验参数哈希（后）…", flush=True)
        try:
            report = engine.close()
        except Exception as exc:
            print(f"[关闭校验失败] {exc}")
            traceback.print_exc(limit=2)
            return 1
        b = report["param_budget"]
        print(f"会话已保存: {report['state_dir']}（{report['turn_count']} 轮，场 t={report['final_field_t']}）")
        sc_close = report.get("string_core_close")
        if sc_close is not None:
            hc = sc_close.get("param_hash_check") or {}
            print(f"弦核心: 模式 {report.get('string_mode')}；弦状态 {sc_close.get('turns_completed_in_state')} 轮，sha {str(sc_close.get('state_sha256'))[:12]}…；外挂模块哈希 {'一致 ✓' if hc.get('match') else '不一致 ✗'}（fast/slow/behavior/fusion before==after）；弦状态目录 {sc_close.get('state_dir')}")
            if report.get("string_core_close_error"):
                print(f"弦核心关闭校验失败: {report['string_core_close_error']}")
        hl_close = report.get("humanlike_close")
        if hl_close is not None:
            hc = hl_close.get("asset_hash_check") or {}
            _rt_c = report.get("realtime_close") or {}
            _rt_s = report.get("realtime") or {}
            _rt_l = report.get("loop") or {}
            _rt_txt = ""
            if (report.get("variant") == "realtime_pure_string") or _rt_s.get("enabled"):
                _rt_txt = (f"；实时纯弦 ticks={(_rt_s.get('ticks') or {}).get('total', 0)}；回写 user={_rt_l.get('user_msgs_fed', 0)}/assistant={_rt_l.get('assistant_msgs_fed', 0)}；"
                           f"feedback_events={_rt_l.get('feedback_events', 0)}；fast→slow={((_rt_l.get('fast_to_slow') or {}).get('status'))}；closed_loop={_rt_l.get('closed_loop')}；"
                           f"coupled_state={'已保存' if _rt_c.get('saved') else '未保存'} {(_rt_c.get('state_path') or '')}（{_rt_c.get('state_bytes', 0)}B）")
                _stt_c = (hl_close.get("self_talk") or {})
                if _stt_c:
                    _rt_txt += (f"；self_talk count={_stt_c.get('count', 0)}（inner {_stt_c.get('inner_count', 0)}/chat {_stt_c.get('chat_count', 0)}）"
                                f"；self_msgs_fed={_stt_c.get('self_msgs_fed', 0)}；last_text={str(_stt_c.get('last_text') or '')[:28]}")
            print(f"拟人弦 v2: 模式 humanlike{(' · 实时纯弦' if _rt_txt else '')}；{report.get('humanlike_turns_completed', report.get('turn_count'))} 轮；外部资产哈希 {'一致 ✓' if hc.get('match') else '不一致 ✗'}（fast/tone{'/coupled' if _rt_txt else ''} before==after）；fallback 轮次 {hl_close.get('fallback_turns', 0)}；最后一轮 fallback={hl_close.get('last_fallback_reason')}{_rt_txt}")
            if report.get("humanlike_close_error"):
                print(f"拟人弦 v2 关闭校验失败: {report['humanlike_close_error']}")
        if report.get("autonomous_ticks") is not None:
            print(f"自主演化: 累计 {report.get('autonomous_ticks')} tick；最近 {report.get('last_idle_tick_at')}")
        if report["param_hash_verified"]:
            print(f"参数哈希: 前 {report['param_hash_before'][:16]}… / 后 {report['param_hash_after'][:16]}… → {'一致 ✓（冻结权重未被修改）' if report['param_hash_match'] else '不一致 ✗'}")
        else:
            print("参数哈希: 已按配置跳过（调试模式；正式验证请勿跳过）")
        g = report["guard"]
        print(f"无梯度守卫: backward 被拦截 {g['backward_calls_blocked']} 次 · optimizer.step 被拦截 {g['optimizer_steps_blocked']} 次 · 梯度开启下的模型调用 {g['grad_enabled_model_calls']} 次 · 跟踪调用 {g['tracked_model_calls']} 次 → {'✓' if g['ok'] else '✗'}")
        print(f"参数预算: 官方 Qwen {b['qwen']['checkpoint_params']:,} + 本产品 {b['ours']['total_params']:,} = {b['conservative_total_params']:,} / {b['limit_total_params']:,} → {'✓ 在 3B 内' if b['within_budget'] else '✗ 超预算'}；余量 {b['headroom_params']:,}")
        if report["vram_after"].get("cuda"):
            print(f"显存收尾: 全卡已用 {report['vram_after']['used_gb']}/{report['vram_after']['total_gb']}GB")
        print(f"日志: {report['log_path']}")
        if report["param_hash_verified"] and report["param_hash_match"] is not True:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
