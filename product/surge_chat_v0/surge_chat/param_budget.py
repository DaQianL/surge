"""Parameter-budget accounting and parameter hashing.

Budget contract (README §参数预算):
  official Qwen3.5-2B checkpoint = 2,274,069,824 params, frozen;
  all SurgeChat modules (field / neural rules / readout head / adapters) <= 725,930,176;
  total < 3,000,000,000.

Why two Qwen numbers:
  * ``checkpoint_params`` (2,274,069,824): all weights stored in
    D:\\models\\qwen3.5-2b-official, including the vision tower (331,416,576) and
    the MTP layer (60,828,160).  This is the official 2.274B figure and the
    conservative budget base.
  * ``runtime_loaded_params`` (~1,881,825,088): what AutoModelForCausalLM actually
    instantiates for text-only chat (text decoder + tied embedding/lm_head).  The
    vision/MTP weights are never loaded into the chat runtime.
  We report both and always check the conservative sum against 3B.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import time
from datetime import datetime
from pathlib import Path

import torch

TOTAL_LIMIT = 3_000_000_000
QWEN_OFFICIAL_PARAMS = 2_274_069_824
QWEN_HEADROOM_PARAMS = TOTAL_LIMIT - QWEN_OFFICIAL_PARAMS  # 725,930,176
QWEN_RUNTIME_TEXT_EXPECTED = 1_881_825_088


def _group_of(name: str) -> str:
    if "visual" in name or "vision" in name:
        return "vision"
    if ".mtp" in name or name.startswith("mtp") or "mtp_" in name:
        return "mtp"
    if "embed_tokens" in name:
        return "text_embed"
    if "lm_head" in name:
        return "text_lm_head"
    return "text_other"


def safetensors_param_count(model_dir: str | Path) -> dict:
    """Read safetensors headers only (no weight loading) and count all params."""
    model_dir = Path(model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"model dir not found: {model_dir}")
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors in {model_dir}")
    total = 0
    total_bytes = 0
    groups: dict[str, int] = {}
    dtypes: set[str] = set()
    for f in files:
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        for k, v in header.items():
            if k == "__metadata__":
                continue
            num = 1
            for d in v["shape"]:
                num *= int(d)
            total += num
            lo, hi = v["data_offsets"]
            total_bytes += int(hi) - int(lo)
            g = _group_of(k)
            groups[g] = groups.get(g, 0) + num
            dtypes.add(str(v["dtype"]))
    return {
        "model_dir": str(model_dir),
        "files": [f.name for f in files],
        "checkpoint_params": int(total),
        "checkpoint_bytes": int(total_bytes),
        "breakdown": groups,
        "dtypes": sorted(dtypes),
    }


def count_module_params(module: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def hash_module_params(module: torch.nn.Module, progress=None) -> str:
    """Deterministic full SHA-256 over every parameter (name, shape, dtype, bytes).

    Used before/after a chat session to prove weights did not change. Works for
    bf16/fp16/fp32 parameters regardless of device; only reads, never mutates.
    """
    h = hashlib.sha256()
    params = list(module.named_parameters())
    n = len(params)
    for i, (name, p) in enumerate(params):
        h.update(name.encode("utf-8"))
        h.update(str(tuple(p.shape)).encode("ascii"))
        h.update(str(p.dtype).encode("ascii"))
        t = p.detach().to("cpu", copy=False).contiguous()
        if t.dtype == torch.bfloat16:
            arr = t.view(torch.uint16).numpy()
        elif t.dtype == torch.float16:
            arr = t.view(torch.uint16).numpy()
        else:
            arr = t.numpy()
        h.update(arr.tobytes())
        if progress and (i + 1) % max(1, n // 8) == 0:
            progress(f"参数哈希 {i + 1}/{n}")
    return h.hexdigest()


def validate_adapters(cfg: dict) -> int:
    """Return active adapter param count. v0 has no adapter loader -> fail loudly."""
    ad = cfg.get("adapters", {}) or {}
    items = ad.get("items") or []
    if ad.get("enabled") or items:
        raise NotImplementedError(
            "adapters.enabled=true / adapters.items is not supported by surge_chat v0: "
            "no LoRA/adapters weights or loader are shipped. The budget slot and config hook "
            "exist for a future high-capacity build; leave enabled=false and items=[]."
        )
    return 0


def _json_write_atomic(path: str | Path, data: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def build_budget_report(
    cfg: dict,
    runtime,
    field_params: int,
    readout_head_params: int,
    adapter_params: int = 0,
    backend_name: str = "",
    readout_mode: str = "",
    extra_ours: dict | None = None,
    state_bytes: dict | None = None,
) -> dict:
    """Assemble the measured budget + VRAM report (conservative base = full official checkpoint)."""
    model_path = cfg["model"]["path"]
    budget_cfg = cfg.get("budget", {})
    limit = int(budget_cfg.get("limit_total_params", TOTAL_LIMIT))
    checkpoint_info = None
    try:
        checkpoint_info = safetensors_param_count(model_path)
        official = int(checkpoint_info["checkpoint_params"])
    except Exception as exc:  # model dir missing on another machine -> fall back to config
        official = int(budget_cfg.get("qwen_official_params", QWEN_OFFICIAL_PARAMS))
        checkpoint_info = {"error": repr(exc), "checkpoint_params": official, "note": "from config fallback"}

    extra = dict(extra_ours or {})
    ours = int(field_params) + int(readout_head_params) + int(adapter_params) + sum(int(v) for v in extra.values())
    conservative_total = official + ours
    loaded = int(getattr(runtime, "param_count_loaded", 0) or 0)
    runtime_loaded_total = loaded + ours
    headroom = limit - conservative_total
    within = conservative_total <= limit

    vram = runtime.vram_stats() if hasattr(runtime, "vram_stats") else {}
    report = {
        "measured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "limit_total_params": limit,
        "qwen": {
            "model_path": model_path,
            "checkpoint_params": official,
            "checkpoint_breakdown": checkpoint_info.get("breakdown") if checkpoint_info else None,
            "checkpoint_bytes": checkpoint_info.get("checkpoint_bytes") if checkpoint_info else None,
            "runtime_loaded_params": loaded,
            "runtime_text_only": bool(getattr(runtime, "is_mock", False) is False and loaded > 0),
            "mock": bool(getattr(runtime, "is_mock", False)),
            "note": "checkpoint_params = full official Qwen3.5-2B (vision+MTP+text, frozen). "
                    "runtime_loaded_params = params AutoModelForCausalLM actually instantiates for text chat "
                    "(text decoder only; vision/MTP towers are not loaded). Budget uses checkpoint_params conservatively.",
        },
        "ours": {
            "field_backend": backend_name,
            "field_params": int(field_params),
            "readout_mode": readout_mode,
            "readout_head_params": int(readout_head_params),
            "adapter_params": int(adapter_params),
            "extra": {k: int(v) for k, v in extra.items()},
            "total_params": ours,
        },
        "conservative_total_params": conservative_total,
        "runtime_loaded_total_params": runtime_loaded_total,
        "headroom_params": headroom,
        "within_budget": bool(within),
        "budget_formula": "checkpoint_params(official Qwen) + ours <= 3,000,000,000; ours <= 725,930,176",
        "vram": vram,
        "state_bytes": state_bytes or {},
        "notes": [
            "运行时无梯度、无优化器、无每消息反传；参数哈希前后自检。",
            "v0 实际加载的 Qwen 文本解码器为 1.882B；按完整官方 checkpoint 2.274B 计入预算更保守。",
            "field_real 场在运行期只有状态数组（非参数）；exp6 神经场/读出头若启用，其参数已计入 ours。",
        ],
    }
    return report


def write_budget_report(path: str | Path, report: dict) -> None:
    _json_write_atomic(path, report)
