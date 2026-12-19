"""Parameter budget, parameter hashing and state-size accounting (exp17).

Budget contract copied from product/surge_chat_v0/surge_chat/param_budget.py:
  * official full Qwen3.5-2B checkpoint = 2,274,069,824 params, FROZEN (not trained,
    not counted in "ours");
  * runtime-loaded text decoder (real Qwen only) ~1,881,825,088 params;
  * all external modules (fast readout + slow L3 + behaviour head + readout fusion)
    <= 725,930,176; conservative total (official Qwen + ours) < 3,000,000,000;
  * mock runs report runtime_loaded_params=0 (no Qwen weights loaded) and are marked
    mock; they never claim real-Qwen totals.
Runtime contract: forward only, no backward / optimizer at inference; parameter
hashes before/after a session must match (all modules + frozen Qwen in real runs).
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import config as C


def hash_module_params(module: torch.nn.Module) -> str:
    """Full SHA-256 over every (name, shape, dtype, bytes); read-only."""
    h = hashlib.sha256()
    for name, p in module.named_parameters():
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
    return h.hexdigest()


def _hash_state_dict(sd: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(sd.keys()):
        v = sd[name]
        if torch.is_tensor(v):
            t = v.detach().to("cpu", copy=False).contiguous()
            h.update(name.encode())
            h.update(str(tuple(t.shape)).encode())
            h.update(str(t.dtype).encode())
            if t.dtype == torch.bfloat16 or t.dtype == torch.float16:
                arr = t.view(torch.uint16).numpy()
            else:
                arr = t.numpy()
            h.update(arr.tobytes())
        else:
            h.update(name.encode())
            h.update(repr(v).encode())
    return h.hexdigest()


def hash_any_module(obj) -> dict:
    """Hash parameters of a module/head (torch module, exp18 head, or None)."""
    if obj is None:
        return {"sha256": None, "param_count": 0, "hashed": False}
    try:
        if isinstance(obj, torch.nn.Module):
            return {"sha256": hash_module_params(obj),
                    "param_count": int(sum(p.numel() for p in obj.parameters())), "hashed": True}
        if hasattr(obj, "state_dict"):
            sd = obj.state_dict()
            return {"sha256": _hash_state_dict(sd), "hashed": True,
                    "param_count": int(sum(int(v.numel()) for v in sd.values() if torch.is_tensor(v)))}
        if hasattr(obj, "parameters"):
            params = list(obj.parameters())
            if params:
                h = hashlib.sha256()
                n = 0
                for i, p in enumerate(params):
                    t = p.detach().float().cpu().contiguous()
                    h.update(str(i).encode()); h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes())
                    n += int(p.numel())
                return {"sha256": h.hexdigest(), "param_count": n, "hashed": True}
    except Exception as exc:  # pragma: no cover - defensive
        return {"sha256": None, "param_count": 0, "hashed": False, "error": repr(exc)}
    return {"sha256": None, "param_count": 0, "hashed": False}


def param_hash_snapshot(fast=None, slow=None, behavior=None, readout=None) -> dict:
    """Hash every external module (before/after session) + combined digest."""
    beh = getattr(behavior, "head", None) if behavior is not None else None
    # exp18 adapter wraps BehaviorHead(model=NgramBehaviorHead nn.Module); hash the
    # underlying nn.Module so the before/after check is a real parameter digest.
    beh_model = getattr(beh, "model", beh) if beh is not None else None
    modules = {
        "fast_readout": hash_any_module(fast.model if fast is not None else None),
        "slow_l3": hash_any_module(slow.rt.model if slow is not None else None),
        "behavior_head": hash_any_module(beh_model),
        "readout_fusion": hash_any_module(readout.behavior_proj if readout is not None else None),
    }
    h = hashlib.sha256()
    for k in sorted(modules):
        h.update(k.encode())
        h.update(str(modules[k].get("sha256")).encode())
    return {"modules": modules, "combined": h.hexdigest(),
            "total_external_params": int(sum(m.get("param_count", 0) for m in modules.values()))}


def compare_param_hashes(before: dict, after: dict) -> dict:
    out = {"match": True, "modules": {}, "qwen": {}}
    for k in sorted(set(before.get("modules", {})) | set(after.get("modules", {}))):
        b = (before.get("modules", {}).get(k) or {}).get("sha256")
        a = (after.get("modules", {}).get(k) or {}).get("sha256")
        ok = (b == a)
        out["modules"][k] = {"before": b, "after": a, "match": bool(ok)}
        out["match"] = out["match"] and ok
    bq = before.get("qwen_sha256")
    aq = after.get("qwen_sha256")
    if bq is not None or aq is not None:
        out["qwen"] = {"before": bq, "after": aq, "match": bool(bq == aq)}
        out["match"] = out["match"] and (bq == aq)
    out["combined_before"] = before.get("combined")
    out["combined_after"] = after.get("combined")
    return out


def state_memory_bytes(fast_state, slow_state, plan=None, slow_module=None) -> dict:
    out = {}
    if fast_state is not None:
        out["fast_mem_emb_bytes"] = int(fast_state.mem_emb.nbytes)
        out["fast_mem_age_bytes"] = int(fast_state.mem_age.nbytes + fast_state.mem_is_user.nbytes)
    if slow_state is not None:
        out["slow_h_bytes"] = int(slow_state.h.nbytes)
    if plan is not None and plan.prefix is not None:
        out["readout_prefix_bytes"] = int(plan.prefix.numel() * 4)
    out["total_state_bytes"] = int(sum(out.values()))
    return out


def build_budget(fast_info: dict, slow_info: dict, behavior_info: dict, readout_info: dict,
                 runtime_info: dict, state_bytes: dict | None = None, config: dict | None = None,
                 mock: bool = True) -> dict:
    """Assemble the parameter ledger.  `ours` excludes the frozen Qwen base."""
    ours_parts = {
        "fast_readout": int(fast_info.get("param_count", 0)),
        "slow_l3": int(slow_info.get("param_count", 0)),
        "behavior_head": int(behavior_info.get("param_count", 0)),
        "readout_fusion": int(readout_info.get("param_count", 0)),
    }
    ours = int(sum(ours_parts.values()))
    official = int(C.QWEN_OFFICIAL_PARAMS)
    loaded = int(runtime_info.get("param_count_loaded", 0) or 0)
    conservative = official + ours
    runtime_total = loaded + ours
    limit = int(C.TOTAL_LIMIT)
    within = conservative <= limit
    return {
        "measured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mock": bool(mock),
        "limit_total_params": limit,
        "qwen": {
            "model_path": runtime_info.get("model_path", C.QWEN_MODEL_PATH),
            "checkpoint_params": official,
            "runtime_loaded_params": loaded,
            "frozen": True,
            "trained_by_exp17": False,
            "mock": bool(mock),
            "note": "2.274B = full official Qwen3.5-2B checkpoint (vision+MTP+text), frozen and NOT trained; "
                    "budget base is conservative. runtime_loaded_params = text decoder only; 0 in mock.",
        },
        "ours": {
            "modules": ours_parts,
            "total_params": ours,
            "trainable_at_runtime": 0,
            "trained_flags": {
                "fast_readout": bool(fast_info.get("trained", False)),
                "slow_l3": bool(slow_info.get("trained", False)),
                "behavior_head": bool(behavior_info.get("trained", False)),
                "readout_fusion": bool(readout_info.get("trained", False)),
            },
            "provenance": {
                "fast_readout": fast_info.get("kind"),
                "slow_l3": slow_info.get("kind"),
                "behavior_head": (behavior_info.get("checkpoint") or "rule_placeholder"),
                "readout_fusion": readout_info.get("kind"),
            },
        },
        "conservative_total_params": conservative,
        "runtime_loaded_total_params": runtime_total,
        "headroom_params": int(limit - conservative),
        "within_budget": bool(within),
        "qwen_counted_in_ours": False,
        "budget_formula": "ours (fast+slow+behavior+fusion) + frozen official Qwen checkpoint <= 3,000,000,000; "
                          "ours <= 725,930,176",
        "state_bytes": state_bytes or {},
        "runtime_forward_only": True,
        "config": config or {},
        "notes": [
            "运行时无梯度、无优化器、无每消息反传；参数哈希前后自检（模块 + 真实 Qwen）。",
            "Qwen 2.274B 只计入总量、不计入 ours；完全冻结，exp17 不训练/不微调 Qwen/LoRA。",
            "untrained/placeholder 模块参数量照实计入 ours，并在 trained_flags 标 false。",
        ],
    }
