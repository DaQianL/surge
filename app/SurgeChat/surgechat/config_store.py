"""App-local settings: gui_overrides.json + gui_state.json.

* `config/gui_overrides.json` lives inside the app directory and stores the
  desktop user's own profile / knob overrides.  It NEVER writes to
  `product/surge_chat_v0/config/default.json`.
* Only knobs that differ from the selected profile's defaults are persisted as
  overrides; that keeps `--config custom.json` effective for untouched knobs.
* `data/gui_state.json` stores UI/session conveniences (last conversation id,
  sidebar open/closed), not model settings.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = APP_ROOT / "config"
DATA_DIR = APP_ROOT / "data"
LOGS_DIR = APP_ROOT / "logs"
ASSETS_DIR = APP_ROOT / "assets"
OVERRIDES_PATH = CONFIG_DIR / "gui_overrides.json"
GUI_STATE_PATH = DATA_DIR / "gui_state.json"

CONV_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
DEFAULT_PROFILE = "product"
PROFILE_LABELS = {
    "product": "实时档（无安全限制）",
    "experimental": "实验探索档",
}
PROFILE_TAGLINES = {
    "product": "PRODUCT",
    "experimental": "EXPERIMENTAL",
}
PROFILE_NOTES = {
    "product": "默认档：空闲基本安静，正文消息直接回复，不自动自言自语。",
    "experimental": "实验档：冥想念力/噪声/软门略放宽，场更活跃；仅作探索观察，不保证产品级稳定。",
}


@dataclass(frozen=True)
class Knob:
    key: str
    label: str
    path: tuple[str, ...]
    kind: str            # "float" | "int"
    lo: float
    hi: float
    step: float
    decimals: int
    default: float | int
    hint: str

    def normalize(self, raw: Any) -> float | int:
        """Parse + range-check one value; raises ValueError with a Chinese message."""
        name = f"{self.label}（{self.key}）"
        if isinstance(raw, bool):
            raise ValueError(f"{name} 需要一个{'整数' if self.kind == 'int' else '数值'}，不能是布尔值。")
        if self.kind == "int":
            if isinstance(raw, int):
                val: float | int = raw
            elif isinstance(raw, float):
                if not math.isfinite(raw) or not float(raw).is_integer():
                    raise ValueError(f"{name} 必须是整数。")
                val = int(raw)
            elif isinstance(raw, str):
                text = raw.strip()
                if not re.fullmatch(r"[+-]?\d+", text):
                    raise ValueError(f"{name} 必须是整数。")
                val = int(text)
            else:
                raise ValueError(f"{name} 必须是整数。")
            if not (self.lo <= val <= self.hi):
                raise ValueError(f"{name} 需在 {int(self.lo)}–{int(self.hi)} 之间（当前 {val}）。")
            return int(val)
        # float
        if isinstance(raw, (int, float)):
            val_f = float(raw)
        elif isinstance(raw, str):
            text = raw.strip().replace("，", ".").replace(",", ".")
            try:
                val_f = float(text)
            except ValueError:
                raise ValueError(f"{name} 必须是数值（例如 {self.default}）。") from None
        else:
            raise ValueError(f"{name} 必须是数值。")
        if not math.isfinite(val_f):
            raise ValueError(f"{name} 必须是有限数值。")
        if not (self.lo - 1e-12 <= val_f <= self.hi + 1e-12):
            raise ValueError(f"{name} 需在 {self.lo:g}–{self.hi:g} 之间（当前 {val_f:g}）。")
        return round(val_f, 6)


# The seven common knobs exposed in the GUI settings dialog.  All of them are
# read from the engine config at ChatEngine creation (or per turn for model
# sampling), so changes take effect after the engine is rebuilt/reloaded.
KNOBS: list[Knob] = [
    Knob("med_I", "冥想念力", ("field", "backends", "field_real", "dynamics", "med_I"),
         "float", 0.0, 1.2, 0.01, 2, 0.5,
         "越高越容易冥想点火/空闲自燃；产品档 0.50，实验档 0.58。"),
    Knob("sigma_a", "幅度噪声", ("field", "backends", "field_real", "dynamics", "sigma_a"),
         "float", 0.0, 0.10, 0.005, 3, 0.05,
         "临界附近的触发器；产品档 0.050，实验档 0.055。"),
    Knob("drive_strength", "驱动强度", ("field", "drive_strength"),
         "float", 0.5, 6.0, 0.1, 2, 3.0,
         "用户消息推动场的力度；越大联想扩散越明显。"),
    Knob("top_k", "读出 top_k", ("readout", "top_k"),
         "int", 4, 16, 1, 0, 8,
         "soft-prefix 取场 top-k 个 token（整数，4–16）。"),
    Knob("prefix_gain", "前缀增益", ("readout", "prefix_gain"),
         "float", 0.0, 2.0, 0.05, 2, 1.0,
         "soft-prefix 幅度增益；1.0 表示不加权。"),
    Knob("temperature", "采样温度", ("model", "temperature"),
         "float", 0.1, 1.2, 0.05, 2, 0.7,
         "越高越随机；产品/实验默认 0.70。"),
    Knob("max_new_tokens", "单轮上限", ("model", "max_new_tokens"),
         "int", 64, 512, 8, 0, 224,
         "单轮生成硬上限（整数 token）；另有约 96 token 后的句界软停。"),
]
KNOB_BY_KEY = {k.key: k for k in KNOBS}
DEFAULT_KNOBS = {k.key: k.default for k in KNOBS}


# --------------------------------------------------------------------- helpers
def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def get_path(cfg: dict, path: tuple[str, ...] | list[str], default: Any = None) -> Any:
    cur: Any = cfg
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def set_path(cfg: dict, path: tuple[str, ...] | list[str], value: Any) -> None:
    cur = cfg
    for key in path[:-1]:
        nxt = cur.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[key] = nxt
        cur = nxt
    cur[path[-1]] = value


def knob_values_from_cfg(cfg: dict) -> dict:
    """Read the seven GUI knobs out of an effective engine config."""
    out = {}
    for k in KNOBS:
        value = get_path(cfg, k.path, k.default)
        try:
            out[k.key] = k.normalize(value)
        except ValueError:
            out[k.key] = k.default
    return out


def valid_conversation_id(value: Any) -> bool:
    return isinstance(value, str) and bool(CONV_RE.match(value)) and value not in (".", "..")


def make_conversation_id(prefix: str = "gui", state_root: Path | None = None) -> str:
    """Timestamped new conversation id, e.g. gui-20261218-190500 (collision-safe)."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = f"{prefix}-{stamp}"
    cid = base
    n = 2
    while state_root is not None and (Path(state_root) / cid).exists():
        cid = f"{base}-{n}"
        n += 1
    return cid


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass


# ------------------------------------------------------- profile default knobs
_FALLBACK_PROFILE_KNOBS = {
    "product": dict(DEFAULT_KNOBS),
    "experimental": {
        "med_I": 0.58, "sigma_a": 0.055, "drive_strength": 3.3, "top_k": 10,
        "prefix_gain": 1.05, "temperature": 0.7, "max_new_tokens": 224,
    },
}


def profile_defaults(profile: str, product_root: Path | None = None) -> dict:
    """Knob defaults for a profile, read from the product config when available."""
    profile = profile if profile in PROFILE_LABELS else DEFAULT_PROFILE
    if product_root is not None:
        root = Path(product_root)
        cfg_path = root / "config" / "default.json"
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            base = copy.deepcopy(raw)
            prof = (base.get("profiles") or {}).get(profile) or {}
            _deep_update(base, prof.get("overrides") or {})
            return knob_values_from_cfg(base)
        except Exception:
            pass
    return dict(_FALLBACK_PROFILE_KNOBS.get(profile, DEFAULT_KNOBS))


def profile_description(profile: str, product_root: Path | None = None) -> str:
    if profile == "experimental":
        return (
            "实验探索档：冥想/噪声/软门略放宽（drive_ticks/settle_ticks 24、top_k 10 等），"
            "预期场更活跃、更易冥想点火；仅用于观察/实验，不保证日常稳定。"
            "idle_self_talk 尚未实现，不会自动自言自语。"
        )
    return (
        "自用实验版：当前未启用安全护栏/内容限制（后续开发者可按需加回）；空闲时弦在后台涨落，用户说过第一句话后可能按弦涨落自言自语；"
        "读出为 zero-training soft-prefix baseline。适合日常聊天。"
    )


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


# --------------------------------------------------------------- gui_overrides
def default_overrides() -> dict:
    return {"schema": 1, "profile": DEFAULT_PROFILE, "knobs": {}}


def load_gui_overrides(path: Path | None = None) -> dict:
    """Load app settings.  Always returns a usable dict; `warnings` lists problems."""
    path = Path(path or OVERRIDES_PATH)
    result: dict[str, Any] = {
        "schema": 1,
        "profile": DEFAULT_PROFILE,
        "knobs": {},
        "path": str(path),
        "exists": False,
        "warnings": [],
    }
    if not path.is_file():
        return result
    result["exists"] = True
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        result["warnings"].append(f"gui_overrides.json 无法解析，已回退默认设置：{exc}")
        return result
    if not isinstance(raw, dict):
        result["warnings"].append("gui_overrides.json 顶层不是对象，已回退默认设置。")
        return result
    prof = raw.get("profile")
    if isinstance(prof, str) and prof in PROFILE_LABELS:
        result["profile"] = prof
    elif prof is not None:
        result["warnings"].append(f"未知档位 {prof!r}，已回退 product。")
    knobs_raw = raw.get("knobs") or {}
    if not isinstance(knobs_raw, dict):
        result["warnings"].append("gui_overrides.json 的 knobs 不是对象，已忽略。")
        knobs_raw = {}
    for key, val in knobs_raw.items():
        knob = KNOB_BY_KEY.get(key)
        if knob is None:
            result["warnings"].append(f"忽略不认识的旋钮 {key!r}。")
            continue
        try:
            result["knobs"][key] = knob.normalize(val)
        except ValueError as exc:
            result["warnings"].append(f"{exc} 已忽略该覆盖值。")
    return result


def compute_knob_overrides(profile: str, knobs: dict, product_root: Path | None = None) -> dict:
    """Keep only values that differ from the selected profile's defaults."""
    defaults = profile_defaults(profile, product_root)
    out: dict[str, Any] = {}
    for k in KNOBS:
        raw = knobs.get(k.key, defaults.get(k.key, k.default))
        val = k.normalize(raw)
        default_val = defaults.get(k.key, k.default)
        if k.kind == "int":
            differs = int(val) != int(default_val)
        else:
            differs = abs(float(val) - float(default_val)) > 1e-9
        if differs:
            out[k.key] = val
    return out


def save_gui_overrides(profile: str, knobs: dict, path: Path | None = None,
                       product_root: Path | None = None) -> dict:
    """Validate + persist app-local overrides; returns the saved payload."""
    path = Path(path or OVERRIDES_PATH)
    if profile not in PROFILE_LABELS:
        raise ValueError(f"未知档位 {profile!r}；可选：{', '.join(PROFILE_LABELS)}")
    normalized = {}
    for k in KNOBS:
        raw = knobs.get(k.key, k.default)
        normalized[k.key] = k.normalize(raw)
    overrides = compute_knob_overrides(profile, normalized, product_root)
    payload = {
        "schema": 1,
        "profile": profile,
        "knobs": overrides,
        "note": (
            "涌澜之心（SurgeMind）桌面端自己的设置覆盖（位于 app/SurgeChat/config/）。"
            "只保存与档位默认值不同的旋钮；不改写 product/surge_chat_v0/config/default.json。"
            "重启涌澜之心或在设置里保存（空闲时自动重载引擎）后生效。"
        ),
        "updated_at": now_iso(),
    }
    _atomic_write_json(path, payload)
    return {"profile": profile, "knobs": overrides, "all_knobs": normalized, "path": str(path), "raw": payload}


# ------------------------------------------------------------------ gui_state
def load_gui_state(path: Path | None = None) -> dict:
    path = Path(path or GUI_STATE_PATH)
    state: dict[str, Any] = {"last_conversation_id": None, "sidebar_open": True}
    if not path.is_file():
        return state
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            cid = raw.get("last_conversation_id")
            if valid_conversation_id(cid):
                state["last_conversation_id"] = cid
            if isinstance(raw.get("sidebar_open"), bool):
                state["sidebar_open"] = raw["sidebar_open"]
    except Exception:
        pass
    return state


def save_gui_state(state: dict, path: Path | None = None) -> None:
    path = Path(path or GUI_STATE_PATH)
    payload = {
        "last_conversation_id": state.get("last_conversation_id") if valid_conversation_id(state.get("last_conversation_id")) else None,
        "sidebar_open": bool(state.get("sidebar_open", True)),
        "updated_at": now_iso(),
    }
    try:
        _atomic_write_json(path, payload)
    except Exception:
        # UI conveniences must never crash the app.
        pass
