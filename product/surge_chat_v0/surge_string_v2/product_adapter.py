"""Product-side adapter helpers for 拟人弦 v2 (humanlike string).

Kept separate from the two independently delivered modules:

  * ``fast_recall.py``  (FastRecall, fast-scale-v2)  — content facts / 【记忆】 block
  * ``tone_film.py``    (SlowFilmTone, slow-scale)   — slow+FiLM v3a tone hooks

The adapter:
  * resolves config/paths relative to the product root (never ``experiments/`` at runtime);
  * converts product turn records to chat messages for tone extraction;
  * safely loads FastRecall and normalizes its output;
  * provides a very small built-in lexical recall fallback ONLY if the fast module
    itself cannot be imported (so the humanlike product path never crashes / never
    silently degrades to the old field path);
  * hashes external asset files before/after a session (frozen-module self-check).
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

from .config import HumanlikeConfig

ASSET_EXCLUDE_DIRS = {"__pycache__", ".git"}
ASSET_EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".tmp"}


def resolve_path(root: str | Path, p: str | Path | None) -> str | None:
    if not p:
        return None
    pp = Path(p)
    return str(pp if pp.is_absolute() else (Path(root) / pp))


# --------------------------------------------------------------------------- history helpers
def records_to_messages(history: list[dict] | None, *, limit_turns: int | None = None) -> list[dict]:
    """Product records ({"user","assistant"}) -> [{"role":"user"/"assistant","content":str}, ...].

    Used for slow-state extraction (tone.prepare) and for debugging.  Only complete
    user/assistant pairs are emitted; ``limit_turns`` keeps the newest N turns.
    """
    rows = [r for r in (history or []) if isinstance(r, dict)]
    if limit_turns is not None and limit_turns > 0:
        rows = rows[-int(limit_turns):]
    msgs: list[dict] = []
    for r in rows:
        u, a = r.get("user"), r.get("assistant")
        if isinstance(u, str) and u.strip():
            msgs.append({"role": "user", "content": u})
        if isinstance(a, str) and a.strip():
            msgs.append({"role": "assistant", "content": a})
    return msgs


def recent_user_texts(history: list[dict] | None, n: int = 4) -> list[str]:
    out = [r.get("user") for r in (history or [])[-int(n):] if isinstance(r, dict) and isinstance(r.get("user"), str)]
    return out


# --------------------------------------------------------------------------- fast result helpers
def facts_to_strings(facts: Any) -> list[str]:
    out: list[str] = []
    for f in facts or []:
        if isinstance(f, str):
            t = f.strip()
        elif isinstance(f, dict):
            t = str(f.get("text") or f.get("value") or "").strip()
        else:
            t = str(f).strip()
        if t and t not in out:
            out.append(t)
    return out


def normalize_fast_result(res: dict | None, cfg: HumanlikeConfig, *, mock: bool = False,
                           safety_bypass: bool = False, elapsed_ms: float = 0.0) -> dict:
    """Normalize a FastRecall result (or None) to the stable app/product schema."""
    if safety_bypass:
        return {
            "enabled": bool(cfg.fast_enabled), "active": False, "used": False, "ok": False,
            "n_facts": 0, "facts": [], "facts_detail": [], "block_present": False, "block": "",
            "elapsed_ms": 0.0, "source": "safety_bypass", "backend": "safety_bypass",
            "reason": "safety_bypass", "fallback": False, "diagnostics": {},
        }
    if not cfg.fast_enabled:
        return {
            "enabled": False, "active": False, "used": False, "ok": True,
            "n_facts": 0, "facts": [], "facts_detail": [], "block_present": False, "block": "",
            "elapsed_ms": round(float(elapsed_ms or 0.0), 3), "source": "disabled", "backend": "disabled",
            "reason": "disabled", "fallback": False, "diagnostics": {},
        }
    if not isinstance(res, dict):
        return {
            "enabled": True, "active": False, "used": False, "ok": False,
            "n_facts": 0, "facts": [], "facts_detail": [], "block_present": False, "block": "",
            "elapsed_ms": round(float(elapsed_ms or 0.0), 3), "source": "fallback", "backend": "unavailable",
            "reason": "fast_unavailable", "fallback": True, "diagnostics": {},
        }
    diag = dict(res.get("diagnostics") or {})
    block = str(res.get("block") or "").strip()
    facts_raw = res.get("facts") or []
    facts = facts_to_strings(facts_raw)
    used = bool(res.get("used", bool(facts or block)))
    ok = bool(res.get("ok", True))
    backend = str(diag.get("backend") or ("fast_recall_v2" if ok else "unavailable"))
    reason = str(diag.get("reason") or ("ok" if used else "no_facts"))
    source = "fast_recall_v2" if backend in ("f1d+lexical", "f1d", "fast_recall_v2") else backend
    degraded = (not ok) or (not res.get("used", used) and bool(res.get("error")))
    # lexical degradation inside FastRecall (assets/tokenizer missing) is an honest fallback
    if backend in ("lexical", "builtin_lexical"):
        source = "builtin_lexical"
        degraded = True
    if not block and facts:
        block = "【记忆】" + " ".join(f"- {x}" for x in facts)
    return {
        "enabled": True,
        "active": bool(ok),
        "used": bool(used and (facts or block)),
        "ok": bool(ok),
        "n_facts": len(facts),
        "facts": facts,
        "facts_detail": list(facts_raw) if isinstance(facts_raw, list) else [],
        "block_present": bool(block),
        "block": block,
        "elapsed_ms": round(float(res.get("latency_ms", elapsed_ms) or 0.0), 3),
        "source": source,
        "backend": backend,
        "reason": reason,
        "fallback": bool(degraded),
        "builtin_fallback": bool(backend in ("lexical", "builtin_lexical")),
        "diagnostics": diag,
    }


# --------------------------------------------------------------------------- built-in lexical fallback
_NAME_RE = re.compile(r"(?:我叫|我的名字(?:是|叫)|名字(?:是|叫)|叫我)([\u4e00-\u9fffA-Za-z·]{2,6}?)(?=[，,。！!？?\s]|今年|$)")
_NAME_STOP = ("什么", "啥", "你呢", "谁", "名字")
_AGE_RE = re.compile(r"(?:今年|我今年|年龄)?\s*(\d{1,3})\s*岁")
_CITY_RE = re.compile(r"(?:我住在|我家在|我来自|我现在住(?:在)?)([\u4e00-\u9fff]{2,8}?)(?=[，,。！!？?\s]|工作|生活|上学|读书|$)")
_PREF_RE = re.compile(r"我(?:很|最|比较|特别|一直|平时)?喜欢([^。！!\n，,？?]{2,20})")
_PLAN_RE = re.compile(r"我(?:打算|准备|计划|想要|要)([^。！!\n，,？?]{2,24})")
_NAME_TRAIL = ("吧", "呀", "啊", "哦", "呢", "啦")


def _clean_value(v: str) -> str:
    v = (v or "").strip().strip("“”\"'「」《》 ")
    for t in _NAME_TRAIL:
        if v.endswith(t) and len(v) > 2:
            v = v[:-len(t)]
    return v


class BuiltinLexicalRecall:
    """Tiny deterministic Chinese fact extractor used ONLY if ``fast_recall.py`` is unavailable.

    It is deliberately marked ``source="builtin_lexical"`` / ``fallback=True`` so the app and
    logs never confuse it with the trained F1d/F2a FastRecall module.
    """

    def __init__(self, **_kwargs):
        self.enabled = True
        self.backend = "builtin_lexical"

    def info(self) -> dict:
        return {"module": "BuiltinLexicalRecall", "backend": "builtin_lexical", "fallback": True,
                "param_count": 0, "note": "built-in regex fallback; NOT the trained fast recall head"}

    def param_count(self) -> int:
        return 0

    def recall(self, history, current, system_prompt="", recent_turns=4) -> dict:
        t0 = time.perf_counter()
        facts: list[dict] = []
        seen: set[tuple[str, str]] = set()

        def add(ftype: str, text: str, value: str, source: str = "regex") -> None:
            key = (ftype, value)
            if value and key not in seen:
                seen.add(key)
                facts.append({"type": ftype, "text": text, "value": value, "source": source})

        rows = [r for r in (history or []) if isinstance(r, dict)]
        for r in rows:
            u = r.get("user")
            if not isinstance(u, str):
                continue
            for m in _NAME_RE.finditer(u):
                name = _clean_value(m.group(1))
                if name and name not in _NAME_STOP:
                    add("name", f"用户叫{name}。", name)
            for m in _AGE_RE.finditer(u):
                age = m.group(1)
                if 1 <= int(age) <= 120:
                    add("age", f"用户今年{age}岁。", age)
            for m in _CITY_RE.finditer(u):
                city = _clean_value(m.group(1))
                if city:
                    add("city", f"用户住在{city}。", city)
            for m in _PREF_RE.finditer(u):
                pref = _clean_value(m.group(1))
                if pref and not pref.startswith(("你", "他", "她", "它")):
                    add("pref", f"用户喜欢{pref}。", pref)
        # newest facts last; keep at most 8, newest priority for duplicates already deduped
        facts = facts[-8:]
        block = ""
        if facts:
            block = "【记忆】" + " ".join(f"- {f['text']}" for f in facts)
        el = (time.perf_counter() - t0) * 1000.0
        return {
            "block": block, "facts": facts, "ok": True, "used": bool(facts), "enabled": True,
            "latency_ms": round(el, 3),
            "diagnostics": {"backend": "builtin_lexical", "enabled": True, "effective_enabled": True,
                            "used": bool(facts), "intents": [], "n_facts": len(facts), "n_nodes": 0,
                            "top_tokens": [], "f1d_ms": 0.0, "rule_ms": round(el, 3),
                            "reason": "ok" if facts else "no_facts",
                            "fallback_note": "fast_recall.py unavailable; built-in lexical fallback only"},
        }


# --------------------------------------------------------------------------- fast loader
def load_fast_recall(cfg: HumanlikeConfig, root: str | Path) -> tuple[Any | None, dict]:
    """Try the trained FastRecall module; on import/init failure return None + honest reason."""
    if not cfg.fast_enabled:
        return None, {"enabled": False, "active": False, "reason": "disabled"}
    assets_dir = resolve_path(root, cfg.fast_assets_dir)
    tok = resolve_path(root, cfg.fast_tokenizer_path) if cfg.fast_tokenizer_path else None
    try:
        from .fast_recall import FastRecall  # type: ignore
    except Exception as exc:  # module not delivered / broken
        return None, {"enabled": True, "active": False, "reason": f"import_error: {type(exc).__name__}: {exc}",
                      "assets_dir": assets_dir}
    try:
        try:
            obj = FastRecall(assets_dir=assets_dir, device=cfg.fast_device, enabled=True,
                             tokenizer_path=tok or None)
        except TypeError:
            obj = FastRecall(assets_dir=assets_dir, device=cfg.fast_device, enabled=True)
        return obj, {"enabled": True, "active": True, "reason": "ok", "assets_dir": assets_dir,
                     "className": type(obj).__name__}
    except Exception as exc:
        return None, {"enabled": True, "active": False, "reason": f"init_error: {type(exc).__name__}: {exc}",
                      "assets_dir": assets_dir}


# --------------------------------------------------------------------------- asset hashing
def hash_asset_dir(path: str | Path | None) -> dict:
    """SHA256 of every non-cache file under an asset dir (frozen external module integrity)."""
    if not path:
        return {"path": None, "files": {}, "combined": None, "bytes": 0}
    p = Path(path)
    files: dict[str, str] = {}
    total = 0
    if p.is_dir():
        for f in sorted(p.rglob("*")):
            if not f.is_file():
                continue
            if any(part in ASSET_EXCLUDE_DIRS for part in f.parts):
                continue
            if f.suffix.lower() in ASSET_EXCLUDE_SUFFIXES:
                continue
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            files[str(f.relative_to(p)).replace("\\", "/")] = h.hexdigest()
            total += f.stat().st_size
    elif p.is_file():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        files[p.name] = h
        total = p.stat().st_size
    combined = hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest() if files else None
    return {"path": str(p), "exists": p.exists(), "files": files, "combined": combined, "bytes": int(total)}


def hash_assets(root: str | Path, cfg: HumanlikeConfig) -> dict:
    out = {}
    if cfg.fast_enabled:
        out["fast"] = hash_asset_dir(resolve_path(root, cfg.fast_assets_dir))
    if cfg.tone_enabled:
        out["tone"] = hash_asset_dir(resolve_path(root, cfg.tone_assets_dir))
    if getattr(cfg, "realtime", None) is not None and cfg.realtime.enabled:
        out["realtime"] = hash_asset_dir(resolve_path(root, cfg.realtime.assets_dir))
    # only actual weights/configs count for the integrity digest; ignore missing dirs (fallback reported separately)
    combined = hashlib.sha256()
    any_file = False
    for k in sorted(out):
        c = out[k].get("combined")
        if c:
            combined.update(k.encode()); combined.update(c.encode()); any_file = True
    out["combined"] = combined.hexdigest() if any_file else None
    return out


# --------------------------------------------------------------------------- tone loader
def load_tone_film(cfg: HumanlikeConfig, runtime, root: str | Path, *, mock: bool = False) -> tuple[Any | None, dict]:
    """Construct SlowFilmTone on the caller's already-loaded single Qwen runtime.

    mock: no Qwen weights/model layers -> tone disabled with reason ``mock_no_qwen``.
    real: passes ``runtime.model`` / ``runtime.tokenizer``; missing assets do not raise
    (fallback_on_error=True) and are surfaced as reason ``assets``.
    """
    if not cfg.tone_enabled:
        return None, {"enabled": False, "available": False, "reason": "disabled"}
    if mock:
        return None, {"enabled": True, "available": False, "reason": "mock_no_qwen",
                      "note": "mock runs do not load Qwen; SlowFilmTone needs the real frozen Qwen forward hooks"}
    assets_dir = resolve_path(root, cfg.tone_assets_dir)
    model = getattr(runtime, "model", None)
    tokenizer = getattr(runtime, "tokenizer", None)
    if model is None or tokenizer is None:
        return None, {"enabled": True, "available": False, "reason": "runtime_missing_model_or_tokenizer"}
    try:
        from .tone_film import SlowFilmTone  # type: ignore
    except Exception as exc:
        return None, {"enabled": True, "available": False,
                      "reason": f"import_error: {type(exc).__name__}: {exc}", "assets_dir": assets_dir}
    try:
        dev = str(getattr(runtime, "device", "cpu") or "cpu")
        obj = SlowFilmTone(model=model, tokenizer=tokenizer, assets_dir=assets_dir,
                           enabled=True, beta=cfg.tone_beta, device=dev,
                           fallback_on_error=bool(cfg.tone_fallback_on_error))
        info = obj.info()
        available = bool(info.get("prepare_ok") is not None and info.get("reason") not in ("assets", "disabled")
                         and not info.get("last_error") and getattr(obj, "_ready", True))
        return obj, {"enabled": True, "available": bool(getattr(obj, "_ready", available)),
                     "reason": ("ok" if getattr(obj, "_ready", available) else str(info.get("reason") or "assets")),
                     "last_error": info.get("last_error"), "assets_dir": assets_dir,
                     "className": type(obj).__name__}
    except Exception as exc:
        return None, {"enabled": True, "available": False,
                      "reason": f"init_error: {type(exc).__name__}: {exc}", "assets_dir": assets_dir}


# --------------------------------------------------------------------------- external params
def count_params(obj) -> int:
    """Best-effort actual parameter count of a loaded module/object (no side effects)."""
    if obj is None:
        return 0
    try:
        import torch
        if isinstance(obj, torch.nn.Module):
            return int(sum(p.numel() for p in obj.parameters()))
    except Exception:
        pass
    for meth in ("param_count", "num_params"):
        fn = getattr(obj, meth, None)
        if callable(fn):
            try:
                return int(fn())
            except Exception:
                pass
    info_fn = getattr(obj, "info", None)
    if callable(info_fn):
        try:
            info = info_fn() or {}
            for k in ("param_count", "params", "n_params"):
                if isinstance(info.get(k), int):
                    return int(info[k])
        except Exception:
            pass
    for attr in ("param_count", "params", "n_params"):
        v = getattr(obj, attr, None)
        if isinstance(v, (int, float)):
            return int(v)
    return 0


def count_fast_params(fast_obj) -> int:
    if fast_obj is None:
        return 0
    n = count_params(fast_obj)
    if n:
        return n
    # FastRecall wrappers often hold a torch head at .head/.model/.net
    for attr in ("_model", "head", "model", "net", "recall_head"):
        sub = getattr(fast_obj, attr, None)
        if sub is not None and sub is not fast_obj:
            n = count_params(sub)
            if n:
                return n
    return 0


def run6_full_params(assets_dir: str | Path | None) -> dict:
    """Param count of the full run6 slow checkpoint state (conservative budget), plus runtime subset.

    SlowFilmTone only instantiates the enc/drive/h_ln/log_tau/omega subset (~0.6M) needed for
    run_cur_only; the shipped run6_p2_model.pt also contains the rest of the trained P2SlowNet
    (~8.4M) and optimizer-related fields.  For a conservative parameter ledger we count the full
    trained model state here; the runtime subset is reported separately.
    """
    out = {"full_model_params": 0, "runtime_subset_hint": 604940, "path": None}
    if not assets_dir:
        return out
    p = Path(assets_dir) / "run6_p2_model.pt"
    out["path"] = str(p)
    if not p.is_file():
        return out
    try:
        import torch
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
        model = ck.get("model") if isinstance(ck, dict) else None
        if isinstance(model, dict):
            out["full_model_params"] = int(sum(int(v.numel()) for v in model.values() if hasattr(v, "numel")))
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def declared_asset_params(assets_dir: str | Path | None, kind: str) -> int:
    """Declared trainable head params from an asset MANIFEST (used when a module is skipped in mock).

    * fast: p2_recall_head_f1d_best.pt (2,313,469 params) noted in MANIFEST sources; 0 if assets absent.
    * tone: film_v3a.pt FiLM adapter (942,464 params) listed as MANIFEST ``params``; 0 if assets absent.
    """
    if not assets_dir:
        return 0
    p = Path(assets_dir)
    man = p / "MANIFEST.json"
    if not man.is_file():
        return 0
    try:
        raw = json.loads(man.read_text(encoding="utf-8"))
    except Exception:
        return 0
    if kind == "tone":
        if (p / "film_v3a.pt").is_file():
            return int(raw.get("params", 0) or 0)
        return 0
    if kind == "fast":
        if not (p / "p2_recall_head_f1d_best.pt").is_file():
            return 0
        try:
            txt = json.dumps(raw.get("sources") or {}, ensure_ascii=False)
            m = re.search(r"([\d,]+)\s*params", txt)
            if m:
                return int(m.group(1).replace(",", ""))
        except Exception:
            pass
        return 0
    return 0


def count_tone_params(tone_obj) -> dict:
    """FiLM params + run6 slow encoder params actually loaded by SlowFilmTone (not optimizer state / file bytes)."""
    out = {"film": 0, "slow_state_encoder": 0}
    if tone_obj is None:
        return out
    info_fn = getattr(tone_obj, "info", None)
    if callable(info_fn):
        try:
            info = info_fn() or {}
            out["film"] = int(info.get("params", 0) or 0)
            slow_info = info.get("slow_params")
            if isinstance(slow_info, int):
                out["slow_state_encoder"] = int(slow_info)
        except Exception:
            pass
    if not out["film"]:
        film = getattr(tone_obj, "_film", None)
        if isinstance(film, dict):
            out["film"] = sum(count_params(f) for f in film.values())
    if not out["slow_state_encoder"]:
        out["slow_state_encoder"] = count_params(getattr(tone_obj, "_slow", None))
    return out
