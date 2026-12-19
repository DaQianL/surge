"""Slow+FiLM v3a tone runtime adapter for SurgeChat (EXPERIMENTAL; research switch; default off).

Single-module boundary (product-integrator contract):
    slow state (h_slow 768 from run6 on extractor prompt hidden; c_slow via ridge/clamp)
        -> slow-conditioned FiLM (v3a: L12 bottleneck64 + L16 bottleneck128; 942,464 params; beta=0.25)
        -> forward hooks on the caller's already-loaded frozen Qwen3.5-2B during generation only.

Does NOT: load a second Qwen, train/update Qwen or FiLM weights, use backward, touch fast field/recall,
read test data, or modify product defaults. NO CFG / NO c-dropout at inference (v3a only; v3b was NOT adopted).
`enabled` is controlled by the caller/engine; this module never enables itself by default.

Public API
----------
    class SlowFilmTone:
        __init__(model, tokenizer, assets_dir=None, enabled=True, beta=0.25, device="cuda", fallback_on_error=True)
        prepare(history, current, system_prompt="") -> dict   # {"ok","c","z","h_norm",...}; no Qwen reload
        begin() -> None      # install L12/L16 FiLM hooks using latest successful prepare; disabled/failed -> no hooks (base pass-through)
        end() -> None        # remove hooks (idempotent; safe in finally)
        active()             # contextmanager: begin() ... end()
        info() -> dict       # enabled/ckpt/sha/beta/c_last/params/hooks state...
        MODULE_DEFAULT_ENABLED = False

Integration sketch (caller owns QwenRuntime and generation):
    tone = SlowFilmTone(rt.model, rt.tokenizer, enabled=FLAG, beta=0.25, device=rt.device)
    st = tone.prepare(history_messages, current_user_text, system_prompt="")   # one no_grad forward on same model
    if st["ok"]:
        with tone.active():
            result = rt.generate(prompt_text, max_new_tokens=..., ...)          # hooks active during generate
    else:
        result = rt.generate(prompt_text, ...)                                   # base pass-through (fallback)
    # or try/finally: tone.begin(); ...; tone.end()

Calibration / safety
--------------------
* v3a was trained/evaluated with slow states extracted from prompt = extractor system prompt + <=8 history
  pairs + current, cap 256 tokens; c_slow = ridge(h_slow) in cached-train warmth units; z=(c-mu)/sd;
  clamp [0.404, 6.587]; beta=0.25 residual. Passing a non-empty system_prompt overrides the extractor
  system prompt for slow-state extraction (documented OOD caveat; default "" reproduces v3a).
* 16-prompt dual-LLM-judge evidence only (not human): v3a B (no obvious negative) holds; slow participation
  is a boundary signal (film_slow > zero/low direction; GLM slow-zero +0.188 [-0.010,0.385], 3/13/0;
  slow≈high; not strict CI>0). No product/success/human-likeness claim; human rating PENDING.
* fallback_on_error=True: any asset/prepare error -> ok=False, begin() installs nothing, base pass-through.

* Generation prompt is independent of prepare(): prepare() always reconstructs v3a's extractor prompt
  (system + <=8 history pairs + current, cap256) from the `history` argument, even when product generation
  uses a "pure-string" context prompt (static humanlike system + fast 【记忆】 block + current only, no raw
  recent turns). Hooks only modulate the generation forward; they do not read the generation prompt.
  Product must keep passing the FULL dialogue history to prepare() and keep system_prompt="" (v3a default).

* Runtime-variable residual strength: `begin(beta=None)` uses current `self.beta`; `begin(beta=beta_eff)` or
  `set_beta(beta)` overrides the FiLM residual strength for this/next generation without touching weights,
  direction c/z (still from run6 + prepare) or Qwen. Product may compute, from its persistent slow state,
  `beta_eff = base_beta * clip(1 + slow_tone_gain * signal, 0.75, 1.25)` and call `begin(beta=beta_eff)`.
  With `slow_tone_gain=0` (or no override) beta_eff == base_beta == 0.25 -> identical to original v3a.
  The module does not compute `signal`/`slow_tone_gain`; those live in the product/coupled slow state.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import zlib
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODULE_DEFAULT_ENABLED = False
MODULE_VERSION = "slow_film_tone_v3a_1.0"
ASSETS_SUBDIR = Path("assets") / "tone"

# Exact system prompt used by exp31 extract_qwen_features.build_prompt_and_ids for slow-state extraction
# (v3a training/eval slow features). Default for prepare(system_prompt="").
SYS_HARNESS = (
    "你是一个真诚、自然的中文对话伙伴。请直接、简洁地回答用户；"
    "如果对话历史或上下文状态里提供了相关信息，请依据它回答，不要编造。"
)
MAX_PROMPT_TOKENS = 256
MAX_HISTORY_TURNS = 8
LIGHT_DIM = 64


# ---------------------------------------------------------------------------
# Vendored minimal pieces from exp31 (kept in-file so product imports nothing from experiments)
#   - light_features / build_raw_features_from_prompt / apply_input_prep: p2_common.py + slow_blackbox.py
#   - P2SlowNet step + run_cur_only: p2_train_eval.py
#   - FiLM: f_mem_probe.py
#   - prompt builder: extract_qwen_features.py
# ---------------------------------------------------------------------------
def light_features(text: str, role: str = "user", dim: int = LIGHT_DIM) -> np.ndarray:
    """Deterministic lightweight text features (char 2/3-gram crc32 hashing + 4 surface cues)."""
    s = (text or "").strip()
    h = np.zeros(dim, dtype=np.float32)
    hd = max(1, dim - 4)
    if s:
        grams = []
        if len(s) >= 2:
            grams += [s[i:i + 2] for i in range(len(s) - 1)]
        if len(s) >= 3:
            grams += [s[i:i + 3] for i in range(len(s) - 2)]
        if len(grams) > 160:
            step = max(1, len(grams) // 160)
            grams = grams[::step][:160]
        for g in grams:
            c = zlib.crc32(g.encode("utf-8"))
            h[c % hd] += 1.0 if ((c // hd) & 1) else -1.0
        h[:hd] /= math.sqrt(max(1, len(grams))) * 1.1
    h[dim - 4] = 1.0 if role == "user" else 0.0
    h[dim - 3] = min(1.0, math.log1p(len(s)) / 5.0)
    h[dim - 2] = 1.0 if ("?" in s or "？" in s) else 0.0
    h[dim - 1] = 1.0 if ("!" in s or "！" in s) else 0.0
    return h


def build_raw_features_from_prompt(z_ctx: np.ndarray, z_cur: np.ndarray, history: list[dict], current: str):
    """Same raw blocks as exp31 p2_common.build_raw_features_from_prompt (history may be role/content or user/assistant pairs)."""
    lc = light_features(current or "", role="user", dim=LIGHT_DIM)
    vecs = []
    for m in history or []:
        if not isinstance(m, dict):
            continue
        if "user" in m or "assistant" in m:
            u = m.get("user"); a = m.get("assistant")
        else:
            role = m.get("role"); content = m.get("content") or ""
            u = content if role == "user" else None
            a = content if role == "assistant" else None
        if isinstance(u, str) and u:
            vecs.append(light_features(u, role="user", dim=LIGHT_DIM))
        if isinstance(a, str) and a:
            vecs.append(light_features(a, role="assistant", dim=LIGHT_DIM))
    lh = np.mean(vecs, axis=0).astype(np.float32) if vecs else np.zeros(LIGHT_DIM, dtype=np.float32)
    return np.asarray(z_ctx, np.float32), np.asarray(z_cur, np.float32), lc, lh


def apply_input_prep(prep: dict, z_ctx: np.ndarray, z_cur: np.ndarray, light_cur: np.ndarray, light_hist: np.ndarray) -> np.ndarray:
    blocks = {"z_ctx": np.asarray(z_ctx, np.float32), "z_cur": np.asarray(z_cur, np.float32),
              "light_cur": np.asarray(light_cur, np.float32), "light_hist": np.asarray(light_hist, np.float32)}
    outs = []
    for name in ("z_cur", "z_ctx", "light_cur", "light_hist"):
        b = prep["blocks"][name]
        Xs = (blocks[name] - b["mu"]) / b["sd"]
        U = b["U"]
        if U.shape[1] > 0:
            Xs = Xs - (Xs @ U) @ U.T
        outs.append(Xs.astype(np.float32))
    return np.concatenate(outs, axis=1)


def context_to_pairs(history: list[dict] | None) -> list[tuple[str, str]]:
    """exp31 context_to_pairs: keep role/content messages; drop leading assistant-only; pair consecutive (user, assistant)."""
    msgs = [m for m in (history or []) if isinstance(m, dict) and m.get("role") in ("user", "assistant") and (m.get("content") or "").strip()]
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    pairs = []
    i = 0
    while i + 1 < len(msgs):
        if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
            pairs.append((msgs[i]["content"], msgs[i + 1]["content"]))
            i += 2
        else:
            i += 1
    return pairs


def _apply_template(tokenizer: Any, messages: list[dict]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if hasattr(tokenizer, "apply_template"):
        return tokenizer.apply_template(messages)
    raise TypeError("tokenizer must expose apply_chat_template or apply_template")


def _encode(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
    enc = tokenizer(text, add_special_tokens=False)
    return [int(x) for x in (enc["input_ids"] if isinstance(enc, dict) else enc)]


def build_prompt_and_ids(tokenizer: Any, history: list[dict], current: str, system_prompt: str = "",
                         max_prompt_tokens: int = MAX_PROMPT_TOKENS, max_history_turns: int = MAX_HISTORY_TURNS):
    """exp31 extract_qwen_features.build_prompt_and_ids equivalent: system + <=8 history pairs + current, cap 256."""
    pairs_all = context_to_pairs(history)
    available = len(pairs_all)
    pairs = pairs_all[-int(max_history_turns):] if max_history_turns and max_history_turns > 0 else list(pairs_all)
    cur = current or ""
    dropped = available - len(pairs)
    user_truncated = False
    system = system_prompt if (system_prompt and system_prompt.strip()) else SYS_HARNESS
    while True:
        msgs = [{"role": "system", "content": system}]
        for u, a in pairs:
            msgs.append({"role": "user", "content": u}); msgs.append({"role": "assistant", "content": a})
        msgs.append({"role": "user", "content": cur})
        text = _apply_template(tokenizer, msgs)
        prompt_ids = _encode(tokenizer, text)
        if len(prompt_ids) <= max_prompt_tokens:
            break
        if pairs:
            pairs = pairs[1:]; dropped += 1; continue
        if len(cur) > 8:
            cur = cur[: int(len(cur) * 0.85)]; user_truncated = True; continue
        prompt_ids = prompt_ids[:max_prompt_tokens]; user_truncated = True; break
    info = {"kept_history_turns": len(pairs), "dropped_history_turns": dropped, "available_history_turns": available,
            "user_truncated": bool(user_truncated), "prompt_tokens_budget": int(max_prompt_tokens),
            "system_source": "caller" if (system_prompt and system_prompt.strip()) else "default_v3a"}
    return prompt_ids, info


class FiLM(nn.Module):
    """exp31 f_mem_probe.FiLM (bottleneck MLP -> adaptive gate/offset); identity at init."""
    def __init__(self, dim: int = 2048, c_dim: int = 1, bottleneck: int = 32, extra: int = 0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(c_dim + extra, bottleneck), nn.GELU(), nn.Linear(bottleneck, 2 * dim))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, h, c):
        gb = self.net(c).to(h.dtype); g, b = gb.chunk(2, dim=-1)
        return h * (1.0 + g.unsqueeze(1)) + b.unsqueeze(1)


class _SlowNet(nn.Module):
    """Minimal P2SlowNet subset required for run_cur_only (step + h_unit) on run6 checked state."""
    K = 12
    d = 64
    state_dim = 768

    def __init__(self, input_dim: int = 4224, bottleneck: int = 64, tau_init: list[float] | None = None):
        super().__init__()
        self.bottleneck = int(bottleneck)
        self.enc = nn.Sequential(nn.Linear(int(input_dim), 128), nn.LayerNorm(128), nn.GELU(),
                                 nn.Linear(128, self.bottleneck), nn.GELU(), nn.Linear(self.bottleneck, 64))
        self.h_ln = nn.LayerNorm(self.state_dim)
        self.drive = nn.Linear(64, self.K * self.d)
        if tau_init is None:
            tau_init = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0, 128.0]
        self.log_tau = nn.Parameter(torch.log(torch.tensor(tau_init, dtype=torch.float32)))
        self.register_buffer("omega", torch.ones(self.K))

    def tau_turns(self):
        return torch.exp(self.log_tau).clamp(0.125, 512.0)

    def h_unit(self, h):
        return h.reshape(h.shape[0], -1) / (h.reshape(h.shape[0], -1).norm(dim=1, keepdim=True) + 1e-9)

    def step(self, x, h, phase):
        """Exact copy of p2_train_eval.P2SlowNet.step (message tick; deterministic; no noise)."""
        B = x.shape[0]
        x64 = self.enc(x)
        drive = torch.tanh(self.drive(x64)).view(B, self.K, self.d)
        alpha = 1.0 - torch.exp(-1.0 / self.tau_turns())
        w_sum = 0.9 * 0.92 + 0.1 * (0.953 * 0.70 + 0.047 * 0.55)
        alpha_eff = alpha * w_sum
        h_new = (1.0 - alpha_eff)[None, :, None] * h + alpha_eff[None, :, None] * drive
        R = 3.0
        n = h_new.reshape(B, -1).norm(dim=1)
        h_new = h_new * (R / torch.sqrt(R * R + n * n + 1e-12))[:, None, None]
        # omega is stored as [K] in run6 ckpt; reshape to [1,K,1] so it broadcasts against phase [B,K,d]
        phase_new = phase + self.omega.reshape(self.K, 1)[None, :, :].to(phase.device) * (0.15 + 0.85 * 0.0474)
        return h_new, phase_new, x64


def run_cur_only(model: _SlowNet, X: np.ndarray) -> np.ndarray:
    """Exact copy of p2_train_eval.run_cur_only: single message tick from zero state -> h_unit (768-d)."""
    X_t = torch.as_tensor(X, dtype=torch.float32)
    with torch.no_grad():
        h = torch.zeros(X_t.shape[0], model.K, model.d)
        ph = torch.zeros(X_t.shape[0], model.K, model.d)
        hn, _, _ = model.step(X_t, h, ph)
        return model.h_unit(hn).numpy()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SlowFilmTone:
    """Slow+FiLM v3a tone adapter (experimental; caller-controlled enabled; default off at engine level)."""

    MODULE_DEFAULT_ENABLED = MODULE_DEFAULT_ENABLED
    BETA_MIN = 0.0
    BETA_MAX = 2.0

    @staticmethod
    def _validate_beta(beta: Any) -> float:
        if isinstance(beta, bool) or not isinstance(beta, (int, float)):
            raise TypeError("beta must be a finite number in [0, 2]")
        b = float(beta)
        if not math.isfinite(b) or not (SlowFilmTone.BETA_MIN <= b <= SlowFilmTone.BETA_MAX):
            raise ValueError(f"beta must be in [{SlowFilmTone.BETA_MIN}, {SlowFilmTone.BETA_MAX}], got {beta!r}")
        return b

    def __init__(self, model, tokenizer, assets_dir: str | Path | None = None, enabled: bool = True,
                 beta: float = 0.25, device: str = "cuda", fallback_on_error: bool = True):
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be bool (research switch; engine controls it)")
        beta = self._validate_beta(beta)
        self.model = model
        self.tokenizer = tokenizer
        self.enabled = bool(enabled)
        self.fallback_on_error = bool(fallback_on_error)
        self.beta = float(beta)          # base/default beta (v3a: 0.25); unchanged API
        self._beta_eff = float(beta)     # effective residual strength for current/next begin()
        self.module_dir = Path(__file__).resolve().parent
        self.assets_dir = Path(assets_dir) if assets_dir is not None else (self.module_dir / ASSETS_SUBDIR)
        # Resolve device to the caller's loaded model (single Qwen instance; never load another model here)
        dev = torch.device(device)
        try:
            p = next(model.parameters())
            if p.device.type != dev.type or (dev.type == "cuda" and not torch.cuda.is_available()):
                dev = p.device
        except Exception:
            if dev.type == "cuda" and not torch.cuda.is_available():
                dev = torch.device("cpu")
        self.device = dev
        self._layers = None
        self._layer_error: str | None = None
        try:
            self._layers = self._resolve_layers(model)
        except Exception as exc:
            self._layer_error = f"{type(exc).__name__}: {exc}"
            if not fallback_on_error:
                raise
        self._ready = False
        self._load_error: str | None = None
        self._film: dict[str, FiLM] = {}
        self._slow: _SlowNet | None = None
        self._prep: dict | None = None
        self._wcoef: np.ndarray | None = None
        self._mu = 3.968; self._sd = 0.778; self._clamp = (0.404, 6.587)
        self._beta_ckpt = 0.25
        self._sha: dict[str, str] = {}
        self._params: int = 0
        self._slow_params: int = 0
        self._last: dict[str, Any] | None = None
        self._hooks: list[Any] = []
        self._hooks_active = False
        self._last_error: str | None = None
        self._last_prepare_s: float | None = None
        self._load_assets()

    # -- asset loading ------------------------------------------------------
    @staticmethod
    def _resolve_layers(model) -> Any:
        m = getattr(model, "model", None)
        layers = getattr(m, "layers", None) if m is not None else None
        if layers is None:
            layers = getattr(model, "layers", None)
        if layers is None or len(layers) < 17:
            raise ValueError("model must expose >=17 decoder layers at model.model.layers (Qwen3.5-2B) or model.layers")
        return layers

    def _load_assets(self) -> None:
        try:
            if self._layers is None:
                raise RuntimeError(self._layer_error or "model has no usable decoder layers (mock runtime?); tone adapter disabled")
            d = self.assets_dir
            film_p = d / "film_v3a.pt"; run6_p = d / "run6_p2_model.pt"; calib_p = d / "calib_v2.json"
            for p in (film_p, run6_p, calib_p):
                if not p.is_file():
                    raise FileNotFoundError(f"missing tone asset: {p}")
            fk = torch.load(film_p, map_location="cpu", weights_only=False)
            if fk.get("schema") != "exp31_f_film_v3a":
                raise ValueError(f"unsupported film ckpt schema: {fk.get('schema')} (only exp31_f_film_v3a / v3a is supported; v3b not adopted)")
            if int(fk.get("dim", -1)) != 2048 or list(fk.get("layers", [])) != [12, 16]:
                raise ValueError(f"unexpected film geometry: dim={fk.get('dim')} layers={fk.get('layers')} (expected 2048, [12,16])")
            self._film = {}
            for name, lay, bn in (("L12", 12, 64), ("L16", 16, 128)):
                f = FiLM(dim=int(fk["dim"]), c_dim=1, bottleneck=bn, extra=int(fk.get("extra", 768)))
                sd = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in fk["state_dicts"][name].items()}
                f.load_state_dict(sd, strict=True); f.to(self.device); f.eval()
                for prm in f.parameters():
                    prm.requires_grad_(False)
                self._film[name] = f
            self._params = int(sum(p.numel() for f in self._film.values() for p in f.parameters()))
            self._beta_ckpt = 0.25
            self._mu = float(fk["c_mu"]); self._sd = float(fk["c_sd"]); self._clamp = (float(fk["clamp"][0]), float(fk["clamp"][1]))
            # run6 slow model (CPU; tiny forward; used only for h_slow/c_slow extraction)
            ck = torch.load(run6_p, map_location="cpu", weights_only=False)
            if "model" not in ck or "prep" not in ck or "input_dim" not in ck:
                raise ValueError("unexpected run6 ckpt structure")
            args = ck.get("args", {})
            slow = _SlowNet(input_dim=int(ck["input_dim"]), bottleneck=int(args.get("bottleneck", 64)))
            src = ck["model"]; own = slow.state_dict(); sub = {k: v for k, v in src.items() if k in own and tuple(own[k].shape) == tuple(v.shape)}
            slow.load_state_dict(sub, strict=False); slow.eval()
            for prm in slow.parameters():
                prm.requires_grad_(False)
            self._slow_params = int(sum(p.numel() for p in slow.parameters()))
            missing = [k for k in own if k not in sub]
            if missing:
                raise ValueError(f"run6 state missing keys: {missing[:6]}")
            self._slow = slow
            self._prep = {"blocks": {name: {"mu": np.asarray(b["mu"], np.float32), "sd": np.asarray(b["sd"], np.float32), "U": np.asarray(b["U"], np.float32)} for name, b in ck["prep"]["blocks"].items()}}
            cal = json.loads(calib_p.read_text(encoding="utf-8"))["calib"]
            if abs(float(cal["c_train_mean"]) - self._mu) > 1e-6 or abs(float(cal["c_train_std"]) - self._sd) > 1e-6:
                raise ValueError("calib_v2.json c_mu/c_sd disagrees with film_v3a.pt")
            self._wcoef = np.asarray(cal["wcoef"], np.float32)
            self._sha = {"film_v3a.pt": _sha256_file(film_p), "run6_p2_model.pt": _sha256_file(run6_p), "calib_v2.json": _sha256_file(calib_p)}
            self._ready = True
            self._load_error = None
        except Exception as exc:
            self._ready = False
            self._load_error = f"{type(exc).__name__}: {exc}"
            if not self.fallback_on_error:
                raise

    # -- state extraction ---------------------------------------------------
    @staticmethod
    def _hidden_from_output(out, ids_len: int) -> torch.Tensor:
        hs = getattr(out, "hidden_states", None)
        if hs is None and isinstance(out, (tuple, list)) and len(out) > 0:
            hs = out[-1] if isinstance(out[-1], (tuple, list)) else out
        if hs is None:
            raise RuntimeError("model forward returned no hidden_states; pass output_hidden_states=True support")
        h = hs[-1]
        if h.dim() != 3 or int(h.shape[1]) != int(ids_len):
            raise RuntimeError(f"unexpected final hidden shape {tuple(h.shape)} for prompt len {ids_len}")
        return h

    @torch.no_grad()
    def prepare(self, history: list[dict], current: str, system_prompt: str = "", system: str | None = None) -> dict:
        """Extract slow state from the caller's already-loaded Qwen (one no_grad forward) and compute c_slow/z/h_norm.

        history: [{"role":"user"/"assistant","content":str}, ...] (full or <=8 turns; pairs are used, last 8 kept).
        system_prompt: "" -> v3a extractor SYS_HARNESS (recommended/calibrated); non-empty -> caller override (OOD caveat).
        `system` is accepted as an alias for `system_prompt` (product-integrator calls prepare(history=..., current=..., system=...)).
        Returns {"ok": True, "c": float, "z": float, "h_norm": float, ...} or {"ok": False, "error": ..., ...}.
        Never raises when fallback_on_error=True; never reloads Qwen.
        """
        t0 = time.perf_counter()
        if not self.enabled:
            self._last = {"ok": False, "error": "disabled", "reason": "disabled", "enabled": False}
            return dict(self._last)
        if not self._ready:
            self._last_error = self._load_error or "assets not loaded"
            self._last = {"ok": False, "error": self._last_error, "reason": "assets", "enabled": True, "c": None, "z": None, "h_norm": None}
            return dict(self._last)
        # never let stale hooks contaminate the slow-state forward
        if self._hooks_active:
            self.end()
        try:
            if system is not None and not (system_prompt and system_prompt.strip()):
                system_prompt = system
            ids, pinfo = build_prompt_and_ids(self.tokenizer, history or [], current or "", system_prompt=system_prompt or "")
            ids_t = torch.tensor([ids], dtype=torch.long, device=self.device)
            out = self.model(input_ids=ids_t, output_hidden_states=True, use_cache=False)
            h = self._hidden_from_output(out, len(ids))
            h_np = h[0].float().cpu().numpy()
            P = len(ids)
            z_cur = h_np[P - 1]
            z_ctx = h_np[: P - 1].mean(0) if P > 1 else np.zeros_like(z_cur)
            z_ctx2, z_cur2, lc, lh = build_raw_features_from_prompt(z_ctx, z_cur, history or [], current or "")
            X = apply_input_prep(self._prep, z_ctx2[None, :], z_cur2[None, :], lc[None, :], lh[None, :])
            h_slow = run_cur_only(self._slow, X)[0].astype(np.float32)  # [768] unit-ish state
            c_raw = float(np.concatenate([h_slow, np.ones((1,), np.float32)], 0) @ self._wcoef)
            lo, hi = self._clamp
            c = float(min(max(c_raw, lo), hi))
            z = float((c - self._mu) / self._sd)
            h_norm = float(np.linalg.norm(h_slow))
            el = time.perf_counter() - t0
            rec = {
                "ok": True, "c": c, "z": z, "h_norm": h_norm, "c_raw": float(c_raw),
                "prompt_tokens": int(P), "kept_history_turns": int(pinfo["kept_history_turns"]),
                "dropped_history_turns": int(pinfo["dropped_history_turns"]), "current_truncated": bool(pinfo["user_truncated"]),
                "system_source": pinfo["system_source"], "elapsed_s": round(el, 4), "error": None, "enabled": True,
            }
            self._last = {"ok": True, "c": c, "z": z, "h_norm": h_norm, "h_slow": h_slow, **{k: rec[k] for k in ("c_raw", "prompt_tokens", "kept_history_turns", "dropped_history_turns", "current_truncated", "system_source")}}
            self._last_error = None
            self._last_prepare_s = round(el, 4)
            return rec
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._last_prepare_s = round(time.perf_counter() - t0, 4)
            self._last = {"ok": False, "error": self._last_error, "reason": "prepare", "enabled": True, "c": None, "z": None, "h_norm": None}
            if not self.fallback_on_error:
                raise
            return dict(self._last)

    # -- hooks --------------------------------------------------------------
    def _make_hook(self, film: FiLM, cond: torch.Tensor):
        def hook(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            gb = film.net(cond.to(device=h.device, dtype=torch.float32)).to(h.dtype)
            g, b = gb.chunk(2, dim=-1)
            strength = float(self._beta_eff)   # runtime-variable beta (set_beta / begin(beta=...)); no weight change
            film_h = h + strength * (h * g.unsqueeze(1) + b.unsqueeze(1))
            if is_tuple:
                return (film_h,) + output[1:]
            return film_h
        return hook

    def begin(self, beta: float | None = None) -> None:
        """Install L12/L16 FiLM hooks for the latest successful prepare; disabled/failed -> no hooks (base pass-through).

        beta=None: use current `self.beta` (default 0.25; slow_tone_gain=0 -> strict v3a behavior).
        beta=float: per-generation effective residual strength, e.g. product
        `beta_eff = base_beta * clip(1 + slow_tone_gain * signal, 0.75, 1.25)`; validated in [0, 2].
        """
        self.end()
        self._beta_eff = self.beta if beta is None else self._validate_beta(beta)
        if not self.enabled:
            return
        if not self._ready or self._last is None or not self._last.get("ok"):
            return
        try:
            h_slow = np.asarray(self._last["h_slow"], dtype=np.float32).reshape(-1)
            z = float(self._last["z"])
            cond = torch.cat([torch.tensor([[z]], dtype=torch.float32, device=self.device), torch.tensor(h_slow, dtype=torch.float32, device=self.device).unsqueeze(0)], 1)
            for lay, name in ((12, "L12"), (16, "L16")):
                h = self._layers[lay].register_forward_hook(self._make_hook(self._film[name], cond))
                self._hooks.append(h)
            self._hooks_active = True
        except Exception as exc:
            self._last_error = f"begin: {type(exc).__name__}: {exc}"
            self.end()
            if not self.fallback_on_error:
                raise

    def end(self) -> None:
        """Remove FiLM hooks. Idempotent; safe in finally."""
        handles, self._hooks = self._hooks, []
        for h in handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hooks_active = False

    def set_beta(self, beta: float) -> float:
        """Set the base/default residual strength at runtime (no training / no weight change / no new params).

        Returns the validated beta. Next `begin()` uses it; if hooks are currently active the live hook strength
        updates immediately (hooks read `_beta_eff` at each forward). `begin(beta=...)` overrides for one call
        without changing `self.beta`; `info()["beta"]` is base, `info()["beta_eff"]` is effective.
        """
        b = self._validate_beta(beta)
        self.beta = b
        self._beta_eff = b
        return b

    @contextmanager
    def active(self, beta: float | None = None):
        """Context manager: begin(beta=...) ... end(); always removes hooks on exit."""
        self.begin(beta=beta)
        try:
            yield self
        finally:
            self.end()

    # -- introspection ------------------------------------------------------
    def info(self) -> dict:
        last = self._last or {}
        return {
            "module": "SlowFilmTone", "version": MODULE_VERSION, "experimental": True,
            "default_enabled": MODULE_DEFAULT_ENABLED, "enabled": self.enabled,
            "assets_dir": str(self.assets_dir), "ckpt": "film_v3a.pt", "ckpt_schema": "exp31_f_film_v3a",
            "sha256": dict(self._sha), "beta": float(self.beta), "beta_eff": float(self._beta_eff),
            "beta_ckpt": self._beta_ckpt, "beta_range": [self.BETA_MIN, self.BETA_MAX],
            "beta_modulation": "runtime-variable residual strength via set_beta()/begin(beta=...)/active(beta=...); "
                               "base beta default 0.25; slow_tone_gain=0 -> strict v3a beta; product computes "
                               "beta_eff=base_beta*clip(1+slow_tone_gain*signal,0.75,1.25); direction c/z unchanged (run6)",
            "params": int(self._params), "layers": [12, 16], "bottlenecks": [64, 128],
            "film_params": int(self._params), "slow_params": int(self._slow_params),
            "c_mu": self._mu, "c_sd": self._sd, "clamp": list(self._clamp),
            "c_last": last.get("c"), "z_last": last.get("z"), "h_norm_last": last.get("h_norm"),
            "prepare_ok": bool(last.get("ok", False)), "hooks_active": bool(self._hooks_active),
            "film_applied": bool(self._hooks_active),
            "reason": ("disabled" if not self.enabled else "assets" if not self._ready
                       else "not_prepared" if not last else "prepare" if not last.get("ok", False)
                       else "applied" if self._hooks_active else "prepared"),
            "prepare_elapsed_s": self._last_prepare_s, "hooks": [12, 16] if self._hooks_active else [],
            "last_error": self._last_error, "last_prepare_s": self._last_prepare_s,
            "device": str(self.device), "fallback_on_error": self.fallback_on_error,
            "generation_prompt_independent": True, "pure_string_prompt_compatible": True,
            "prepare_prompt": "extractor system + <=8 history pairs + current (cap 256); independent of generation prompt",
            "fast_separation": "fast=F1d+hybrid/v5 content only; this module never touches fast; slow->fast DORMANT",
            "cfg": False, "c_dropout_inference": False, "qwen_weights": "frozen; no training/backward; caller's single loaded instance",
            "human_rating": "PENDING", "test_read": False,
            "fallbacks": ["base (no hooks)", "explicit_warm", "behavior3"],
            "evidence": "v3a 16-prompt dual-LLM judge (not human): B no obvious negative; A slow boundary signal; not strict CI>0; NOT product/success/human-likeness",
        }

    def __enter__(self):
        self.begin(); return self

    def __exit__(self, exc_type, exc, tb):
        self.end(); return False
