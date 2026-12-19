"""Readout from field state to Qwen soft prefix.

Modes (config ``readout.mode`` / CLI ``--readout``):
  * ``soft_prefix_topk`` (default, zero-training baseline): take the field's top-k
    real token ids in descending amplitude order and prepend their official Qwen
    input embeddings directly as a soft prefix. No training, no projector.
  * ``none``: no prefix (control).
  * ``shuffled_topk``: same top-k embeddings in shuffled order (control).
  * ``head``: optional trained readout head that adds a residual delta
    ``[k, hidden_size]`` to the top-k embeddings. No trained head is shipped; a
    checkpoint must be supplied (config ``readout.head.checkpoint`` or
    ``--readout-head``). Its parameters count toward the <3B budget.

Optional ``readout.text_hint_enabled`` (default false) prepends the field words
as a system text hint; the exp4 report showed this causes bolding / repetition /
invented details, so it is OFF by default and research-only.

Honesty note (v0): the zero-training top-k soft prefix only establishes the
channel. exp4 found no stable advantage over shuffled/no prefix; v0 does NOT
claim the field controls content or tone. See README "读出效果与限制".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PRODUCT_ROOT, resolve_path


class ReadoutHead(nn.Module):
    """Field-state summary -> residual soft-prefix delta [k, hidden_size].

    Last layer is zero-initialized, so an untrained/zero head is exactly the
    zero-training baseline. Train offline if desired; runtime only runs forward
    under no_grad and never calls backward.
    """

    def __init__(self, n_tokens: int, k: int = 8, hidden_size: int = 2048, head_hidden: int = 64):
        super().__init__()
        self.n_tokens = int(n_tokens)
        self.k = int(k)
        self.hidden_size = int(hidden_size)
        self.head_hidden = int(head_hidden)
        self.in_dim = 6 * self.n_tokens  # a, s, a*cos(phi), a*sin(phi), s*cos(psi), s*sin(psi)
        self.fc1 = nn.Linear(self.in_dim, self.head_hidden)
        self.fc2 = nn.Linear(self.head_hidden, self.head_hidden)
        self.fc3 = nn.Linear(self.head_hidden, self.k * self.hidden_size)
        nn.init.zeros_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        x = feat.float()
        h = F.silu(self.fc1(x))
        h = F.silu(self.fc2(h))
        return self.fc3(h).view(x.shape[0], self.k, self.hidden_size)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


@dataclass
class ReadoutPlan:
    mode: str
    prefix_ids: list = field(default_factory=list)
    prefix_tokens: list = field(default_factory=list)
    prefix_delta: torch.Tensor | None = None
    prefix_gain: float = 1.0
    text_hint: str | None = None
    head_used: bool = False
    delta_norm: float = 0.0
    notes: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "k": len(self.prefix_ids),
            "prefix_ids": [int(x) for x in self.prefix_ids],
            "prefix_tokens": list(self.prefix_tokens),
            "prefix_gain": float(self.prefix_gain),
            "text_hint": self.text_hint,
            "text_hint_enabled": self.text_hint is not None,
            "head_used": bool(self.head_used),
            "delta_norm": round(float(self.delta_norm), 6),
            "notes": dict(self.notes),
        }


TEXT_HINT_TEMPLATE = "你此刻脑中自然浮现的词：{words}（只作背景，不要直接复述）。"


class Readout:
    def __init__(self, cfg: dict, n_tokens: int, hidden_size: int, root: str | Path = PRODUCT_ROOT,
                 checkpoint_override: str | None = None):
        self.cfg = cfg or {}
        self.n_tokens = int(n_tokens)
        self.hidden_size = int(hidden_size)
        self.root = Path(root)
        self.mode = str(self.cfg.get("mode", "soft_prefix_topk"))
        self.top_k = int(self.cfg.get("top_k", 8))
        self.min_amplitude = float(self.cfg.get("min_amplitude", 0.0))
        self.prefix_gain = float(self.cfg.get("prefix_gain", 1.0))
        self.text_hint_enabled = bool(self.cfg.get("text_hint_enabled", False))
        self.shuffled_seed = int(self.cfg.get("shuffled_seed", 17))
        self.head: ReadoutHead | None = None
        self.head_param_count = 0
        self.head_gain = 1.0
        self.head_meta: dict = {}
        head_cfg = self.cfg.get("head") or {}
        self.head_gain = float(head_cfg.get("gain", 1.0))
        self._head_path: Path | None = None
        ckpt_raw = checkpoint_override or head_cfg.get("checkpoint") or ""
        if ckpt_raw:
            ckpt = Path(ckpt_raw)
            self._head_path = ckpt if ckpt.is_absolute() else resolve_path(self.root, ckpt)
        if self.mode == "head":
            if self._head_path is None:
                raise FileNotFoundError(
                    "readout.mode='head' requires a trained readout-head checkpoint "
                    "(config readout.head.checkpoint or --readout-head PATH); none is shipped in v0. "
                    "Use soft_prefix_topk for the zero-training baseline."
                )
            self._load_head(self._head_path)
        elif self.mode not in ("soft_prefix_topk", "none", "shuffled_topk"):
            raise ValueError(f"unknown readout mode {self.mode!r}")

    def _load_head(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"readout head checkpoint not found: {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError("readout head checkpoint must be a dict with 'state_dict'")
        k = int(ckpt.get("k", self.top_k))
        hidden = int(ckpt.get("hidden_size", self.hidden_size))
        n_tok = int(ckpt.get("n_tokens", self.n_tokens))
        head_hidden = int(ckpt.get("head_hidden", (ckpt.get("state_dict", {}).get("fc1.weight", torch.zeros(1, 1)).shape[0])))
        if k != self.top_k:
            raise ValueError(f"readout head k={k} != readout.top_k={self.top_k}")
        if hidden != self.hidden_size:
            raise ValueError(f"readout head hidden_size={hidden} != model hidden_size={self.hidden_size}")
        if n_tok != self.n_tokens:
            raise ValueError(f"readout head n_tokens={n_tok} != field n_tokens={self.n_tokens}")
        head = ReadoutHead(n_tokens=n_tok, k=k, hidden_size=hidden, head_hidden=head_hidden)
        head.load_state_dict(ckpt["state_dict"], strict=True)
        head.eval()
        for p in head.parameters():
            p.requires_grad_(False)
        self.head = head
        self.head_param_count = head.param_count()
        self.head_meta = {"checkpoint": str(path), "trained": bool(ckpt.get("trained", False)),
                          "head_hidden": head_hidden, "k": k, "n_tokens": n_tok, "hidden_size": hidden,
                          "note": ckpt.get("note", "")}

    def plan(self, field_result, backend, turn_index: int = 0) -> ReadoutPlan:
        top = list(field_result.top)
        top = [t for t in top if float(t.get("amp", 0.0)) >= self.min_amplitude]
        top = top[: self.top_k]
        tokens = [t["token"] for t in top]
        ids = [int(t["id"]) for t in top]
        notes = {"shuffled": False, "head": None, "text_hint": False}

        if self.mode == "none":
            plan = ReadoutPlan(mode="none", prefix_ids=[], prefix_tokens=[], prefix_gain=1.0,
                               text_hint=None, head_used=False,
                               notes={"note": "no soft prefix (control)"})
        elif self.mode == "soft_prefix_topk":
            plan = ReadoutPlan(mode=self.mode, prefix_ids=ids, prefix_tokens=tokens,
                               prefix_gain=self.prefix_gain, head_used=False,
                               notes={"note": "zero-training baseline: field top-k Qwen input embeddings as soft prefix"})
        elif self.mode == "shuffled_topk":
            rng = np.random.default_rng(self.shuffled_seed + int(turn_index))
            order = rng.permutation(len(ids))
            s_ids = [ids[int(i)] for i in order]
            s_tokens = [tokens[int(i)] for i in order]
            notes["shuffled"] = True
            plan = ReadoutPlan(mode=self.mode, prefix_ids=s_ids, prefix_tokens=s_tokens,
                               prefix_gain=self.prefix_gain, head_used=False,
                               notes={"note": "control: top-k embeddings in shuffled order"})
        elif self.mode == "head":
            assert self.head is not None
            if len(ids) != self.top_k:
                raise ValueError(
                    f"readout head expects {self.top_k} top tokens, got {len(ids)}; "
                    "check readout.min_amplitude/top_k"
                )
            feat = np.asarray(backend.feature_vector(), dtype=np.float32)[None, :]
            with torch.no_grad():
                delta = self.head(torch.from_numpy(feat))[0] * float(self.head_gain)
            plan = ReadoutPlan(mode=self.mode, prefix_ids=ids, prefix_tokens=tokens,
                               prefix_delta=delta.detach().cpu(),
                               prefix_gain=self.prefix_gain, head_used=True,
                               delta_norm=float(delta.float().norm()),
                               notes={"note": "top-k prefix + trained readout-head residual delta",
                                      "head": dict(self.head_meta)})
        else:  # pragma: no cover
            raise ValueError(self.mode)

        if self.text_hint_enabled and tokens:
            plan.text_hint = TEXT_HINT_TEMPLATE.format(words="、".join(tokens))
            plan.notes["text_hint"] = True
            plan.notes["text_hint_warning"] = "research-only: text hints can cause repetition/added drama"
        return plan

    def info(self) -> dict:
        return {
            "mode": self.mode,
            "top_k": self.top_k,
            "hidden_size": self.hidden_size,
            "head_loaded": self.head is not None,
            "head_param_count": self.head_param_count,
            "head_meta": self.head_meta,
            "text_hint_enabled": self.text_hint_enabled,
            "note": "zero-training top-k soft prefix baseline; control is not proven",
        }
