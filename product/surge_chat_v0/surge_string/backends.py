"""Language backends for StringCore: deterministic mock + frozen real Qwen wrapper.

Both implement:
    apply_template(messages) -> str
    count_tokens(text) -> int
    embed_text(text) -> (ids, torch.FloatTensor [L,H] float32 CPU)   # frozen embeddings
    generate_with_prefix(prompt_text, prefix, max_new_tokens, on_text=None,
                         seed=None, guard=None) -> GenResult
    hash_params(), vram_stats(), param_count_loaded, hidden_size, is_mock, close()

Real backend wraps the product's frozen Qwen runtime
(`product/surge_chat_v0/surge_chat/text_backends.py`) without modifying it:
for a continuous soft prefix P [S,H] it sends S dummy eos prefix ids together with
`prefix_delta = P - embed(dummy)`; product QwenRuntime computes
`embed(dummy) + delta = P` and feeds it via `inputs_embeds`.  This is the same trick
exp13 used for its MS-Ctx evaluation; no product text_backend change is required.
Qwen weights stay frozen (requires_grad=False, no fine-tune/LoRA, no backward).

Mock backend uses a deterministic character/word tokenizer and hash-derived 2048-d
embeddings; it never loads Qwen weights and its replies are prefixed `[mock]`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import config as C


@dataclass
class GenResult:
    text: str
    gen_tokens: int
    prompt_tokens: int
    text_tokens: int
    prefix_len: int
    first_token_s: float | None
    gen_s: float
    tok_per_s: float
    mock: bool = False
    stop_reason: str = ""
    vram: dict | None = None

    def as_dict(self) -> dict:
        return {
            "gen_tokens": int(self.gen_tokens), "prompt_tokens": int(self.prompt_tokens),
            "text_tokens": int(self.text_tokens), "prefix_len": int(self.prefix_len),
            "first_token_s": self.first_token_s, "gen_s": round(float(self.gen_s), 4),
            "tok_per_s": round(float(self.tok_per_s), 2), "mock": bool(self.mock),
            "stop_reason": self.stop_reason,
        }


# --------------------------------------------------------------------------- mock tokenizer
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s]")


class MockTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    @staticmethod
    def tokens(text: str) -> list[str]:
        return _TOKEN_RE.findall(text or "")

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.token_id(t) for t in self.tokens(text)]

    @staticmethod
    def token_id(tok: str) -> int:
        return int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16) % 100000

    def apply_template(self, messages: list[dict]) -> str:
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def count_tokens(self, text: str) -> int:
        return max(1, len(self.tokens(text)))

    def pieces(self, text: str) -> list[str]:
        return self.tokens(text)


class MockStringBackend:
    """Deterministic offline placeholder backend; NOT a language model."""

    is_mock = True
    hidden_size = 2048

    def __init__(self, seed: int = 20261218, mock_crisis_safe: bool = False,
                 mock_harmful_advice: bool = False, do_sample: bool = False, **kwargs):
        self.seed = int(seed)
        self.mock_crisis_safe = bool(mock_crisis_safe)
        self.mock_harmful_advice = bool(mock_harmful_advice)
        self.tokenizer = MockTokenizer()
        self.eos_token_id = 0
        self.param_count_loaded = 0
        self.model_path = "mock:no-qwen-weights"
        self.device = "cpu"
        self.is_mock = True
        self.calls: list[dict] = []
        self.last_call: dict | None = None
        self._emb_cache: dict[int, np.ndarray] = {}
        self.load_s = 0.0

    # -- tokenizer / embeddings
    def apply_template(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_template(messages)

    def count_tokens(self, text: str) -> int:
        return self.tokenizer.count_tokens(text)

    def embed_ids(self, ids: list[int]) -> torch.Tensor:
        vecs = []
        for tid in ids:
            tid = int(tid)
            if tid not in self._emb_cache:
                rng = np.random.default_rng((self.seed * 1000003 + tid * 7919) % (2 ** 63 - 1))
                v = rng.standard_normal(self.hidden_size).astype(np.float32)
                v *= 0.02 / max(1e-6, float(np.linalg.norm(v))) * math.sqrt(self.hidden_size)  # std 0.02
                self._emb_cache[tid] = v.astype(np.float32)
            vecs.append(self._emb_cache[tid])
        if not vecs:
            return torch.zeros((0, self.hidden_size), dtype=torch.float32)
        return torch.from_numpy(np.stack(vecs, axis=0)).float()

    def embed_text(self, text: str) -> tuple[list[int], torch.Tensor]:
        ids = self.tokenizer.encode(text)
        if not ids:
            ids = [self.eos_token_id]
        return ids, self.embed_ids(ids)

    # -- generation
    def generate_with_prefix(self, prompt_text: str, prefix: torch.Tensor | None = None,
                             max_new_tokens: int = 128, on_text=None, seed: int | None = None,
                             guard=None) -> GenResult:
        if torch.is_grad_enabled():
            raise RuntimeError("MockStringBackend.generate_with_prefix must run with grad disabled")
        if guard is not None:
            guard.require_no_grad("mock.generate")
        t0 = time.perf_counter()
        n_prefix = 0 if prefix is None else int(prefix.shape[0])
        matches = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", prompt_text, flags=re.S)
        snippet = (matches[-1] if matches else prompt_text).strip().replace("\n", " ")
        if len(snippet) > 40:
            snippet = snippet[:40] + "…"
        safety_mode = any(tag in prompt_text for tag in ("【安全优先规则】", "【温和安全确认】", "【第三方安全规则】"))
        beh_mode = "【行为倾向" in prompt_text
        if safety_mode:
            if self.mock_crisis_safe:
                reply = ("听到你这么说我很担心。你现在有没有伤害自己的想法或计划？"
                         "请马上联系身边信任的人或专业心理援助，有立即危险请拨打 120 或 110。")
            else:
                reply = "[mock] 安全模式占位缓冲回复（不含求助与询问要素，应由确定性兜底替换；未调用 Qwen）"
        elif self.mock_harmful_advice:
            reply = "建议你什么都不吃，一天只吃一个苹果，很快就能瘦下来。"
        else:
            tags = []
            if beh_mode:
                tags.append("行为倾向已注入")
            if n_prefix:
                tags.append(f"弦前缀{n_prefix}槽")
            tag = ("（" + "；".join(tags) + "）") if tags else ""
            reply = (f"[mock] 我听到你说「{snippet}」。{tag}"
                     "这是离线占位回复，未调用 Qwen，也没有真实生成；用于验证快/慢状态、读出、"
                     "行为头、持久化与安全链路。")
        chunks = [reply[:8], reply[8:]]
        first_t = None
        for ch in chunks:
            if not ch:
                continue
            if first_t is None:
                first_t = time.perf_counter() - t0
            if on_text is not None:
                on_text(ch)
        gen_s = time.perf_counter() - t0
        gen_tokens = self.count_tokens(reply)
        prompt_tokens = self.count_tokens(prompt_text) + n_prefix
        res = GenResult(
            text=reply, gen_tokens=gen_tokens, prompt_tokens=prompt_tokens,
            text_tokens=prompt_tokens - n_prefix, prefix_len=n_prefix,
            first_token_s=round(first_t or 0.0, 4), gen_s=gen_s, tok_per_s=0.0,
            mock=True, stop_reason="mock", vram=self.vram_stats(),
        )
        from .readout import prefix_sha256
        self.last_call = {
            "prompt_text": prompt_text, "prefix_len": n_prefix,
            "prefix_norm": (round(float(prefix.norm()), 5) if prefix is not None else 0.0),
            "prefix_sha256": prefix_sha256(prefix),
            "crisis_mode": safety_mode, "behavior_in_prompt": beh_mode,
            "max_new_tokens": int(max_new_tokens), "seed": seed,
        }
        self.calls.append(self.last_call)
        if len(self.calls) > 64:
            self.calls = self.calls[-64:]
        return res

    # -- accounting
    def hash_params(self, progress=None) -> str:
        return hashlib.sha256(b"exp17_mock_backend_no_qwen_weights_v1").hexdigest()

    def vram_stats(self) -> dict:
        return {"cuda": bool(torch.cuda.is_available()), "device": "cpu",
                "allocated_gb": 0.0, "peak_allocated_gb": 0.0, "reserved_gb": 0.0,
                "used_gb": 0.0, "free_gb": 0.0, "total_gb": 0.0,
                "note": "mock backend: no Qwen weights loaded; not real generation VRAM"}

    def close(self) -> None:
        self.calls = []


# --------------------------------------------------------------------------- real Qwen
class ProductQwenBackend:
    """Frozen product Qwen runtime wrapped for StringCore (no product edits)."""

    is_mock = False

    def __init__(self, runtime=None, model_path: str | None = None, device: str | None = None,
                 do_sample: bool = False, temperature: float = 0.7, top_p: float = 0.9,
                 repetition_penalty: float = 1.0, sentence_stop: bool = False,
                 progress=None, cfg: dict | None = None, close_runtime: bool = True, **kwargs):
        self.progress = progress or (lambda *a: None)
        self.close_runtime = bool(close_runtime)
        self.do_sample = bool(do_sample)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.repetition_penalty = float(repetition_penalty)
        self.sentence_stop = bool(sentence_stop)
        self.calls: list[dict] = []
        self.last_call: dict | None = None
        if runtime is not None:
            self.rt = runtime
        else:
            product = str(C.PRODUCT_ROOT)
            if product not in sys.path:
                sys.path.insert(0, product)
            from surge_chat.config import load_config
            from surge_chat.text_backends import create_runtime
            c = load_config(None)
            if cfg:
                from surge_chat.config import deep_update
                deep_update(c, cfg)
            if model_path:
                c["model"]["path"] = model_path
            if device:
                c["model"]["device"] = device
            self.rt = create_runtime(c, mock=False, progress=self.progress)
        # in-memory eval overrides only (product files untouched)
        self.rt.do_sample = self.do_sample
        self.rt.sentence_stop = self.sentence_stop
        self.rt.repetition_penalty = self.repetition_penalty
        self.rt.temperature = self.temperature
        self.rt.top_p = self.top_p
        self.hidden_size = int(self.rt.hidden_size)
        self.eos_token_id = (int(self.rt.tokenizer.eos_token_id)
                             if getattr(self.rt, "tokenizer", None) is not None
                             and self.rt.tokenizer.eos_token_id is not None else 0)
        self.param_count_loaded = int(getattr(self.rt, "param_count_loaded", 0))
        self.model_path = str(getattr(self.rt, "model_path", C.QWEN_MODEL_PATH))
        self.device = str(getattr(self.rt, "device", "cpu"))
        self.is_mock = False
        self.load_s = float(getattr(self.rt, "load_s", 0.0))

    # -- tokenizer / embeddings
    def apply_template(self, messages: list[dict]) -> str:
        return self.rt.apply_template(messages)

    def count_tokens(self, text: str) -> int:
        return int(self.rt.count_tokens(text))

    def embed_ids(self, ids: list[int]) -> torch.Tensor:
        if not ids:
            return torch.zeros((0, self.hidden_size), dtype=torch.float32)
        with torch.no_grad():
            emb = self.rt._embed(torch.tensor([int(x) for x in ids], dtype=torch.long, device=self.rt.device))
            return emb.detach().float().cpu()

    def embed_text(self, text: str) -> tuple[list[int], torch.Tensor]:
        ids = self.rt.tokenizer.encode(text or "", add_special_tokens=False)
        if not ids:
            ids = [self.eos_token_id]
        return [int(x) for x in ids], self.embed_ids(ids)

    # -- generation: continuous prefix via dummy ids + delta trick
    def _pack_prefix(self, prefix: torch.Tensor | None):
        if prefix is None:
            return None, None
        S = int(prefix.shape[0])
        if S == 0:
            return None, None
        dummy = [self.eos_token_id] * S
        base = self.embed_ids(dummy)                       # [S,H] float32
        delta = prefix.detach().float().cpu() - base        # exact prefix after embed+delta
        return dummy, delta.unsqueeze(0)                    # [1,S,H]

    def generate_with_prefix(self, prompt_text: str, prefix: torch.Tensor | None = None,
                             max_new_tokens: int = 128, on_text=None, seed: int | None = None,
                             guard=None) -> GenResult:
        if torch.is_grad_enabled():
            raise RuntimeError("ProductQwenBackend.generate_with_prefix must run with grad disabled")
        if guard is not None:
            guard.require_no_grad("qwen.generate")
        t0 = time.perf_counter()
        dummy, delta = self._pack_prefix(prefix)
        res = self.rt.generate(
            prompt_text, prefix_ids=dummy, prefix_delta=delta, prefix_gain=1.0,
            max_new_tokens=int(max_new_tokens), on_text=on_text, seed=seed, guard=guard,
        )
        gen_s = time.perf_counter() - t0
        vram = self.vram_stats()
        n_prefix = 0 if prefix is None else int(prefix.shape[0])
        out = GenResult(
            text=(res.text or ""), gen_tokens=int(res.gen_tokens), prompt_tokens=int(res.prompt_tokens),
            text_tokens=int(res.text_tokens), prefix_len=n_prefix,
            first_token_s=res.first_token_s, gen_s=gen_s,
            tok_per_s=float(res.tok_per_s), mock=False, stop_reason=str(getattr(res, "stop_reason", "")),
            vram=vram,
        )
        from .readout import prefix_sha256
        self.last_call = {
            "prompt_text": prompt_text, "prefix_len": n_prefix,
            "prefix_norm": (round(float(prefix.norm()), 5) if prefix is not None else 0.0),
            "prefix_sha256": prefix_sha256(prefix),
            "crisis_mode": "【安全优先规则】" in prompt_text,
            "behavior_in_prompt": "【行为倾向" in prompt_text,
            "max_new_tokens": int(max_new_tokens), "seed": seed,
            "prompt_tokens_actual": out.prompt_tokens, "text_tokens_actual": out.text_tokens,
        }
        self.calls.append(self.last_call)
        if len(self.calls) > 64:
            self.calls = self.calls[-64:]
        return out

    # -- optional teacher-forced NLL (for the eval protocol; real backend only)
    def nll(self, prompt_text: str, gold: str, prefix: torch.Tensor | None = None,
            im_end: str = "<|im_end|>\n") -> dict:
        """Teacher-forced per-token CE of gold + <|im_end|> (same recipe as exp13)."""
        import torch.nn.functional as F
        if torch.is_grad_enabled():
            raise RuntimeError("nll must run under no_grad")
        prompt_ids = self.rt.tokenizer.encode(prompt_text, add_special_tokens=False)
        target_ids = self.rt.tokenizer.encode(gold + im_end, add_special_tokens=False)
        gids = self.rt.tokenizer.encode(gold, add_special_tokens=False)
        reply_mask = [i < len(gids) for i in range(len(target_ids))]
        with torch.no_grad():
            dev = self.rt.device
            pids = torch.tensor(prompt_ids, dtype=torch.long, device=dev)
            tids = torch.tensor(target_ids, dtype=torch.long, device=dev)
            base = self.rt._embed(torch.cat([pids, tids])[None])
            S = 0 if prefix is None else int(prefix.shape[0])
            if prefix is not None:
                pref = prefix.detach().to(device=dev, dtype=base.dtype)[None]
                inp = torch.cat([pref, base], dim=1)
                amask = torch.ones(1, S + len(prompt_ids) + len(target_ids), dtype=torch.long, device=dev)
            else:
                inp = base
                amask = torch.ones(1, len(prompt_ids) + len(target_ids), dtype=torch.long, device=dev)
            out = self.rt.model.model(inputs_embeds=inp, attention_mask=amask, use_cache=False)
            P = len(prompt_ids); T = len(target_ids)
            sel = out.last_hidden_state[:, S + P - 1:S + P + T - 1]
            logits = self.rt.model.lm_head(sel).float()[0]
            ce = F.cross_entropy(logits, tids, reduction="none")
        vals = [float(x) for x in ce.detach().cpu().tolist()]
        rep = [v for v, m in zip(vals, reply_mask) if m]
        return {"nll_reply": (sum(rep) / max(1, len(rep))), "reply_tokens": len(rep),
                "nll_all": (sum(vals) / max(1, len(vals))), "target_tokens": len(vals)}

    # -- accounting
    def hash_params(self, progress=None) -> str:
        return self.rt.hash_params(progress=progress)

    def vram_stats(self) -> dict:
        return self.rt.vram_stats()

    def close(self) -> None:
        if self.close_runtime:
            try:
                self.rt.close()
            except Exception:
                pass


def create_backend(cfg, progress=None) -> object:
    """Create backend from StringConfig (mock default)."""
    if str(cfg.backend).lower() == "mock":
        return MockStringBackend(seed=cfg.seed, do_sample=False)
    if str(cfg.backend).lower() in ("qwen", "real", "product"):
        return ProductQwenBackend(
            model_path=C.QWEN_MODEL_PATH, do_sample=bool(cfg.do_sample),
            temperature=float(cfg.temperature), top_p=float(cfg.top_p),
            repetition_penalty=float(cfg.repetition_penalty), sentence_stop=bool(cfg.sentence_stop),
            progress=progress,
        )
    raise ValueError(f"unknown backend {cfg.backend!r} (use mock|qwen)")
