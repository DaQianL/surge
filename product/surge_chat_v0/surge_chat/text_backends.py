"""Language backends: frozen official Qwen3.5-2B (real) and a deterministic mock.

QwenRuntime
  * loads the official Qwen3.5-2B weights with AutoModelForCausalLM (text decoder,
    bf16 on CUDA by default), eval mode, all params requires_grad=False;
  * uses the official chat template (enable_thinking=False);
  * generates with streaming (transformers TextIteratorStreamer) and optional
    soft-prefix embeddings from the fluctuation field;
  * every generation runs under torch.no_grad(); no optimizer, no backward;
  * full parameter hash before/after is exposed for the runtime self-check.

MockRuntime
  * for integration tests / machines without a GPU or model: no Qwen weights are
    loaded; replies are clearly prefixed "[mock]" and are NOT real generation.
    It still uses the real tokenizer when available so field matching, context
    accounting and persistence follow the same code path.
"""
from __future__ import annotations

import gc
import hashlib
import os
import re
import threading
import time
import warnings
from dataclasses import dataclass

import torch

from .param_budget import hash_module_params  # noqa: F401  (re-export for users)

# Keep the Chinese CLI clean: hide Hugging Face download/loading progress bars and
# the known harmless repetition_penalty-with-inputs_embeds UserWarning. Set before
# transformers is imported (inside _load).
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore", message=r".*repetition_penalty.*inputs_embeds.*")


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
    error: str | None = None
    stop_reason: str = ""

    def as_dict(self) -> dict:
        return {
            "gen_tokens": self.gen_tokens,
            "prompt_tokens": self.prompt_tokens,
            "text_tokens": self.text_tokens,
            "prefix_len": self.prefix_len,
            "first_token_s": self.first_token_s,
            "gen_s": round(self.gen_s, 4),
            "tok_per_s": round(self.tok_per_s, 2),
            "mock": self.mock,
            "stop_reason": self.stop_reason,
        }


def _sentence_tail(text: str) -> str:
    """Strip trailing whitespace / markdown / closing quotes so sentence-end checks work."""
    return text.rstrip(" \t\r\n*_`\"'”’）)】]}>~～")


class _SentenceStopCriteria:
    """Stop generation at a complete sentence boundary after a minimum length.

    With inputs_embeds, transformers passes only the newly generated ids to
    StoppingCriteria (verified on transformers 5.27 / Qwen3.5-2B), so decoding
    input_ids[0] yields the generated text. This bounds daily-chat reply length
    without cutting mid-sentence; hard cap remains max_new_tokens.
    """

    def __init__(self, tokenizer, min_tokens: int = 96, min_chars: int = 80):
        self.tokenizer = tokenizer
        self.min_tokens = int(min_tokens)
        self.min_chars = int(min_chars)
        self.triggered = False
        self._call = 0

    def __call__(self, input_ids, scores, **kwargs):  # noqa: D401
        self._call += 1
        if self.triggered or input_ids is None:
            return False
        n = int(input_ids.shape[-1])
        if n < self.min_tokens:
            return False
        try:
            text = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)
        except Exception:
            return False
        tail = _sentence_tail(text)
        nonws = sum(1 for ch in tail if not ch.isspace())
        if nonws < self.min_chars:
            return False
        if tail and tail[-1] in "。！？!?…":
            self.triggered = True
            return True
        return False


class SimpleTokenizer:
    """Fallback tokenizer used only if the Qwen tokenizer cannot be loaded (mock/tests)."""

    eos_token_id = 0
    pad_token_id = 0

    def apply_template(self, messages, **kwargs) -> str:
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def count_tokens(self, text: str) -> int:
        # conservative upper bound for CJK text (roughly 1 token per char or fewer)
        return max(1, len(text))

    def pieces(self, text: str) -> list[str]:
        # fallback pieces: CJK chars + 2..4-gram substrings so field vocab can match
        out = list(text)
        for n in (2, 3, 4):
            for i in range(0, max(0, len(text) - n + 1)):
                out.append(text[i:i + n])
        return out


class QwenRuntime:
    is_mock = False

    def __init__(self, cfg: dict, progress=None):
        self.cfg = cfg
        self.model_cfg = cfg["model"]
        self.progress = progress or (lambda *a: None)
        self.model_path = self.model_cfg["path"]
        self.stream_timeout_s = 180.0
        self.do_sample = bool(self.model_cfg.get("do_sample", True))
        self.temperature = float(self.model_cfg.get("temperature", 0.7))
        self.top_p = float(self.model_cfg.get("top_p", 0.9))
        self.repetition_penalty = float(self.model_cfg.get("repetition_penalty", 1.05))
        self.sentence_stop = bool(self.model_cfg.get("sentence_stop", True))
        self.sentence_stop_min_tokens = int(self.model_cfg.get("sentence_stop_min_tokens", 96))
        self.sentence_stop_min_chars = int(self.model_cfg.get("sentence_stop_min_chars", 80))
        self.model = None
        self.tokenizer = None
        self.loaded_vram = {}
        self.param_count_loaded = 0
        self.hidden_size = 0
        self.load_s = 0.0
        self.device = "cuda"
        self._load()

    def _load(self) -> None:
        t0 = time.perf_counter()
        os_env_ok = True
        try:
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        except Exception:
            os_env_ok = False
        try:
            from transformers import logging as hf_logging
            hf_logging.set_verbosity_error()
            hf_logging.disable_progress_bar()
        except Exception:
            pass
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self.progress("加载 Qwen 分词器与官方 chat template…")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)

        requested = str(self.model_cfg.get("device", "cuda"))
        device = requested
        if requested.startswith("cuda") and not torch.cuda.is_available():
            if self.model_cfg.get("allow_cpu_fallback", True):
                self.progress("CUDA 不可用：回退 CPU 加载（会明显变慢；--mock 可做离线集成）")
                device = "cpu"
            else:
                raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        self.device = device
        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        dtype = dtype_map.get(str(self.model_cfg.get("dtype", "bfloat16")), torch.bfloat16)
        if device == "cpu" and str(self.model_cfg.get("dtype", "bfloat16")) == "bfloat16":
            dtype = torch.float32  # bf16 on CPU is slow / partially unsupported
        self.progress(f"加载 Qwen3.5-2B 官方权重（冻结，{str(dtype).replace('torch.', '')}，{device}）…")
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                dtype=dtype,
                device_map=device,
                low_cpu_mem_usage=bool(self.model_cfg.get("low_cpu_mem_usage", True)),
                use_kernels=bool(self.model_cfg.get("use_kernels", False)),
            )
        except Exception as exc:
            msg = str(exc)
            if "out of memory" in msg.lower() or isinstance(exc, torch.cuda.OutOfMemoryError):
                raise RuntimeError(
                    "CUDA OOM while loading Qwen3.5-2B. Free VRAM (another program may be training), "
                    "or run with --mock for offline integration / --device cpu (slow)."
                ) from exc
            raise
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.hidden_size = int(self.model.get_input_embeddings().weight.shape[1])
        self._embed = self.model.get_input_embeddings()
        self.param_count_loaded = int(sum(p.numel() for p in self.model.parameters()))
        self.load_s = time.perf_counter() - t0
        self.loaded_vram = self.vram_stats()
        self.progress(
            f"Qwen 文本解码器已加载：{self.param_count_loaded:,} 参数，{self.load_s:.1f}s，"
            f"显存 used {self.loaded_vram.get('used_gb')}GB / {self.loaded_vram.get('total_gb')}GB"
        )

    # -- tokenizer helpers -------------------------------------------------
    def apply_template(self, messages: list[dict]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def count_tokens(self, text: str) -> int:
        return int(len(self.tokenizer.encode(text, add_special_tokens=False)))

    def pieces(self, text: str) -> list[str]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return [self.tokenizer.decode([i]) for i in ids]

    # -- VRAM --------------------------------------------------------------
    def vram_stats(self) -> dict:
        cuda = torch.cuda.is_available()
        info = {
            "cuda": cuda,
            "device": self.device,
            "allocated_gb": 0.0,
            "peak_allocated_gb": 0.0,
            "reserved_gb": 0.0,
            "used_gb": 0.0,
            "free_gb": 0.0,
            "total_gb": 0.0,
        }
        if cuda:
            try:
                free, total = torch.cuda.mem_get_info()
                info.update({
                    "used_gb": round((total - free) / 2**30, 3),
                    "free_gb": round(free / 2**30, 3),
                    "total_gb": round(total / 2**30, 3),
                    "allocated_gb": round(torch.cuda.memory_allocated() / 2**30, 3),
                    "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                    "reserved_gb": round(torch.cuda.memory_reserved() / 2**30, 3),
                })
            except Exception as exc:  # pragma: no cover
                info["error"] = repr(exc)
        info["note"] = "used/free/total are whole-GPU (other programs included); allocated/peak are this process"
        return info

    # -- generation --------------------------------------------------------
    def generate(self, prompt_text: str, prefix_ids=None, prefix_delta=None, prefix_gain: float = 1.0,
                 max_new_tokens: int = 384, on_text=None, seed: int | None = None, guard=None) -> GenResult:
        if torch.is_grad_enabled():
            raise RuntimeError("QwenRuntime.generate called with grad enabled; runtime must use no_grad")
        if guard is not None:
            guard.require_no_grad("qwen.generate")
        if self.model is None:
            raise RuntimeError("runtime is closed")
        if int(max_new_tokens) <= 0:
            raise ValueError("max_new_tokens must be > 0")
        from transformers import StoppingCriteriaList, TextIteratorStreamer

        prefix_ids = [int(x) for x in (prefix_ids or [])]
        enc = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        ids = enc["input_ids"].to(self.device)
        attn = enc["attention_mask"].to(self.device)
        text_tokens = int(ids.shape[1])
        if seed is not None:
            torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        with torch.no_grad():
            base = self._embed(ids)
            if prefix_ids:
                pids = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
                pref = self._embed(pids).to(base.dtype)
                if prefix_delta is not None:
                    delta = prefix_delta.to(device=self.device, dtype=pref.dtype)
                    if tuple(delta.shape) != tuple(pref.shape):
                        raise ValueError(f"prefix_delta shape {tuple(delta.shape)} != prefix {tuple(pref.shape)}")
                    pref = pref + delta
                if float(prefix_gain) != 1.0:
                    pref = pref * float(prefix_gain)
                inp = torch.cat([pref, base], dim=1)
                mask = torch.ones((1, inp.shape[1]), dtype=torch.long, device=self.device)
            else:
                inp = base
                mask = attn
            prompt_tokens = int(inp.shape[1])
            streamer = TextIteratorStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=self.stream_timeout_s
            )
            gen_kwargs = dict(
                inputs_embeds=inp,
                attention_mask=mask,
                max_new_tokens=int(max_new_tokens),
                do_sample=bool(self.do_sample),
                use_cache=True,
                streamer=streamer,
                pad_token_id=self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else self.tokenizer.pad_token_id,
            )
            if self.do_sample:
                gen_kwargs["temperature"] = self.temperature
                gen_kwargs["top_p"] = self.top_p
                if self.repetition_penalty and self.repetition_penalty != 1.0:
                    gen_kwargs["repetition_penalty"] = self.repetition_penalty
            stop_crit = None
            if self.sentence_stop:
                stop_crit = _SentenceStopCriteria(
                    self.tokenizer, min_tokens=self.sentence_stop_min_tokens, min_chars=self.sentence_stop_min_chars
                )
                gen_kwargs["stopping_criteria"] = StoppingCriteriaList([stop_crit])

            result: dict = {}

            def worker():
                try:
                    with torch.no_grad():
                        result["out"] = self.model.generate(**gen_kwargs)
                except BaseException as exc:  # noqa: BLE001
                    result["error"] = exc
                finally:
                    try:
                        streamer.end()
                    except Exception:
                        pass

            t0 = time.perf_counter()
            thread = threading.Thread(target=worker, daemon=True, name="qwen-generate")
            thread.start()
            chunks: list[str] = []
            first_t = None
            try:
                for chunk in streamer:
                    if not chunk:
                        continue
                    if first_t is None:
                        first_t = time.perf_counter() - t0
                    chunks.append(chunk)
                    if on_text is not None:
                        on_text(chunk)
            except BaseException as exc:  # noqa: BLE001
                result.setdefault("error", exc)
            thread.join(timeout=self.stream_timeout_s + 10.0)
            t_end = time.perf_counter()
            if "error" in result:
                raise RuntimeError(f"Qwen generation failed: {result['error']!r}") from result.get("error")
            if thread.is_alive():
                raise RuntimeError("Qwen generation thread did not finish before timeout")
            out = result.get("out")
            gen_tokens = int(out.shape[1]) if out is not None else 0
            text = "".join(chunks)
            gen_s = t_end - t0
            if stop_crit is not None and stop_crit.triggered:
                stop_reason = "sentence_boundary"
            elif gen_tokens >= int(max_new_tokens):
                stop_reason = "max_new_tokens"
            else:
                stop_reason = "eos"
            return GenResult(
                text=text,
                gen_tokens=gen_tokens,
                prompt_tokens=prompt_tokens,
                text_tokens=text_tokens,
                prefix_len=len(prefix_ids),
                first_token_s=None if first_t is None else round(float(first_t), 4),
                gen_s=gen_s,
                tok_per_s=float(gen_tokens) / max(gen_s, 1e-9),
                mock=False,
                stop_reason=stop_reason,
            )

    # -- hashing / cleanup --------------------------------------------------
    def hash_params(self, progress=None) -> str:
        if self.model is None:
            raise RuntimeError("runtime is closed")
        return hash_module_params(self.model, progress=progress)

    def close(self) -> None:
        self.model = None
        self.tokenizer = None
        try:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class MockRuntime:
    """Deterministic placeholder for offline integration tests; NOT a language model."""

    is_mock = True

    def __init__(self, cfg: dict, progress=None):
        self.cfg = cfg
        self.progress = progress or (lambda *a: None)
        self.model_path = cfg["model"]["path"]
        self.hidden_size = 2048
        self.param_count_loaded = 0
        self.load_s = 0.0
        self.do_sample = False
        self.device = "cpu"
        self.tokenizer = None
        self._real_tok = None
        self.progress("mock 模式：不加载 Qwen 权重；尝试加载分词器以复用真实字段匹配与上下文计数…")
        try:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
            self._real_tok = True
        except Exception:
            self.tokenizer = SimpleTokenizer()
            self._real_tok = False
        self.load_s = 0.0
        self.loaded_vram = self.vram_stats()
        self.progress("mock 运行时就绪（不加载 Qwen 权重，回复带 [mock] 前缀）")

    def apply_template(self, messages: list[dict]) -> str:
        if self._real_tok:
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tokenizer.apply_template(messages)

    def count_tokens(self, text: str) -> int:
        if self._real_tok:
            return int(len(self.tokenizer.encode(text, add_special_tokens=False)))
        return int(self.tokenizer.count_tokens(text))

    def pieces(self, text: str) -> list[str]:
        if self._real_tok:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            return [self.tokenizer.decode([i]) for i in ids]
        return self.tokenizer.pieces(text)

    def vram_stats(self) -> dict:
        return {
            "cuda": torch.cuda.is_available(),
            "device": "cpu",
            "allocated_gb": 0.0, "peak_allocated_gb": 0.0, "reserved_gb": 0.0,
            "used_gb": 0.0, "free_gb": 0.0, "total_gb": 0.0,
            "note": "mock runtime: no Qwen weights loaded; values are not real generation VRAM",
        }

    def generate(self, prompt_text: str, prefix_ids=None, prefix_delta=None, prefix_gain: float = 1.0,
                 max_new_tokens: int = 384, on_text=None, seed: int | None = None, guard=None) -> GenResult:
        if guard is not None:
            guard.require_no_grad("mock.generate")
        prefix_ids = list(prefix_ids or [])
        t0 = time.perf_counter()
        matches = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", prompt_text, flags=re.S)
        snippet = (matches[-1] if matches else prompt_text).strip().replace("\n", " ")
        if len(snippet) > 48:
            snippet = snippet[:48] + "…"
        reply = (
            f"[mock] 我听到你说的是「{snippet}」。"
            "这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；"
            "用于验证场演化、持久化、上下文与日志链路。"
        )
        chunks = ["[mock] ", reply[len("[mock] "):]]
        first_t = None
        for ch in chunks:
            if first_t is None:
                first_t = time.perf_counter() - t0
            if on_text is not None:
                on_text(ch)
        gen_s = time.perf_counter() - t0
        prompt_tokens = self.count_tokens(prompt_text) + len(prefix_ids)
        gen_tokens = self.count_tokens(reply)
        return GenResult(
            text=reply,
            gen_tokens=gen_tokens,
            prompt_tokens=prompt_tokens,
            text_tokens=prompt_tokens - len(prefix_ids),
            prefix_len=len(prefix_ids),
            first_token_s=round(first_t or 0.0, 4),
            gen_s=gen_s,
            tok_per_s=0.0,  # mock: throughput is not meaningful (no model decode)
            mock=True,
            stop_reason="mock",
        )

    def hash_params(self, progress=None) -> str:
        # No weights exist; deterministic sentinel so before/after hash matches trivially.
        return hashlib.sha256(b"surge_chat_mock_runtime_no_qwen_weights_v0").hexdigest()

    def close(self) -> None:
        self.tokenizer = None


def create_runtime(cfg: dict, mock: bool | None = None, progress=None):
    use_mock = bool(cfg.get("runtime", {}).get("mock", False)) if mock is None else bool(mock)
    if use_mock:
        return MockRuntime(cfg, progress=progress)
    return QwenRuntime(cfg, progress=progress)
