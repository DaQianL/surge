"""8k context-window management for SurgeChat v0.

Contract: prompt tokens (system + kept history + current user + soft-prefix slots)
+ generated tokens <= config.context.max_context_tokens (default 8192).
Policy:
  1. keep the most recent max_history_turns turns;
  2. drop the oldest whole turns until the chat template fits the prompt budget;
  3. if the current user message alone still does not fit, keep its beginning,
     append a visible truncation notice, and record user_truncated=True.
The full dialogue archive (history.jsonl) is never deleted; trimming only affects
what is sent to Qwen on this turn.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PromptBuild:
    text: str
    messages: list
    prompt_tokens: int              # template tokens + soft-prefix slots
    text_tokens: int                # template tokens only
    prefix_len: int
    budget_tokens: int              # max allowed prompt tokens (text + prefix)
    kept_history_turns: int
    dropped_history_turns: int      # total dropped (cap + token budget)
    dropped_token_budget_turns: int
    history_turns_available: int
    user_truncated: bool
    user_chars_kept: int
    user_chars_total: int
    max_context_tokens: int
    reserve_output_tokens: int
    safety_margin_tokens: int
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "max_context_tokens": self.max_context_tokens,
            "reserve_output_tokens": self.reserve_output_tokens,
            "safety_margin_tokens": self.safety_margin_tokens,
            "budget_prompt_tokens": self.budget_tokens,
            "prompt_tokens": self.prompt_tokens,
            "text_tokens": self.text_tokens,
            "prefix_len": self.prefix_len,
            "kept_history_turns": self.kept_history_turns,
            "dropped_history_turns": self.dropped_history_turns,
            "dropped_token_budget_turns": self.dropped_token_budget_turns,
            "history_turns_available": self.history_turns_available,
            "user_truncated": self.user_truncated,
            "user_chars_kept": self.user_chars_kept,
            "user_chars_total": self.user_chars_total,
        }


DEFAULT_TRUNCATION_NOTICE = "\n……（后文较长，因本地 8k 上下文上限被截断）"


def build_prompt(
    history: list[dict],
    user_text: str,
    system_prompt: str,
    tokenizer,
    max_context_tokens: int = 8192,
    reserve_output_tokens: int = 384,
    max_history_turns: int = 40,
    prefix_len: int = 0,
    safety_margin_tokens: int = 16,
    truncation_notice: str = DEFAULT_TRUNCATION_NOTICE,
) -> PromptBuild:
    """Build chat-template text that fits the context budget.

    ``history`` records need ``user`` and ``assistant`` string fields (records
    from history.jsonl). ``tokenizer`` must expose ``apply_template(messages)``
    and ``count_tokens(text)``.
    """
    if not isinstance(user_text, str) or not user_text:
        raise ValueError("user_text must be a non-empty string")

    pairs = []
    for r in history:
        u = r.get("user")
        a = r.get("assistant")
        if isinstance(u, str) and isinstance(a, str) and u and a:
            pairs.append((u, a))
    available = len(pairs)
    # budget is for prompt tokens *including* soft-prefix slots; prefix_len is
    # added once in the n_text + prefix_len checks below (previously it was
    # subtracted here AND added below, double-counting prefix slots and
    # needlessly dropping history for large top-k / prefix budgets).
    budget = int(max_context_tokens) - int(reserve_output_tokens) - int(safety_margin_tokens)
    if budget <= 0:
        raise ValueError(
            f"context budget <= 0 (max={max_context_tokens}, reserve={reserve_output_tokens}, "
            f"margin={safety_margin_tokens})"
        )

    capped = pairs[-int(max_history_turns):] if max_history_turns and max_history_turns > 0 else pairs
    capped_dropped = available - len(capped)

    def make_messages(kept_pairs, content):
        msgs = [{"role": "system", "content": system_prompt}]
        for u, a in kept_pairs:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": a})
        msgs.append({"role": "user", "content": content})
        return msgs

    # 1) drop oldest whole turns until the template fits
    for drop in range(len(capped) + 1):
        kept = capped[drop:]
        msgs = make_messages(kept, user_text)
        text = tokenizer.apply_template(msgs)
        n_text = int(tokenizer.count_tokens(text))
        if n_text + int(prefix_len) <= budget:
            return PromptBuild(
                text=text,
                messages=msgs,
                prompt_tokens=n_text + int(prefix_len),
                text_tokens=n_text,
                prefix_len=int(prefix_len),
                budget_tokens=budget,
                kept_history_turns=len(kept),
                dropped_history_turns=capped_dropped + drop,
                dropped_token_budget_turns=drop,
                history_turns_available=available,
                user_truncated=False,
                user_chars_kept=len(user_text),
                user_chars_total=len(user_text),
                max_context_tokens=int(max_context_tokens),
                reserve_output_tokens=int(reserve_output_tokens),
                safety_margin_tokens=int(safety_margin_tokens),
                note="all history within cap and token budget" if (capped_dropped + drop) == 0
                     else f"dropped {capped_dropped + drop} oldest turn(s) to fit budget",
            )

    # 2) even with no history the current message is too long: keep its beginning
    best = None
    lo, hi = 0, len(user_text)
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = user_text[:mid] + (truncation_notice if mid < len(user_text) else "")
        msgs = make_messages([], cand)
        text = tokenizer.apply_template(msgs)
        n_text = int(tokenizer.count_tokens(text))
        if n_text + int(prefix_len) <= budget:
            best = (mid, cand, msgs, text, n_text)
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        raise RuntimeError(
            f"cannot fit even an empty user message into prompt budget {budget} tokens; "
            "increase max_context_tokens or reduce reserve_output_tokens/system_prompt"
        )
    mid, cand, msgs, text, n_text = best
    return PromptBuild(
        text=text,
        messages=msgs,
        prompt_tokens=n_text + int(prefix_len),
        text_tokens=n_text,
        prefix_len=int(prefix_len),
        budget_tokens=budget,
        kept_history_turns=0,
        dropped_history_turns=available,
        dropped_token_budget_turns=len(capped),
        history_turns_available=available,
        user_truncated=True,
        user_chars_kept=mid,
        user_chars_total=len(user_text),
        max_context_tokens=int(max_context_tokens),
        reserve_output_tokens=int(reserve_output_tokens),
        safety_margin_tokens=int(safety_margin_tokens),
        note=f"current message truncated to {mid}/{len(user_text)} chars to fit 8k budget",
    )
