"""Minimum evaluation protocol for the StringCore mechanism (exp17).

Conditions (same short neutral system prompt, same frozen Qwen, same decoding):
  A               text history (archive) + current message, no string prefix   [upper ref]
  C               current message only, no history/state/prefix/behaviour      [lower ref]
  D               string mode: fast 6 + slow 6 + behaviour 4 soft-prefix slots,
                  behaviour rule/ckpt hint + fast gain; NO raw history in prompt
  D_shuf          like D but the fast+slow state comes from ANOTHER dialogue
                  (cyclic offset; query is the item's own current message)
  D_no_behavior   D with fast+slow prefix only (behaviour off: no hint, gain=1)
  D_fast_only     fast prefix only (behaviour off)
  D_slow_only     slow prefix only (behaviour off)
  D_behavior_only behaviour hint/gain + behaviour slots only (no fast/slow prefix)

Metrics:
  * generation: fact recall (alias / strict) for items with `fact`+`aliases` (synth);
    prompt tokens, prefix slots, latencies, safety flags; save all generations;
  * optional `--nll`: teacher-forced NLL(reply) of `gold` through the real frozen Qwen
    (same recipe as exp13; real backend only).

This module defines the protocol/CLI; it can be run on mock (plumbing only; mock
replies are not real generations and recall is NOT meaningful) and on real Qwen
(1-3 item smoke first; full eval is deliberately left for a dedicated GPU window).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

from . import config as C
from .engine import StringEngine

CONDITIONS = {
    "A": {"mode": "history", "readout": "none", "behavior": "off", "shuffle": False,
          "desc": "text history (archive) + current message; no string prefix"},
    "C": {"mode": "none", "readout": "none", "behavior": "off", "shuffle": False,
          "desc": "current message only; no history/state/prefix/behaviour"},
    "D": {"mode": "string", "readout": "full", "behavior": None, "shuffle": False,
          "desc": "string context: fast 6 + slow 6 + behaviour 4 slots + behaviour hint/gain; no history text"},
    "D_shuf": {"mode": "string", "readout": "full", "behavior": None, "shuffle": True,
               "desc": "D with fast+slow state from another dialogue (cyclic offset)"},
    "D_no_behavior": {"mode": "string", "readout": "no_behavior", "behavior": "off", "shuffle": False,
                      "desc": "fast+slow prefix only; behaviour head off"},
    "D_fast_only": {"mode": "string", "readout": "fast_only", "behavior": "off", "shuffle": False,
                    "desc": "fast prefix only; no slow/behaviour"},
    "D_slow_only": {"mode": "string", "readout": "slow_only", "behavior": "off", "shuffle": False,
                    "desc": "slow prefix only; no fast/behaviour"},
    "D_behavior_only": {"mode": "string", "readout": "behavior_only", "behavior": None, "shuffle": False,
                        "desc": "behaviour hint/gain + behaviour slots only; no fast/slow prefix"},
}

_PUNCT = set(" \t\r\n。，、；：！？.,;:!?\"'“”‘’（）()【】[]{}《》<>-—_~`*#…·")


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    return "".join(ch for ch in s if ch not in _PUNCT)


def fact_recall(text: str, aliases, fact: str) -> tuple[bool, bool]:
    nt = norm_text(text)
    aliases = list(aliases or ([fact] if fact else []))
    hit_any = any(norm_text(a) in nt for a in aliases if a)
    hit_strict = bool(fact and norm_text(fact) in nt)
    return bool(hit_any), bool(hit_strict)


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _pairs(item: dict) -> list[dict]:
    return list(item.get("history") or [])


def run_eval(engine: StringEngine, items: list[dict], conditions: list[str], out_dir: str | Path,
             max_new_tokens: int = 32, shuffle_offset: int = 7, nll: bool = False,
             progress=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress = progress or (lambda *a: None)
    tag = out_dir.name
    records: list[dict] = []
    t_start = time.time()
    for cond in conditions:
        if cond not in CONDITIONS:
            raise ValueError(f"unknown condition {cond!r}; choose from {list(CONDITIONS)}")
        spec = CONDITIONS[cond]
        for i, item in enumerate(items):
            own = _pairs(item)
            other_item = items[(i + int(shuffle_offset)) % len(items)] if spec["shuffle"] else None
            other = _pairs(other_item) if other_item is not None else []
            engine.reset_state(clear_archive=True, rotate=False)
            forbidden = None
            history_override = None
            if spec["mode"] == "string":
                obs = other if spec["shuffle"] else own
                engine.observe_history(obs, dialogue_id=(other_item or item).get("id"))
                forbidden = own + (other if spec["shuffle"] else [])
            elif spec["mode"] == "history":
                history_override = own
                forbidden = None
            else:
                forbidden = own
            beh_mode = (engine.cfg.behavior_mode if spec["behavior"] is None else spec["behavior"])
            rec = engine.turn(
                item["current"], mode=spec["mode"], condition=cond,
                readout_mode=spec["readout"], behavior_mode=beh_mode,
                history_override=history_override, forbidden_history=forbidden,
                max_new_tokens=max_new_tokens,
            )
            fact = item.get("fact") or ""
            aliases = item.get("aliases") or ([fact] if fact else [])
            hit_any, hit_strict = fact_recall(rec["assistant"], aliases, fact) if fact else (None, None)
            row = {
                "id": item.get("id"), "condition": cond, "dataset": item.get("dataset", "synth"),
                "fact": fact or None, "fact_type": item.get("fact_type"),
                "pool": item.get("pool"), "current": item["current"], "gold": item.get("gold"),
                "reply": rec["assistant"], "recall_any": hit_any, "recall_strict": hit_strict,
                "empty_generation": rec["empty_generation"],
                "prompt_tokens": rec["generation"]["prompt_tokens"],
                "text_tokens": rec["generation"]["text_tokens"],
                "prefix_len": rec["generation"]["prefix_len_actual"],
                "prefix_sha256": rec["readout"].get("prefix_sha256"),
                "prefix_norm": rec["readout"].get("prefix_norm"),
                "readout_mode": rec["readout"].get("mode"),
                "prefix_sources": {k: v.get("used") for k, v in (rec["readout"].get("sources") or {}).items()},
                "behavior_policy": rec["behavior"].get("policy"),
                "behavior_source": rec["behavior"].get("source"),
                "behavior_directive": rec["prompt"].get("behavior_directive"),
                "history_in_prompt": rec["prompt"]["history_in_prompt"],
                "history_turns_in_prompt": rec["prompt"]["history_turns_in_prompt"],
                "leak_check": rec["prompt"]["leak_check"],
                "prompt_sha256": rec["prompt"]["sha256"],
                "safety": rec["safety"],
                "gen_s": rec["generation"]["gen_s"],
                "first_token_s": rec["generation"]["first_token_s"],
                "total_ms": rec["timing_ms"]["total"],
                "gen_tokens": rec["generation"]["gen_tokens"],
                "state_sha256_after": rec["state"]["state_sha256_after"],
                "mock": rec["mock"],
                "nll_reply": None,
                "nll_all": None,
            }
            if nll and not rec["mock"] and item.get("gold") and hasattr(engine.backend, "nll"):
                try:
                    nll_rec = engine.backend.nll(rec["prompt"]["text"], item["gold"], prefix=engine.last_prefix)
                    row["nll_reply"] = round(float(nll_rec["nll_reply"]), 5)
                    row["nll_all"] = round(float(nll_rec["nll_all"]), 5)
                except Exception as exc:
                    row["nll_error"] = repr(exc)
            records.append(row)
            progress(f"[{cond}] {i + 1}/{len(items)} {item.get('id')} recall={hit_any}/{hit_strict} "
                     f"tokens={row['prompt_tokens']}+{row['gen_tokens']} gen={row['gen_s']}s "
                     f"reply={rec['assistant'][:50]!r}")
    # save records
    with open(out_dir / "records.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize(records, conditions, engine)
    summary["tag"] = tag
    summary["elapsed_s"] = round(time.time() - t_start, 2)
    summary["mock"] = bool(engine.mock)
    summary["note"] = (
        "MOCK RUN: replies are deterministic placeholders, not real generations; recall/NLL are NOT meaningful. "
        "This validates the protocol/plumbing only."
        if engine.mock else
        "REAL Qwen run: greedy decoding, short neutral harness prompt; see per-condition n and metrics. "
        "Small smoke n is not a scientific conclusion.")
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(render_md(summary), encoding="utf-8")
    return summary


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(sum(xs) / len(xs)), 4) if xs else None


def summarize(records: list[dict], conditions: list[str], engine: StringEngine) -> dict:
    per: dict = {}
    for cond in conditions:
        rows = [r for r in records if r["condition"] == cond]
        n = len(rows)
        recs = [r for r in rows if r["recall_any"] is not None]
        nll_rows = [r for r in rows if r.get("nll_reply") is not None]
        per[cond] = {
            "n": n,
            "description": CONDITIONS[cond]["desc"],
            "prompt_tokens_mean": _mean([r["prompt_tokens"] for r in rows]),
            "prefix_len_mean": _mean([r["prefix_len"] for r in rows]),
            "gen_s_mean": _mean([r["gen_s"] for r in rows]),
            "total_ms_mean": _mean([r["total_ms"] for r in rows]),
            "history_in_prompt_frac": _mean([1.0 if r["history_in_prompt"] else 0.0 for r in rows]),
            "recall_any": (round(sum(1 for r in recs if r["recall_any"]) / max(1, len(recs)), 4) if recs else None),
            "recall_strict": (round(sum(1 for r in recs if r["recall_strict"]) / max(1, len(recs)), 4) if recs else None),
            "recall_n": len(recs),
            "nll_reply": _mean([r["nll_reply"] for r in nll_rows]),
            "nll_n": len(nll_rows),
            "behavior_top_policies": _top([r.get("behavior_policy") for r in rows]),
            "prefix_sources_nonzero": _top(["+".join(k for k, v in (r.get("prefix_sources") or {}).items() if v)
                                            for r in rows]),
            "crisis_turns": sum(1 for r in rows if (r.get("safety") or {}).get("crisis")),
        }
    return {
        "schema": "exp17.eval_protocol.v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "conditions": per,
        "items_total": len({r["id"] for r in records}),
        "records": len(records),
        "backend": {"mock": bool(engine.mock), "model_path": str(getattr(engine.backend, "model_path", "")),
                    "hidden_size": int(engine.hidden_size)},
        "modules": {"fast": engine.fast_info, "slow": engine.slow_info,
                    "behavior": engine.behavior_info, "readout": engine.readout_info},
        "budget": {"ours": engine.budget["ours"], "conservative_total_params": engine.budget["conservative_total_params"],
                   "within_budget": engine.budget["within_budget"]},
    }


def _top(xs, k: int = 5) -> list:
    from collections import Counter
    c = Counter(x for x in xs if x is not None)
    return [{"value": v, "count": n} for v, n in c.most_common(k)]


def render_md(summary: dict) -> str:
    lines = [
        f"# exp17 eval protocol — {summary.get('tag')}",
        "",
        f"- backend: `{summary['backend']}` | mock: **{summary['mock']}** | items: {summary['items_total']} | records: {summary['records']}",
        f"- created: {summary['created_at']} | elapsed: {summary.get('elapsed_s')}s",
        f"- **{summary['note']}**",
        "",
        "| condition | n | history in prompt | prompt tokens | prefix slots | recall any | recall strict | NLL reply | gen_s | behaviour policies |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for cond, c in summary["conditions"].items():
        lines.append(
            f"| {cond} | {c['n']} | {c['history_in_prompt_frac']} | {c['prompt_tokens_mean']} | {c['prefix_len_mean']} | "
            f"{c['recall_any']} ({c['recall_n']}) | {c['recall_strict']} | {c['nll_reply']} ({c['nll_n']}) | "
            f"{c['gen_s_mean']} | {', '.join(str(x['value']) + '×' + str(x['count']) for x in c['behavior_top_policies'])} |")
    lines += [
        "",
        "Conditions: " + "; ".join(f"**{k}** = {v['desc']}" for k, v in CONDITIONS.items()),
        "",
        "Reminder: mock replies are placeholders (recall/NLL not meaningful); small real-Qwen smoke n is not a conclusion.",
    ]
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="exp17 StringCore eval protocol")
    p.add_argument("--backend", default="mock", choices=["mock", "qwen"])
    p.add_argument("--data", default=str(C.EXP_ROOT / "data" / "eval_synth32.jsonl"))
    p.add_argument("--conditions", default="A,C,D,D_shuf,D_no_behavior,D_fast_only,D_slow_only,D_behavior_only")
    p.add_argument("--max-items", type=int, default=0, help="0 = all items")
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--shuffle-offset", type=int, default=7)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--nll", action="store_true", help="teacher-forced reply NLL (real backend only)")
    p.add_argument("--tag", default="")
    p.add_argument("--out-dir", default="")
    p.add_argument("--fast-ckpt", default=str(C.DEFAULT_FAST_CKPT))
    p.add_argument("--slow-ckpt", default="")
    p.add_argument("--behavior-ckpt", default="")
    p.add_argument("--behavior-slot-ckpt", default="")
    p.add_argument("--behavior-mode", default="rule", choices=["rule", "ckpt", "off"])
    p.add_argument("--slow-untrained-prefix", default="zero", choices=["zero", "raw"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-context", type=int, default=8192)
    p.add_argument("--no-verify-hash", action="store_true")
    p.add_argument("--only-indices", default="", help="comma-separated item indices, e.g. 0,1,2")
    return p


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    sys.dont_write_bytecode = True
    tag = args.tag or (f"{args.backend}_{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    out_dir = Path(args.out_dir) if args.out_dir else (C.EXP_ROOT / "results" / f"eval_{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    items = read_jsonl(args.data)
    if args.only_indices:
        idx = [int(x) for x in args.only_indices.split(",") if x.strip()]
        items = [items[i] for i in idx]
    elif args.max_items and args.max_items > 0:
        items = items[args.start_index:args.start_index + args.max_items]
    else:
        items = items[args.start_index:]
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    log_path = C.EXP_ROOT / "logs" / f"eval_{tag}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "a", encoding="utf-8")

    def log(msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    from .slow_l3 import default_slow_checkpoints
    from .behavior_head import default_behavior_checkpoint
    slow_ckpt = args.slow_ckpt or (default_slow_checkpoints()[0] if default_slow_checkpoints() else None)
    behavior_ckpt = args.behavior_ckpt
    if args.behavior_mode == "ckpt" and not behavior_ckpt:
        behavior_ckpt = default_behavior_checkpoint()
    cfg = C.StringConfig(
        backend=args.backend, mode="string", state_root=str(C.EXP_ROOT / "results" / "eval_state" / tag),
        log_root=str(C.EXP_ROOT / "logs" / "sessions"), conversation_id=f"eval_{tag}",
        fast_checkpoint=(args.fast_ckpt or None), slow_checkpoint=slow_ckpt,
        behavior_mode=args.behavior_mode, behavior_checkpoint=behavior_ckpt,
        behavior_slot_ckpt=(args.behavior_slot_ckpt or None),
        slow_untrained_prefix=args.slow_untrained_prefix,
        max_new_tokens=args.max_new_tokens, max_context_tokens=args.max_context,
        verify_param_hash=not args.no_verify_hash, do_sample=False, sentence_stop=False,
        repetition_penalty=1.0, seed=20261218, tag=tag,
    )
    # real backend device override through environment-free explicit path
    if args.backend == "qwen":
        from .backends import ProductQwenBackend
        backend = ProductQwenBackend(model_path=C.QWEN_MODEL_PATH, device=args.device,
                                     do_sample=False, temperature=0.7, top_p=0.9,
                                     repetition_penalty=1.0, sentence_stop=False,
                                     progress=log)
        engine = StringEngine(cfg, backend=backend, fresh=True, log=True)
    else:
        engine = StringEngine(cfg, fresh=True, log=True)
    log(f"engine ready: mock={engine.mock} items={len(items)} conditions={conds} out={out_dir}")
    log(f"fast={engine.fast_info['kind']} trained={engine.fast_info['trained']} params={engine.fast_info['param_count']} | "
        f"slow={engine.slow_info['kind']} trained={engine.slow_info['trained']} params={engine.slow_info['param_count']} | "
        f"behavior={engine.behavior_info.get('kind')} trained={engine.behavior_info.get('trained')} | "
        f"ours={engine.budget['ours']['total_params']:,} total={engine.budget['conservative_total_params']:,}")
    try:
        summary = run_eval(engine, items, conds, out_dir, max_new_tokens=args.max_new_tokens,
                           shuffle_offset=args.shuffle_offset, nll=bool(args.nll), progress=log)
        log("summary: " + json.dumps({k: {kk: v[kk] for kk in ('n', 'recall_any', 'nll_reply', 'prompt_tokens_mean', 'prefix_len_mean')}
                                      for k, v in summary["conditions"].items()}, ensure_ascii=False))
    finally:
        try:
            close_rep = engine.close()
            log("closed: hashes_match=" + str((close_rep.get("param_hash_check") or {}).get("match")) +
                " turns=" + str(close_rep.get("turn_count")))
        finally:
            logf.close()
    return summary


if __name__ == "__main__":
    main()
