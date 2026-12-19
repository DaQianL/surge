"""CLI for the exp17 StringCore prototype.

Examples (PowerShell, PYTHONDONTWRITEBYTECODE=1 recommended):
  # mock 3-turn closed loop, fresh state
  python -m surge_string.cli --backend mock --state-root ..\\results\\state_demo --conv demo --fresh ^
      --turns "你好，我叫林见夏。;我最近有点累，不过晚上吃了顿好的。;你还记得我叫什么名字吗？"
  # real frozen Qwen smoke (after GPU is free)
  python -m surge_string.cli --backend qwen --conv real_smoke --fresh --max-new-tokens 48 ^
      --turns "你好，我叫林见夏。;你还记得我叫什么名字吗？"
  # reset / inspect
  python -m surge_string.cli --backend mock --state-root ... --conv demo --reset

No product files are modified; product QwenRuntime is imported read-only in qwen mode.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from . import config as C
from .engine import StringEngine


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="exp17 StringCore CLI (string-as-context complete loop)")
    p.add_argument("--backend", default="mock", choices=["mock", "qwen"])
    p.add_argument("--mode", default="string", choices=["string", "history", "none"])
    p.add_argument("--readout", default="full",
                   choices=["full", "fast_only", "slow_only", "behavior_only", "no_behavior", "none"])
    p.add_argument("--behavior", default="rule", choices=["rule", "ckpt", "off"])
    p.add_argument("--fast-ckpt", default=str(C.DEFAULT_FAST_CKPT))
    p.add_argument("--slow-ckpt", default="")
    p.add_argument("--behavior-ckpt", default="")
    p.add_argument("--behavior-slot-ckpt", default="", help="offline-trained BehaviorSlotProjector state_dict (optional; 16-slot full mode)")
    p.add_argument("--slow-untrained-prefix", default="zero", choices=["zero", "raw"])
    p.add_argument("--state-root", default=str(C.EXP_ROOT / "results" / "state"))
    p.add_argument("--log-root", default=str(C.EXP_ROOT / "logs" / "sessions"))
    p.add_argument("--conv", default="main")
    p.add_argument("--turns", default="", help="semicolon-separated user messages")
    p.add_argument("--script", default="", help="file with one user message per line (or JSONL of {user})")
    p.add_argument("--fresh", action="store_true", help="start a fresh conversation (rotates old archive)")
    p.add_argument("--reset", action="store_true", help="reset state+archive before running turns, then exit if no turns")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--max-context", type=int, default=8192)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--device", default="cuda")
    p.add_argument("--system-prompt", default="")
    p.add_argument("--no-verify-hash", action="store_true")
    p.add_argument("--json-out", default="")
    p.add_argument("--show-prompt", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p


def _load_turns(args) -> list[str]:
    turns: list[str] = []
    if args.script:
        raw = Path(args.script).read_text(encoding="utf-8")
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    turns.append(str(json.loads(line).get("user", "")).strip())
                    continue
                except Exception:
                    pass
            turns.append(line)
    if args.turns:
        turns += [t.strip() for t in args.turns.split(";") if t.strip()]
    return turns


def main(argv=None) -> int:
    sys.dont_write_bytecode = True
    args = build_parser().parse_args(argv)
    turns = _load_turns(args)
    log = (lambda *a: None) if args.quiet else (lambda m: print(m, flush=True))
    from .slow_l3 import default_slow_checkpoints
    from .behavior_head import default_behavior_checkpoint
    slow_ckpt = args.slow_ckpt or (default_slow_checkpoints()[0] if default_slow_checkpoints() else None)
    behavior_ckpt = args.behavior_ckpt
    if args.behavior == "ckpt" and not behavior_ckpt:
        behavior_ckpt = default_behavior_checkpoint()
    cfg = C.StringConfig(
        backend=args.backend, mode=args.mode, readout_mode=args.readout,
        behavior_mode=args.behavior,
        fast_checkpoint=(args.fast_ckpt or None), slow_checkpoint=slow_ckpt,
        behavior_checkpoint=behavior_ckpt,
        behavior_slot_ckpt=(args.behavior_slot_ckpt or None),
        slow_untrained_prefix=args.slow_untrained_prefix,
        state_root=args.state_root, log_root=args.log_root, conversation_id=args.conv,
        max_new_tokens=args.max_new_tokens, max_context_tokens=args.max_context,
        seed=args.seed, verify_param_hash=not args.no_verify_hash,
        system_prompt=(args.system_prompt or C.SYS_PROMPT),
        do_sample=False, sentence_stop=False, repetition_penalty=1.0,
        verbose=not args.quiet,
    )
    if args.backend == "qwen":
        from .backends import ProductQwenBackend
        backend = ProductQwenBackend(model_path=C.QWEN_MODEL_PATH, device=args.device,
                                     do_sample=False, temperature=0.7, top_p=0.9,
                                     repetition_penalty=1.0, sentence_stop=False, progress=log)
        engine = StringEngine(cfg, backend=backend, fresh=bool(args.fresh), log=True)
    else:
        engine = StringEngine(cfg, fresh=bool(args.fresh), log=True)
    out = {
        "version": engine.startup_info["version"], "conversation_id": args.conv,
        "backend": args.backend, "mock": engine.mock, "mode": args.mode,
        "readout_mode": args.readout, "behavior_mode": args.behavior,
        "startup": engine.startup_info, "turns": [],
    }
    try:
        log(f"[startup] mock={engine.mock} resumed={engine.resumed} turns_completed={engine.turns_completed} "
            f"fast={engine.fast_info['kind']}(trained={engine.fast_info['trained']}) "
            f"slow={engine.slow_info['kind']}(trained={engine.slow_info['trained']}) "
            f"behavior={engine.behavior_info.get('kind')}")
        log(f"[budget] ours={engine.budget['ours']['total_params']:,} "
            f"conservative_total={engine.budget['conservative_total_params']:,} within_3B={engine.budget['within_budget']} "
            f"trained={engine.budget['ours']['trained_flags']}")
        if args.reset:
            r = engine.reset_state(clear_archive=True)
            log(f"[reset] state_sha256={r['state_sha256'][:16]} archived_to={r['archived_to']}")
        for i, text in enumerate(turns):
            rec = engine.turn(text)
            out["turns"].append(rec)
            log(f"\n[turn {rec['turn']}] USER: {text}\nASSISTANT: {rec['assistant']}")
            log(f"  mode={rec['mode']} policy={rec['behavior'].get('policy')} ({rec['behavior'].get('source')}) "
                f"prefix_slots={rec['readout'].get('prefix_len')} norm={rec['readout'].get('prefix_norm')} "
                f"sources={ {k: v.get('used') for k, v in (rec['readout'].get('sources') or {}).items()} }")
            log(f"  prompt_tokens={rec['prompt']['prompt_tokens']} history_in_prompt={rec['prompt']['history_in_prompt']} "
                f"leak={rec['prompt']['leak_check']['leaked']} safety={ {k: rec['safety'][k] for k in ('crisis','prefix_disabled','fallback_used')} } "
                f"total_ms={rec['timing_ms']['total']}")
            if args.show_prompt:
                log("  --- prompt ---\n" + str(rec["prompt"].get("text")) + "  --- end prompt ---")
        out["state_before_close"] = engine.state()
    finally:
        close_rep = engine.close()
        out["close"] = close_rep
        out["state_after_close"] = engine.state()
        log(f"\n[close] hashes_match={(close_rep.get('param_hash_check') or {}).get('match')} "
            f"guard_ok={close_rep['guard']['ok']} turns_archive={close_rep['turn_count']} "
            f"turns_completed={close_rep['turns_completed_in_state']} state_sha={str(close_rep.get('state_sha256'))[:16]}")
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        log(f"[json] wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
