"""One-shot MOCK verification runner for 涌澜之心 / SurgeMind desktop shell.

Runs, in order, with the workspace .venv Python and isolated app-local dirs:
  1. syntax compile check (all app Python files)
  2. headless config/override/Cli-compat unit tests (tests/test_config_store.py)
  3. in-process Tk UI flow test (tests/test_ui_flow.py)
  4. crisis-safety GUI test (tests/test_safety_ui.py)
  5. real-Tk-window auto test via main.py: --mock --auto-test --auto-turns 3
     (Enter binding; isolated state/logs/measured dirs; parsed result asserted)

Prints a summary, writes logs/tests/verify_all.json + logs/tests/*.txt, exits 0/1.
This NEVER loads real Qwen weights and never writes product/state or product/logs.

Run:
    D:\\SurgeMind\\.venv\\Scripts\\python.exe -X utf8 tools\\verify_all.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
PYTHON = Path(r"D:\SurgeMind\.venv\Scripts\python.exe")
if not PYTHON.is_file():
    PYTHON = Path(sys.executable)
TESTS = APP_ROOT / "logs" / "tests"
TESTS.mkdir(parents=True, exist_ok=True)
ENV = dict(os.environ)
ENV["PYTHONUTF8"] = "1"
ENV.pop("ELECTRON_RUN_AS_NODE", None)
STAMP = datetime.now().strftime("%Y%m%d-%H%M%S")

results: list[dict] = []


def run_step(name: str, cmd: list[str], timeout: int = 180, check=None) -> bool:
    t0 = time.time()
    print(f"\n=== [{name}] {' '.join(cmd)}", flush=True)
    try:
        p = subprocess.run(cmd, cwd=str(APP_ROOT), env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=timeout, encoding="utf-8", errors="replace")
        out = p.stdout or ""
        code = p.returncode
    except Exception as exc:  # noqa: BLE001
        out = f"EXCEPTION: {type(exc).__name__}: {exc}"
        code = 99
    dt = round(time.time() - t0, 2)
    log_path = TESTS / f"verify_{name}_{STAMP}.txt"
    log_path.write_text(out, encoding="utf-8")
    tail = "\n".join(out.strip().splitlines()[-8:])
    print(tail, flush=True)
    ok = code == 0
    detail = ""
    if check is not None:
        try:
            ok2, detail = check(out)
            ok = ok and bool(ok2)
        except Exception as exc:  # noqa: BLE001
            ok = False
            detail = f"check error: {exc}"
    results.append({"step": name, "exit": code, "ok": bool(ok), "seconds": dt, "log": str(log_path), "detail": detail})
    print(f"--- [{name}] exit={code} ok={ok} {dt}s {detail}", flush=True)
    return bool(ok)


def parse_auto(out: str):
    """Extract the auto result path printed by main.py and validate its JSON."""
    path = None
    for line in out.splitlines():
        if "[auto-test] result:" in line:
            path = line.split("[auto-test] result:", 1)[1].strip()
    if not path or not Path(path).is_file():
        return False, "auto result file not found"
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    close = data.get("close") or {}
    guard = data.get("close_guard") or {}
    ok = (
        data.get("exit_code") == 0 and data.get("turns_completed") == data.get("turns_planned") == 3
        and close.get("param_hash_match") is True and close.get("param_hash_verified") is True
        and guard.get("ok") is True and guard.get("tracked_model_calls") == 3
        and guard.get("backward_calls_blocked") == 0 and guard.get("grad_enabled_model_calls") == 0
        and not data.get("errors")
    )
    detail = (f"result={Path(path).name} exit={data.get('exit_code')} turns={data.get('turns_completed')}/3 "
              f"hash={close.get('param_hash_match')} guard_ok={guard.get('ok')} tracked={guard.get('tracked_model_calls')} "
              f"field_t={close.get('final_field_t')} transports="
              f"{[e.get('event') for e in data.get('events', []) if str(e.get('event', '')).startswith('sent_via')]}")
    return ok, detail


def parse_auto_humanlike(out: str):
    """Validate the --mock --humanlike 3-turn auto result (humanlike fields present)."""
    path = None
    for line in out.splitlines():
        if "[auto-test] result:" in line:
            path = line.split("[auto-test] result:", 1)[1].strip()
    if not path or not Path(path).is_file():
        return False, "humanlike auto result file not found"
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    close = data.get("close") or {}
    guard = data.get("close_guard") or {}
    turns = data.get("turns") or []
    hl_turns = [t.get("humanlike") for t in turns]
    facts_any = any(isinstance(h, dict) and isinstance((h.get("fast") or {}).get("facts"), list)
                    and len((h.get("fast") or {}).get("facts") or []) > 0 for h in hl_turns)
    film_reasons = [((h or {}).get("slow_film") or {}).get("reason") for h in hl_turns if isinstance(h, dict)]
    fallbacks = [((h or {}).get("fallback")) for h in hl_turns if isinstance(h, dict)]
    ok = (
        data.get("exit_code") == 0 and data.get("turns_completed") == data.get("turns_planned") == 3
        and data.get("mode") == "humanlike"
        and close.get("param_hash_match") is True and close.get("param_hash_verified") is True
        and guard.get("ok") is True and guard.get("tracked_model_calls") == 3
        and guard.get("backward_calls_blocked") == 0 and guard.get("grad_enabled_model_calls") == 0
        and all(isinstance(h, dict) for h in hl_turns) and len(hl_turns) == 3
        and facts_any
        and all(r == "mock_no_qwen" for r in film_reasons)
        and len(fallbacks) == 3 and all(isinstance(x, bool) for x in fallbacks)
        and not data.get("errors")
    )
    detail = (f"result={Path(path).name} exit={data.get('exit_code')} turns={data.get('turns_completed')}/3 "
              f"mode={data.get('mode')} hash={close.get('param_hash_match')} guard_ok={guard.get('ok')} "
              f"tracked={guard.get('tracked_model_calls')} facts_any={facts_any} "
              f"mock_film_reasons={film_reasons} fallbacks={fallbacks}")
    return ok, detail


def parse_auto_realtime(out: str):
    """Validate --mock --humanlike --humanlike-realtime 3-turn auto + idle tick growth + loop/writeback."""
    path = None
    for line in out.splitlines():
        if "[auto-test] result:" in line:
            path = line.split("[auto-test] result:", 1)[1].strip()
    if not path or not Path(path).is_file():
        return False, "realtime auto result file not found"
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    close = data.get("close") or {}
    guard = data.get("close_guard") or {}
    turns = data.get("turns") or []
    rt_final = data.get("realtime") or {}
    ticks_final = ((rt_final.get("ticks") or {}).get("total"))
    try:
        ticks_final = int(ticks_final) if ticks_final is not None else None
    except Exception:
        ticks_final = None
    app_ticks = data.get("app_idle_ticks")
    rt_turns = [(t.get("realtime") or {}) for t in turns]
    t_first_ticks = ((rt_turns[0].get("ticks") or {}).get("total") if rt_turns else None)
    t_last_ticks = ((rt_turns[-1].get("ticks") or {}).get("total") if rt_turns else None)
    facts_any = any(bool((rt.get("gate") or {}).get("facts") or (rt.get("fast") or {}).get("facts")) for rt in rt_turns)
    film_reasons = [(((t.get("humanlike") or {}).get("slow_film") or rt.get("slow_film") or {}).get("reason"))
                    for t, rt in zip(turns, rt_turns)]
    raw_ok = all(rt.get("raw_history_in_prompt") is False for rt in rt_turns) and len(rt_turns) == 3
    kept_ok = all((t.get("context") or {}).get("kept_history_turns") in (0, None) for t in turns)
    loop_last = (rt_turns[-1].get("loop") or {}) if rt_turns else {}
    am_fed = loop_last.get("assistant_msgs_fed")
    um_fed = loop_last.get("user_msgs_fed")
    fb_events = loop_last.get("feedback_events")
    f2s_applied = loop_last.get("f2s_applied")
    slow = (rt_turns[-1].get("slow") or {}) if rt_turns else {}
    slow_mod_ok = len(slow.get("slow_mod") or []) == 6 or len(slow.get("slow_mod_named") or {}) >= 6
    beta_eff = slow.get("beta_eff")
    coupled = rt_final.get("coupled") or {}
    coupled_ok = bool(coupled.get("loaded") or coupled.get("loaded_from_disk"))
    fallbacks = [bool(rt.get("fallback")) for rt in rt_turns]
    tick_grow = (ticks_final is not None and t_last_ticks is not None and ticks_final > t_last_ticks) or \
                (ticks_final is not None and t_first_ticks is not None and ticks_final >= t_first_ticks + 2)
    ok = (
        data.get("exit_code") == 0 and data.get("turns_completed") == data.get("turns_planned") == 3
        and data.get("mode") == "humanlike"
        and bool((rt_final.get("enabled"))) and (rt_final.get("raw_history_in_prompt") is False)
        and raw_ok and kept_ok
        and close.get("param_hash_match") is True and close.get("param_hash_verified") is True
        and guard.get("ok") is True and guard.get("tracked_model_calls") == 3
        and guard.get("backward_calls_blocked") == 0 and guard.get("grad_enabled_model_calls") == 0
        and len(rt_turns) == 3 and all(rt.get("enabled") for rt in rt_turns)
        and facts_any
        and all(r == "mock_no_qwen" for r in film_reasons)
        and all(f is False for f in fallbacks)
        and coupled_ok and slow_mod_ok and beta_eff is not None
        and isinstance(am_fed, int) and am_fed >= 3 and isinstance(um_fed, int) and um_fed >= 3
        and fb_events is not None and int(fb_events) > 0 and f2s_applied is not None and int(f2s_applied) > 0
        and isinstance(app_ticks, int) and app_ticks >= 3
        and ticks_final is not None and ticks_final >= 3 and tick_grow
        and not data.get("errors")
    )
    detail = (f"result={Path(path).name} exit={data.get('exit_code')} turns={data.get('turns_completed')}/3 mode={data.get('mode')} "
              f"raw_history=false:{raw_ok} kept0:{kept_ok} facts_any={facts_any} film={set(film_reasons)} fallbacks={fallbacks} "
              f"coupled={coupled_ok} slow_mod={slow_mod_ok} beta_eff={beta_eff} am_fed={am_fed} um_fed={um_fed} "
              f"feedback_events={fb_events} f2s_applied={f2s_applied} app_ticks={app_ticks} ticks_total={ticks_final} "
              f"ticks_first={t_first_ticks} ticks_last={t_last_ticks} tick_grow={tick_grow}")
    return ok, detail


def parse_auto_selftalk(out: str):
    """Validate mock realtime + self-talk auto run (short smoke cooldown config, mode=both, prob=1.0)."""
    path = None
    for line in out.splitlines():
        if "[auto-test] result:" in line:
            path = line.split("[auto-test] result:", 1)[1].strip()
    if not path or not Path(path).is_file():
        return False, "selftalk auto result file not found"
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    close = data.get("close") or {}
    guard = data.get("close_guard") or {}
    items = data.get("self_talk_items") or []
    st_events = data.get("self_talk_events") or []
    ev_all = data.get("events") or []
    rt_final = data.get("realtime") or {}
    loop = rt_final.get("loop") or {}
    st_final = data.get("self_talk") or {}
    mock_items = [it for it in items if "[独白 mock]" in str(it.get("text") or "") and it.get("mock") is True]
    chat_events = [e for e in ev_all if e.get("event") == "selftalk_proactive" and e.get("appended_to_chat")]
    inner_events = [e for e in ev_all if e.get("event") == "selftalk_inner"]
    ticks_final = ((rt_final.get("ticks") or {}).get("total"))
    app_ticks = data.get("app_idle_ticks")
    ok = (
        data.get("exit_code") == 0 and data.get("turns_completed") == data.get("turns_planned") == 3
        and data.get("mode") == "humanlike"
        and bool(rt_final.get("enabled")) and rt_final.get("raw_history_in_prompt") is False
        and bool(mock_items)
        and len(chat_events) >= 1
        and bool(st_events)
        and int(loop.get("self_msgs_fed") or 0) >= 1
        and int(st_final.get("self_msgs_fed") or 0) >= 1
        and int(st_final.get("total_count") or 0) >= 1
        and int(st_final.get("proactive_count") or 0) >= 1
        and close.get("param_hash_match") is True and close.get("param_hash_verified") is True
        and guard.get("ok") is True and guard.get("backward_calls_blocked") == 0
        and isinstance(app_ticks, int) and app_ticks >= 3
        and ticks_final is not None and int(ticks_final) >= 3
        and not data.get("errors")
    )
    detail = (f"result={Path(path).name} exit={data.get('exit_code')} turns={data.get('turns_completed')}/3 "
              f"mock_items={len(mock_items)}/{len(items)} chat_events={len(chat_events)} inner_events={len(inner_events)} "
              f"st_events={len(st_events)} self_msgs_fed(loop)={loop.get('self_msgs_fed')} self_msgs_fed(state)={st_final.get('self_msgs_fed')} "
              f"count={st_final.get('total_count')} chat={st_final.get('proactive_count')} ticks={ticks_final} app_ticks={app_ticks} "
              f"close_turn_count={close.get('turn_count')}")
    return ok, detail


def main() -> int:
    print(f"SurgeMind verify_all | app={APP_ROOT} | python={PYTHON} | mock only, no Qwen", flush=True)
    py_files = sorted([str(APP_ROOT / "main.py")] + [str(p) for p in (APP_ROOT / "surgechat").glob("*.py")] +
                      [str(p) for p in (APP_ROOT / "tools").glob("*.py")])
    run_step("syntax", [str(PYTHON), "-X", "utf8", "-m", "py_compile", *py_files], timeout=60)
    run_step("unittest_config", [str(PYTHON), "-X", "utf8", "-m", "unittest", "discover", "-s", "tests", "-p", "test_config_store.py", "-v"],
             timeout=120, check=lambda out: ("OK" in out and "Ran 29 tests" in out, "29 tests expected"))
    run_step("ui_flow", [str(PYTHON), "-X", "utf8", "tests\\test_ui_flow.py"], timeout=150,
             check=lambda out: ("ok=True" in out and "checks=49/49" in out, "49/49 assertions expected"))
    run_step("safety_ui", [str(PYTHON), "-X", "utf8", "tests\\test_safety_ui.py"], timeout=120,
             check=lambda out: ("ok=True" in out and "checks=15/15" in out, "15/15 assertions expected"))
    run_step("humanlike_ui_mock", [str(PYTHON), "-X", "utf8", "tests\\test_humanlike_ui.py"], timeout=150,
             check=lambda out: ("ok=True" in out and "checks=" in out and "FAIL " not in out, "humanlike UI assertions expected"))
    run_step("realtime_ui_mock", [str(PYTHON), "-X", "utf8", "tests\\test_realtime_ui.py"], timeout=180,
             check=lambda out: ("ok=True" in out and "checks=" in out and "FAIL " not in out, "realtime UI assertions expected"))
    run_step("selftalk_ui_mock", [str(PYTHON), "-X", "utf8", "tests\\test_selftalk_ui.py"], timeout=180,
             check=lambda out: ("ok=True" in out and "checks=" in out and "FAIL " not in out, "self-talk UI assertions expected"))
    conv = f"gui_verify_{STAMP.replace('-', '')}"
    auto_cmd = [
        str(PYTHON), "-X", "utf8", "main.py", "--mock", "--auto-test", "--auto-turns", "3", "--conversation", conv,
        "--state-dir", str(APP_ROOT / "data" / "verify_state"),
        "--logs-dir", str(APP_ROOT / "data" / "verify_logs"),
        "--measured-runtime-file", str(APP_ROOT / "data" / "verify_measured.json"),
    ]
    run_step("auto_mock_3turns", auto_cmd, timeout=150, check=parse_auto)
    conv_hl = f"gui_verify_hl_{STAMP.replace('-', '')}"
    hl_cmd = [
        str(PYTHON), "-X", "utf8", "main.py", "--mock", "--humanlike", "--auto-test", "--auto-turns", "3",
        "--conversation", conv_hl,
        "--state-dir", str(APP_ROOT / "data" / "verify_hl_state"),
        "--logs-dir", str(APP_ROOT / "data" / "verify_hl_logs"),
        "--measured-runtime-file", str(APP_ROOT / "data" / "verify_hl_measured.json"),
    ]
    run_step("auto_humanlike_mock_3turns", hl_cmd, timeout=150, check=parse_auto_humanlike)
    conv_rt = f"gui_verify_rt_{STAMP.replace('-', '')}"
    rt_cmd = [
        str(PYTHON), "-X", "utf8", "main.py", "--mock", "--humanlike", "--humanlike-realtime",
        "--auto-test", "--auto-turns", "3", "--auto-hold-ms", "2500", "--realtime-tick-ms", "250",
        "--conversation", conv_rt,
        "--state-dir", str(APP_ROOT / "data" / "verify_rt_state"),
        "--logs-dir", str(APP_ROOT / "data" / "verify_rt_logs"),
        "--measured-runtime-file", str(APP_ROOT / "data" / "verify_rt_measured.json"),
    ]
    run_step("auto_realtime_mock_3turns", rt_cmd, timeout=180, check=parse_auto_realtime)
    conv_st = f"gui_verify_st_{STAMP.replace('-', '')}"
    st_cmd = [
        str(PYTHON), "-X", "utf8", "main.py", "--mock", "--humanlike", "--humanlike-realtime",
        "--self-talk-mode", "both", "--self-talk-min-interval", "4", "--self-talk-proactive-prob", "1.0",
        "--self-talk-trigger-boost", "2.0",
        "--auto-test", "--auto-turns", "3", "--auto-hold-ms", "7000", "--realtime-tick-ms", "250",
        "--conversation", conv_st,
        "--state-dir", str(APP_ROOT / "data" / "verify_st_state"),
        "--logs-dir", str(APP_ROOT / "data" / "verify_st_logs"),
        "--measured-runtime-file", str(APP_ROOT / "data" / "verify_st_measured.json"),
    ]
    run_step("auto_selftalk_mock", st_cmd, timeout=200, check=parse_auto_selftalk)

    all_ok = all(r["ok"] for r in results)
    summary = {"app": str(APP_ROOT), "time": datetime.now().astimezone().isoformat(timespec="seconds"),
               "mock_only": True,
               "real_qwen": ("verify_all itself is MOCK-only; separate real-Qwen GUI smokes: 2026-12-18 classic "
                             "2-turn (logs/auto/auto_real_20261218-185051.json), 2026-12-19 hybrid humanlike 3-turn "
                             "(logs/auto/auto_real_20261219-181730.json, logs/humanlike_real/REAL_SMOKE_RESULT.md), and "
                             "2026-12-19 19:10 realtime pure-string + self-talk 3-turn+idle11s+2 monologues "
                             "(logs/auto/auto_real_20261219-191001.json, logs/realtime_real/REAL_SMOKE_RESULT.md, "
                             "logs/selftalk/selftalk_real.json)"),
               "ok": all_ok, "results": results}
    out_path = TESTS / "verify_all.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    for r in results:
        print(f"  [{'PASS' if r['ok'] else 'FAIL'}] {r['step']} ({r['seconds']}s) {r['detail']}", flush=True)
    print(f"overall_ok={all_ok}  summary={out_path}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
