"""Headless unit tests for SurgeChat app config/override/Cli-compat logic.

Run:
    D:\\SurgeMind\\.venv\\Scripts\\python.exe -X utf8 -m unittest tests.test_config_store -v
(or `python -m unittest discover -s tests -v`; no Tk window is created here.)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from surgechat import config_store as cs
from surgechat import engine_bridge as eb

PRODUCT_ROOT = eb.DEFAULT_PRODUCT_ROOT


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ns(**kw) -> argparse.Namespace:
    base = dict(
        mock=False, profile=None, conversation=None, new=False, config=None, product_root=None,
        state_dir=None, logs_dir=None, measured_runtime_file=None,
        auto_test=False, auto_turns=2, auto_hold_ms=0,
    )
    base.update(kw)
    return argparse.Namespace(**base)


class KnobTests(unittest.TestCase):
    def test_defaults_valid(self):
        for k in cs.KNOBS:
            val = k.normalize(k.default)
            self.assertEqual(val, k.default)
            self.assertIsInstance(val, int if k.kind == "int" else float)

    def test_bounds_and_errors(self):
        med = cs.KNOB_BY_KEY["med_I"]
        self.assertEqual(med.normalize("0.55"), 0.55)
        self.assertEqual(med.normalize(1.2), 1.2)
        self.assertEqual(med.normalize(0), 0.0)
        for bad in (-0.01, 1.21, "abc", float("nan"), float("inf"), None, True):
            with self.assertRaises(ValueError, msg=f"med_I accepted {bad!r}"):
                med.normalize(bad)
        topk = cs.KNOB_BY_KEY["top_k"]
        self.assertEqual(topk.normalize("10"), 10)
        self.assertEqual(topk.normalize(8.0), 8)
        for bad in (3, 17, 8.5, "8.5", "x", True, 7.2):
            with self.assertRaises(ValueError, msg=f"top_k accepted {bad!r}"):
                topk.normalize(bad)
        # entry-style decimal comma / spaces
        self.assertAlmostEqual(cs.KNOB_BY_KEY["temperature"].normalize(" 0，85 "), 0.85)
        self.assertEqual(cs.KNOB_BY_KEY["max_new_tokens"].normalize(" 160 "), 160)
        for bad in (63, 513, 160.5, "160.0", "x"):
            with self.assertRaises(ValueError):
                cs.KNOB_BY_KEY["max_new_tokens"].normalize(bad)


class ProfileDefaultsTests(unittest.TestCase):
    def test_profile_defaults_from_product_config(self):
        raw = json.loads((PRODUCT_ROOT / "config" / "default.json").read_text(encoding="utf-8"))
        base = json.loads(json.dumps(raw))
        cs._deep_update(base, raw["profiles"]["experimental"]["overrides"])
        exp = cs.profile_defaults("experimental", PRODUCT_ROOT)
        for k in cs.KNOBS:
            self.assertEqual(exp[k.key], cs.get_path(base, k.path), k.key)
        self.assertEqual(exp["med_I"], 0.58)
        self.assertEqual(exp["sigma_a"], 0.055)
        self.assertEqual(exp["drive_strength"], 3.3)
        self.assertEqual(exp["top_k"], 10)
        self.assertEqual(exp["prefix_gain"], 1.05)
        self.assertEqual(exp["temperature"], 0.7)
        self.assertEqual(exp["max_new_tokens"], 224)
        prod = cs.profile_defaults("product", PRODUCT_ROOT)
        self.assertEqual(prod["med_I"], 0.5)
        self.assertEqual(prod["top_k"], 8)
        self.assertEqual(prod["drive_strength"], 3.0)


class OverridesFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "gui_overrides.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_file_defaults(self):
        d = cs.load_gui_overrides(self.path)
        self.assertFalse(d["exists"])
        self.assertEqual(d["profile"], "product")
        self.assertEqual(d["knobs"], {})
        self.assertEqual(d["warnings"], [])

    def test_save_only_stores_diffs_and_roundtrips(self):
        exp = cs.profile_defaults("experimental", PRODUCT_ROOT)
        knobs = dict(exp)
        knobs["temperature"] = 0.85
        knobs["med_I"] = 0.55
        saved = cs.save_gui_overrides("experimental", knobs, path=self.path, product_root=PRODUCT_ROOT)
        self.assertEqual(saved["profile"], "experimental")
        self.assertEqual(saved["knobs"], {"med_I": 0.55, "temperature": 0.85})
        on_disk = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["profile"], "experimental")
        self.assertEqual(on_disk["knobs"], {"med_I": 0.55, "temperature": 0.85})
        self.assertIn("updated_at", on_disk)
        self.assertIn("不改写", on_disk["note"])
        self.assertIn("default.json", on_disk["note"])
        loaded = cs.load_gui_overrides(self.path)
        self.assertTrue(loaded["exists"])
        self.assertEqual(loaded["profile"], "experimental")
        self.assertEqual(loaded["knobs"], {"med_I": 0.55, "temperature": 0.85})
        self.assertEqual(loaded["warnings"], [])

    def test_all_defaults_produces_empty_overrides(self):
        prod = cs.profile_defaults("product", PRODUCT_ROOT)
        saved = cs.save_gui_overrides("product", prod, path=self.path, product_root=PRODUCT_ROOT)
        self.assertEqual(saved["knobs"], {})
        on_disk = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["profile"], "product")
        self.assertEqual(on_disk["knobs"], {})

    def test_corrupt_file_falls_back_with_warning(self):
        self.path.write_text("{not json", encoding="utf-8")
        d = cs.load_gui_overrides(self.path)
        self.assertEqual(d["profile"], "product")
        self.assertEqual(d["knobs"], {})
        self.assertTrue(d["exists"])
        self.assertTrue(any("回退" in w or "无法解析" in w for w in d["warnings"]), d["warnings"])

    def test_unknown_knob_and_out_of_range_ignored(self):
        self.path.write_text(json.dumps({
            "schema": 1, "profile": "bogus",
            "knobs": {"med_I": 9.9, "temperature": 0.8, "no_such_knob": 1},
        }), encoding="utf-8")
        d = cs.load_gui_overrides(self.path)
        self.assertEqual(d["profile"], "product")
        self.assertEqual(d["knobs"], {"temperature": 0.8})
        self.assertTrue(any("未知档位" in w for w in d["warnings"]))
        self.assertTrue(any("med_I" in w for w in d["warnings"]))
        self.assertTrue(any("no_such_knob" in w for w in d["warnings"]))

    def test_save_rejects_invalid(self):
        with self.assertRaises(ValueError):
            cs.save_gui_overrides("bogus", cs.DEFAULT_KNOBS, path=self.path)
        with self.assertRaises(ValueError):
            cs.save_gui_overrides("product", {"med_I": 99}, path=self.path)


class ConversationIdTests(unittest.TestCase):
    def test_validation_and_generation(self):
        for ok in ("gui_main", "gui-20261218-190500", "a_b.c", "x"):
            self.assertTrue(cs.valid_conversation_id(ok), ok)
        for bad in ("", "has space", "中文", "a/b", "..", ".", "x" * 81, None, 12):
            self.assertFalse(cs.valid_conversation_id(bad), repr(bad))
        with tempfile.TemporaryDirectory() as td:
            cid = cs.make_conversation_id("gui", Path(td))
            self.assertRegex(cid, r"^gui-\d{8}-\d{6}(-\d+)?$")
            (Path(td) / cid).mkdir()
            cid2 = cs.make_conversation_id("gui", Path(td))
            self.assertNotEqual(cid, cid2)
            self.assertTrue(cs.valid_conversation_id(cid2))


class BuildConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = eb.import_engine_env(PRODUCT_ROOT)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tmpdir = Path(cls.tmp.name)
        cls.default_sha = _sha(PRODUCT_ROOT / "config" / "default.json")
        cls.measured = PRODUCT_ROOT / "config" / "measured_runtime.json"
        cls.measured_sha = _sha(cls.measured) if cls.measured.is_file() else None
        cls.custom_path = cls.tmpdir / "custom.json"
        cls.custom_path.write_text(json.dumps({
            "profile": "experimental",
            "model": {"temperature": 0.9},
            "readout": {"top_k": 12},
            "field": {"drive_strength": 4.0},
        }, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _settings(self, profile="product", knobs=None):
        return {"schema": 1, "profile": profile, "knobs": dict(knobs or {}), "path": "mem"}

    def test_precedence_default_profile_custom_gui(self):
        custom = self.tmpdir / "custom.json"
        settings = self._settings("product", {"temperature": 0.8, "drive_strength": 3.6})
        args = _ns(mock=True, conversation="gui_unit", config=str(custom),
                   state_dir=str(self.tmpdir / "state"), logs_dir=str(self.tmpdir / "logs"),
                   measured_runtime_file=str(self.tmpdir / "measured.json"))
        cfg, meta = eb.build_config(self.env, args, settings, "gui_unit")
        # profile: custom file's experimental beats saved product; --profile would beat both (tested below)
        self.assertEqual(meta["profile"], "experimental")
        self.assertEqual(cfg["active_profile"], "experimental")
        self.assertTrue(meta["mock"])
        self.assertEqual(cfg["conversation_id"], "gui_unit")
        # default -> profile (experimental): med_I .58, sigma_a .055, drive 3.3, top_k 10, gain 1.05
        self.assertAlmostEqual(cfg["field"]["backends"]["field_real"]["dynamics"]["med_I"], 0.58)
        self.assertAlmostEqual(cfg["field"]["backends"]["field_real"]["dynamics"]["sigma_a"], 0.055)
        self.assertEqual(cfg["field"]["drive_ticks"], 24)
        # custom overrides temperature .9, top_k 12, drive 4.0; then GUI saved
        # overrides sit on top of --config: temp .8, drive 3.6; top_k stays custom 12
        self.assertAlmostEqual(cfg["model"]["temperature"], 0.8)
        self.assertAlmostEqual(cfg["field"]["drive_strength"], 3.6)
        self.assertEqual(cfg["readout"]["top_k"], 12)
        self.assertAlmostEqual(cfg["readout"]["prefix_gain"], 1.05)
        self.assertEqual(meta["knobs"]["temperature"], 0.8)
        self.assertEqual(meta["knobs"]["top_k"], 12)
        self.assertEqual(meta["knobs"]["med_I"], 0.58)
        self.assertEqual(meta["state_dir"], str((self.tmpdir / "state").resolve()))
        self.assertEqual(meta["logs_dir"], str((self.tmpdir / "logs").resolve()))
        self.assertEqual(meta["measured_runtime_file"], str((self.tmpdir / "measured.json").resolve()))
        self.assertEqual(meta["custom_config"], str(custom.resolve()))
        self.assertEqual(meta["product_root"], str(PRODUCT_ROOT.resolve()))
        self.assertEqual(meta["knob_overrides"], {"temperature": 0.8, "drive_strength": 3.6})

    def test_cli_profile_flag_beats_custom_profile(self):
        custom = self.tmpdir / "custom.json"
        args = _ns(mock=True, profile="product", conversation="gui_unit2", config=str(custom))
        cfg, meta = eb.build_config(self.env, args, self._settings("experimental", {"drive_strength": 3.6}), "gui_unit2")
        self.assertEqual(meta["profile"], "product")
        self.assertEqual(cfg["field"]["drive_ticks"], 20)
        # custom knobs still applied on top of the selected profile, then the
        # saved GUI overrides win where they exist
        self.assertEqual(cfg["readout"]["top_k"], 12)
        self.assertAlmostEqual(cfg["field"]["drive_strength"], 3.6)
        self.assertAlmostEqual(cfg["model"]["temperature"], 0.9)
        self.assertAlmostEqual(cfg["field"]["backends"]["field_real"]["dynamics"]["med_I"], 0.5)

    def test_profile_override_ignores_flags_and_custom_profile(self):
        custom = self.tmpdir / "custom.json"
        args = _ns(mock=True, profile="product", conversation="gui_unit3", config=str(custom))
        cfg, meta = eb.build_config(self.env, args, self._settings("experimental", {"med_I": 0.55}),
                                    "gui_unit3", profile_override="experimental")
        self.assertEqual(meta["profile"], "experimental")
        self.assertEqual(cfg["field"]["drive_ticks"], 24)
        self.assertAlmostEqual(cfg["field"]["backends"]["field_real"]["dynamics"]["med_I"], 0.55)
        self.assertEqual(cfg["readout"]["top_k"], 12)  # custom still applies
        self.assertEqual(meta["knob_overrides"], {"med_I": 0.55})

    def test_default_paths_same_as_cli_without_isolation(self):
        args = _ns(conversation="gui_paths_check")
        cfg, meta = eb.build_config(self.env, args, self._settings("product"), "gui_paths_check")
        self.assertFalse(meta["mock"])
        self.assertEqual(meta["profile"], "product")
        self.assertEqual(meta["state_dir"], str((PRODUCT_ROOT / "state").resolve()))
        self.assertEqual(meta["logs_dir"], str((PRODUCT_ROOT / "logs").resolve()))
        self.assertEqual(meta["measured_runtime_file"], str((PRODUCT_ROOT / "config" / "measured_runtime.json").resolve()))
        self.assertEqual(cfg["conversation_id"], "gui_paths_check")
        self.assertEqual(cfg["runtime"]["state_dir"], "state")
        self.assertEqual(cfg["runtime"]["logs_dir"], "logs")
        self.assertEqual(cfg["model"]["path"], r"D:\models\qwen3.5-2b-official")
        # no new conversation dir / no file write happens during config building
        self.assertFalse((PRODUCT_ROOT / "state" / "gui_paths_check").exists())
        self.assertFalse((PRODUCT_ROOT / "logs" / "sessions").exists() and any(
            p.name.startswith("gui_paths_check") for p in (PRODUCT_ROOT / "logs" / "sessions").glob("*")))
        self.assertEqual(_sha(PRODUCT_ROOT / "config" / "default.json"), self.default_sha)
        if self.measured_sha is not None:
            self.assertEqual(_sha(self.measured), self.measured_sha)

    def test_errors_are_chinese_config_errors(self):
        with self.assertRaises(eb.ConfigError):
            eb.build_config(self.env, _ns(mock=True, profile="bogus"), self._settings(), "gui_x")
        with self.assertRaises(eb.ConfigError):
            eb.build_config(self.env, _ns(mock=True, conversation="bad id!"), self._settings(), "bad id!")
        with self.assertRaises(eb.ConfigError):
            eb.build_config(self.env, _ns(mock=True, config=str(self.tmpdir / "nope.json")), self._settings(), "gui_x")
        bad_json = self.tmpdir / "bad.json"
        bad_json.write_text("{oops", encoding="utf-8")
        with self.assertRaises(eb.ConfigError):
            eb.build_config(self.env, _ns(mock=True, config=str(bad_json)), self._settings(), "gui_x")
        with self.assertRaises(eb.ConfigError):
            eb.build_config(self.env, _ns(mock=True), {"profile": "product", "knobs": {"med_I": 9.9}}, "gui_x")

    def test_error_descriptions(self):
        cases = [
            (RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"), "显存不足"),
            (RuntimeError("PARAMETER BUDGET EXCEEDED: conservative total 4,000,000,000 > limit 3,000,000,000"), "参数预算超限"),
            (RuntimeError("chat_turn must run with grad disabled (NoGradRuntime guard)"), "无梯度守卫拦截"),
            (RuntimeError("parameter hash verification FAILED (before=x, after=y)"), "参数哈希校验不一致"),
            (OSError("D:\\models\\qwen3.5-2b-official does not appear to have a file named config.json"), "模型或数据文件"),
            (RuntimeError("Torch not compiled with CUDA enabled"), "GPU / CUDA 不可用"),
            (ValueError("conversation id must match ..."), "会话 id 不合法"),
            (FileNotFoundError("[Errno 2] No such file or directory: 'x'"), "配置或文件路径"),
        ]
        for exc, expect in cases:
            info = eb.describe_error(exc, stage="startup", meta={"model_path": r"D:\models\qwen3.5-2b-official"})
            self.assertIn(expect, info["title"], f"{exc!r} -> {info['title']}")
            self.assertTrue(info["message"])
            self.assertTrue(info["raw"])


class HumanlikeConfigTests(unittest.TestCase):
    """--humanlike flag plumbing / mutual exclusion / tolerant status extraction."""

    @classmethod
    def setUpClass(cls):
        cls.env = eb.import_engine_env(PRODUCT_ROOT)

    def _settings(self):
        return {"schema": 1, "profile": "product", "knobs": {}, "path": "mem"}

    def test_humanlike_flag_sets_config_and_meta(self):
        args = _ns(mock=True, humanlike=True, conversation="gui_hl_unit")
        cfg, meta = eb.build_config(self.env, args, self._settings(), "gui_hl_unit")
        self.assertEqual(meta["mode"], "humanlike")
        self.assertIn("拟人弦 v2", meta["mode_label"])
        self.assertTrue(meta["humanlike"]["enabled"])
        self.assertTrue(meta["humanlike"]["requested"])
        self.assertEqual(meta["humanlike"]["source"], "flag")
        self.assertEqual(meta["humanlike"]["mode"], "humanlike")
        self.assertTrue(cfg["humanlike"]["enabled"])
        self.assertFalse((cfg.get("string_core") or {}).get("enabled", False))
        self.assertTrue(meta["mock"])

    def test_classic_and_string_modes_unchanged(self):
        cfg, meta = eb.build_config(self.env, _ns(mock=True, classic=True), self._settings(), "gui_cls_unit")
        self.assertEqual(meta["mode"], "classic")
        self.assertFalse(meta["humanlike"]["enabled"])
        self.assertEqual(meta["humanlike"]["source"], "none")
        self.assertFalse((cfg.get("humanlike") or {}).get("enabled", False))
        cfg2, meta2 = eb.build_config(self.env, _ns(mock=True, string=True), self._settings(), "gui_str_unit")
        self.assertEqual(meta2["mode"], "string")
        self.assertTrue(meta2["string_core"]["enabled"])
        self.assertFalse(meta2["humanlike"]["enabled"])
        self.assertFalse((cfg2.get("humanlike") or {}).get("enabled", False))

    def test_humanlike_and_string_are_mutually_exclusive(self):
        with self.assertRaises(eb.ConfigError) as cm:
            eb.build_config(self.env, _ns(mock=True, humanlike=True, string=True), self._settings(), "gui_hl_x")
        self.assertIn("互斥", str(cm.exception))
        with self.assertRaises(eb.ConfigError) as cm2:
            eb.build_config(self.env, _ns(mock=True, humanlike=True, classic=True), self._settings(), "gui_hl_y")
        self.assertIn("不能同时", str(cm2.exception))
        info = eb.describe_error(cm.exception, stage="startup")
        self.assertIn("运行模式", info["title"])
        self.assertIn("--string", info["hint"])

    def test_config_enabled_humanlike_without_flag(self):
        # custom --config turning humanlike on should be recognised as source=config
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "hl.json"
            p.write_text(json.dumps({"humanlike": {"enabled": True}}), encoding="utf-8")
            cfg, meta = eb.build_config(self.env, _ns(mock=True, config=str(p)), self._settings(), "gui_hl_cfg")
            self.assertEqual(meta["mode"], "humanlike")
            self.assertEqual(meta["humanlike"]["source"], "config")
            self.assertTrue(cfg["humanlike"]["enabled"])

    def test_extract_humanlike_tolerant_and_record_priority(self):
        state = {"mode": "humanlike", "backend": "humanlike", "humanlike": {
            "enabled": True, "mode": "humanlike", "mode_label": "拟人弦 v2", "prompt_style": "behavior3",
            "recent_turns": 3, "fallback": False, "fallback_reason": None,
            "fast": {"enabled": True, "active": True, "used": True, "n_facts": 2,
                     "facts": ["你叫林见夏。", "你今年33岁。"], "block_present": True, "elapsed_ms": 12.5,
                     "source": "fast_recall", "reason": None},
            "slow_film": {"enabled": True, "available": True, "active": False, "loaded": True, "film_applied": False,
                          "c": 0.42, "z": None, "beta": 0.25, "layers": [12, 16], "elapsed_ms": 3.0, "reason": "mock_no_qwen"},
            "generation": {"temperature": 0.8, "top_p": 0.9, "repetition_penalty": 1.05, "max_new_tokens": 128},
            "elapsed_ms": 21.0,
        }}
        hl = eb.extract_humanlike(state=state)
        self.assertTrue(hl["enabled"])
        self.assertEqual(hl["mode_label"], "拟人弦 v2")
        self.assertEqual(hl["prompt_style"], "behavior3")
        self.assertEqual(hl["fast"]["facts"], ["你叫林见夏。", "你今年33岁。"])
        self.assertEqual(hl["fast"]["n_facts"], 2)
        self.assertEqual(hl["slow_film"]["beta"], 0.25)
        self.assertEqual(hl["slow_film"]["reason"], "mock_no_qwen")
        self.assertEqual(hl["generation"]["max_new_tokens"], 128)
        self.assertTrue(eb.humanlike_enabled(state))
        self.assertEqual(eb.mode_kind(state=state), "humanlike")
        # record details win over state for per-turn facts/fallback
        record = {"mode": "humanlike", "backend": "humanlike", "humanlike": {
            "fast": {"used": True, "facts": ["你叫林见夏。"], "n_facts": 1},
            "slow_film": {"film_applied": True, "c": 0.5, "reason": None},
            "fallback": True, "fallback_reason": "tone_error:x", "elapsed_ms": 33.0}}
        hl2 = eb.extract_humanlike(state=state, record=record)
        self.assertEqual(hl2["fast"]["facts"], ["你叫林见夏。"])
        self.assertEqual(hl2["fast"]["n_facts"], 1)
        self.assertTrue(hl2["slow_film"]["film_applied"])
        self.assertTrue(hl2["fallback"])
        self.assertEqual(hl2["fallback_reason"], "tone_error:x")
        self.assertAlmostEqual(hl2["elapsed_ms"], 33.0)
        # an engine that ignored humanlike must not be reported active
        silent = {"humanlike": {"enabled": False}, "string_core": {"enabled": False}, "backend": "field_real"}
        self.assertFalse(eb.humanlike_enabled(silent, {"humanlike": {"enabled": False}}))
        self.assertEqual(eb.mode_kind(state=silent, meta={"mode": "humanlike", "humanlike": {"enabled": True}}), "classic")
        # old string mode still detected when humanlike is off
        self.assertEqual(eb.mode_kind(state={"string_core": {"enabled": True}, "backend": "string"}), "string")
        # missing fast fields do not crash
        hl3 = eb.extract_humanlike(state={"humanlike": {"enabled": True}})
        self.assertTrue(hl3["enabled"])
        self.assertEqual(hl3["fast"], {})
        self.assertFalse(hl3["fallback"])


class RealtimeConfigTests(unittest.TestCase):
    """--humanlike-realtime plumbing: implies humanlike, pure-string meta, conflicts, loop extraction."""

    @classmethod
    def setUpClass(cls):
        cls.env = eb.import_engine_env(PRODUCT_ROOT)

    def _settings(self):
        return {"schema": 1, "profile": "product", "knobs": {}, "path": "mem"}

    def test_realtime_flag_implies_humanlike_and_defaults(self):
        args = _ns(mock=True, humanlike_realtime=True, conversation="gui_rt_unit")
        cfg, meta = eb.build_config(self.env, args, self._settings(), "gui_rt_unit")
        self.assertEqual(meta["mode"], "humanlike")
        self.assertIn("实时", meta["mode_label"])
        self.assertTrue(meta["realtime"]["enabled"])
        self.assertTrue(meta["realtime"]["requested"])
        self.assertEqual(meta["realtime"]["source"], "flag")
        self.assertEqual(meta["realtime"]["context_mode"], "pure_string")
        self.assertIs(meta["realtime"]["raw_history_in_prompt"], False)
        self.assertTrue(meta["humanlike"]["enabled"])
        self.assertEqual(meta["humanlike"]["variant"], "realtime_pure_string")
        self.assertEqual(meta["humanlike"]["context_mode"], "pure_string")
        self.assertIs(meta["humanlike"]["raw_history_in_prompt"], False)
        self.assertTrue(cfg["humanlike"]["enabled"])
        self.assertTrue(cfg["humanlike"]["realtime"]["enabled"])
        self.assertEqual(meta["realtime"]["tick_ms"], 500)
        self.assertEqual(meta["realtime"]["top_k"], 2)
        self.assertEqual(meta["realtime"]["field_weight"], 3.0)
        self.assertEqual(meta["realtime"]["slow_mod_scale"], 1.0)
        self.assertEqual(meta["realtime"]["slow_tone_gain"], 0.2)
        self.assertEqual(meta["humanlike"]["realtime"]["enabled"], True)

    def test_realtime_overrides_in_meta(self):
        args = _ns(mock=True, humanlike=True, humanlike_realtime=True,
                   realtime_tick_ms=300, realtime_top_k=4, realtime_field_weight=1.5,
                   realtime_slow_mod_scale=0.5, realtime_slow_tone_gain=0.0)
        cfg, meta = eb.build_config(self.env, args, self._settings(), "gui_rt_over")
        self.assertEqual(meta["realtime"]["tick_ms"], 300)
        self.assertEqual(meta["realtime"]["top_k"], 4)
        self.assertEqual(meta["realtime"]["field_weight"], 1.5)
        self.assertEqual(meta["realtime"]["slow_mod_scale"], 0.5)
        self.assertEqual(meta["realtime"]["slow_tone_gain"], 0.0)

    def test_realtime_conflicts(self):
        cases = [
            (dict(humanlike_realtime=True, string=True), "互斥"),
            (dict(humanlike_realtime=True, classic=True), "不能同时"),
            (dict(humanlike_realtime=True, humanlike_hybrid=True), "不能同时"),
        ]
        for kw, needle in cases:
            with self.assertRaises(eb.ConfigError) as cm:
                eb.build_config(self.env, _ns(mock=True, **kw), self._settings(), "gui_rt_bad")
            self.assertIn(needle, str(cm.exception), kw)
            info = eb.describe_error(cm.exception, stage="startup")
            self.assertIn("运行模式", info["title"])

    def test_hybrid_flag_forces_realtime_off(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rt_on.json"
            p.write_text(json.dumps({"humanlike": {"enabled": True, "realtime": {"enabled": True}}}), encoding="utf-8")
            cfg, meta = eb.build_config(self.env, _ns(mock=True, humanlike_hybrid=True, config=str(p)),
                                        self._settings(), "gui_rt_hybrid")
            self.assertFalse(meta["realtime"]["enabled"])
            self.assertTrue(meta["realtime"]["forced_hybrid"])
            self.assertEqual(meta["humanlike"]["variant"], "hybrid_raw_turns")
            self.assertEqual(meta["humanlike"]["context_mode"], "raw_recent_turns")
            self.assertTrue(cfg["humanlike"]["enabled"])
            self.assertFalse(cfg["humanlike"]["realtime"]["enabled"])

    def test_extract_realtime_fallback_and_hybrid(self):
        # realtime fallback must be explicit (never silently treated as active coupled runtime)
        fb = {"humanlike": {"enabled": True, "variant": "realtime_pure_string", "raw_history_in_prompt": False,
                            "realtime": {"enabled": True, "active": False, "fallback": True,
                                         "fallback_reason": "realtime_fallback:missing_coupled",
                                         "raw_history_in_prompt": False, "recent_turns_used": 0,
                                         "context_mode": "pure_string", "slow": None, "fast": None}}}
        rt = eb.extract_realtime(state=fb)
        self.assertTrue(rt["enabled"])
        self.assertTrue(rt["fallback"])
        self.assertIn("realtime_fallback", rt["fallback_reason"])
        self.assertIs(rt["raw_history_in_prompt"], False)
        self.assertTrue(eb.realtime_enabled(state=fb))
        # hybrid: humanlike without realtime / enabled false -> not realtime
        self.assertFalse(eb.extract_realtime(state={"humanlike": {"enabled": True, "variant": "hybrid_raw_turns"}})["enabled"])
        self.assertFalse(eb.extract_realtime(state={"humanlike": {"enabled": True, "realtime": {"enabled": False}}})["enabled"])
        # meta-only (before engine ready) counts as requested
        self.assertTrue(eb.realtime_enabled(meta={"realtime": {"enabled": True, "requested": True}}))

    def test_extract_realtime_and_loop_fields(self):
        state = {"context": {"raw_history_in_prompt": False}, "humanlike": {
            "enabled": True, "variant": "realtime_pure_string", "context_mode": "pure_string",
            "raw_history_in_prompt": False, "recent_turns_used": 0,
            "realtime": {
                "enabled": True, "active": True, "fallback": False, "raw_history_in_prompt": False,
                "recent_turns_used": 0, "context_mode": "pure_string", "tick_interval_ms": 500,
                "ticks": {"total": 7, "cue": 2, "quiet": 3, "med": 2, "idle_total": 7, "last_mode": "quiet", "last_n": 1},
                "fast": {"energy": 0.12, "a_mean": 0.2, "a_std": 0.05, "a_top": 0.4, "trigger": 0.3,
                         "trigger_eff": 0.33, "swaps": 2, "n_ticks": 7, "field_t": 7},
                "slow": {"state_norm": 2.1, "energy": 0.7, "change": 0.01, "p_med": 0.5,
                         "slow_mod": [1.02, 0.98, 0.5, 1.0, 0.03, 0.01],
                         "slow_mod_named": {"gain_a": 1.02, "noise_amp": 0.98, "med_I": 0.5,
                                            "attention_temp": 1.0, "swap_rate": 0.03, "trigger_bias": 0.01},
                         "tone_gain": 0.2, "tone_signal": 0.3, "beta_base": 0.25, "beta_eff": 0.265,
                         "c": None, "z": None},
                "gate": {"passed": True, "used": True, "selected_facts": ["用户叫林见夏。"],
                         "facts": ["用户叫林见夏。"], "block_present": True, "gate": 0.8,
                         "field_signal": 0.4, "top_k": 2, "field_weight": 3.0, "reason": "ok"},
                "coupled": {"loaded": True, "loaded_from_disk": False, "persisted": True, "ticks_restored": 0},
                "loop": {"closed_loop": True, "user_msgs": 1, "assistant_msgs": 1, "user_msgs_fed": 1,
                         "assistant_msgs_fed": 1, "turns_fed": 1, "feedback_events": 2, "f2s_applied": 2,
                         "s2f_applied": 7, "last_mod": [1.0] * 6, "last_trigger": 0.31,
                         "ticks_since_last_msg": 4, "n_ticks": 7,
                         "fast_to_slow": {"trigger": 0.3, "trigger_eff": 0.33, "swaps": 2, "swaps_delta": 1,
                                          "slow_delta": 0.02, "applied_count": 2, "last_role": "assistant"},
                         "slow_to_fast": {"slow_mod": [1.0] * 6, "applied_every_tick": True, "applied_count": 7}},
                "feedback": {"fast_to_slow": {"trigger": 0.3, "trigger_eff": 0.33, "swaps": 2, "swaps_delta": 1,
                                              "slow_delta": 0.02, "applied_count": 2, "last_role": "assistant"},
                             "slow_to_fast": {"slow_mod": [1.0] * 6, "applied_every_tick": True, "applied_count": 7}},
            }}}
        rt = eb.extract_realtime(state=state)
        self.assertTrue(rt["enabled"])
        self.assertIs(rt["raw_history_in_prompt"], False)
        self.assertEqual(rt["ticks"]["total"], 7)
        self.assertAlmostEqual(rt["fast"]["energy"], 0.12)
        self.assertAlmostEqual(rt["slow"]["state_norm"], 2.1)
        self.assertTrue(rt["gate"]["passed"])
        self.assertTrue(rt["coupled"]["loaded"])
        loop = eb.extract_loop(rt)
        self.assertTrue(loop["closed_loop"])
        self.assertEqual(loop["assistant_msgs_fed"], 1)
        self.assertEqual(loop["user_msgs_fed"], 1)
        self.assertEqual(loop["feedback_events"], 2)
        self.assertEqual(loop["f2s_applied"], 2)
        self.assertEqual(loop["s2f_applied"], 7)
        self.assertAlmostEqual(loop["fast_to_slow"]["slow_delta"], 0.02)
        self.assertEqual(loop["fast_to_slow"]["last_role"], "assistant")
        self.assertEqual(loop["slow_to_fast"]["applied_count"], 7)
        self.assertAlmostEqual(loop["beta_eff"], 0.265)
        self.assertAlmostEqual(loop["slow_tone_gain"], 0.2)
        self.assertAlmostEqual(loop["slow_tone_signal"], 0.3)
        # missing fields never raise
        rt_empty = eb.extract_realtime(state={"humanlike": {"enabled": True, "realtime": {"enabled": True}}})
        self.assertEqual(rt_empty["fast"], {})
        self.assertEqual(eb.extract_loop(rt_empty)["closed_loop"], None)

    def test_self_talk_flags_meta_and_extract(self):
        args = _ns(mock=True, humanlike=True, humanlike_realtime=True,
                   self_talk_mode="both", self_talk_min_interval=4.0,
                   self_talk_proactive_prob=0.8, self_talk_trigger_boost=2.0,
                   self_talk_max_per_minute=3)
        cfg, meta = eb.build_config(self.env, args, self._settings(), "gui_st_unit")
        stm = meta.get("self_talk") or {}
        self.assertEqual(stm.get("mode"), "both")
        self.assertEqual(stm.get("min_interval"), 4.0)
        self.assertEqual(stm.get("proactive_prob"), 0.8)
        self.assertEqual(stm.get("trigger_boost"), 2.0)
        self.assertEqual(stm.get("max_per_minute"), 3)
        self.assertTrue(stm.get("enabled"))
        self.assertEqual(meta["humanlike"]["self_talk"]["mode"], "both")
        # tick result: due=true + last_event candidate + events (cumulative) -> due must win
        tick_res = {"performed": True, "self_talk": {
            "due": True, "candidate": True, "p_speak_raw": 0.35676, "p_speak_eff": 0.14575,
            "candidates": [{"tick": 1, "candidate": True}],
            "events": [{"tick": 1, "candidate": True}, {"tick": 2, "candidate": False}],
            "last_event": {"tick": 1, "candidate": True}, "last_candidate": {"tick": 1},
        }}
        st_tick = eb.extract_self_talk(tick=tick_res)
        self.assertTrue(st_tick["due"])
        self.assertAlmostEqual(st_tick["p_speak_raw"], 0.35676)
        self.assertAlmostEqual(st_tick["p_speak_eff"], 0.14575)
        self.assertEqual(len(st_tick["candidates"]), 1)
        # state after a generated self-talk: counts + last_text + last_record
        state = {"self_talk": {
            "enabled": True, "mode": "both", "proactive_prob": 1.0, "min_interval_s": 1.5,
            "trigger_boost": 2.0, "due": False, "candidate": True,
            "candidates": [{"tick": 1, "candidate": True}], "events": [],
            "count": 1, "inner_count": 1, "chat_count": 1, "self_msgs_fed": 1,
            "p_speak_raw": 0.35676, "p_speak_eff": 0.14575,
            "last_text": "[独白 mock] 心里有点安静。", "last_at": "2026-12-19T19:00:01+08:00",
            "last_record": {"ts": "2026-12-19T19:00:01+08:00", "proactive": True, "mock": True},
            "next_allowed_at": None, "cooldown_s": None,
        }, "humanlike": {"realtime": {"loop": {"self_msgs_fed": 1, "self_msgs": 1, "assistant_msgs_fed": 0}}}}
        st = eb.extract_self_talk(state=state, tick={"self_talk": {"due": False, "candidate": False}})
        self.assertTrue(st["enabled"])
        self.assertEqual(st["mode"], "both")
        self.assertFalse(st["due"])
        self.assertEqual(st["total_count"], 1)
        self.assertEqual(st["inner_count"], 1)
        self.assertEqual(st["proactive_count"], 1)
        self.assertEqual(st["self_msgs_fed"], 1)
        self.assertEqual(len(st["recent"]), 1)
        self.assertIn("[独白 mock]", st["recent"][0]["text"])
        self.assertTrue(st["recent"][0]["proactive"])
        self.assertTrue(st["recent"][0]["mock"])
        self.assertIsInstance(st["recent"][0]["ts"], float)
        loop = eb.extract_loop(eb.extract_realtime(state=state))
        self.assertEqual(loop["self_msgs_fed"], 1)
        self.assertEqual(loop["assistant_msgs_fed"], 0)

    def test_self_talk_mode_off(self):
        args = _ns(mock=True, humanlike=True, humanlike_realtime=True, self_talk_mode="off")
        cfg, meta = eb.build_config(self.env, args, self._settings(), "gui_st_off")
        self.assertEqual(meta["self_talk"]["mode"], "off")
        self.assertFalse(meta["self_talk"]["enabled"])
        st = eb.extract_self_talk(state={"self_talk": {"enabled": True, "mode": "off", "count": 0}},
                                  tick={"self_talk": {"due": False}})
        self.assertFalse(st["enabled"])
        self.assertEqual(st["mode"], "off")
        self.assertEqual(st["recent"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
