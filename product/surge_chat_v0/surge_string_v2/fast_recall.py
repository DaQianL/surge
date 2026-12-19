"""SurgeChat v2 — fast recall runtime adapter (exp30 F1d field recall + gold-free template facts).

Pure CPU; no Qwen weights loaded (only the tokenizer from the local model directory, or a configured
tokenizer path); no experiments/ path dependency at runtime (vendored fast_field_p1 + p2_head +
int8-quantized token embedding subset + F1d checkpoint under assets/fast/).
No test/eval gold, no eval-gold conflict wordlist: every fact is derived from the *user's own history*
messages (explicit patterns + F1d node salience for ranking); if nothing is supported, block is "".

Public API:
    fr = FastRecall(assets_dir=None, device="cpu", enabled=True)
    out = fr.recall(history=[{"role":"user","content":...}, ...] or [{"user":..., "assistant":...}],
                    current="...", system_prompt="", recent_turns=4)
    -> {"block": str, "facts": list[dict], "diagnostics": dict, "ok": bool, "latency_ms": float,
        "used": bool, "enabled": bool}

Design notes:
- history -> exp30-style field item: tokenizer -> token_layout (turn/role/age) -> unique token nodes
  (tok/count/age_min/role/first_pos/turn_mask) + current tokens as cue (same convention as exp30
  build_field_items / ms_context_v2.token_layout; only own history is read, never any eval/test data).
- P2 old-field features (12-d) from FastFieldP1 (P1Config seed=0, swap_p0=0, med_I=0.6, sigma_a=0.05)
  -> F1d recall head (P2RecallHead, frozen) -> per-node effective gate + bundle weight; node salience
  is used to rank topic/preference/plan candidates and reported in diagnostics.
- Facts are template-first (v5-style), gold-free: explicit user statements (name/age/city/preference/
  plan/topic/relation/pet) + F1d salience for ranking; max 3 short facts; no raw tokens.
- Safe fallbacks: enabled=False -> always empty; missing assets/tokenizer -> lexical-only rules (still
  returns facts); any exception -> block="", facts=[], ok=False, diagnostics.error.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Optional

VERSION = "surge-fast-recall-v2.1"
ASSET_SUBDIR = Path("surge_string_v2") / "assets" / "fast"
DEFAULT_TOKENIZER = r"D:\models\qwen3.5-2b-official"

# External generic concern lexicon (general Chinese life/emotion topics; NOT derived from eval gold).
CONCERN_LEXICON = [
    "焦虑", "紧张", "压力", "孤独", "孤单", "失眠", "睡不着", "难过", "伤心", "痛苦", "烦躁", "烦恼",
    "迷茫", "无助", "自卑", "担心", "害怕", "抑郁", "情绪低落", "心情不好", "崩溃", "心累", "疲惫",
    "工作", "上班", "加班", "同事", "领导", "老板", "辞职", "失业", "考试", "学习", "论文", "毕业",
    "孩子", "父母", "妈妈", "爸爸", "家庭", "婚姻", "结婚", "离婚", "分手", "恋爱", "男朋友", "女朋友",
    "朋友", "健康", "生病", "减肥", "睡眠", "钱", "房贷", "房租", "搬家", "未来", "规划", "选择",
]
CITIES = {
    "北京", "上海", "广州", "深圳", "杭州", "成都", "重庆", "南京", "武汉", "西安", "苏州", "天津", "长沙",
    "郑州", "青岛", "厦门", "昆明", "合肥", "福州", "济南", "大连", "沈阳", "哈尔滨", "长春", "石家庄",
    "太原", "南昌", "贵阳", "南宁", "海口", "兰州", "银川", "西宁", "乌鲁木齐", "拉萨", "呼和浩特",
    "无锡", "宁波", "佛山", "东莞", "珠海", "三亚", "丽江", "桂林", "洛阳", "扬州", "绍兴", "温州",
    "泉州", "烟台", "唐山", "徐州", "常州", "南通", "嘉兴", "金华", "台州", "中山", "惠州", "江门",
    "湛江", "汕头", "潮州", "绵阳", "德阳", "乐山", "宜宾", "遵义", "大理", "柳州", "莆田", "漳州",
    "九江", "赣州", "芜湖", "蚌埠", "安庆", "宜昌", "襄阳", "荆州", "株洲", "湘潭", "衡阳", "岳阳",
    "常德", "淄博", "枣庄", "东营", "潍坊", "济宁", "泰安", "威海", "临沂", "德州", "聊城", "邯郸",
    "保定", "沧州", "廊坊", "大同", "运城", "临汾", "包头", "鄂尔多斯", "吉林", "大庆", "牡丹江",
}
STOP_GENERIC = {
    "什么", "啥", "名字", "一声", "这个", "那个", "自己", "我们", "你们", "他们", "大家", "一个人",
    "事情", "东西", "时候", "时间", "问题", "烦恼", "心情", "感觉", "觉得", "知道", "记得", "希望",
    "想要", "需要", "应该", "可以", "可能", "其实", "真的", "一直", "总是", "开始", "然后", "之后",
    "之前", "以后", "当然", "虽然", "而且", "或者", "还是", "就是", "已经", "也许", "大概", "必须",
    "非常", "特别", "比较", "更加", "最好", "一起", "一样", "一定", "关于", "对于", "为了", "的话",
    "方面", "地方", "今天", "明天", "昨天", "还有", "以及", "不是", "不能", "不要", "不会", "有点",
    "有些", "很多", "更多", "更好", "了解", "关心", "关注", "陪伴", "聊天", "对话", "感受", "状态",
    "心里", "内心", "回答", "建议", "尝试", "面对", "接受", "调整", "改变", "帮助", "支持", "鼓励",
    "解决", "处理", "表达", "交流", "沟通", "建立", "寻找", "保持", "学会", "发现", "看到", "听到",
    "想到", "感到", "认为", "告诉", "分享", "说说", "聊聊", "问问", "想想", "试试", "看看", "听听",
}
NAME_VERB_PRIORITY = [("我叫", 6), ("我的名字是", 6), ("我的名字叫", 6), ("名字是", 3), ("名字叫", 3),
                      ("叫我", 2), ("称呼我为", 2), ("称呼我", 2)]
REL_WORDS = ["男朋友", "女朋友", "男友", "女友", "老公", "丈夫", "老婆", "妻子", "对象", "孩子", "女儿", "儿子"]
PET_WORDS = ["猫", "狗", "宠物", "兔子", "仓鼠", "鹦鹉"]
_REF = re.compile(r"不记得|没有记忆|无法直接|无法知道|没有收到|记不清|没记住")


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s or ""))


def _strip_tail(s: str) -> str:
    s = s.strip()
    s = re.sub(r"[，。！？；、,.!?;:\s]+$", "", s)
    s = re.sub(r"(?:吧|啊|呀|呢|哦|嘛|哈|啦|了|的|哈|嗯)+$", "", s)
    s = re.sub(r"(?:平时|最近|其实|真的|一直|总是|然后|但是|不过|所以|因为|还有|和|跟|也)+$", "", s)
    return s.strip()


def _clean_value(v: str, max_len: int = 14) -> str:
    v = _strip_tail(str(v or "").strip())
    v = re.sub(r"^(?:一个|一份|一次|一些|个|份|次|进行|参加)", "", v) if len(v) > 4 else v
    v = v.strip("“”\"'‘’《》【】()（）")
    return v[:max_len].strip()


class _EmbTable:
    """Runtime int8-quantized token embedding table (unknown token -> row 0, same as exp30)."""

    def __init__(self, ids, q, scale):
        import numpy as np
        self.ids = np.asarray(ids, dtype=np.int64)
        self.q = q
        self.scale = np.asarray(scale, dtype=np.float32)
        self.id2row = {int(t): i for i, t in enumerate(self.ids.tolist())}

    def lookup(self, toks):
        import numpy as np
        toks = np.asarray(toks, dtype=np.int64)
        rows = np.asarray([self.id2row.get(int(t), 0) for t in toks.tolist()], dtype=np.int64)
        return self.q[rows].astype(np.float32) * self.scale[rows, None]


class FastRecall:
    """Fast recall adapter: F1d field recall + gold-free template fact extraction (CPU only)."""

    def __init__(self, assets_dir: Optional[str] = None, device: str = "cpu", enabled: bool = True,
                 tokenizer_path: Optional[str] = None):
        self.enabled = bool(enabled)
        self.device = "cpu"  # pure CPU by contract (never touches Qwen/GPU)
        self.assets_dir = Path(assets_dir) if assets_dir else (Path(__file__).resolve().parent / "assets" / "fast")
        self.tokenizer_path = tokenizer_path or os.environ.get("SURGE_FAST_TOKENIZER") or DEFAULT_TOKENIZER
        self.backend = "disabled" if not self.enabled else "lexical"
        self.init_error: Optional[str] = None
        self.load_ms = 0.0
        self._tok = None
        self._emb = None
        self._model = None
        self._mean = None
        self._std = None
        self._gain = 3.0
        self._torch = None
        self._np = None
        self._feat_cls = None
        self._field_mod = None
        if not self.enabled:
            return
        t0 = _now_ms()
        try:
            self._load_backend()
            self.backend = "f1d+lexical"
        except Exception as e:  # safe fallback: lexical-only rules still work
            self.init_error = f"{type(e).__name__}: {e}"
            self.backend = "lexical"
            self._model = None
            self._emb = None
        self.load_ms = round(_now_ms() - t0, 2)

    # ------------------------------------------------------------------ backend loading
    def _load_backend(self) -> None:
        import numpy as np
        import torch
        from transformers import AutoTokenizer
        vendor = self.assets_dir / "vendor"
        if not vendor.exists():
            raise FileNotFoundError(f"vendor dir missing: {vendor}")
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        import p2_head  # type: ignore  # noqa: E402
        import fast_field_p1  # type: ignore  # noqa: E402
        tok_path = self.tokenizer_path
        tok = AutoTokenizer.from_pretrained(tok_path, local_files_only=True, trust_remote_code=True)
        emb_file = self.assets_dir / "fast_tokemb_i8.npz"
        ckpt_file = self.assets_dir / "p2_recall_head_f1d_best.pt"
        if not emb_file.exists() or not ckpt_file.exists():
            raise FileNotFoundError(f"assets missing in {self.assets_dir}: {emb_file.name}/{ckpt_file.name}")
        z = np.load(emb_file, allow_pickle=True)
        ids = z["token_ids"].astype(np.int64)
        q = z["q"]
        scale = z["scale"].astype(np.float32)
        emb_table = _EmbTable(ids, q, scale)
        # dequantized float32 table for the F1d embedding layer (same numbers as exp30 tok_emb within int8 error)
        emb_f32 = q.astype(np.float32) * scale[:, None]
        ck = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        cfg = p2_head.P2HeadConfig(**ck["config"])
        model = p2_head.P2RecallHead(cfg, ids, emb_f32)
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval()
        torch.set_num_threads(1)
        self._torch = torch
        self._np = np
        self._tok = tok
        self._emb = emb_table
        self._model = model
        self._mean = np.asarray(ck["feat_mean"], dtype=np.float32)
        self._std = np.asarray(ck["feat_std"], dtype=np.float32)
        self._gain = float(ck["args"].get("gate_gain", 3.0))
        self._feat_cls = p2_head
        self._field_mod = fast_field_p1

    # ------------------------------------------------------------------ history normalization
    @staticmethod
    def _to_messages(history: Any) -> list[tuple[str, str]]:
        """Accept [{'user','assistant'}], [{'role','content'}], or {'messages':[...]}."""
        msgs: list[tuple[str, str]] = []
        if history is None:
            return msgs
        if isinstance(history, dict):
            history = history.get("messages") or history.get("history") or []
        if not isinstance(history, (list, tuple)):
            return msgs
        for m in history:
            if isinstance(m, dict):
                if "role" in m or "content" in m:
                    role = str(m.get("role") or m.get("speaker") or "user").lower().strip()
                    content = m.get("content")
                    if content is None:
                        content = m.get("text") or m.get("message") or ""
                    if role in ("user", "human", "me", "主人"):
                        r = "user"
                    elif role in ("assistant", "ai", "bot", "system", "model", "bot"):
                        r = "assistant"
                    else:
                        r = "assistant" if role == "system" else "user"
                    if isinstance(content, str) and content.strip():
                        msgs.append((r, content.strip()))
                else:
                    u = m.get("user")
                    a = m.get("assistant")
                    if isinstance(u, str) and u.strip():
                        msgs.append(("user", u.strip()))
                    if isinstance(a, str) and a.strip():
                        msgs.append(("assistant", a.strip()))
            elif isinstance(m, str) and m.strip():
                msgs.append(("user", m.strip()))
        return msgs

    @staticmethod
    def _to_turns(msgs: list[tuple[str, str]], current: str, recent_turns: int) -> list[dict]:
        # drop a trailing duplicate of current if the caller already appended it to history
        if msgs and msgs[-1][0] == "user" and _norm(msgs[-1][1]) == _norm(current):
            msgs = msgs[:-1]
        turns: list[dict] = []
        pending_user: Optional[str] = None
        for role, content in msgs:
            if role == "user":
                if pending_user:
                    turns.append({"user": pending_user, "assistant": ""})
                pending_user = content
            else:
                turns.append({"user": pending_user or "", "assistant": content})
                pending_user = None
        if pending_user:
            turns.append({"user": pending_user, "assistant": ""})
        n = max(1, int(recent_turns or 4))
        return turns[-n:]

    # ------------------------------------------------------------------ exp30-style field item
    def _build_item(self, turns: list[dict], current: str) -> dict:
        np = self._np
        tok = self._tok
        mem_ids: list[int] = []
        mem_age: list[int] = []
        mem_user: list[float] = []
        mem_span: list[tuple[int, str, int, int]] = []
        H = len(turns)
        for ti, turn in enumerate(turns):
            age = H - 1 - ti
            for role in ("user", "assistant"):
                text = str(turn.get(role) or "")
                if not text:
                    continue
                ids = tok.encode(text, add_special_tokens=False)
                for tid in ids:
                    mem_ids.append(int(tid))
                    mem_age.append(int(age))
                    mem_user.append(1.0 if role == "user" else 0.0)
                    mem_span.append((ti, role, 0, 0))
        if len(mem_ids) > 384:
            mem_ids = mem_ids[-384:]
            mem_age = mem_age[-384:]
            mem_user = mem_user[-384:]
            mem_span = mem_span[-384:]
        M0 = len(mem_ids)
        n_turns = max(1, H)
        groups: dict[int, list[int]] = {}
        for j, tid in enumerate(mem_ids):
            groups.setdefault(int(tid), []).append(j)
        nodes = []
        for tid, occ in groups.items():
            tm = np.zeros(n_turns, dtype=np.uint8)
            for ti in sorted(set(int(mem_span[j][0]) for j in occ)):
                if 0 <= ti < n_turns:
                    tm[ti] = 1
            ages = [float(mem_age[j]) for j in occ]
            nodes.append({
                "tok": int(tid), "count": float(len(occ)), "age_min": float(min(ages)), "age_mean": float(sum(ages) / len(ages)),
                "role": float(sum(mem_user[j] for j in occ) / len(occ)), "first_pos": float(min(occ) / max(1, M0 - 1)), "tm": tm,
            })
        tok_ids = np.asarray([n["tok"] for n in nodes], dtype=np.int64)
        tm_arr = np.stack([n["tm"] for n in nodes], axis=0) if nodes else np.zeros((0, n_turns), dtype=np.uint8)
        # cue = distinct content token ids of current message (same spirit as exp30 raw_to_item cue)
        eos = {int(getattr(tok, "eos_token_id", -1) or -1), int(getattr(tok, "pad_token_id", -1) or -1)}
        cue: list[int] = []
        seen = set()
        for tid in tok.encode(current or "", add_special_tokens=False):
            tid = int(tid)
            if tid in eos or tid in seen:
                continue
            s = tok.decode([tid]).strip()
            if not s or not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", s):
                continue
            seen.add(tid)
            cue.append(tid)
            if len(cue) >= 48:
                break
        zeros = np.zeros(len(nodes), dtype=np.float32)
        item = {
            "id": "runtime", "tok": tok_ids,
            "age": np.asarray([n["age_min"] for n in nodes], dtype=np.float32),
            "age_mean": np.asarray([n["age_mean"] for n in nodes], dtype=np.float32),
            "role": np.asarray([n["role"] for n in nodes], dtype=np.float32),
            "count": np.asarray([n["count"] for n in nodes], dtype=np.float32),
            "pos": zeros.copy(), "fact": zeros.copy(), "rel": zeros.copy(), "old": zeros.copy(),
            "first_pos": np.asarray([n["first_pos"] for n in nodes], dtype=np.float32),
            "turn_mask": tm_arr, "n_turns": n_turns,
            "cue": np.asarray(cue, dtype=np.int64),
        }
        return item

    def _extract_features(self, item: dict):
        """P2 old-field features (12-d) exactly as exp30 p2_features.extract_one."""
        np, torch = self._np, self._torch
        P1Config = self._field_mod.P1Config
        FastFieldP1 = self._field_mod.FastFieldP1
        hist_tok = np.asarray(item["tok"], dtype=np.int64)
        cue_ids = np.asarray(item["cue"], dtype=np.int64)
        hist_set = set(int(t) for t in hist_tok.tolist())
        extra = [int(t) for t in cue_ids.tolist() if int(t) not in hist_set]
        extra = list(dict.fromkeys(extra))
        tok = np.concatenate([hist_tok, np.asarray(extra, dtype=np.int64)]) if extra else hist_tok
        M = len(tok)
        H = len(hist_tok)
        age = np.concatenate([item["age"], np.zeros(len(extra))]) if extra else item["age"]
        role = np.concatenate([item["role"], np.full(len(extra), 0.5)]) if extra else item["role"]
        count = np.concatenate([item["count"], np.zeros(len(extra))]) if extra else item["count"]
        first_pos = np.concatenate([item["first_pos"], np.ones(len(extra))]) if extra else item["first_pos"]
        tm = item["turn_mask"]
        if len(extra):
            tm2 = np.zeros((M, tm.shape[1]), dtype=np.uint8)
            tm2[:H] = tm
            tm = tm2
        labels = {k: np.concatenate([item[k], np.zeros(len(extra))]) if extra else item[k] for k in ("pos", "fact", "rel", "old")}
        cue_set = set(int(x) for x in cue_ids.tolist())
        labels["is_cue"] = np.asarray([1.0 if int(t) in cue_set else 0.0 for t in tok.tolist()], dtype=np.float64)
        E = self._emb.lookup(tok)
        cfg = P1Config(seed=0, swap_p0=0.0, med_I=0.6, sigma_a=0.05)
        f = FastFieldP1(self._emb, tok, [str(int(t)) for t in tok.tolist()], E=E, labels=labels, age=age, role=role, count=count,
                        first_pos=first_pos, turn_mask=tm, C0=None, cfg=cfg, seed=0)
        f.drive_history(ticks=10, spacing=1, meditation=True, strength=3.0, record=False)
        cm = f.drive_cue(np.asarray(cue_ids, dtype=np.int64), ticks=8, meditation=True, strength=3.0, record=True)
        fe = f.features(cm)
        X = np.stack([fe["a"], fe["s"], fe["match"], fe["assoc"], fe["attn"], fe["recency"], fe["age"], fe["role"],
                      fe["count"], fe["med_gain"], f.first_pos, fe["match"]], axis=-1).astype(np.float32)
        return X, tok

    def _run_f1d(self, X, tok_ids):
        np, torch = self._np, self._torch
        mean, std = self._mean, self._std
        xn = np.clip((X - mean) / std, -10.0, 10.0).astype(np.float32)
        x_t = torch.from_numpy(xn[None].copy())
        tok_t = torch.from_numpy(np.asarray(tok_ids, dtype=np.int64)[None].copy())
        mask = torch.ones_like(tok_t, dtype=torch.bool)
        cue_ids = np.asarray([int(t) for t in self._cur_item["cue"].tolist()[:32]], dtype=np.int64) if getattr(self, "_cur_item", None) is not None else np.zeros(0, dtype=np.int64)
        if len(cue_ids) == 0:
            cue_t = torch.zeros((1, 1), dtype=torch.long); cue_mask = torch.zeros((1, 1), dtype=torch.bool)
        else:
            cue_t = torch.from_numpy(cue_ids[None].copy()); cue_mask = torch.ones_like(cue_t, dtype=torch.bool)
        with torch.no_grad():
            out = self._model(x_t, tok_t, mask, cue=cue_t, cue_mask=cue_mask, gain=self._gain)
        eff = out["effective_gate"][0].cpu().numpy().astype(float)
        bm = out["bm"][0].cpu().numpy().astype(float)
        raw = out["raw_p"][0].cpu().numpy().astype(float)
        return eff, bm, raw

    # ------------------------------------------------------------------ fact extraction (gold-free)
    def _decode_tokens(self, tok_ids) -> list[str]:
        return [str(self._tok.decode([int(t)])).strip() for t in tok_ids.tolist()]

    def _node_salience(self, text: str, item: dict, eff, bm) -> float:
        """Mean F1d effective gate of history nodes whose decoded token is a substring of text."""
        if item is None or eff is None or not text:
            return 0.0
        try:
            strs = self._decode_tokens(item["tok"])
        except Exception:
            return 0.0
        vals = [float(eff[j]) for j, s in enumerate(strs) if s and (s in text or text in s) and len(s) >= 1]
        return float(sum(vals) / len(vals)) if vals else 0.0

    def _extract_facts(self, turns: list[dict], current: str, item: Optional[dict], eff, bm) -> tuple[list[dict], list[str], list[str]]:
        user_msgs = [str(t.get("user") or "") for t in turns if str(t.get("user") or "").strip()]
        asst_msgs = [str(t.get("assistant") or "") for t in turns if str(t.get("assistant") or "").strip()]
        user_text = "\n".join(user_msgs)
        current = current or ""
        intents: list[str] = []
        if re.search(r"多大|几岁|多少岁|年龄|岁数|年纪", current):
            intents.append("age")
        if re.search(r"我叫什么|我的名字|我名字|我叫啥|我是谁|怎么称呼我|称呼我|叫我什么|我该怎么叫", current):
            intents.append("name")
        if re.search(r"孩子叫什么|孩子叫|女儿叫什么|儿子叫什么|宝宝叫什么|宠物叫什么|猫叫什么|狗叫什么|我家.*叫", current):
            intents.append("relation")
        if re.search(r"哪里人|哪个城市|哪座城市|哪里的|住在哪|住哪|家在|来自哪|籍贯|哪个地方", current):
            intents.append("city")
        if re.search(r"喜欢|爱好|爱喝|爱吃|爱看|爱听|爱玩|口味|喝什么|吃什么|看什么|听什么", current):
            intents.append("pref")
        if re.search(r"计划|打算|安排|准备|周末.*(做|干|去)|假期|明天.*(做|干|去)|想去|要去|忙什么|在忙", current):
            intents.append("plan")
        if re.search(r"烦恼|困扰|焦虑|心事|不开心|难过|烦|压力|心情|为什么.*烦|最近.*(怎么样|如何|在忙什么)", current):
            intents.append("topic")
        if re.search(r"男朋友|女朋友|对象|老公|老婆|丈夫|妻子|恋爱|结婚|有没有.*朋友|有.*朋友吗", current):
            intents.append("relation")
        personal_cue = bool(re.search(
            r"记得|还记|关于我|我的|你记|了解我|我是谁|还记得|"
            r"我(?:叫|今年|多大|几岁|喜欢|是哪里|哪里人|住在|家在|有|养|平时|最近|计划|打算|准备|想去|在忙|的)",
            current)) or bool(intents)

        facts: list[dict] = []
        seen_text = set()

        def add(ftype: str, text: str, value: str, source: str, sal: float = 0.0, prio: int = 0):
            text = text.strip()
            if not text or text in seen_text:
                return
            seen_text.add(text)
            facts.append({"type": ftype, "text": text, "value": str(value), "source": source, "salience": round(float(sal), 3), "prio": int(prio)})

        # ---- age ----
        age_val = None
        for m in re.finditer(r"(?:我|本人)?(?:今年|现在|已经|都)?\s*(\d{1,2})\s*岁", user_text):
            n = int(m.group(1))
            if 10 <= n <= 99:
                age_val = n
        for m in re.finditer(r"(?:年龄|岁数|今年)\s*(\d{1,2})", user_text):
            n = int(m.group(1))
            if 10 <= n <= 99:
                age_val = n
        if age_val is not None:
            add("age", f"用户今年{age_val}岁。", str(age_val), "regex_age", self._node_salience(str(age_val), item, eff, bm), 10)
        # ---- name ----
        name_cands: list[tuple[int, int, str]] = []
        for pat, w in NAME_VERB_PRIORITY:
            for m in re.finditer(re.escape(pat) + r"([\u4e00-\u9fff]{2,4})", user_text):
                cand = _strip_tail(m.group(1))
                if len(cand) < 2 or cand in STOP_GENERIC or cand in ("什么", "啥", "名字"):
                    continue
                if re.match(r"^(?:什么|啥|你|我|他|她|它|这|那|哪|谁)", cand):
                    continue
                if any(x in cand for x in ("名字", "什么", "怎么", "一声")):
                    continue
                name_cands.append((w, m.start(), cand))
        if name_cands:
            name_cands.sort(key=lambda x: (-x[0], -x[1]))
            nm = name_cands[0][2]
            # "叫我X" can be a nickname; if "我叫Y" exists prefer Y (already by weight)
            add("name", f"用户叫{nm}。", nm, "regex_name", self._node_salience(nm, item, eff, bm), 20)
        # ---- relative / pet ----
        for m in re.finditer(r"(?:我的)?(孩子|女儿|儿子|宝宝)(?:叫|名字叫|名字是|的小名叫)([\u4e00-\u9fff]{1,4})", user_text):
            rel = m.group(1); nm = _strip_tail(m.group(2))
            if nm and nm not in STOP_GENERIC:
                add("relation", f"用户的{rel}叫{nm}。", nm, "regex_relative", self._node_salience(nm, item, eff, bm), 12)
        for m in re.finditer(r"(?:我家|我的)?(猫|狗|宠物|兔子|仓鼠|鹦鹉)(?:叫|名字叫|名字是|的名字叫)([\u4e00-\u9fff]{1,4})", user_text):
            pet = m.group(1); nm = _strip_tail(m.group(2))
            if nm and nm not in STOP_GENERIC:
                add("entity", f"用户的{pet}叫{nm}。", nm, "regex_pet", self._node_salience(nm, item, eff, bm), 12)
        for m in re.finditer(r"(?:我|我们)(?:有|养了?)(?:一个|一只|两只|一位)?(男朋友|女朋友|男友|女友|老公|丈夫|老婆|妻子|对象|孩子|女儿|儿子|猫|狗|宠物)", user_text):
            rel = m.group(1)
            is_pet = rel in PET_WORDS
            add("relation", f"用户{'养了' if is_pet else '有'}{rel}。", rel, "regex_relation", self._node_salience(rel, item, eff, bm), 8)
        # ---- city ----
        city_fact = None
        for m in re.finditer(r"我(?:是|来自|住在|家在|生活在)([\u4e00-\u9fff]{2,4}?)(?:人|市|的|。|，|,|\n|$)", user_text):
            c = m.group(1)
            if c.endswith("市"):
                c = c[:-1]
            if len(c) >= 2 and c not in STOP_GENERIC and (c in CITIES or m.group(0).find("人") >= 0 or m.group(0).find("市") >= 0):
                city_fact = ("是", c, m.start())
        for m in re.finditer(r"我(?:来自|住在|家在|生活在)([\u4e00-\u9fff]{2,4})", user_text):
            c = m.group(1)
            if c in CITIES or (len(c) == 2 and c not in STOP_GENERIC):
                if city_fact is None or m.start() >= city_fact[2]:
                    city_fact = ("住", c, m.start())
        if city_fact:
            kind, c, _ = city_fact
            text = f"用户是{c}人。" if kind == "是" else f"用户住在{c}。"
            add("city", text, c, "regex_city", self._node_salience(c, item, eff, bm), 15)
        # ---- preference ----
        pref_cands: list[tuple[float, int, str]] = []
        for m in re.finditer(r"(?:我)?(?:最|很|特别|比较|平常|平时|一直|也)?喜欢([^，。！？；,.;!?\n]{1,16})", user_text):
            ph = _strip_tail(m.group(1))
            ph = re.sub(r"^(?:的|了|是|在|和|跟|还有|也)+", "", ph).strip()
            if len(ph) < 2 or ph in STOP_GENERIC or re.search(r"什么|吗|你|他|她|它|为什么|怎么", ph):
                continue
            if len(ph) > 12:
                ph = ph[:12]
            sal = self._node_salience(ph, item, eff, bm)
            pref_cands.append((sal, m.start(), ph))
        if pref_cands:
            pref_cands.sort(key=lambda x: (-x[0], -x[1]))
            ph = pref_cands[0][2]
            add("pref", f"用户喜欢{ph}。", ph, "regex_pref+f1d", pref_cands[0][0], 18)
        # ---- plan ----
        plan_cands: list[tuple[int, str]] = []
        for m in re.finditer(r"(?:我)?(?:最近|接下来|这周末|周末|明天|下周|假期|打算|计划|准备|安排|想去|要去)(?:要|会|去|在)?([^，。！？；,.;!?\n]{2,16})", user_text):
            ph = _clean_value(m.group(1))
            if len(ph) < 2 or ph in STOP_GENERIC or re.search(r"什么|吗|你|他|她", ph):
                continue
            if re.search(r"^(?:做|干|去|看|吃|玩)", ph) and len(ph) == 2:
                pass
            plan_cands.append((m.start(), ph))
        # only keep plan if a plan verb/current plan-question is present (avoid "周末很累" false plans)
        if plan_cands and re.search(r"(?:打算|计划|准备|安排|想去|要去|这周末|周末|明天|下周|假期|在忙|忙什么)", user_text + " " + current):
            better = []
            for m in re.finditer(r"(?:打算|计划|准备|安排|想去|要去|这周末|周末|明天|下周|假期)(?:要|会|去|在)?([^，。！？；,.;!?\n]{2,16})", user_text):
                ph = _clean_value(m.group(1))
                if len(ph) >= 2 and ph not in STOP_GENERIC and not re.search(r"什么|吗|你|他|她", ph):
                    better.append((m.start(), ph))
            if better:
                better.sort(key=lambda x: -x[0])
                ph = better[0][1]
                add("plan", f"用户计划{ph}。", ph, "regex_plan", self._node_salience(ph, item, eff, bm), 10)
        # ---- topic ----
        topic_cands: list[tuple[float, int, str]] = []
        canon = {"压力大": "压力", "压力很大": "压力", "压力山大": "压力", "睡不着": "失眠", "烦躁": "烦恼", "烦": "烦恼",
                 "情绪低落": "情绪低落", "心情不好": "心情不好", "心累": "心累"}
        pat_topic = r"(?:焦虑|紧张|压力大|压力很大|压力|孤独|孤单|失眠|睡不着|难过|伤心|痛苦|烦躁|烦|迷茫|无助|自卑|担心|害怕|抑郁|情绪低落|心情不好|崩溃|心累)"
        for m in re.finditer(pat_topic, user_text):
            s = m.start()
            ctx = user_text[max(0, s - 12): s]
            if not re.search(r"我|最近|一直|经常|总是|感到|觉得|感觉|心里|真的|特别|非常|很|有点|比较|这两天|这阵子", ctx + m.group(0)):
                continue
            # only count if in a user concern statement (not "你" / advice "你可以...")
            if re.search(r"(?:你|建议|可以试试|试试|应该|需要|不要|别)[^。！？\n]{0,6}$", ctx):
                continue
            tw = canon.get(m.group(0), m.group(0))
            sal = self._node_salience(tw, item, eff, bm)
            topic_cands.append((sal, s, tw))
        for m in re.finditer(r"(?:因为|为了?)([^，。！？；,.;!?\n]{1,10}?)(?:的事情|的事)?(?:感到|觉得|很|特别|非常|有点|心里)?(?:烦恼|焦虑|困扰|难过|担心|发愁|心烦|难受)", user_text):
            tw = _clean_value(m.group(1))
            if len(tw) < 2 or tw in STOP_GENERIC or re.search(r"什么|吗|你|他|她|这个|那个", tw):
                continue
            tw = re.sub(r"^(?:我|自己|一些|这些|那些|的)+", "", tw)
            if len(tw) < 2:
                continue
            sal = self._node_salience(tw, item, eff, bm)
            topic_cands.append((sal, m.start(), tw[:8]))
        for m in re.finditer(r"(?:最近|一直|经常|总是|最近一直|最近总是|最近经常)[^。！？\n]{0,14}?(?:我|自己)?(?:有点|很|特别|非常|比较)?(?:焦虑|紧张|孤独|孤单|失眠|难过|伤心|痛苦|迷茫|无助|自卑|担心|害怕|抑郁|压力大|压力很大|压力)", user_text):
            # already covered by pat_topic; skip duplicates
            pass
        if topic_cands:
            # rank: F1d salience + recency (later occurrence) + prefer explicit concern words
            mt = max(x[1] for x in topic_cands) or 1
            topic_cands.sort(key=lambda x: (x[0] + 0.25 * (x[1] / mt)), reverse=True)
            tw = topic_cands[0][2]
            add("topic", f"用户最近因为{tw}感到烦恼。", tw, "regex_topic+f1d", topic_cands[0][0], 14)
        elif "topic" in intents:
            # F1d fallback: generic concern lexicon words present in user text, ranked by F1d node salience
            cands = []
            for w in CONCERN_LEXICON:
                if w in user_text and len(w) >= 2:
                    cands.append((self._node_salience(w, item, eff, bm), user_text.rfind(w), w))
            if cands:
                cands.sort(key=lambda x: (-x[0], -x[1]))
                best = cands[0]
                if best[0] >= 0.20 or len(cands) == 1:
                    add("topic", f"用户最近因为{best[2]}感到烦恼。", best[2], "f1d_lexicon", best[0], 6)

        # ---- intent filtering / ordering ----
        type_map = {"age": "age", "name": "name", "city": "city", "pref": "pref", "plan": "plan", "topic": "topic", "relation": "relation", "entity": "entity"}
        want = {type_map[i] for i in intents if i in type_map}
        # relation question about pet also allows entity
        if "relation" in intents and re.search(r"猫|狗|宠物|兔|仓鼠|鹦鹉", current):
            want.add("entity")
        if "relation" in intents and re.search(r"孩子|女儿|儿子|宝宝", current):
            want.add("relation")
        if want:
            chosen = [f for f in facts if f["type"] in want]
            # if no relation/entity fact but relation asked, also allow any pet/relation facts
            if not chosen and ("relation" in want or "entity" in want):
                chosen = [f for f in facts if f["type"] in ("relation", "entity")]
        elif personal_cue:
            chosen = list(facts)
        else:
            chosen = []
        # sort: prefer intents order (as asked), then prio desc, then salience
        def _rank(f):
            t_index = 99
            for k, it in enumerate(intents):
                if type_map.get(it) == f["type"] or (it == "relation" and f["type"] in ("relation", "entity")):
                    t_index = min(t_index, k)
            return (t_index, -f["prio"], -f["salience"])
        chosen.sort(key=_rank)
        # dedupe by text and cap 3
        out: list[dict] = []
        texts = set()
        for f in chosen:
            if f["text"] in texts:
                continue
            texts.add(f["text"])
            out.append({"type": f["type"], "text": f["text"], "value": f["value"], "source": f["source"], "salience": f["salience"]})
            if len(out) >= 3:
                break
        return out, intents, user_msgs

    # ------------------------------------------------------------------ public API
    def recall(self, history: list, current: str, system_prompt: str = "", recent_turns: int = 4) -> dict:
        t0 = _now_ms()
        def _empty(ok: bool = True, reason: str = "no_facts", err: Optional[str] = None) -> dict:
            diag = {"backend": self.backend, "enabled": self.enabled, "effective_enabled": bool(self._model is not None),
                    "used": False, "intents": [], "n_facts": 0, "n_turns": 0, "n_nodes": 0, "top_tokens": [],
                    "f1d_ms": 0.0, "rule_ms": 0.0, "reason": reason, "version": VERSION,
                    "load_ms": self.load_ms, "init_error": self.init_error}
            if err:
                diag["error"] = err
            return {"block": "", "facts": [], "diagnostics": diag, "ok": bool(ok), "latency_ms": round(_now_ms() - t0, 2),
                    "used": False, "enabled": self.enabled, "backend": self.backend}
        try:
            if not self.enabled:
                return _empty(ok=True, reason="disabled")
            current = "" if current is None else str(current)
            if not current.strip():
                return _empty(ok=True, reason="empty_current")
            msgs = self._to_messages(history)
            turns = self._to_turns(msgs, current, recent_turns)
            if not turns:
                return _empty(ok=True, reason="empty_history")
            item = None
            eff = bm = None
            f1d_ms = 0.0
            f1d_info: dict = {}
            if self._model is not None:
                tf = _now_ms()
                item = self._build_item(turns, current)
                self._cur_item = item
                X, tok_ids = self._extract_features(item)
                eff, bm, raw = self._run_f1d(X, tok_ids)
                f1d_ms = _now_ms() - tf
                strs = self._decode_tokens(item["tok"])
                order = sorted(range(len(strs)), key=lambda j: -float(eff[j]))[:8]
                f1d_info = {"top_tokens": [{"token": strs[j], "eff": round(float(eff[j]), 3), "bm": round(float(bm[j]), 3)} for j in order],
                            "n_nodes": int(len(strs))}
            tr = _now_ms()
            facts, intents, user_msgs = self._extract_facts(turns, current, item, eff, bm)
            rule_ms = _now_ms() - tr
            if not facts:
                r = _empty(ok=True, reason="no_facts")
                r["diagnostics"].update({"intents": intents, "n_turns": len(turns), "n_nodes": int(item is not None and len(item["tok"]) or 0),
                                         "top_tokens": f1d_info.get("top_tokens", []), "f1d_ms": round(f1d_ms, 2), "rule_ms": round(rule_ms, 2)})
                r["latency_ms"] = round(_now_ms() - t0, 2)
                return r
            block = "【记忆】" + " ".join("- " + f["text"] for f in facts)
            diag = {"backend": self.backend, "enabled": self.enabled, "effective_enabled": bool(self._model is not None),
                    "used": True, "intents": intents, "n_facts": len(facts), "n_turns": len(turns),
                    "n_nodes": int(len(item["tok"]) if item is not None else 0), "top_tokens": f1d_info.get("top_tokens", []),
                    "f1d_ms": round(f1d_ms, 2), "rule_ms": round(rule_ms, 2), "reason": "ok", "version": VERSION,
                    "load_ms": self.load_ms, "init_error": self.init_error}
            return {"block": block, "facts": facts, "diagnostics": diag, "ok": True, "latency_ms": round(_now_ms() - t0, 2),
                    "used": True, "enabled": self.enabled, "backend": self.backend}
        except Exception as e:
            r = _empty(ok=False, reason="error", err=f"{type(e).__name__}: {e}")
            r["latency_ms"] = round(_now_ms() - t0, 2)
            return r


__all__ = ["FastRecall", "VERSION"]
