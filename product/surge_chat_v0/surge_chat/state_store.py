"""Persistent conversation state for SurgeChat v0.

Layout under ``<state_dir>/<conversation_id>/``:
  session.json      conversation metadata, last field t / state hash, budget snapshot, verify info
  history.jsonl     append-only raw turn archive (full records incl. field/readout/timing)
  field_<backend>.npz / field_<backend>.json   exact field state (arrays + RNG/ticks/meta)
  readout_head.pt   optional readout head checkpoint (only if user supplies one)

Writes use temp-file + os.replace so a crash cannot leave a half-written JSON/NPZ.
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1
_CONV_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_BACKEND_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def validate_conversation_id(conversation_id: str) -> str:
    if not isinstance(conversation_id, str) or not _CONV_RE.match(conversation_id):
        raise ValueError(
            "conversation id must match ^[A-Za-z0-9_.-]{1,80}$ (e.g. 'main', 'verify_e2e'); "
            f"got {conversation_id!r}"
        )
    if conversation_id in (".", ".."):
        raise ValueError("invalid conversation id")
    return conversation_id


# ---- big-int safe JSON encoding for numpy PCG64 RNG state -------------------
def _encode_bigints(obj):
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        if abs(obj) > (1 << 53):
            return {"__bigint_hex__": format(obj, "x")}
        return obj
    if isinstance(obj, dict):
        return {k: _encode_bigints(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode_bigints(v) for v in obj]
    return obj


def _decode_bigints(obj):
    if isinstance(obj, dict):
        if set(obj.keys()) == {"__bigint_hex__"}:
            return int(obj["__bigint_hex__"], 16)
        return {k: _decode_bigints(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_bigints(v) for v in obj]
    return obj


def encode_rng_state(state: dict) -> dict:
    return _encode_bigints(state)


def decode_rng_state(state: dict) -> dict:
    return _decode_bigints(state)


def atomic_write_json(path: str | Path, data) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, p)


class ConversationStore:
    def __init__(self, state_root: str | Path, conversation_id: str):
        self.state_root = Path(state_root)
        self.conversation_id = validate_conversation_id(conversation_id)
        self.dir = self.state_root / self.conversation_id

    # -- paths -------------------------------------------------------------
    @property
    def session_path(self) -> Path:
        return self.dir / "session.json"

    @property
    def history_path(self) -> Path:
        return self.dir / "history.jsonl"

    def field_paths(self, backend_name: str) -> tuple[Path, Path]:
        safe = _BACKEND_RE.sub("_", backend_name)
        return self.dir / f"field_{safe}.npz", self.dir / f"field_{safe}.json"

    def exists(self) -> bool:
        return self.session_path.exists() or self.history_path.exists() or self.dir.exists()

    def ensure_dir(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)

    # -- session -----------------------------------------------------------
    def load_session(self) -> dict | None:
        if not self.session_path.exists():
            return None
        return json.loads(self.session_path.read_text(encoding="utf-8"))

    def save_session(self, session: dict) -> None:
        self.ensure_dir()
        atomic_write_json(self.session_path, session)

    # -- history -----------------------------------------------------------
    def load_history(self) -> list[dict]:
        if not self.history_path.exists():
            return []
        rows = []
        with open(self.history_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    # keep whatever is parseable; a torn last line from a hard crash is skipped
                    continue
        return rows

    def append_history(self, record: dict) -> None:
        self.ensure_dir()
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with open(self.history_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass

    # -- field state -------------------------------------------------------
    def save_field_state(self, backend_name: str, arrays: dict, meta: dict) -> tuple[Path, Path]:
        self.ensure_dir()
        npz_path, meta_path = self.field_paths(backend_name)
        tmp_npz = npz_path.with_name(npz_path.name + f".tmp.{os.getpid()}")
        # write through a file handle so numpy does not append a second .npz suffix
        with open(tmp_npz, "wb") as fh:
            np.savez(fh, **{k: np.ascontiguousarray(v) for k, v in arrays.items()})
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_npz, npz_path)
        atomic_write_json(meta_path, meta)
        return npz_path, meta_path

    def load_field_state(self, backend_name: str) -> tuple[dict, dict] | None:
        npz_path, meta_path = self.field_paths(backend_name)
        if not (npz_path.exists() and meta_path.exists()):
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(npz_path, allow_pickle=False) as d:
            arrays = {k: d[k] for k in d.files}
        return arrays, meta

    def state_bytes_report(self) -> dict:
        out = {}
        if not self.dir.exists():
            return out
        for p in sorted(self.dir.iterdir()):
            if p.is_file():
                out[p.name] = p.stat().st_size
        return out


# ---- run log writer ---------------------------------------------------------
class RunLogger:
    """Human-readable .log + machine-readable .jsonl under logs/sessions/."""

    def __init__(self, logs_dir: str | Path, conversation_id: str, run_kind: str = "chat", header: dict | None = None):
        self.logs_dir = Path(logs_dir)
        self.conversation_id = validate_conversation_id(conversation_id)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = self.logs_dir / "sessions" / f"{self.conversation_id}_{run_kind}_{stamp}_{os.getpid()}"
        base.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = str(base.with_suffix(".jsonl"))
        self.log_path = str(base.with_suffix(".log"))
        self._jsonl = open(self.jsonl_path, "a", encoding="utf-8", newline="\n")
        self._log = open(self.log_path, "a", encoding="utf-8", newline="\n")
        self.event("session_start", **(header or {}))

    def event(self, name: str, **fields) -> None:
        rec = {"ts": now_iso(), "event": name, **fields}
        self._jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._jsonl.flush()
        self._log_write(f"[{rec['ts']}] EVENT {name} " + _compact(fields))

    def turn(self, record: dict) -> None:
        rec = {"ts": now_iso(), "event": "turn", **record}
        self._jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._jsonl.flush()
        fld = record.get("field", {})
        ctx = record.get("context", {})
        tm = record.get("timing", {})
        self._log_write(
            f"\n[{rec['ts']}] TURN {record.get('turn')} user_chars={len(record.get('user',''))} "
            f"assistant_chars={len(record.get('assistant',''))}\n"
            f"USER: {record.get('user','')}\nASSISTANT: {record.get('assistant','')}\n"
            f"field: t={fld.get('t_after')} matched={fld.get('matched')} top={[t.get('token') for t in fld.get('top', [])]}\n"
            f"readout: {record.get('readout', {}).get('mode')} prefix={record.get('readout', {}).get('prefix_tokens')}\n"
            f"context: prompt={ctx.get('prompt_tokens')} gen={ctx.get('gen_tokens')} total={ctx.get('total_tokens')}/{ctx.get('limit')} "
            f"dropped_turns={ctx.get('dropped_history_turns')} user_truncated={ctx.get('user_truncated')}\n"
            f"timing: field_ms={tm.get('field_ms')} first_token_s={tm.get('first_token_s')} gen_s={tm.get('gen_s')} total_s={tm.get('total_s')} "
            f"tok_per_s={tm.get('tok_per_s')}\n"
            f"vram: {record.get('vram')}\n"
        )

    def _log_write(self, text: str) -> None:
        self._log.write(text if text.endswith("\n") else text + "\n")
        self._log.flush()

    def close(self, **fields) -> None:
        try:
            self.event("session_end", **fields)
        finally:
            self._jsonl.close()
            self._log.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close(error=None if exc is None else repr(exc))
        return False


def _compact(fields: dict, max_len: int = 500) -> str:
    s = json.dumps(fields, ensure_ascii=False, default=str)
    return s if len(s) <= max_len else s[:max_len] + "…"
