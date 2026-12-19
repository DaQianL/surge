"""Atomic persistent store for the unified StringCore state + raw archive.

Layout under <state_root>/<conversation_id>/:
  string_state.npz    fast memory embeddings/ages/roles + slow h + slow counters
  string_state.json   schema/version/fingerprints/turns/state_sha256 (NO raw text)
  history.jsonl       append-only raw dialogue + per-turn metadata archive
                      (display / replay / debug only; never fed to Qwen in string mode)
  session.json        conversation metadata, hashes, budget snapshot, guard summary

Integrity:
  * state_sha256 is recomputed over arrays + canonical meta on load; mismatch raises
    StateCorruptError; schema/config fingerprint mismatch raises StateMismatchError.
  * writes are temp-file + os.replace (atomic); the archive is append+fsync.
  * state files never contain raw user/assistant text (embeddings only).
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

SCHEMA_VERSION = "exp17.string_state.v1"
_CONV_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")


class StateError(RuntimeError):
    pass


class StateCorruptError(StateError):
    pass


class StateMismatchError(StateError):
    pass


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def validate_conversation_id(cid: str) -> str:
    if not isinstance(cid, str) or not _CONV_RE.match(cid) or cid in (".", ".."):
        raise ValueError("conversation_id must match ^[A-Za-z0-9_.-]{1,80}$")
    return cid


def atomic_write_json(path: str | Path, data) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def _canonical_meta(meta: dict) -> dict:
    return {k: v for k, v in meta.items() if k not in ("state_sha256", "updated_at", "saved_at")}


def compute_state_sha256(arrays: dict, meta: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays.keys()):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode())
        h.update(a.tobytes())
    h.update(json.dumps(_canonical_meta(meta), ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


class StringStateStore:
    def __init__(self, state_root: str | Path, conversation_id: str = "main"):
        self.state_root = Path(state_root)
        self.conversation_id = validate_conversation_id(conversation_id)
        self.dir = self.state_root / self.conversation_id

    # -- paths
    @property
    def npz_path(self) -> Path:
        return self.dir / "string_state.npz"

    @property
    def meta_path(self) -> Path:
        return self.dir / "string_state.json"

    @property
    def history_path(self) -> Path:
        return self.dir / "history.jsonl"

    @property
    def session_path(self) -> Path:
        return self.dir / "session.json"

    def exists(self) -> bool:
        return self.meta_path.exists() and self.npz_path.exists()

    def ensure_dir(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)

    # -- state
    def save_state(self, arrays: dict, meta: dict) -> dict:
        self.ensure_dir()
        meta = dict(meta)
        meta["schema_version"] = SCHEMA_VERSION
        meta["conversation_id"] = self.conversation_id
        meta["updated_at"] = now_iso()
        meta["state_sha256"] = compute_state_sha256(arrays, meta)
        tmp = self.npz_path.with_name(self.npz_path.name + f".tmp.{os.getpid()}")
        with open(tmp, "wb") as fh:
            np.savez(fh, **{k: np.ascontiguousarray(v) for k, v in arrays.items()})
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, self.npz_path)
        atomic_write_json(self.meta_path, meta)
        return meta

    def load_state(self, expected_fingerprints: dict | None = None) -> tuple[dict, dict]:
        if not self.exists():
            raise StateError(f"no string state at {self.dir}")
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise StateCorruptError(f"cannot parse {self.meta_path}: {exc}") from exc
        try:
            with np.load(self.npz_path, allow_pickle=False) as d:
                arrays = {k: d[k] for k in d.files}
        except Exception as exc:
            raise StateCorruptError(f"cannot read {self.npz_path}: {exc}") from exc
        if meta.get("schema_version") != SCHEMA_VERSION:
            raise StateMismatchError(
                f"state schema {meta.get('schema_version')!r} != {SCHEMA_VERSION!r}; refusing to load. "
                "Use --fresh to start a new conversation under this state root.")
        got = meta.get("state_sha256")
        want = compute_state_sha256(arrays, meta)
        if got != want:
            raise StateCorruptError(
                f"state_sha256 mismatch for {self.dir}: stored={got} recomputed={want}; "
                "state file corrupt or hand-edited. Use --fresh to reset explicitly.")
        if expected_fingerprints:
            stored = meta.get("fingerprints") or {}
            diffs = []
            for k, v in expected_fingerprints.items():
                if stored.get(k) != v:
                    diffs.append({"key": k, "stored": stored.get(k), "current": v})
            if diffs:
                raise StateMismatchError(
                    "state fingerprint mismatch (state was written with different modules/checkpoints): "
                    + json.dumps(diffs, ensure_ascii=False)
                    + "; use --fresh to reset the conversation or restore the matching checkpoint.")
        return arrays, meta

    def state_bytes_report(self) -> dict:
        out = {}
        if not self.dir.exists():
            return out
        for p in sorted(self.dir.iterdir()):
            if p.is_file():
                out[p.name] = int(p.stat().st_size)
        out["total"] = int(sum(v for k, v in out.items() if k != "total"))
        return out

    # -- archive
    def load_archive(self) -> list[dict]:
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
                    continue
        return rows

    def append_archive(self, record: dict) -> None:
        self.ensure_dir()
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with open(self.history_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass

    def rotate_archive(self, reason: str = "reset") -> str | None:
        if not self.history_path.exists():
            return None
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        dst = self.dir / f"history_archive_{stamp}_{reason}.jsonl"
        os.replace(self.history_path, dst)
        return str(dst)

    # -- session
    def load_session(self) -> dict | None:
        if not self.session_path.exists():
            return None
        try:
            return json.loads(self.session_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def save_session(self, session: dict) -> None:
        self.ensure_dir()
        atomic_write_json(self.session_path, session)
