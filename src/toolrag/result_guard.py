"""Opt-in result-size guard for downstream tool results.

Problem: find_tools slims *schemas*, but a single downstream call can still
return a megabyte of text, a base64 image, or a giant ``structuredContent`` blob
that floods the model's context — undoing the savings. This guard bounds the
size of what call_tool returns, while preserving the *native* MCP result shape
(``content`` / ``structuredContent`` / ``isError``) and being honest about what
was lost.

Design (locked with GPT-5.5):
  * Default OFF (``TOOLRAG_MAX_RESULT_TOKENS=0``). Pure opt-in; zero behaviour
    change unless enabled.
  * Keep the native result dict; add a ``_toolrag`` metadata key INSIDE it rather
    than introducing a new wrapper level (no semantic break for callers).
  * ALWAYS strip inline base64 image/audio ``data`` from the returned view,
    regardless of size — it is never useful as context tokens.
  * head+tail truncation for long text (errors/totals often live at the tail),
    not head-only.
  * ``structuredContent`` is PREVIEWED (top-level keys, array lengths, small
    samples, depth cap) — never silently dropped whole.
  * Budget the FINAL returned object at ~80% of the limit (the chars/4 heuristic
    undercounts JSON/code/base64, so we leave margin).
  * Spill the FULL original result to ``~/.cache/toolrag/results/`` (0600, atomic,
    TTL-cleaned) so it is retrievable. NEVER spill project-local (secret-commit
    risk). Be honest: ``retrievable`` is only true if the spill actually succeeded.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import re as _re
import stat as _stat

from .canonical import estimate_tokens

_DEFAULT_DIR = Path.home() / ".cache/toolrag/results"
_HEAD_FRACTION = 0.7          # head+tail split for truncated text
_BUDGET_FRACTION = 0.8        # target % of the limit for the FINAL object
_MEDIA_TYPES = {"image", "audio", "blob"}
_MEDIA_MIN = 256              # only treat inline data > this many chars as media
_ID_RE = _re.compile(r"^[0-9a-f]{1,32}$")   # spill ids are uuid4().hex[:16]
_MAX_READ_BYTES = 64 * 1024 * 1024          # refuse to load a spill file bigger than this


def _toklen(text: str) -> int:
    """Token estimate from an ALREADY-serialized string — lets us reuse a single
    json.dumps pass instead of re-serializing inside estimate_tokens."""
    if not text:
        return 0
    punct = sum(text.count(c) for c in '{}[]":,')
    return max(1, round(len(text) / 4) + punct // 3)


def _has_big_media(result: dict[str, Any]) -> bool:
    """Cheap scan: is there inline base64 worth stripping? Lets the fast path
    skip the deep copy when there's nothing to strip."""
    content = result.get("content")
    if not isinstance(content, list):
        return False
    for block in content:
        if isinstance(block, dict):
            data = block.get("data")
            if isinstance(data, str) and len(data) > _MEDIA_MIN:
                return True
    return False


# ---- env knobs ----

def max_result_tokens() -> int:
    try:
        return int(os.environ.get("TOOLRAG_MAX_RESULT_TOKENS", "0"))
    except ValueError:
        return 0


def _spill_enabled() -> bool:
    # When the guard is on, spilling is the primary "nothing is truly lost"
    # mechanism, so it defaults ON; opt out with TOOLRAG_RESULT_SPILL=0.
    return os.environ.get("TOOLRAG_RESULT_SPILL", "1") not in ("0", "false")


def _spill_dir() -> Path:
    return Path(os.environ.get("TOOLRAG_RESULT_DIR", str(_DEFAULT_DIR))).expanduser()


def _spill_ttl() -> float:
    try:
        return float(os.environ.get("TOOLRAG_RESULT_TTL", "3600"))
    except ValueError:
        return 3600.0


# ---- helpers ----

def _head_tail(s: str, budget: int) -> tuple[str, bool]:
    if budget <= 0 or len(s) <= budget:
        return s, False
    head = int(budget * _HEAD_FRACTION)
    tail = max(0, budget - head)
    dropped = len(s) - head - tail
    middle = f"\n…[truncated {dropped} chars; full result spilled if retrievable]…\n"
    return (s[:head] + middle + (s[-tail:] if tail else "")), True


def _strip_media(view: dict[str, Any]) -> int:
    """Replace inline base64 image/audio payloads with a tiny descriptor. Returns
    how many blocks were stripped. Mutates ``view`` in place."""
    stripped = 0
    content = view.get("content")
    if not isinstance(content, list):
        return 0
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        data = block.get("data")
        if (btype in _MEDIA_TYPES or isinstance(data, str)) and isinstance(data, str) \
                and len(data) > _MEDIA_MIN:
            block["data"] = None
            block["_toolrag_omitted"] = {
                "type": btype or "blob",
                "mimeType": block.get("mimeType"),
                "bytes_est": (len(data) * 3) // 4,  # base64 -> raw bytes estimate
                "note": "inline media stripped from context",
            }
            stripped += 1
    return stripped


def _preview(obj: Any, depth: int = 2, *, str_cap: int = 120,
             list_sample: int = 3) -> Any:
    """Compact, depth-bounded preview of structuredContent: keep shape (keys,
    array lengths, small samples) without the full payload."""
    if depth < 0:
        return "…"
    if isinstance(obj, dict):
        out = {}
        for i, (k, v) in enumerate(obj.items()):
            if i >= 25:
                out["…"] = f"+{len(obj) - 25} more keys"
                break
            out[k] = _preview(v, depth - 1, str_cap=str_cap, list_sample=list_sample)
        return out
    if isinstance(obj, list):
        head = [_preview(x, depth - 1, str_cap=str_cap, list_sample=list_sample)
                for x in obj[:list_sample]]
        if len(obj) > list_sample:
            head.append(f"…(+{len(obj) - list_sample} more of {len(obj)})")
        return head
    if isinstance(obj, str) and len(obj) > str_cap:
        return obj[:str_cap] + f"…(+{len(obj) - str_cap} chars)"
    return obj


def _truncate_text(view: dict[str, Any], budget_chars: int) -> bool:
    """head+tail truncate the text blocks so their combined size fits the char
    budget. Allocates the budget proportionally to each block's length."""
    content = view.get("content")
    if not isinstance(content, list):
        return False
    text_blocks = [b for b in content
                   if isinstance(b, dict) and b.get("type") == "text"
                   and isinstance(b.get("text"), str)]
    total = sum(len(b["text"]) for b in text_blocks)
    if total <= budget_chars or not text_blocks:
        return False
    truncated = False
    for b in text_blocks:
        share = max(64, int(budget_chars * (len(b["text"]) / total)))
        new_text, did = _head_tail(b["text"], share)
        if did:
            b["text"] = new_text
            truncated = True
    return truncated


def _cleanup_ttl(d: Path, ttl: float) -> None:
    if ttl <= 0:
        return
    now = time.time()
    try:
        for f in d.glob("*.json"):
            try:
                if now - f.stat().st_mtime > ttl:
                    f.unlink()
            except OSError:
                pass
    except OSError:
        pass


def _spill(result: Any, fqn: str, blob: str | None = None) -> tuple[str, str]:
    """Write the full original result to a private file; return (path, id).
    Reuses ``blob`` (an already-serialized ``result``) when provided to avoid a
    second json.dumps pass on the hot path."""
    d = _spill_dir()
    d.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(d, 0o700)
    except OSError:
        pass
    _cleanup_ttl(d, _spill_ttl())
    sid = uuid.uuid4().hex[:16]
    target = d / f"{sid}.json"
    tmp = d / f".{sid}.{os.getpid()}.tmp"
    if blob is not None:
        payload = ('{"fqn":' + json.dumps(fqn) + ',"ts":' + json.dumps(time.time())
                   + ',"result":' + blob + '}')
    else:
        payload = json.dumps({"fqn": fqn, "ts": time.time(), "result": result},
                             ensure_ascii=False, default=str)
    tmp.write_text(payload)
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, target)
    return str(target), sid


# ---- public entry ----

def guard_result(result: Any, fqn: str, *, max_tokens: int | None = None
                 ) -> tuple[Any, dict[str, Any]]:
    """Bound the size of a downstream result. Returns ``(view, metrics)`` where
    ``view`` is the (possibly-trimmed) result with a ``_toolrag`` key when it was
    modified, and ``metrics`` carries the observability fields for the call_tool
    event.

    Performance: when the guard is off this is one estimate (same cost as before
    the guard existed). When on, we serialize the result EXACTLY ONCE and, if it
    is already under budget with no big inline media, return it untouched — no
    deep copy, no re-estimate. Only oversized results (the ones that would
    otherwise flood the context) pay the trim/spill cost."""
    limit = max_result_tokens() if max_tokens is None else max_tokens
    if limit <= 0 or not isinstance(result, dict):
        return result, {"result_tokens_est": estimate_tokens(result)}

    # ONE serialization for the whole guard. Reused for sizing, fast-path exit,
    # the deep copy, and (if needed) the spill payload.
    blob = json.dumps(result, separators=(",", ":"), ensure_ascii=False, default=str)
    orig_tokens = _toklen(blob)
    budget = max(64, int(limit * _BUDGET_FRACTION))

    # Fast path: already small and nothing to strip — return as-is, no copy.
    if orig_tokens <= budget and not _has_big_media(result):
        return result, {
            "result_tokens_est": orig_tokens,
            "result_returned_tokens_est": orig_tokens,
            "result_truncated": False,
            "result_spilled": False,
            "result_retrievable": True,
            "result_stripped_media": 0,
        }

    # Slow path: deep copy from the blob we already have (no second dumps).
    view = json.loads(blob)
    stripped = _strip_media(view)
    truncated = bool(stripped)
    spilled = retrievable = False
    spill_path = spill_id = spill_error = None

    over = orig_tokens > budget
    if over:
        # We are about to lose data — spill the FULL original first so it stays
        # retrievable, then trim the view.
        if _spill_enabled():
            try:
                spill_path, spill_id = _spill(result, fqn, blob=blob)
                spilled = retrievable = True
            except Exception as e:  # noqa: BLE001 - honest: record, don't claim safety
                spill_error = f"{type(e).__name__}: {e}"[:200]
        sc = view.get("structuredContent")
        if sc is not None:
            view["structuredContent"] = _preview(sc)
            truncated = True
        if estimate_tokens(view) > budget:
            if _truncate_text(view, int(budget * 4 * 0.85)):
                truncated = True

    meta: dict[str, Any] = {
        "truncated": truncated,
        "spilled": spilled,
        "retrievable": retrievable,
        "original_tokens_est": orig_tokens,
    }
    if stripped:
        meta["stripped_media"] = stripped
    if spill_id:
        # Surface only the opaque id to the model — never the filesystem path
        # (path is server-side observability, carried in `metrics` below).
        meta["spill_id"] = spill_id
    if spill_error:
        meta["spill_error"] = spill_error
    if truncated:
        meta["note"] = (
            "result trimmed to fit the context budget; retrieve the full result "
            f"with get_result(id='{spill_id}') — pass path=[...] to fetch just the "
            "field you need" if retrievable else
            "result trimmed to fit the context budget and is NOT retrievable "
            "(enable TOOLRAG_RESULT_SPILL to keep the full result)"
        )
    view["_toolrag"] = meta

    returned_tokens = estimate_tokens(view)
    metrics = {
        "result_tokens_est": orig_tokens,
        "result_returned_tokens_est": returned_tokens,
        "result_truncated": truncated,
        "result_spilled": spilled,
        "result_retrievable": retrievable,
        "result_stripped_media": stripped,
    }
    if spill_id:
        # server-side observability only — the model view carries just spill_id
        metrics["result_spill_id"] = spill_id
        metrics["result_spill_path"] = spill_path
    return view, metrics


# ---- retrieval (closes the CCR loop: spill -> retrieve on demand) ----

def guard_retrievable() -> bool:
    """True when the result-guard is configured such that oversized results are
    spilled and therefore retrievable via ``read_result``. Used by the gateway to
    decide whether to register the ``get_result`` meta-tool at all — when the
    guard is off, nothing is ever spilled, so the tool would be dead schema tax."""
    return max_result_tokens() > 0 and _spill_enabled()


def _open_spill_secure(target: Path) -> tuple[Any, int] | dict[str, Any]:
    """Open a spill file defensively. Returns ``(fd, size)`` on success or a
    machine-readable error dict. Guards against symlink swaps, non-regular files,
    wrong-owner files, and oversized payloads (TOCTOU-safe: we fstat the OPEN fd,
    not the path)."""
    flags = os.O_RDONLY
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    flags |= nofollow  # refuse to traverse a symlink planted in the cache dir
    try:
        fd = os.open(str(target), flags)
    except FileNotFoundError:
        return {"error": "not_found"}
    except OSError as e:
        # ELOOP (symlink with O_NOFOLLOW) lands here — treat as not_found, never leak.
        return {"error": "not_found", "detail": type(e).__name__}
    try:
        st = os.fstat(fd)
        if not _stat.S_ISREG(st.st_mode):
            os.close(fd)
            return {"error": "not_found", "detail": "not_regular_file"}
        if st.st_uid != os.getuid():
            os.close(fd)
            return {"error": "not_found", "detail": "owner_mismatch"}
        if st.st_size > _MAX_READ_BYTES:
            os.close(fd)
            return {"error": "too_large", "file_bytes": st.st_size,
                    "max_bytes": _MAX_READ_BYTES}
        return fd, st.st_size
    except OSError as e:
        try:
            os.close(fd)
        except OSError:
            pass
        return {"error": "not_found", "detail": type(e).__name__}


def _navigate(obj: Any, path: list) -> tuple[bool, Any, dict[str, Any] | None]:
    """Walk ``path`` (a list of str keys / int indices) into ``obj``. Returns
    ``(ok, value, error)``. str => dict key, int => list index. Negative indices
    are rejected (no Python-style wraparound). On any miss we report WHERE it
    failed and what was available, so the model can self-correct."""
    cur = obj
    for i, seg in enumerate(path):
        at = path[:i + 1]
        if isinstance(seg, bool):  # bool is an int subclass — disallow explicitly
            return False, None, {"error": "bad_path", "at": at,
                                 "reason": "boolean path segment"}
        if isinstance(seg, int):
            if not isinstance(cur, list):
                return False, None, {"error": "bad_path", "at": at,
                                     "reason": "int index into non-list",
                                     "available_type": type(cur).__name__}
            if seg < 0:
                return False, None, {"error": "bad_path", "at": at,
                                     "reason": "negative index not allowed"}
            if seg >= len(cur):
                return False, None, {"error": "bad_path", "at": at,
                                     "reason": "index out of range",
                                     "available": len(cur)}
            cur = cur[seg]
        elif isinstance(seg, str):
            if not isinstance(cur, dict):
                return False, None, {"error": "bad_path", "at": at,
                                     "reason": "str key into non-dict",
                                     "available_type": type(cur).__name__}
            if seg not in cur:
                return False, None, {"error": "bad_path", "at": at,
                                     "reason": "key not found",
                                     "available": list(cur.keys())[:50]}
            cur = cur[seg]
        else:
            return False, None, {"error": "bad_path", "at": at,
                                 "reason": f"unsupported segment type {type(seg).__name__}"}
    return True, cur, None


def read_result(spill_id: str, path: list | None = None) -> dict[str, Any]:
    """Retrieve a previously spilled tool result by its opaque ``spill_id``.

    Returns the original native MCP result (``result`` key) or, when ``path`` is
    given, just that slice (``value`` key). The full result is returned VERBATIM
    and is NOT re-guarded — the model asked for it on purpose; ``path=`` is the
    flood-control. Hard byte cap still applies. Errors are machine-readable and
    consistent with the rest of the gateway (``{"error": ...}``)."""
    if not isinstance(spill_id, str) or not _ID_RE.match(spill_id):
        return {"error": "bad_id", "id": spill_id,
                "message": "id must be the lowercase hex spill_id from a prior "
                           "call_tool result's _toolrag.spill_id"}
    d = _spill_dir()
    # Lazy TTL sweep on read too (mirrors spill-time cleanup), but do it BEFORE we
    # open our own target so we never sweep the file we are about to serve.
    target = d / f"{spill_id}.json"
    opened = _open_spill_secure(target)
    if isinstance(opened, dict):
        if opened.get("error") == "not_found":
            opened.setdefault("id", spill_id)
            opened["message"] = ("no spilled result for this id — it expired "
                                 "(results are TTL-cleaned) or was never spilled")
        else:
            opened.setdefault("id", spill_id)
        return opened
    fd, size = opened
    try:
        raw = os.read(fd, _MAX_READ_BYTES + 1)
    finally:
        os.close(fd)
    if len(raw) > _MAX_READ_BYTES:
        return {"error": "too_large", "id": spill_id, "max_bytes": _MAX_READ_BYTES}
    # Refresh mtime so an actively-used result survives later TTL sweeps.
    try:
        os.utime(target, None)
    except OSError:
        pass
    try:
        wrapper = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        return {"error": "corrupt", "id": spill_id, "detail": type(e).__name__}
    inner = wrapper.get("result") if isinstance(wrapper, dict) else None
    fqn = wrapper.get("fqn") if isinstance(wrapper, dict) else None
    if path:
        ok, value, err = _navigate(inner, list(path))
        if not ok:
            err["id"] = spill_id
            return err
        return {"id": spill_id, "fqn": fqn, "path": list(path), "value": value,
                "file_bytes": size}
    return {"id": spill_id, "fqn": fqn, "result": inner, "file_bytes": size}
