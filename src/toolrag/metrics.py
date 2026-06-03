"""toolrag observability — fail-open JSONL event metrics for the gateway.

Design (rubber-ducked with GPT-5.5):

* Append-only JSONL, one event per line, per-process file under
  ``~/.cache/toolrag/metrics/events-<YYYYMMDD>-<pid>.jsonl`` (0600). Safe for an
  MCP stdio subprocess: we NEVER write to stdout/stderr, every emit is wrapped
  fail-open (a metrics error can never break a tool call), and writes are a
  single ``os.write`` so a hard kill loses at most the last line.
* Privacy by default: raw queries / arguments / results are NOT stored — only
  salted-free SHA-256 prefixes, lengths, top-level arg keys, and token
  estimates. Set ``TOOLRAG_METRICS_RAW=1`` to opt in to raw query text.
* Retrieval correctness has no ground truth, so we approximate it with a
  sliding in-memory correlation: each ``call_tool`` is matched to the most
  recent ``find_tools`` (within a 5-min window) and labelled with a confidence
  (``matched_result`` / ``nearest_previous`` / ``none``).

Env knobs:
  TOOLRAG_METRICS=0        disable entirely
  TOOLRAG_METRICS_DIR      override metrics directory
  TOOLRAG_METRICS_RAW=1    store raw query text (off by default)
  TOOLRAG_METRICS_FSYNC=1  fsync after every event (debug/bench only)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
_CORRELATION_WINDOW_MS = 5 * 60 * 1000
_DEQUE_MAX = 64


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("toolrag")
    except Exception:  # noqa: BLE001
        return "0"


def monotonic_ms() -> float:
    """Monotonic clock in milliseconds for latency + ordering."""
    return time.monotonic() * 1000.0


def hash_text(text: str | None) -> str | None:
    if not text:
        return None
    return "sha256:" + hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


class _Emitter:
    """Lazy, fail-open JSONL writer + find/call correlator. One per process."""

    def __init__(self) -> None:
        self.enabled = os.environ.get("TOOLRAG_METRICS", "1") not in ("0", "false", "")
        self.raw = os.environ.get("TOOLRAG_METRICS_RAW", "") in ("1", "true")
        self._fsync = os.environ.get("TOOLRAG_METRICS_FSYNC", "") in ("1", "true")
        self.run_id = uuid.uuid4().hex
        self.version = _version()
        self._fd: int | None = None
        self._path: Path | None = None
        # correlation state
        self._recent_finds: deque[dict[str, Any]] = deque(maxlen=_DEQUE_MAX)
        self._finds_since_call = 0

    # ---- file handling -------------------------------------------------
    def _dir(self) -> Path:
        override = os.environ.get("TOOLRAG_METRICS_DIR")
        if override:
            return Path(override).expanduser()
        return Path.home() / ".cache" / "toolrag" / "metrics"

    def _ensure_fd(self) -> int | None:
        if self._fd is not None:
            return self._fd
        try:
            d = self._dir()
            d.mkdir(parents=True, exist_ok=True)
            day = datetime.now(timezone.utc).strftime("%Y%m%d")
            self._path = d / f"events-{day}-{os.getpid()}.jsonl"
            self._fd = os.open(
                self._path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600
            )
        except Exception:  # noqa: BLE001
            self.enabled = False
            self._fd = None
        return self._fd

    # ---- core emit -----------------------------------------------------
    def emit(self, event: str, **fields: Any) -> None:
        if not self.enabled:
            return
        try:
            fd = self._ensure_fd()
            if fd is None:
                return
            rec: dict[str, Any] = {
                "v": SCHEMA_VERSION,
                "event_id": uuid.uuid4().hex,
                "run_id": self.run_id,
                "event": event,
                "ts": datetime.now(timezone.utc).isoformat(),
                "ts_mono_ms": round(monotonic_ms(), 3),
                "pid": os.getpid(),
                "ver": self.version,
            }
            rec.update(fields)
            line = json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n"
            os.write(fd, line.encode("utf-8", "replace"))
            if self._fsync:
                os.fsync(fd)
        except Exception:  # noqa: BLE001 - observability must never break the hot path
            pass

    # ---- correlation ---------------------------------------------------
    def record_find(self, query_id: str, ranks: dict[str, int]) -> None:
        """Remember a find_tools result so the next call_tool can be matched."""
        try:
            self._recent_finds.append(
                {"query_id": query_id, "mono_ms": monotonic_ms(), "ranks": ranks}
            )
            self._finds_since_call += 1
        except Exception:  # noqa: BLE001
            pass

    def correlate_call(self, fqn: str) -> dict[str, Any]:
        """Match a call to the most recent relevant find. Returns correlation
        fields; treat as a proxy (carries an explicit confidence label)."""
        out: dict[str, Any] = {
            "correlated_find_id": None,
            "correlation_method": "none",
            "correlation_confidence": "none",
            "retrieval_hit": None,
            "retrieval_rank": None,
            "ms_since_find": None,
            "finds_since_previous_call": self._finds_since_call,
        }
        try:
            now = monotonic_ms()
            nearest = None
            for rec in reversed(self._recent_finds):
                if now - rec["mono_ms"] > _CORRELATION_WINDOW_MS:
                    break
                if nearest is None:
                    nearest = rec
                if fqn in rec["ranks"]:
                    out.update(
                        correlated_find_id=rec["query_id"],
                        correlation_method="matched_result",
                        correlation_confidence="high",
                        retrieval_hit=True,
                        retrieval_rank=rec["ranks"][fqn],
                        ms_since_find=round(now - rec["mono_ms"], 1),
                    )
                    self._finds_since_call = 0
                    return out
            if nearest is not None:
                out.update(
                    correlated_find_id=nearest["query_id"],
                    correlation_method="nearest_previous",
                    correlation_confidence="medium",
                    retrieval_hit=False,
                    ms_since_find=round(now - nearest["mono_ms"], 1),
                )
            self._finds_since_call = 0
        except Exception:  # noqa: BLE001
            pass
        return out


_EMITTER: _Emitter | None = None


def emitter() -> _Emitter:
    global _EMITTER
    if _EMITTER is None:
        _EMITTER = _Emitter()
    return _EMITTER


def emit(event: str, **fields: Any) -> None:
    emitter().emit(event, **fields)


# --------------------------------------------------------------------------
# Offline aggregation (used by `toolrag stats`)
# --------------------------------------------------------------------------

def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 2)
    k = (len(s) - 1) * pct
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 2)


def _lat_stats(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "max": round(max(values), 2) if values else None,
    }


def load_events(
    since: str | None = None, metrics_dir: str | None = None
) -> list[dict[str, Any]]:
    """Read all JSONL events (optionally newer than ISO ``since``)."""
    d = Path(metrics_dir).expanduser() if metrics_dir else (
        Path(os.environ.get("TOOLRAG_METRICS_DIR", ""))
        if os.environ.get("TOOLRAG_METRICS_DIR")
        else Path.home() / ".cache" / "toolrag" / "metrics"
    )
    events: list[dict[str, Any]] = []
    if not d.exists():
        return events
    for fp in sorted(d.glob("events-*.jsonl")):
        try:
            for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if since and rec.get("ts", "") < since:
                    continue
                events.append(rec)
        except Exception:  # noqa: BLE001
            continue
    return events


def aggregate(events: list[dict[str, Any]], server: str | None = None) -> dict[str, Any]:
    """Turn raw events into an efficiency report. All token figures are
    *estimates* of schema-exposure savings, not host prompt accounting."""
    finds = [e for e in events if e.get("event") == "find_tools"]
    calls = [e for e in events if e.get("event") == "call_tool"]
    fulls = [e for e in events if e.get("event") == "get_full_schema"]
    snaps = [e for e in events if e.get("event") == "index_snapshot"]

    if server:
        calls = [e for e in calls if e.get("server") == server]

    latest_snap = snaps[-1] if snaps else {}
    baseline_per_turn = latest_snap.get("baseline_schema_tokens_est", 0)
    meta_per_turn = latest_snap.get("meta_schema_tokens_est", 0)

    # --- token economics (estimated schema-exposure savings) -------------
    meta_calls = len(finds) + len(calls) + len(fulls)
    find_payload = sum(e.get("response_tokens_est", 0) for e in finds)
    full_payload = sum(e.get("schema_tokens_est", 0) for e in fulls)
    baseline_cum = baseline_per_turn * meta_calls
    actual_cum = meta_per_turn * meta_calls + find_payload + full_payload
    savings = baseline_cum - actual_cum
    token_econ = {
        "baseline_tokens_per_turn": baseline_per_turn,
        "meta_tokens_per_turn": meta_per_turn,
        "meta_tool_invocations": meta_calls,
        "find_payload_tokens": find_payload,
        "full_schema_payload_tokens": full_payload,
        "estimated_baseline_cumulative": baseline_cum,
        "estimated_actual_cumulative": actual_cum,
        "estimated_savings_tokens": savings,
        "estimated_savings_pct": round(100 * savings / baseline_cum, 1)
        if baseline_cum else None,
        "note": "estimated schema-exposure savings, not host prompt accounting",
    }

    # --- call outcomes ---------------------------------------------------
    outcomes: dict[str, int] = {}
    for e in calls:
        outcomes[e.get("outcome", "?")] = outcomes.get(e.get("outcome", "?"), 0) + 1
    total_calls = len(calls)
    success = outcomes.get("success", 0)

    # --- retrieval proxy -------------------------------------------------
    with_find = [e for e in calls if e.get("correlation_method") in
                 ("matched_result", "nearest_previous")]
    hits = [e for e in calls if e.get("correlation_method") == "matched_result"]
    ranks = [e["retrieval_rank"] for e in hits if e.get("retrieval_rank")]
    no_find = [e for e in calls if e.get("correlation_method") == "none"]
    requery = [e.get("finds_since_previous_call", 0) for e in with_find]
    followed_find_ids = {e.get("correlated_find_id") for e in hits}
    no_followup = [e for e in finds if e.get("query_id") not in followed_find_ids]
    retrieval = {
        "calls_with_preceding_find": len(with_find),
        "hit_before_call_rate": round(len(hits) / len(with_find), 3)
        if with_find else None,
        "median_chosen_rank": _percentile([float(r) for r in ranks], 0.5),
        "mrr_proxy": round(sum(1.0 / r for r in ranks) / len(ranks), 3)
        if ranks else None,
        "calls_without_find": len(no_find),
        "mean_requery_before_call": round(sum(requery) / len(requery), 2)
        if requery else None,
        "find_without_followup": len(no_followup),
        "find_without_followup_rate": round(len(no_followup) / len(finds), 3)
        if finds else None,
    }

    # --- latency split ---------------------------------------------------
    latency = {
        "find_tools_ms": _lat_stats([e["latency_ms"] for e in finds
                                     if e.get("latency_ms") is not None]),
        "call_total_ms": _lat_stats([e["total_latency_ms"] for e in calls
                                     if e.get("total_latency_ms") is not None]),
        "client_session_ms": _lat_stats([e["client_session_ms"] for e in calls
                                         if e.get("client_session_ms") is not None]),
        "downstream_call_ms": _lat_stats([e["downstream_call_ms"] for e in calls
                                          if e.get("downstream_call_ms") is not None]),
    }

    # --- validation repair (per-run ordered scan) ------------------------
    by_run: dict[str, list[dict[str, Any]]] = {}
    for e in calls:
        by_run.setdefault(e.get("run_id", "?"), []).append(e)
    invalids = recovered = 0
    for run_calls in by_run.values():
        run_calls.sort(key=lambda e: e.get("ts_mono_ms", 0))
        for i, e in enumerate(run_calls):
            if e.get("outcome") != "invalid_arguments":
                continue
            invalids += 1
            for later in run_calls[i + 1:]:
                if (later.get("fqn") == e.get("fqn")
                        and later.get("outcome") == "success"
                        and later.get("ts_mono_ms", 0) - e.get("ts_mono_ms", 0)
                        <= _CORRELATION_WINDOW_MS):
                    recovered += 1
                    break
    repair = {
        "invalid_argument_calls": invalids,
        "invalid_argument_rate": round(invalids / total_calls, 3) if total_calls else None,
        "repair_recovery_rate": round(recovered / invalids, 3) if invalids else None,
    }

    # --- usage distribution ----------------------------------------------
    tool_calls: dict[str, int] = {}
    server_calls: dict[str, int] = {}
    for e in calls:
        tool_calls[e.get("fqn", "?")] = tool_calls.get(e.get("fqn", "?"), 0) + 1
        server_calls[e.get("server", "?")] = server_calls.get(e.get("server", "?"), 0) + 1
    retrieved: set[str] = set()
    for e in finds:
        for r in e.get("results", []):
            retrieved.add(r.get("fqn"))
    called = set(tool_calls.keys())
    usage = {
        "top_tools": sorted(tool_calls.items(), key=lambda kv: -kv[1])[:10],
        "top_servers": sorted(server_calls.items(), key=lambda kv: -kv[1]),
        "retrieved_never_called": sorted(retrieved - called)[:20],
        "called_without_retrieval": sorted(
            e.get("fqn") for e in no_find),
    }

    return {
        "window": {"events": len(events), "finds": len(finds),
                   "calls": total_calls, "full_schema_fetches": len(fulls),
                   "server_filter": server},
        "token_economics": token_econ,
        "call_outcomes": {"total": total_calls, "success": success,
                          "success_rate": round(success / total_calls, 3)
                          if total_calls else None, "breakdown": outcomes},
        "retrieval_quality": retrieval,
        "latency": latency,
        "validation_repair": repair,
        "usage": usage,
        "index": {k: latest_snap.get(k) for k in
                  ("server_count", "tool_count", "baseline_schema_tokens_est",
                   "failed_server_count", "ts")} if latest_snap else {},
    }
