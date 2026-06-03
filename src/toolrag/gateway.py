"""toolrag gateway — a single MCP server that fronts all the user's MCP servers.

The model sees only THREE tools instead of dozens:

  find_tools(task, k)        -> RAG retrieval; returns top-k tool cards
  call_tool(server,name,args)-> validates args, proxies the real call, and on
                                bad args returns precise, model-actionable repair
                                guidance (incl. matching enum values) instead of
                                a raw downstream error
  get_full_schema(name)      -> on-demand full schema for tools with big enums

A 4th tool, get_result(id, path), is registered ONLY when the opt-in result-guard
is configured to spill (TOOLRAG_MAX_RESULT_TOKENS>0): it serves back the full
original of a result that call_tool truncated (CCR retrieve loop).

This is the per-prompt RAG layer that off-the-shelf CLIs can't do natively:
token cost is ~constant regardless of how many downstream tools exist, and tool
selection happens fresh every turn.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .canonical import CanonicalTool, estimate_tokens
from .config import ServerSpec, discover
from .harvest import (
    _spec_fingerprint,
    harvest,
    harvest_async,
    harvest_async_cached,
    save_cache,
)
from .index import ToolIndex
from .result_guard import guard_result, guard_retrievable, read_result
from . import metrics
from . import pool as _pool


@dataclass
class IndexState:
    """One atomically-swappable snapshot of the whole gateway inventory.

    Replacing the old ``_INDEX``/``_SPECS``/``_META_TOKENS`` globals with a single
    bundle is the core correctness fix: every meta-tool captures the *current*
    bundle ONCE at entry, so an index, its server specs, and its fingerprints can
    never be observed half-updated. A refresh builds a brand-new bundle off to the
    side and swaps the single ``_STATE`` reference — atomic under single-thread
    asyncio (no reader can see a torn write)."""

    index: ToolIndex
    specs: dict[str, ServerSpec]
    fingerprints: dict[str, str]
    meta_tokens: int
    built_at: float
    generation: int = 0
    failures: dict[str, str] = field(default_factory=dict)


_STATE: IndexState | None = None
_INDEX_LOCK: asyncio.Lock | None = None
_GENERATION = 0


def _build_state(specs, tools, failures, build_ms: float,
                 prior: IndexState | None = None) -> IndexState:
    """Construct a fresh IndexState from harvested tools and emit the snapshot
    metric. Working-set priors are carried forward from ``prior`` (intersected
    with surviving FQNs) so retrieval stays stable across a refresh."""
    global _GENERATION
    _GENERATION += 1
    index = ToolIndex(tools)
    if prior is not None:
        index.seed_usage(prior.index.usage)
    state = IndexState(
        index=index,
        specs={s.name: s for s in specs},
        fingerprints={s.name: _spec_fingerprint(s) for s in specs},
        meta_tokens=_meta_tool_tokens(),
        built_at=time.time(),
        generation=_GENERATION,
        failures=dict(failures or {}),
    )
    baseline = sum(t.full_tokens for t in tools)
    metrics.emit(
        "index_snapshot",
        server_count=len(specs),
        tool_count=len(tools),
        baseline_schema_tokens_est=baseline,
        meta_schema_tokens_est=state.meta_tokens,
        index_build_ms=build_ms,
        failed_server_count=len(failures),
        failed_servers=sorted(failures.keys()),
        generation=state.generation,
    )
    return state


def _ensure_state() -> IndexState:
    """Synchronous build — for CLI / prewarm (no running loop)."""
    global _STATE
    if _STATE is None:
        specs = discover()
        t0 = metrics.monotonic_ms()
        tools, failures = harvest(specs)
        _STATE = _build_state(specs, tools, failures,
                              round(metrics.monotonic_ms() - t0, 2))
    return _STATE


async def _ensure_state_async() -> IndexState:
    """Awaitable build — for the async meta-tools (running loop).

    Guarded by a lock so two concurrent first-calls can't both harvest; the
    double-check inside the lock makes the second waiter a no-op. Also starts the
    background config-watch task lazily, now that we know a loop is running."""
    global _STATE, _INDEX_LOCK
    _ensure_watch()
    if _STATE is not None:
        return _STATE
    if _INDEX_LOCK is None:
        _INDEX_LOCK = asyncio.Lock()
    async with _INDEX_LOCK:
        if _STATE is None:
            specs = discover()
            t0 = metrics.monotonic_ms()
            tools, failures = await harvest_async_cached(specs)
            _STATE = _build_state(specs, tools, failures,
                                  round(metrics.monotonic_ms() - t0, 2))
    return _STATE


# ---------- inventory refresh (one centralized path for all triggers) ----------

_REFRESH_LOCK: asyncio.Lock | None = None


def _group_by_server(tools) -> dict[str, list]:
    out: dict[str, list] = {}
    for t in tools:
        out.setdefault(t.server, []).append(t)
    return out


async def refresh(reason: str, *, force: bool = False) -> dict[str, Any]:
    """Rebuild the inventory and atomically swap it in. This is the SINGLE path
    every trigger (config-watch, SIGHUP, lazy first build) funnels through, so
    the diff/last-known-good/eviction logic can never diverge between callers.

    Strategy (locked with GPT-5.5):
      * Re-``discover()`` and fingerprint every spec. mtime is only a wake hint;
        the fingerprint set is the decisive comparison (also catches brand-new
        config files).
      * Harvest ONLY added + changed servers, on throwaway connections (never the
        warm pool — that would entangle the refresh plane with the call plane).
      * UNCHANGED servers carry their prior tools forward verbatim (last-known-
        good by construction — same spec, same tools).
      * A CHANGED server that fails to re-harvest is marked unavailable; we do
        NOT keep its old callable tools (the user deliberately replaced it).
      * REMOVED servers are dropped and their warm connections evicted.
      * Working-set priors carry forward, intersected with surviving FQNs.
      * Pool eviction for changed/removed is generation-safe (only retires the
        exact old connection), then the single ``_STATE`` ref is swapped.
    """
    global _STATE, _REFRESH_LOCK
    if _REFRESH_LOCK is None:
        _REFRESH_LOCK = asyncio.Lock()
    # One refresh at a time. A second trigger that arrives while we hold the lock
    # will re-discover after we finish and short-circuit if nothing changed
    # (coalescing) — so duplicate triggers don't cause duplicate harvests.
    async with _REFRESH_LOCK:
        return await _refresh_locked(reason, force)


async def _refresh_locked(reason: str, force: bool) -> dict[str, Any]:
    global _STATE
    t0 = metrics.monotonic_ms()
    prior = _STATE
    new_specs = discover()
    new_by = {s.name: s for s in new_specs}
    new_fp = {n: _spec_fingerprint(s) for n, s in new_by.items()}

    # Cold start (or post-failure): no prior state — just do a full build.
    if prior is None:
        tools, failures = await harvest_async(new_specs)
        _STATE = _build_state(new_specs, tools, failures,
                              round(metrics.monotonic_ms() - t0, 2))
        metrics.emit("inventory_refresh", reason=reason, changed=True,
                     cold_start=True, added=len(new_by), removed=0, changed_count=0,
                     server_count=len(new_by), tool_count=len(tools),
                     failed_servers=sorted(failures.keys()),
                     refresh_ms=round(metrics.monotonic_ms() - t0, 2),
                     generation=_STATE.generation)
        return {"changed": True, "reason": reason, "added": sorted(new_by),
                "removed": [], "changed_servers": [], "generation": _STATE.generation}

    old_fp = prior.fingerprints
    added = [n for n in new_by if n not in old_fp]
    removed = [n for n in old_fp if n not in new_by]
    changed = [n for n in new_by if n in old_fp and new_fp[n] != old_fp[n]]
    unchanged = [n for n in new_by if n in old_fp and new_fp[n] == old_fp[n]]

    if force:
        # Re-harvest everything: treat every surviving server as needing harvest.
        changed = [n for n in new_by if n not in added]
        unchanged = []

    if not added and not removed and not changed:
        # Coalesced / nothing changed: cheap no-op (just file reads + sha1).
        metrics.emit("inventory_refresh", reason=reason, changed=False,
                     added=0, removed=0, changed_count=0,
                     server_count=len(new_by),
                     refresh_ms=round(metrics.monotonic_ms() - t0, 2),
                     generation=prior.generation)
        return {"changed": False, "reason": reason, "generation": prior.generation}

    # Harvest only the delta, on throwaway connections (not the warm pool).
    delta_specs = [new_by[n] for n in (added + changed)]
    dtools, dfailures = (await harvest_async(delta_specs)) if delta_specs else ([], {})
    fresh_by_server = _group_by_server(dtools)
    prior_by_server = _group_by_server(prior.index.tools)

    new_tools: list = []
    for n in unchanged:                       # last-known-good (spec unchanged)
        new_tools.extend(prior_by_server.get(n, []))
    for n in added + changed:                 # fresh; failed harvest => no tools
        new_tools.extend(fresh_by_server.get(n, []))

    # Failures: keep prior failures for servers we did NOT re-harvest; overlay the
    # delta's failures (changed-and-failed lands here, marking it unavailable).
    failures: dict[str, str] = {
        n: v for n, v in prior.failures.items() if n in unchanged
    }
    failures.update(dfailures)

    new_state = _build_state(new_specs, new_tools, failures,
                             round(metrics.monotonic_ms() - t0, 2), prior=prior)

    # Pool: retire warm connections for changed+removed servers, generation-safe,
    # synchronously (no await) BEFORE the swap so no in-flight submit can reuse a
    # stale connection; then await the actual teardown.
    stale_fps: dict[str, str | None] = {n: old_fp[n] for n in changed}
    stale_fps.update({n: old_fp[n] for n in removed})
    detached = _pool.pool().evict_servers_sync(stale_fps) if stale_fps else []
    _STATE = new_state
    if detached:
        await _pool.pool().teardown(detached)

    try:
        save_cache(new_specs, new_tools, failures)
    except Exception:  # noqa: BLE001 - cache persistence is best-effort
        pass

    metrics.emit("inventory_refresh", reason=reason, changed=True,
                 added=len(added), removed=len(removed), changed_count=len(changed),
                 unchanged=len(unchanged), server_count=len(new_by),
                 tool_count=len(new_tools), failed_servers=sorted(failures.keys()),
                 evicted_servers=sorted(n for n, _ in detached),
                 refresh_ms=round(metrics.monotonic_ms() - t0, 2),
                 generation=new_state.generation)
    return {"changed": True, "reason": reason, "added": sorted(added),
            "removed": sorted(removed), "changed_servers": sorted(changed),
            "generation": new_state.generation}


# ---------- background config-watch + manual refresh trigger ----------

_WATCH_TASK: asyncio.Task | None = None
_SIGHUP_INSTALLED = False


def _watch_disabled() -> bool:
    return os.environ.get("TOOLRAG_NO_WATCH", "") in ("1", "true")


def _ensure_watch() -> None:
    """Start the background config-watch task once, lazily, on the running loop.
    Also installs the SIGHUP manual-refresh handler here, because this runs on
    FastMCP's actual event loop (``run()`` is too early — FastMCP creates its own
    loop)."""
    global _WATCH_TASK
    _install_sighup()
    if _watch_disabled():
        return
    if _WATCH_TASK is not None and not _WATCH_TASK.done():
        return
    try:
        _WATCH_TASK = asyncio.ensure_future(_config_watch())
    except RuntimeError:           # no running loop yet (sync prewarm) — retry later
        _WATCH_TASK = None


async def _config_watch() -> None:
    """Periodically re-discover and refresh if the spec fingerprints changed.

    Using a timer as the wake source (rather than per-file mtime watches) keeps
    v1 simple and is cheap: ``discover()`` only reads a handful of small JSON
    files, and ``refresh`` short-circuits to a no-op unless the fingerprint set
    actually changed — so a quiet config costs ~nothing per tick, and harvest
    only runs for the servers that genuinely changed."""
    interval = float(os.environ.get("TOOLRAG_WATCH_INTERVAL", "10"))
    while True:
        try:
            await asyncio.sleep(interval)
            await refresh("config-watch")
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - never let the watcher die on a transient
            pass


def _install_sighup() -> None:
    """SIGHUP => force a full re-harvest. This is the manual refresh path for a
    long-lived gateway daemon (``kill -HUP <pid>``) without adding a 4th tool to
    the model-facing surface. Installed once; idempotent."""
    global _SIGHUP_INSTALLED
    if _SIGHUP_INSTALLED:
        return
    import signal

    def _handler(*_a) -> None:
        try:
            asyncio.ensure_future(refresh("sighup", force=True))
        except RuntimeError:
            pass

    try:
        asyncio.get_event_loop().add_signal_handler(signal.SIGHUP, _handler)
        _SIGHUP_INSTALLED = True
    except (NotImplementedError, RuntimeError, ValueError, AttributeError):
        pass  # platform without SIGHUP / no loop — manual refresh simply absent


def _meta_tool_tokens() -> int:
    """Stable estimate of the context cost of advertising the 3 meta-tools."""
    from .cli import _meta_tool_tokens as _m

    try:
        return _m()
    except Exception:  # noqa: BLE001
        return 250


# ---------- argument validation + repair ----------

def _validate(tool: CanonicalTool, args: dict[str, Any]) -> list[dict[str, Any]]:
    """Return a list of structured problems; empty == valid."""
    try:
        from jsonschema import Draft7Validator
    except Exception:
        return []
    schema = tool.input_schema or {}
    problems: list[dict[str, Any]] = []
    for err in Draft7Validator(schema).iter_errors(args):
        path = "/".join(str(p) for p in err.absolute_path) or "(root)"
        entry: dict[str, Any] = {"field": path, "problem": err.message}
        # enum repair: surface candidate allowed values that resemble the input
        if err.validator == "enum":
            allowed = err.validator_value or []
            cand = _closest_enum(err.instance, allowed)
            if cand:
                entry["did_you_mean"] = cand
        problems.append(entry)
    return problems


def _closest_enum(value: Any, allowed: list[Any], n: int = 10) -> list[Any]:
    from .text import tokenize

    vt = set(tokenize(str(value)))
    scored = []
    for a in allowed:
        at = set(tokenize(str(a)))
        overlap = len(vt & at)
        sub = 1 if str(value).lower() in str(a).lower() else 0
        if overlap or sub:
            scored.append((overlap + sub, a))
    scored.sort(key=lambda x: -x[0])
    return [a for _, a in scored[:n]] or allowed[:n]


# ---------- downstream proxy ----------

async def _proxy_call(
    spec: ServerSpec, name: str, args: dict[str, Any],
    timings: dict[str, float] | None = None,
) -> Any:
    """Proxy a downstream MCP call. If ``timings`` is given, fills
    ``client_session_ms`` (connect + initialize) and ``downstream_call_ms``
    (the actual tool execution) so we can tell session spin-up from real work."""
    from mcp import ClientSession

    from .metrics import monotonic_ms

    def _split(t0: float, t1: float, t2: float) -> None:
        if timings is not None:
            timings["client_session_ms"] = round(t1 - t0, 2)
            timings["downstream_call_ms"] = round(t2 - t1, 2)

    if spec.transport == "http":
        from mcp.client.streamable_http import streamablehttp_client

        t0 = monotonic_ms()
        async with streamablehttp_client(spec.url, headers=spec.headers) as (r, w, _):
            async with ClientSession(r, w) as s:
                await s.initialize()
                t1 = monotonic_ms()
                res = await s.call_tool(name, args)
                _split(t0, t1, monotonic_ms())
                return res
    from mcp import StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=spec.command[0], args=spec.command[1:], env={**os.environ, **spec.env}
    )
    t0 = monotonic_ms()
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            t1 = monotonic_ms()
            res = await s.call_tool(name, args)
            _split(t0, t1, monotonic_ms())
            return res


def _normalize(res: Any) -> Any:
    """Downstream call results may be pydantic models (CallToolResult) or plain
    dicts (fakes/tests). Return a JSON-serialisable form."""
    return res.model_dump() if hasattr(res, "model_dump") else res


# ---------- MCP server ----------

def build_server():  # noqa: ANN201 - FastMCP type
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("toolrag")

    @mcp.tool()
    async def find_tools(task: str, k: int = 5, server: str | None = None) -> dict[str, Any]:
        """Retrieve the most relevant downstream tools for a task. ALWAYS call
        this before call_tool. `task` = a short natural-language description of
        what you want to do; returns ranked tool cards with names, args and
        usage guidance. Optionally pass `server=` to restrict results to a single
        downstream MCP server (e.g. when you already know which server you want);
        an exact tool name or `server/name` in `task` is pinned to the top."""
        state = await _ensure_state_async()
        idx = state.index
        t0 = metrics.monotonic_ms()
        # server= is a hard filter: reject an unknown server up front with a
        # MACHINE-READABLE hint (available_servers list), not a silent fallback.
        if server is not None:
            known = idx.servers()
            if server.lower() not in {s.lower() for s in known}:
                latency_ms = round(metrics.monotonic_ms() - t0, 2)
                payload = {
                    "task": task,
                    "server": server,
                    "results": [],
                    "error": "unknown_server",
                    "available_servers": known,
                    "hint": ("server not found; retry with one of "
                             "available_servers, or omit server to search all."),
                }
                try:
                    metrics.emit(
                        "find_tools",
                        query_hash=metrics.hash_text(task),
                        k=k, result_count=0,
                        server_filter=server, server_unknown=True,
                        latency_ms=latency_ms,
                    )
                except Exception:  # noqa: BLE001
                    pass
                return payload
        hits = idx.find(task, k=k, server=server)
        latency_ms = round(metrics.monotonic_ms() - t0, 2)
        results = [{**t.card(), "score": score} for t, score in hits]
        pinned_fqns = [t.fqn for t in idx.pinned(task, server)]
        pin_fired = bool(hits and pinned_fqns and hits[0][0].fqn in pinned_fqns)
        payload = {
            "task": task,
            "results": results,
            "hint": "Pick one and call call_tool(server, name, arguments).",
        }
        if server is not None:
            payload["server"] = server
        try:
            query_id = uuid.uuid4().hex
            ranks = {t.fqn: i + 1 for i, (t, _s) in enumerate(hits)}
            metrics.emitter().record_find(query_id, ranks)
            metrics.emit(
                "find_tools",
                query_id=query_id,
                query_hash=metrics.hash_text(task),
                query=(task if metrics.emitter().raw else None),
                query_len_chars=len(task or ""),
                query_tokens_est=estimate_tokens(task),
                k=k,
                result_count=len(hits),
                server_filter=server,
                server_unknown=False,
                pin_fired=pin_fired,
                pinned_fqn=(pinned_fqns[0] if pin_fired else None),
                results=[
                    {"fqn": t.fqn, "rank": i + 1, "score": round(s, 4),
                     "card_tokens_est": estimate_tokens(results[i])}
                    for i, (t, s) in enumerate(hits)
                ],
                latency_ms=latency_ms,
                response_tokens_est=estimate_tokens(payload),
            )
        except Exception:  # noqa: BLE001
            pass
        return payload

    @mcp.tool()
    async def call_tool(server: str, name: str, arguments: dict | None = None) -> dict[str, Any]:
        """Invoke a downstream tool by server + name with arguments. If the tool
        is unknown or arguments are invalid, returns structured guidance to fix
        the call (including matching enum values) rather than failing."""
        state = await _ensure_state_async()
        idx = state.index
        arguments = arguments or {}
        t_start = metrics.monotonic_ms()
        timings: dict[str, float] = {}
        outcome = "success"
        error_class = None
        result_tokens = 0
        result_meta: dict[str, Any] = {}
        validation_count = 0
        # FQN-first resolution: server+name is authoritative, so two servers can
        # expose the same bare tool name without colliding.
        tool = idx.get(name, server=server)
        fqn = tool.fqn if tool is not None else f"{server}/{name}"

        def _record(resp: dict[str, Any]) -> dict[str, Any]:
            try:
                corr = metrics.emitter().correlate_call(fqn)
                metrics.emit(
                    "call_tool", server=server, name=name, fqn=fqn,
                    arg_keys=sorted(arguments.keys()),
                    arg_hash=metrics.hash_text(
                        json.dumps(arguments, sort_keys=True, default=str)),
                    arg_tokens_est=estimate_tokens(arguments),
                    outcome=outcome, error_class=error_class,
                    validation_error_count=validation_count,
                    total_latency_ms=round(metrics.monotonic_ms() - t_start, 2),
                    validation_ms=timings.get("validation_ms"),
                    client_session_ms=timings.get("client_session_ms"),
                    downstream_call_ms=timings.get("downstream_call_ms"),
                    pool=timings.get("pool"),
                    pool_wait_ms=timings.get("pool_wait_ms"),
                    result_tokens_est=result_meta.get(
                        "result_tokens_est", result_tokens),
                    result_returned_tokens_est=result_meta.get(
                        "result_returned_tokens_est"),
                    result_truncated=result_meta.get("result_truncated"),
                    result_spilled=result_meta.get("result_spilled"),
                    result_retrievable=result_meta.get("result_retrievable"),
                    **corr,
                )
            except Exception:  # noqa: BLE001
                pass
            return resp

        if tool is None:
            # The tool resolved against the card the model saw last turn but is
            # gone now — either the inventory was refreshed (server reconfigured/
            # removed) or the name was never valid. Inter-turn staleness is normal
            # in a long-lived gateway, so we don't try to prevent it; we fail
            # cleanly and tell the model to re-discover rather than silently
            # routing to a same-named tool on a different server.
            outcome = "tool_not_available"
            sugg = idx.find(f"{server} {name}", k=5)
            cands = idx.candidates(name)
            return _record({
                "error": "tool_not_available",
                "tool": f"{server}/{name}",
                "message": (
                    f"Tool '{server}/{name}' is not in the current inventory "
                    "(it may have been reconfigured or removed). Call find_tools "
                    "again to get fresh tool cards."
                ),
                "same_name_on": [t.fqn for t in cands],
                "did_you_mean": [t.fqn for t, _ in sugg],
            })
        tv = metrics.monotonic_ms()
        problems = _validate(tool, arguments)
        timings["validation_ms"] = round(metrics.monotonic_ms() - tv, 2)
        if problems:
            outcome = "invalid_arguments"
            validation_count = len(problems)
            return _record({
                "error": "invalid_arguments",
                "tool": tool.fqn,
                "required": tool.required,
                "args": tool.arg_types,
                "problems": problems,
                "message": "Fix the arguments and call call_tool again.",
            })
        spec = state.specs.get(tool.server)
        if spec is None:
            outcome = "no_server_spec"
            return _record({"error": "no_server_spec", "tool": tool.fqn})
        try:
            if _pool.enabled():
                timeout = float(os.environ.get("TOOLRAG_CALL_TIMEOUT", "120"))
                raw = await _pool.pool().submit(
                    spec, tool.name, arguments, timeout=timeout, timings=timings)
            else:
                raw = await _proxy_call(spec, tool.name, arguments, timings)
            result = _normalize(raw)
            idx.note_usage(tool.fqn)
            # Bound the size of large results so a single call can't flood the
            # context (opt-in; no-op unless TOOLRAG_MAX_RESULT_TOKENS is set).
            result, result_meta = guard_result(result, tool.fqn)
            result_tokens = result_meta.get(
                "result_returned_tokens_est", result_meta["result_tokens_est"])
            return _record({"tool": tool.fqn, "result": result})
        except Exception as e:  # noqa: BLE001
            outcome = "downstream_error"
            error_class = type(e).__name__
            return _record({"error": "downstream_error", "tool": tool.fqn,
                            "message": f"{type(e).__name__}: {e}"[:300]})

    @mcp.tool()
    async def get_full_schema(name: str, server: str | None = None) -> dict[str, Any]:
        """Return the complete (un-slimmed) input schema for a tool, including
        full enums. Use only when find_tools' slimmed schema is insufficient.
        `name` may be a bare tool name or a fully-qualified `server/name`; pass
        `server` to disambiguate when two servers share a tool name."""
        state = await _ensure_state_async()
        idx = state.index
        t0 = metrics.monotonic_ms()
        tool = idx.get(name, server=server)
        if tool is None:
            # Distinguish "ambiguous bare name" from "no such tool" so the model
            # knows to re-issue with a server rather than give up.
            cands = idx.candidates(name) if server is None else []
            if len(cands) > 1:
                metrics.emit("get_full_schema", requested_name=name, found=False,
                             ambiguous=True, candidate_count=len(cands),
                             latency_ms=round(metrics.monotonic_ms() - t0, 2))
                return {
                    "error": "ambiguous_tool",
                    "name": name,
                    "message": "Multiple servers expose this tool name; pass "
                               "server= to disambiguate.",
                    "candidates": [t.fqn for t in cands],
                }
            metrics.emit("get_full_schema", requested_name=name, found=False,
                         latency_ms=round(metrics.monotonic_ms() - t0, 2))
            return {"error": "unknown_tool", "name": name}
        resp = {"tool": tool.fqn, "inputSchema": tool.input_schema,
                "required": tool.required}
        metrics.emit("get_full_schema", requested_name=name, resolved_fqn=tool.fqn,
                     found=True, latency_ms=round(metrics.monotonic_ms() - t0, 2),
                     schema_tokens_est=estimate_tokens(resp))
        return resp

    # 4th meta-tool, registered ONLY when the result-guard is configured to spill
    # (otherwise nothing is ever retrievable and the tool would be dead schema tax
    # on every turn). Closes the CCR loop: call_tool spills -> get_result fetches.
    if guard_retrievable():
        @mcp.tool()
        async def get_result(id: str, path: list | None = None) -> dict[str, Any]:
            """Retrieve a result that a prior call_tool TRUNCATED to fit the context
            budget. `id` is the `_toolrag.spill_id` from that result. Prefer passing
            `path` — a list of keys/indices (e.g. ["structuredContent","items",0,
            "name"]) — to fetch only the field you need instead of re-loading the
            whole (possibly large) result. Without `path`, returns the full original
            result verbatim."""
            t0 = metrics.monotonic_ms()
            resp = await asyncio.to_thread(read_result, id, path)
            err = resp.get("error") if isinstance(resp, dict) else None
            metrics.emit("get_result", requested_id=id, has_path=bool(path),
                         found=err is None, error=err,
                         file_bytes=resp.get("file_bytes") if isinstance(resp, dict) else None,
                         returned_tokens_est=estimate_tokens(resp),
                         latency_ms=round(metrics.monotonic_ms() - t0, 2))
            return resp

    return mcp


def run() -> None:
    # Prewarm the index synchronously BEFORE the event loop starts so the first
    # find_tools/call_tool is fast and there's no harvest-on-running-loop clash.
    try:
        _ensure_state()
    except Exception:  # noqa: BLE001 - fail open; async path will retry lazily
        pass

    import atexit

    def _shutdown() -> None:
        # Ordering matters: cancel the background watch/refresh task BEFORE tearing
        # down the pool, so a refresh can't be mid-flight evicting connections
        # while we're closing them. (At true process exit the FastMCP loop is
        # already gone, so this is best-effort; the pid's death reaps children.)
        global _WATCH_TASK
        if _WATCH_TASK is not None:
            try:
                _WATCH_TASK.cancel()
            except Exception:  # noqa: BLE001
                pass
        try:
            asyncio.run(_pool.pool().aclose())
        except Exception:  # noqa: BLE001
            pass

    atexit.register(_shutdown)
    build_server().run()


if __name__ == "__main__":
    run()
