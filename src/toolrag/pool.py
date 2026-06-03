"""Persistent downstream-session pool for the toolrag gateway.

Why: every cold downstream call pays ~500ms to spawn the subprocess + run the
MCP initialize handshake (measured via observability). This pool keeps one warm
``ClientSession`` per downstream server so only the FIRST call to a server pays
that cost.

Design (rubber-ducked with GPT-5.5), locked decisions:

* Runs on the CALLER's event loop (the gateway's meta-tools are ``async def``,
  which FastMCP awaits) — no second thread, no run_coroutine_threadsafe.
* ONE owner task per connection. The ``ClientSession`` and its anyio
  stdio/http context managers are entered, used, and closed ONLY inside that
  one task — this is the only anyio-safe way to keep them warm (avoids the
  "cancel scope exited in a different task" trap) and serialises calls on a
  single connection (no concurrent stdio writes). Different servers = different
  tasks = still parallel.
* Calls are delivered to the owner task via a bounded queue; results come back
  through per-request futures.
* Eviction policy: an in-flight timeout/cancel or any in-flight transport error
  POISONS the connection — we cancel the owner task (which unwinds the
  ``async with`` stack in its own task, reaping the subprocess) and the next
  call reconnects. A still-queued request that times out is just dropped.
* Reconnect is lazy (on next submit); idle connections are swept after a TTL.
* Automatic retry is only safe for pre-send failures (open/initialize), never
  for an in-flight failure (could duplicate side effects) — the caller decides.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable

from .config import ServerSpec
from .harvest import _spec_fingerprint

_SHUTDOWN = object()
MAX_QUEUE_PER_SERVER = 32
IDLE_TTL_SECONDS = float(os.environ.get("TOOLRAG_POOL_IDLE_TTL", "600"))
CLOSE_GRACE_SECONDS = 2.0


def _ms() -> float:
    return time.monotonic() * 1000.0


class ConnectionEvicted(Exception):
    """Raised into pending requests when their connection is evicted."""


@asynccontextmanager
async def _default_open(spec: ServerSpec) -> AsyncIterator[Any]:
    """Open a real downstream MCP session (not yet initialised)."""
    from mcp import ClientSession

    if spec.transport == "http":
        from mcp.client.streamable_http import streamablehttp_client

        async with streamablehttp_client(spec.url, headers=spec.headers) as (r, w, _):
            async with ClientSession(r, w) as s:
                yield s
    else:
        from mcp import StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(
            command=spec.command[0], args=spec.command[1:],
            env={**os.environ, **spec.env},
        )
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                yield s


@dataclass
class _Req:
    name: str
    args: dict[str, Any]
    fut: asyncio.Future
    enq_ms: float
    started: bool = False
    wait_ms: float | None = None
    down_ms: float | None = None


@dataclass
class _Entry:
    spec: ServerSpec
    inbox: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(MAX_QUEUE_PER_SERVER))
    ready: asyncio.Future = field(default=None)  # type: ignore[assignment]
    task: asyncio.Task | None = None
    closing: bool = False
    opened_at: float = 0.0
    open_ms: float = 0.0
    last_used: float = field(default_factory=time.monotonic)
    current: _Req | None = None
    fp: str = ""  # spec fingerprint this connection was opened against


class Pool:
    """Keeps warm downstream MCP sessions, one owner task per server."""

    def __init__(self, opener: Callable[[ServerSpec], Any] | None = None) -> None:
        self._opener = opener or _default_open
        self._conns: dict[str, _Entry] = {}
        self.closing = False
        self.stats: Counter = Counter()
        self._sweeper: asyncio.Task | None = None

    # -- public ----------------------------------------------------------
    async def submit(
        self, spec: ServerSpec, name: str, args: dict[str, Any],
        timeout: float, timings: dict[str, Any] | None = None,
    ) -> Any:
        if self.closing:
            raise RuntimeError("pool is shutting down")
        self._ensure_sweeper()
        key = spec.name
        entry = self._conns.get(key)
        cold = False
        if entry is None or entry.closing:
            # Insert BEFORE awaiting ready so concurrent first-callers share it.
            entry = _Entry(spec=spec, fp=_spec_fingerprint(spec))
            entry.ready = asyncio.get_event_loop().create_future()
            self._conns[key] = entry
            entry.task = asyncio.ensure_future(self._serve(key, entry))
            cold = True
        topen = _ms()
        try:
            await entry.ready
        except Exception:
            # open/initialize failed: pre-send, safe for the caller to retry.
            if self._conns.get(key) is entry:
                self._conns.pop(key, None)
            raise
        open_ms = (_ms() - topen) if cold else 0.0

        fut: asyncio.Future = asyncio.get_event_loop().create_future()
        req = _Req(name=name, args=args, fut=fut, enq_ms=_ms())
        await entry.inbox.put(req)
        try:
            res = await asyncio.wait_for(fut, timeout=timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            if req.started:
                self.stats["timeout"] += 1
                await self._evict(key, entry, "timeout")
            # else: still queued — owner will skip a done()/cancelled future
            raise
        entry.last_used = time.monotonic()
        if timings is not None:
            timings["pool"] = "cold" if cold else "warm"
            timings["pool_wait_ms"] = req.wait_ms
            timings["client_session_ms"] = round(open_ms, 2) if cold else 0.0
            timings["downstream_call_ms"] = req.down_ms
        return res

    async def aclose(self) -> None:
        self.closing = True
        if self._sweeper:
            self._sweeper.cancel()
        for key, entry in list(self._conns.items()):
            await self._evict(key, entry, "shutdown")

    # -- refresh support -------------------------------------------------
    def evict_servers_sync(self, expected: dict[str, str | None]) -> list[tuple[str, _Entry]]:
        """Generation-safe detach for an inventory refresh.

        ``expected`` maps server name -> the OLD spec fingerprint we intend to
        retire. We only detach an entry whose fingerprint still matches that old
        value: if a newer call already reconnected with a different (newer) spec,
        its fingerprint won't match and we leave it alone — this prevents the
        classic ``evict old foo -> reopen new foo -> late eviction kills the new
        one`` race.

        This is SYNCHRONOUS up to the return: it flips ``closing`` and pops every
        matched entry from ``_conns`` with no ``await`` in between, so the caller
        can swap the index state immediately afterwards with no window for a
        concurrent ``submit`` to reuse a stale connection. Actual teardown is
        deferred to ``teardown`` (which awaits)."""
        detached: list[tuple[str, _Entry]] = []
        for name, old_fp in expected.items():
            entry = self._conns.get(name)
            if entry is None or entry.closing:
                continue
            if old_fp is not None and entry.fp != old_fp:
                continue  # already a newer generation; don't touch it
            entry.closing = True
            self.stats["evict_refresh"] += 1
            if self._conns.get(name) is entry:
                self._conns.pop(name, None)
            detached.append((name, entry))
        return detached

    async def teardown(self, detached: list[tuple[str, _Entry]]) -> None:
        """Await the actual connection teardown for entries already detached by
        ``evict_servers_sync``. Cancels each owner task (which unwinds the anyio
        stack in its own task and reaps the subprocess)."""
        for _name, entry in detached:
            task = entry.task
            if task is None or task.done():
                continue
            task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(task), CLOSE_GRACE_SECONDS)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):  # noqa: BLE001
                if not task.done():
                    task.cancel()

    # -- internals -------------------------------------------------------
    def _ensure_sweeper(self) -> None:
        if self._sweeper is None or self._sweeper.done():
            try:
                self._sweeper = asyncio.ensure_future(self._sweep())
            except RuntimeError:
                self._sweeper = None

    async def _sweep(self) -> None:
        while not self.closing:
            await asyncio.sleep(min(60.0, max(5.0, IDLE_TTL_SECONDS / 4)))
            now = time.monotonic()
            for key, entry in list(self._conns.items()):
                if entry.closing or entry.current is not None:
                    continue
                if now - entry.last_used > IDLE_TTL_SECONDS:
                    await self._evict(key, entry, "idle")

    async def _serve(self, key: str, entry: _Entry) -> None:
        try:
            async with self._opener(entry.spec) as session:
                await session.initialize()
                entry.opened_at = time.monotonic()
                self.stats["open"] += 1
                if not entry.ready.done():
                    entry.ready.set_result(True)
                while True:
                    req = await entry.inbox.get()
                    if req is _SHUTDOWN:
                        return
                    if req.fut.cancelled() or req.fut.done():
                        continue
                    req.started = True
                    entry.current = req
                    now = _ms()
                    req.wait_ms = round(now - req.enq_ms, 2)
                    try:
                        res = await session.call_tool(req.name, req.args)
                        req.down_ms = round(_ms() - now, 2)
                        if not req.fut.done():
                            req.fut.set_result(res)
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:  # noqa: BLE001 - in-flight failure poisons conn
                        if not req.fut.done():
                            req.fut.set_exception(e)
                        raise
                    finally:
                        entry.current = None
        except asyncio.CancelledError:
            pass
        except Exception as e:  # noqa: BLE001
            if not entry.ready.done():
                entry.ready.set_exception(e)
        finally:
            entry.closing = True
            # fail anything still queued so callers don't hang
            try:
                while not entry.inbox.empty():
                    r = entry.inbox.get_nowait()
                    if r is not _SHUTDOWN and not r.fut.done():
                        r.fut.set_exception(ConnectionEvicted(key))
            except Exception:  # noqa: BLE001
                pass
            if self._conns.get(key) is entry:  # generation-safe removal
                self._conns.pop(key, None)

    async def _evict(self, key: str, entry: _Entry, reason: str) -> None:
        if entry.closing and self._conns.get(key) is not entry:
            return
        entry.closing = True
        self.stats[f"evict_{reason}"] += 1
        if self._conns.get(key) is entry:
            self._conns.pop(key, None)
        task = entry.task
        if task is None or task.done():
            return
        # try a graceful shutdown sentinel first (for idle), else cancel
        if reason == "idle":
            try:
                entry.inbox.put_nowait(_SHUTDOWN)  # type: ignore[arg-type]
            except Exception:  # noqa: BLE001
                pass
        else:
            task.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(task), CLOSE_GRACE_SECONDS)
        except (asyncio.TimeoutError, asyncio.CancelledError, Exception):  # noqa: BLE001
            if not task.done():
                task.cancel()


_POOL: Pool | None = None


def pool() -> Pool:
    global _POOL
    if _POOL is None:
        _POOL = Pool()
    return _POOL


def enabled() -> bool:
    return os.environ.get("TOOLRAG_NO_POOL", "") not in ("1", "true")
