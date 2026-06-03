"""Tests for the warm session pool.

No real MCP servers needed: we inject a fake connection opener so we can control
initialize/call_tool timing and failures, and count how many times each server is
actually opened (the whole point of the pool is to open once and reuse).

Run:  uv run python tests/pool_test.py
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager

from toolrag.config import ServerSpec
from toolrag.pool import Pool, ConnectionEvicted


def spec(name: str) -> ServerSpec:
    return ServerSpec(name, "stdio", command=["fake", name])


class FakeSession:
    def __init__(self, ctl: "FakeServer") -> None:
        self.ctl = ctl

    async def initialize(self) -> None:
        if self.ctl.init_delay:
            await asyncio.sleep(self.ctl.init_delay)
        if self.ctl.init_raises:
            raise RuntimeError("init boom")

    async def call_tool(self, name: str, args: dict):  # noqa: ANN201
        self.ctl.calls.append((name, args))
        if self.ctl.call_delay:
            await asyncio.sleep(self.ctl.call_delay)
        if self.ctl.call_raises:
            raise RuntimeError("call boom")
        return {"echo": name, "args": args, "open_id": self.ctl.open_id}


class FakeServer:
    """One per server name; tracks opens/closes and behaviour knobs."""

    def __init__(self) -> None:
        self.opens = 0
        self.closes = 0
        self.open_id = 0
        self.calls: list = []
        self.init_delay = 0.0
        self.init_raises = False
        self.call_delay = 0.0
        self.call_raises = False


class FakeOpener:
    def __init__(self) -> None:
        self.servers: dict[str, FakeServer] = {}

    def server(self, name: str) -> FakeServer:
        return self.servers.setdefault(name, FakeServer())

    def __call__(self, spec: ServerSpec):  # noqa: ANN201
        ctl = self.server(spec.name)

        @asynccontextmanager
        async def _open(_spec):
            ctl.opens += 1
            ctl.open_id += 1
            try:
                yield FakeSession(ctl)
            finally:
                ctl.closes += 1

        return _open(spec)


# ---------- individual cases ----------

async def t_warm_reuse() -> None:
    op = FakeOpener()
    p = Pool(opener=op)
    a = spec("alpha")
    timings: dict = {}
    r1 = await p.submit(a, "x", {"i": 1}, timeout=5, timings=timings)
    assert r1["echo"] == "x" and timings["pool"] == "cold"
    t2: dict = {}
    r2 = await p.submit(a, "y", {"i": 2}, timeout=5, timings=t2)
    assert r2["echo"] == "y" and t2["pool"] == "warm"
    assert op.server("alpha").opens == 1, "warm reuse must open exactly once"
    assert t2["client_session_ms"] == 0.0
    await p.aclose()
    print("ok  warm_reuse (1 open for 2 calls)")


async def t_same_server_serializes() -> None:
    op = FakeOpener()
    p = Pool(opener=op)
    a = spec("alpha")
    op.server("alpha").call_delay = 0.05
    await p.submit(a, "warm", {}, timeout=5)  # warm it
    order: list = []

    async def call(tag):
        await p.submit(a, tag, {}, timeout=5)
        order.append(tag)

    t0 = time.monotonic()
    await asyncio.gather(call("a"), call("b"), call("c"))
    elapsed = time.monotonic() - t0
    # serialized on one connection => ~3 * 0.05s, not overlapped
    assert elapsed >= 0.14, f"calls should serialize, took {elapsed:.3f}s"
    assert op.server("alpha").opens == 1
    await p.aclose()
    print("ok  same_server_serializes")


async def t_different_servers_parallel() -> None:
    op = FakeOpener()
    p = Pool(opener=op)
    for n in ("a", "b", "c"):
        op.server(n).call_delay = 0.1
    t0 = time.monotonic()
    await asyncio.gather(
        p.submit(spec("a"), "f", {}, timeout=5),
        p.submit(spec("b"), "f", {}, timeout=5),
        p.submit(spec("c"), "f", {}, timeout=5),
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 0.25, f"different servers should run in parallel, took {elapsed:.3f}s"
    await p.aclose()
    print("ok  different_servers_parallel")


async def t_open_failure_then_reconnect() -> None:
    op = FakeOpener()
    p = Pool(opener=op)
    a = spec("alpha")
    op.server("alpha").init_raises = True
    try:
        await p.submit(a, "x", {}, timeout=5)
        raise AssertionError("expected init failure to propagate")
    except RuntimeError:
        pass
    # entry must be removed so a retry can reconnect
    assert "alpha" not in p._conns
    op.server("alpha").init_raises = False
    r = await p.submit(a, "x", {}, timeout=5)
    assert r["echo"] == "x"
    assert op.server("alpha").opens == 2  # failed open + successful reopen
    await p.aclose()
    print("ok  open_failure_then_reconnect")


async def t_inflight_failure_evicts() -> None:
    op = FakeOpener()
    p = Pool(opener=op)
    a = spec("alpha")
    await p.submit(a, "warm", {}, timeout=5)
    op.server("alpha").call_raises = True
    try:
        await p.submit(a, "x", {}, timeout=5)
        raise AssertionError("expected downstream error")
    except RuntimeError:
        pass
    await asyncio.sleep(0.05)  # let owner task unwind
    assert "alpha" not in p._conns, "in-flight failure must evict the connection"
    op.server("alpha").call_raises = False
    r = await p.submit(a, "x", {}, timeout=5)  # lazy reconnect
    assert r["echo"] == "x"
    assert op.server("alpha").opens == 2
    await p.aclose()
    print("ok  inflight_failure_evicts")


async def t_inflight_timeout_evicts() -> None:
    op = FakeOpener()
    p = Pool(opener=op)
    a = spec("alpha")
    op.server("alpha").call_delay = 1.0
    try:
        await p.submit(a, "slow", {}, timeout=0.1)
        raise AssertionError("expected timeout")
    except asyncio.TimeoutError:
        pass
    await asyncio.sleep(0.05)
    assert "alpha" not in p._conns, "in-flight timeout must evict"
    assert p.stats["timeout"] == 1
    await p.aclose()
    print("ok  inflight_timeout_evicts")


async def t_shutdown_closes_all() -> None:
    op = FakeOpener()
    p = Pool(opener=op)
    for n in ("a", "b"):
        await p.submit(spec(n), "x", {}, timeout=5)
    await p.aclose()
    await asyncio.sleep(0.05)
    assert op.server("a").closes == 1 and op.server("b").closes == 1
    # submit after close is rejected
    try:
        await p.submit(spec("a"), "x", {}, timeout=5)
        raise AssertionError("submit after close must fail")
    except RuntimeError:
        pass
    print("ok  shutdown_closes_all")


async def t_concurrent_cold_shares_one_open() -> None:
    op = FakeOpener()
    p = Pool(opener=op)
    a = spec("alpha")
    op.server("alpha").init_delay = 0.05
    await asyncio.gather(*[p.submit(a, f"c{i}", {}, timeout=5) for i in range(4)])
    assert op.server("alpha").opens == 1, "concurrent cold callers must share one open"
    await p.aclose()
    print("ok  concurrent_cold_shares_one_open")


async def t_refresh_evict_matching_fp() -> None:
    """A refresh that retires a server's OLD fingerprint must close its warm
    connection (so the next call reconnects with the new config)."""
    from toolrag.harvest import _spec_fingerprint

    op = FakeOpener()
    p = Pool(opener=op)
    a = spec("alpha")
    await p.submit(a, "warm", {}, timeout=5)  # open it
    assert op.server("alpha").opens == 1
    old_fp = _spec_fingerprint(a)
    detached = p.evict_servers_sync({"alpha": old_fp})
    assert [n for n, _ in detached] == ["alpha"]
    assert "alpha" not in p._conns, "matched entry must be detached synchronously"
    await p.teardown(detached)
    await asyncio.sleep(0.02)
    assert op.server("alpha").closes == 1, "old connection must be torn down"
    await p.aclose()
    print("ok  refresh_evict_matching_fp")


async def t_refresh_evict_skips_newer_generation() -> None:
    """If the live connection's fingerprint no longer matches the OLD one we were
    asked to retire (a newer call already reconnected with the new spec), eviction
    must NOT touch it — otherwise we'd kill the replacement."""
    op = FakeOpener()
    p = Pool(opener=op)
    a = spec("alpha")
    await p.submit(a, "warm", {}, timeout=5)
    detached = p.evict_servers_sync({"alpha": "deadbeefdeadbeef"})  # stale/old fp
    assert detached == [], "must not detach a non-matching (newer) connection"
    assert "alpha" in p._conns, "live connection must survive a stale eviction"
    await p.aclose()
    print("ok  refresh_evict_skips_newer_generation")


async def main() -> None:
    for fn in (
        t_warm_reuse,
        t_same_server_serializes,
        t_different_servers_parallel,
        t_open_failure_then_reconnect,
        t_inflight_failure_evicts,
        t_inflight_timeout_evicts,
        t_shutdown_closes_all,
        t_concurrent_cold_shares_one_open,
        t_refresh_evict_matching_fp,
        t_refresh_evict_skips_newer_generation,
    ):
        await fn()
    print("\nALL POOL TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
