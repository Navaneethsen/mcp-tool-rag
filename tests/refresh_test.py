"""Phase 2 tests: centralized inventory refresh.

Drives ``gateway.refresh`` with monkeypatched discover/harvest so no real MCP
servers are needed. Verifies the spec diff, last-known-good, drop-on-remove,
changed-but-failed => unavailable, usage carry-forward, and no-op coalescing.

Run:  uv run python tests/refresh_test.py
"""

from __future__ import annotations

import asyncio

from toolrag import gateway as G
from toolrag.canonical import CanonicalTool
from toolrag.config import ServerSpec

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"ok  {name}")
    else:
        FAIL += 1
        print(f"FAIL {name} :: {detail}")


# ---- controllable fakes ----
_SPECS: list[ServerSpec] = []
_FAIL_SERVERS: set[str] = set()


def _schema() -> dict:
    return {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}


def _spec(name: str, ver: str = "1") -> ServerSpec:
    # command carries a version token so changing it changes the fingerprint.
    return ServerSpec(name, "stdio", command=["run", name, ver], source="test")


async def _fake_harvest_async(specs, *, timeout: float = 12.0):
    tools, failures = [], {}
    for s in specs:
        if s.name in _FAIL_SERVERS:
            failures[s.name] = "timeout>12s"
            continue
        # one tool per server, named t_<server>
        tools.append(CanonicalTool(s.name, f"t_{s.name}", f"{s.name} tool", _schema()))
    return tools, failures


def _install_fakes() -> None:
    G.discover = lambda *a, **k: list(_SPECS)            # type: ignore[assignment]
    G.harvest_async = _fake_harvest_async                 # type: ignore[assignment]
    G.save_cache = lambda *a, **k: None                   # type: ignore[assignment]
    # neutralize the pool: refresh only calls evict_servers_sync/teardown
    class _NoPool:
        def evict_servers_sync(self, expected):
            _NoPool.last_evict = dict(expected)
            return []
        async def teardown(self, detached):
            return None
    G._pool.pool = lambda: _NoPool()                      # type: ignore[assignment]


def _reset_state() -> None:
    G._STATE = None
    G._REFRESH_LOCK = None
    G._GENERATION = 0


def _servers_in_state() -> set[str]:
    return {t.server for t in G._STATE.index.tools}


def main() -> int:
    _install_fakes()
    _reset_state()
    global _SPECS, _FAIL_SERVERS

    # 1. cold start builds everything
    _SPECS = [_spec("alpha"), _spec("beta")]
    r = asyncio.run(G.refresh("test-cold"))
    check("cold_changed", r["changed"] is True, str(r))
    check("cold_has_both", _servers_in_state() == {"alpha", "beta"}, str(_servers_in_state()))
    gen1 = G._STATE.generation

    # 2. no-op when nothing changed (coalesce)
    r = asyncio.run(G.refresh("test-noop"))
    check("noop_unchanged", r["changed"] is False, str(r))
    check("noop_same_generation", G._STATE.generation == gen1, "gen advanced on no-op")

    # 3. add a server
    _SPECS = [_spec("alpha"), _spec("beta"), _spec("gamma")]
    r = asyncio.run(G.refresh("test-add"))
    check("add_reports_gamma", r.get("added") == ["gamma"], str(r))
    check("add_in_state", "gamma" in _servers_in_state(), str(_servers_in_state()))

    # 4. usage carry-forward survives refresh for surviving FQN, drops removed
    G._STATE.index.note_usage("alpha/t_alpha")
    G._STATE.index.note_usage("gamma/t_gamma")
    # 5. change beta (new version => new fingerprint) and remove gamma
    _SPECS = [_spec("alpha"), _spec("beta", ver="2")]
    r = asyncio.run(G.refresh("test-change-remove"))
    check("change_reports_beta", r.get("changed_servers") == ["beta"], str(r))
    check("remove_reports_gamma", r.get("removed") == ["gamma"], str(r))
    check("gamma_gone", "gamma" not in _servers_in_state(), str(_servers_in_state()))
    check("beta_present", "beta" in _servers_in_state())
    check("usage_kept_alpha", G._STATE.index.usage.get("alpha/t_alpha") == 1)
    check("usage_dropped_gamma", "gamma/t_gamma" not in G._STATE.index.usage)
    # pool eviction asked to retire changed(beta)+removed(gamma) with OLD fps
    ev = getattr(G._pool.pool().__class__, "last_evict", {})

    # 6. changed-but-failed => server marked unavailable, old tools NOT retained
    _FAIL_SERVERS = {"beta"}
    _SPECS = [_spec("alpha"), _spec("beta", ver="3")]  # beta changed again, will fail
    r = asyncio.run(G.refresh("test-change-fail"))
    check("changed_fail_beta_unavailable", "beta" not in _servers_in_state(),
          str(_servers_in_state()))
    check("changed_fail_alpha_retained", "alpha" in _servers_in_state())
    check("changed_fail_recorded", "beta" in G._STATE.failures, str(G._STATE.failures))
    _FAIL_SERVERS = set()

    # 7. unchanged server's tools are carried forward verbatim (last-known-good):
    #    add delta only re-harvests the new one, alpha tool object identity stable
    alpha_tool_before = G._STATE.index.get("alpha/t_alpha")
    _SPECS = [_spec("alpha"), _spec("beta", ver="3"), _spec("delta")]
    asyncio.run(G.refresh("test-add-delta"))
    alpha_tool_after = G._STATE.index.get("alpha/t_alpha")
    check("unchanged_carried_forward", alpha_tool_after is alpha_tool_before,
          "alpha tool was needlessly rebuilt")

    print()
    if FAIL:
        print(f"{FAIL} FAILED, {PASS} passed")
        return 1
    print(f"ALL REFRESH TESTS PASSED ({PASS})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
