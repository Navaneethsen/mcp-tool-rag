"""Phase 1 tests: FQN identity resolution, usage carry-forward, atomic cache.

Plain-script style (no pytest): run with `uv run python tests/identity_test.py`.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from toolrag import harvest as H
from toolrag.canonical import CanonicalTool
from toolrag.config import ServerSpec
from toolrag.index import ToolIndex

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


def _schema() -> dict:
    return {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}


def _two_servers_same_name() -> ToolIndex:
    # Two servers expose a tool with the SAME bare name "search".
    return ToolIndex([
        CanonicalTool("alpha", "search", "alpha search", _schema()),
        CanonicalTool("beta", "search", "beta search", _schema()),
        CanonicalTool("alpha", "unique_a", "only on alpha", _schema()),
    ])


def test_fqn_disambiguation() -> None:
    idx = _two_servers_same_name()
    # Bare ambiguous name -> None (must NOT silently pick a server)
    check("ambiguous_bare_returns_none", idx.get("search") is None,
          repr(idx.get("search")))
    # server= disambiguates
    a = idx.get("search", server="alpha")
    b = idx.get("search", server="beta")
    check("server_kw_resolves_alpha", a is not None and a.fqn == "alpha/search", repr(a))
    check("server_kw_resolves_beta", b is not None and b.fqn == "beta/search", repr(b))
    # explicit FQN key resolves
    check("fqn_key_resolves", idx.get("alpha/search").fqn == "alpha/search")
    # unique bare name still resolves without server
    check("unique_bare_resolves", idx.get("unique_a").fqn == "alpha/unique_a")
    # missing -> None
    check("missing_returns_none", idx.get("nope") is None)
    check("missing_with_server_none", idx.get("search", server="gamma") is None)


def test_candidates() -> None:
    idx = _two_servers_same_name()
    cands = sorted(t.fqn for t in idx.candidates("search"))
    check("candidates_lists_both", cands == ["alpha/search", "beta/search"], str(cands))
    check("candidates_fqn_single",
          [t.fqn for t in idx.candidates("alpha/search")] == ["alpha/search"])
    check("candidates_unknown_empty", idx.candidates("nope") == [])


def test_seed_usage_intersection() -> None:
    idx = _two_servers_same_name()
    # prior usage includes a removed/unknown fqn that must be dropped
    idx.seed_usage(Counter({"alpha/search": 3, "gone/old": 9, "alpha/unique_a": 1}))
    check("usage_kept_known", idx.usage.get("alpha/search") == 3)
    check("usage_dropped_unknown", "gone/old" not in idx.usage)
    check("usage_kept_unique", idx.usage.get("alpha/unique_a") == 1)
    check("usage_total_only_survivors", set(idx.usage) == {"alpha/search", "alpha/unique_a"})


def test_atomic_cache_roundtrip(tmp: Path) -> None:
    H.CACHE = tmp / "inventory.json"  # redirect cache to a temp dir
    specs = [ServerSpec("alpha", "stdio", command=["echo"], source="test")]
    tools = [CanonicalTool("alpha", "search", "alpha search", _schema())]
    H.save_cache(specs, tools, {})
    data = H.load_cache()
    check("cache_roundtrip_tool",
          [t["name"] for t in data.get("tools", [])] == ["search"], str(data))
    check("cache_has_fingerprint", "alpha" in data.get("servers", {}))
    # no temp files left behind in the cache dir
    leftovers = list((tmp).glob(".inventory.*.tmp"))
    check("no_tmp_leftover", leftovers == [], str(leftovers))


def test_corrupt_cache_is_miss(tmp: Path) -> None:
    H.CACHE = tmp / "inventory.json"
    H.CACHE.write_text("{ this is not valid json ")
    data = H.load_cache()
    check("corrupt_cache_defaults",
          data == {"servers": {}, "tools": []}, str(data))
    # _resolve_cache should treat corrupt as a miss (cached_tools is None)
    specs = [ServerSpec("alpha", "stdio", command=["echo"], source="test")]
    cached, _failures, _specs = H._resolve_cache(specs, force=False)
    check("corrupt_resolve_miss", cached is None, repr(cached))


def main() -> int:
    test_fqn_disambiguation()
    test_candidates()
    test_seed_usage_intersection()
    with tempfile.TemporaryDirectory() as d:
        test_atomic_cache_roundtrip(Path(d))
        test_corrupt_cache_is_miss(Path(d))
    print()
    if FAIL:
        print(f"{FAIL} FAILED, {PASS} passed")
        return 1
    print(f"ALL IDENTITY TESTS PASSED ({PASS})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
