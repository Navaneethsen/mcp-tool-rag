"""find_tools server= filter + exact-name pin tests.

Plain-script style (no pytest): run with `uv run python tests/find_filter_test.py`.
Exercises the rubber-ducked rules: fqn always pins, bare-name pins only when
server= is given or the name is identifier-like, plain words are never
force-pinned, server= is a hard filter, unknown server -> empty.
"""

from __future__ import annotations

import asyncio
import time

from toolrag.canonical import CanonicalTool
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


def _idx() -> ToolIndex:
    return ToolIndex([
        # codeindex family: many share tokens, get_rule gets buried under siblings
        CanonicalTool("codeindex", "get_rule", "get a single pega rule by key", _schema()),
        CanonicalTool("codeindex", "find_rules", "find pega rules by filters", _schema()),
        CanonicalTool("codeindex", "search_rules", "full text search rules", _schema()),
        CanonicalTool("codeindex", "find_symbol", "find a java symbol by name", _schema()),
        CanonicalTool("codeindex", "search", "glob search over symbols", _schema()),
        CanonicalTool("codeindex", "context", "navigation context for a symbol", _schema()),
        CanonicalTool("codeindex", "CreatePage", "create a wiki page", _schema()),
        # second server that ALSO exposes a bare "search"
        CanonicalTool("agile-studio", "search", "search agile studio items", _schema()),
        CanonicalTool("agile-studio", "get_epic", "fetch an epic by id", _schema()),
    ])


def main() -> None:
    idx = _idx()

    # ---- server= hard filter ----
    hits = idx.find("search", k=5, server="agile-studio")
    check("server filter scopes results",
          all(t.server == "agile-studio" for t, _ in hits) and hits,
          str([t.fqn for t, _ in hits]))

    check("unknown server -> empty from find()",
          idx.find("anything", server="nope") == [])

    # empty task + server -> enumeration of that server only
    enum = idx.find("", k=10, server="codeindex")
    check("empty task + server enumerates server",
          enum and all(t.server == "codeindex" for t, _ in enum),
          str([t.fqn for t, _ in enum]))

    # ---- exact-name pin: identifier-like bare name ----
    hits = idx.find("get_rule", k=5)
    check("identifier-like name pins to rank 1",
          hits and hits[0][0].fqn == "codeindex/get_rule",
          str([t.fqn for t, _ in hits]))

    # CamelCase (mixed case, all-alpha) counts as identifier-like
    hits = idx.find("CreatePage", k=5)
    check("CamelCase name pins to rank 1",
          hits and hits[0][0].fqn == "codeindex/CreatePage",
          str([t.fqn for t, _ in hits]))

    # ---- plain English word that is ALSO a tool name: NOT force-pinned ----
    pins = idx.pinned("search")
    check("plain word 'search' is not pinned (no server)", pins == [],
          str([t.fqn for t in pins]))
    # but BM25 still ranks a 'search' tool; pin must not be what put it there
    hits = idx.find("search", k=5)
    check("'search' still retrievable via BM25", bool(hits),
          str([t.fqn for t, _ in hits]))

    # ---- with server=, even a plain word pins (disambiguated by server) ----
    pins = idx.pinned("search", server="agile-studio")
    check("plain word pins when server given",
          [t.fqn for t in pins] == ["agile-studio/search"],
          str([t.fqn for t in pins]))

    # ---- fqn always pins, regardless of word-ness ----
    pins = idx.pinned("codeindex/search")
    check("fqn pins even for plain-word name",
          [t.fqn for t in pins] == ["codeindex/search"],
          str([t.fqn for t in pins]))
    hits = idx.find("codeindex/search", k=5)
    check("fqn query pins to rank 1",
          hits and hits[0][0].fqn == "codeindex/search",
          str([t.fqn for t, _ in hits]))

    # fqn pin loses to a conflicting server= filter
    pins = idx.pinned("codeindex/search", server="agile-studio")
    check("server filter overrides fqn pin", pins == [],
          str([t.fqn for t in pins]))

    # ---- bare-name ambiguity (no server, identifier-like) pins both, usage-ordered ----
    idx.note_usage("agile-studio/search")  # 'search' is plain so won't pin anyway
    # use an identifier-like ambiguous name instead:
    idx2 = ToolIndex([
        CanonicalTool("a", "get_item", "a get", _schema()),
        CanonicalTool("b", "get_item", "b get", _schema()),
    ])
    idx2.note_usage("b/get_item")
    pins = idx2.pinned("get_item")
    check("ambiguous identifier name pins both, usage-first",
          [t.fqn for t in pins] == ["b/get_item", "a/get_item"],
          str([t.fqn for t in pins]))

    # ---- case-insensitive matching ----
    hits = idx.find("GET_RULE", k=5)
    check("pin is case-insensitive",
          hits and hits[0][0].fqn == "codeindex/get_rule",
          str([t.fqn for t, _ in hits]))

    # ---- typo name -> no pin, normal ranking only ----
    pins = idx.pinned("get_rulez")
    check("typo name does not pin", pins == [])

    _negatives(idx)
    _gateway_negatives()
    print(f"\n{PASS} passed, {FAIL} failed")
    if FAIL:
        raise SystemExit(1)


def _negatives(idx: ToolIndex) -> None:
    """Negative / edge-case coverage for the server filter + pin."""

    # ---- _identifier_like heuristic (the rule most likely to misfire) ----
    il = ToolIndex._identifier_like
    check("identifier-like: snake_case", il("get_rule"))
    check("identifier-like: kebab-case", il("find-rules"))
    check("identifier-like: dotted", il("a.b"))
    check("identifier-like: has digit", il("md5"))
    check("identifier-like: CamelCase mixed", il("CreatePage"))
    check("identifier-like: plain lower word is NOT", not il("search"))
    check("identifier-like: ALLCAPS word is NOT", not il("SEARCH"))
    check("identifier-like: single letter is NOT", not il("a"))
    check("identifier-like: empty string treated as identifier", il(""))

    # ---- non-positive k must never negative-slice / drop the pin ----
    check("k=0 returns empty (plain)", idx.find("rules", k=0) == [])
    check("k=0 returns empty (with pin)", idx.find("get_rule", k=0) == [])
    check("k<0 returns empty, never drops pin (regression)",
          idx.find("get_rule", k=-1) == [])
    check("k<0 plain returns empty", idx.find("rules", k=-3) == [])

    # ---- server= negatives ----
    check("unknown server -> [] (find)", idx.find("rules", server="ghost") == [])
    check("empty-string server -> [] (find)", idx.find("rules", server="") == [])
    check("empty-string server -> [] (pinned)",
          idx.pinned("get_rule", server="") == [])
    # server filter is case-insensitive on the positive side
    upper = idx.find("rules", k=5, server="CODEINDEX")
    check("server filter is case-insensitive",
          bool(upper) and all(t.server == "codeindex" for t, _ in upper),
          str([t.fqn for t, _ in upper]))
    # known server that simply has no match for the query -> empty, NOT a fallback
    check("known server, no query match -> [] (no cross-server bleed)",
          idx.find("epic agile", server="codeindex") == [] or
          all(t.server == "codeindex" for t, _ in
              idx.find("epic agile", server="codeindex")))

    # ---- pin must respect the server filter ----
    # get_rule lives only in codeindex; pinning it under agile-studio must fail
    check("bare-name pin in wrong server -> not pinned",
          idx.pinned("get_rule", server="agile-studio") == [])
    check("find: exact name absent from filtered server -> []",
          idx.find("get_rule", server="agile-studio") == [])
    # fqn whose server conflicts with server= -> server wins, no pin
    check("fqn pin overridden by conflicting server=",
          idx.pinned("codeindex/get_rule", server="agile-studio") == [])

    # ---- substring / multi-word must NOT pin (whole-query match only) ----
    check("multi-word query does not pin", idx.pinned("get_rule references") == [])
    check("prefix substring does not pin", idx.pinned("get_rul") == [])
    check("suffix substring does not pin", idx.pinned("et_rule") == [])
    # ...but BM25 may still legitimately rank the tool first; pin just didn't cause it
    hits = idx.find("get_rule references", k=5)
    check("multi-word still retrievable via BM25 (pin not required)", bool(hits),
          str([t.fqn for t, _ in hits]))

    # ---- fqn negatives ----
    check("typo fqn does not pin", idx.pinned("codeindex/nope") == [])
    check("bare server with trailing slash does not pin",
          idx.pinned("codeindex/") == [])
    check("slash-only query does not pin", idx.pinned("/") == [])

    # ---- whitespace / empty query ----
    check("empty query -> no pin", idx.pinned("") == [])
    check("whitespace query -> no pin", idx.pinned("   ") == [])
    # surrounding whitespace around an exact name is stripped, so it still pins
    check("padded exact name still pins (strip)",
          [t.fqn for t in idx.pinned("  get_rule  ")] == ["codeindex/get_rule"],
          str([t.fqn for t in idx.pinned("  get_rule  ")]))
    # whitespace query falls back to usage-ranked enumeration (not empty)
    check("whitespace query enumerates via fallback",
          bool(idx.find("   ", k=5)))

    # ---- empty index must not explode ----
    empty = ToolIndex([])
    check("empty index, plain find -> []", empty.find("anything", k=5) == [])
    check("empty index, server filter -> []",
          empty.find("anything", k=5, server="x") == [])
    check("empty index, servers() -> []", empty.servers() == [])
    check("empty index, pinned -> []", empty.pinned("get_rule") == [])


def _gateway_negatives() -> None:
    """Gateway-level find_tools: unknown-server payload shape (must be
    machine-readable) + happy-path metadata. Injects a hand-built _STATE so the
    test never harvests real MCP servers."""
    from toolrag import gateway as G

    sc = _schema()
    tools = [
        CanonicalTool("codeindex", "get_rule", "get a single rule by key", sc),
        CanonicalTool("codeindex", "find_rules", "find rules by filter", sc),
        CanonicalTool("agile-studio", "get_epic", "fetch an epic", sc),
    ]
    idx = ToolIndex(tools)
    G._STATE = G.IndexState(
        index=idx,
        specs={"codeindex": None, "agile-studio": None},
        fingerprints={},
        meta_tokens=0,
        built_at=time.time(),
        generation=1,
    )
    mcp = G.build_server()
    find_tools = mcp._tool_manager._tools["find_tools"].fn

    async def _run() -> None:
        # unknown server: empty + MACHINE-READABLE fields (not prose-only)
        r = await find_tools("anything", server="ghost")
        check("gw unknown server: results empty", r["results"] == [])
        check("gw unknown server: error code present",
              r.get("error") == "unknown_server", str(r))
        check("gw unknown server: available_servers is a list",
              isinstance(r.get("available_servers"), list)
              and "codeindex" in r["available_servers"]
              and "agile-studio" in r["available_servers"], str(r))
        check("gw unknown server: echoes server", r.get("server") == "ghost")

        # empty-string server is also unknown
        r = await find_tools("anything", server="")
        check("gw empty-string server -> unknown_server",
              r.get("error") == "unknown_server", str(r))

        # known server (case-insensitive) succeeds and scopes results
        r = await find_tools("rules", server="CodeIndex")
        check("gw known server case-insensitive: no error",
              "error" not in r, str(r))
        check("gw known server: results scoped",
              all(c["server"] == "codeindex" for c in r["results"]),
              str(r))
        check("gw known server: echoes caller's server string",
              r.get("server") == "CodeIndex", str(r))

        # exact-name pin fires through the gateway
        r = await find_tools("get_rule")
        check("gw pin: exact name at rank 1",
              r["results"] and r["results"][0]["fqn"] == "codeindex/get_rule",
              str([c["fqn"] for c in r["results"]]))
        check("gw pin: no server key when omitted", "server" not in r)

        # no server filter, normal task -> no error, results present
        r = await find_tools("find rules")
        check("gw no-filter happy path", "error" not in r and bool(r["results"]),
              str(r))

    try:
        asyncio.run(_run())
    finally:
        G._STATE = None  # don't leak fake state into other tests


if __name__ == "__main__":
    main()
