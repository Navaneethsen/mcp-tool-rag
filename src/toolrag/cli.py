"""toolrag CLI: discover, harvest, query, and report token savings."""

from __future__ import annotations

import argparse
import json
import sys

from .canonical import estimate_tokens
from .config import discover
from .harvest import harvest
from .index import ToolIndex


def _meta_tool_tokens() -> int:
    # cost of advertising the 3 gateway meta-tools (stable upper bound)
    return estimate_tokens(
        {"tools": [
            {"name": "find_tools", "description": "Retrieve relevant tools " * 6,
             "inputSchema": {"type": "object", "properties": {
                 "task": {"type": "string"}, "k": {"type": "integer"}}}},
            {"name": "call_tool", "description": "Invoke a tool by name " * 6,
             "inputSchema": {"type": "object", "properties": {
                 "server": {"type": "string"}, "name": {"type": "string"},
                 "arguments": {"type": "object"}}}},
            {"name": "get_full_schema", "description": "Full schema on demand " * 4,
             "inputSchema": {"type": "object", "properties": {
                 "name": {"type": "string"}}}},
        ]}
    )


def cmd_discover(_a: argparse.Namespace) -> int:
    for s in discover():
        loc = s.url or " ".join(s.command)
        print(f"  {s.name:24s} {s.transport:6s} {loc}  [{s.source.split('/')[-1]}]")
    return 0


def cmd_harvest(a: argparse.Namespace) -> int:
    tools, failures = harvest(force=a.force, timeout=a.timeout)
    by_server: dict[str, int] = {}
    for t in tools:
        by_server[t.server] = by_server.get(t.server, 0) + 1
    print(f"Harvested {len(tools)} tools from {len(by_server)} server(s):")
    for srv, n in sorted(by_server.items()):
        print(f"  {srv:24s} {n} tools")
    if failures:
        print("Failures:")
        for srv, why in failures.items():
            print(f"  {srv:24s} {why}")
    return 0


def cmd_query(a: argparse.Namespace) -> int:
    tools, _ = harvest(timeout=a.timeout)
    if not tools:
        print("No tools (run `toolrag harvest` / check `toolrag discover`).")
        return 1
    idx = ToolIndex(tools)
    hits = idx.find(a.task, k=a.k, server=a.server)
    if a.server and not hits and a.server.lower() not in {s.lower() for s in idx.servers()}:
        print(f"Unknown server {a.server!r}. Available: {', '.join(idx.servers())}")
        return 1
    pinned = {t.fqn for t in idx.pinned(a.task, a.server)}
    if a.json:
        print(json.dumps([{**t.card(), "score": s,
                           "pinned": t.fqn in pinned} for t, s in hits], indent=2))
        return 0
    scope = f" [server={a.server}]" if a.server else ""
    print(f"Top {len(hits)} for: {a.task!r}{scope}\n")
    for t, s in hits:
        req = ",".join(t.required)
        tag = " *PINNED" if t.fqn in pinned else ""
        print(f"  {s:7.3f}  {t.fqn}{tag}")
        print(f"           {t.description[:80]}")
        if req:
            print(f"           required: {req}")
    return 0


def cmd_savings(a: argparse.Namespace) -> int:
    tools, failures = harvest(timeout=a.timeout)
    if not tools:
        print("No tools harvested.")
        return 1
    total = sum(t.full_tokens for t in tools)
    meta = _meta_tool_tokens()
    heavy = sorted(tools, key=lambda t: -t.full_tokens)[:5]
    print(f"Tools: {len(tools)}   full-schema context cost: ~{total} tokens/turn")
    print(f"Gateway meta-tools cost:                 ~{meta} tokens/turn")
    print(f"Reduction:                                {100 * (1 - meta / total):.1f}% "
          f"(~{total - meta} tokens/turn saved)")
    print("\nHeaviest tools (best slimming/RAG candidates):")
    for t in heavy:
        flag = "  <-- big enum" if t.has_big_enum else ""
        print(f"  {t.full_tokens:6d} tok  {t.fqn}{flag}")
    if failures:
        print(f"\n(servers skipped: {', '.join(failures)})")
    return 0


def _fmt_stats(rep: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(rep, indent=2, default=str))
        return
    w = rep["window"]
    te = rep["token_economics"]
    co = rep["call_outcomes"]
    rq = rep["retrieval_quality"]
    lat = rep["latency"]
    rp = rep["validation_repair"]
    us = rep["usage"]
    ix = rep["index"]

    def line(label: str, val: Any) -> None:
        print(f"  {label:<34}{val}")

    print(f"toolrag stats  ({w['events']} events: {w['finds']} find, "
          f"{w['calls']} call, {w['full_schema_fetches']} full-schema"
          + (f", server={w['server_filter']}" if w["server_filter"] else "") + ")")

    print("\nToken economics (estimated schema-exposure savings):")
    line("baseline / turn", f"~{te['baseline_tokens_per_turn']} tok")
    line("gateway meta / turn", f"~{te['meta_tokens_per_turn']} tok")
    line("meta-tool invocations", te["meta_tool_invocations"])
    line("est. cumulative saved",
         f"~{te['estimated_savings_tokens']} tok ({te['estimated_savings_pct']}%)")

    print("\nCall outcomes:")
    line("total / success", f"{co['total']} / {co['success']} "
         f"({(co['success_rate'] or 0) * 100:.1f}%)")
    for k, v in sorted(co["breakdown"].items(), key=lambda kv: -kv[1]):
        line(f"  {k}", v)

    print("\nRetrieval quality (proxy):")
    line("hit-before-call rate", rq["hit_before_call_rate"])
    line("median chosen rank", rq["median_chosen_rank"])
    line("MRR proxy", rq["mrr_proxy"])
    line("calls without a find", rq["calls_without_find"])
    line("finds without follow-up", f"{rq['find_without_followup']} "
         f"({rq['find_without_followup_rate']})")

    print("\nLatency p50/p95 (ms):")
    for k in ("find_tools_ms", "call_total_ms", "client_session_ms", "downstream_call_ms"):
        s = lat[k]
        line(k, f"p50={s['p50']}  p95={s['p95']}  max={s['max']}  (n={s['n']})")

    print("\nValidation repair:")
    line("invalid-arg calls / rate",
         f"{rp['invalid_argument_calls']} ({rp['invalid_argument_rate']})")
    line("recovery rate", rp["repair_recovery_rate"])

    print("\nUsage:")
    line("top tools", ", ".join(f"{f}×{n}" for f, n in us["top_tools"][:5]) or "—")
    line("top servers", ", ".join(f"{s}×{n}" for s, n in us["top_servers"]) or "—")
    line("retrieved, never called", len(us["retrieved_never_called"]))
    line("called without retrieval", len(us["called_without_retrieval"]))

    if ix:
        print("\nIndex (latest snapshot):")
        line("servers / tools", f"{ix.get('server_count')} / {ix.get('tool_count')}")
        line("baseline schema tokens", ix.get("baseline_schema_tokens_est"))
        line("failed servers", ix.get("failed_server_count"))


def cmd_stats(a: argparse.Namespace) -> int:
    from . import metrics

    since = None
    if a.since:
        since = a.since
        if a.since.startswith("-") or a.since[0].isdigit() and a.since[-1] in "dh":
            import datetime as _dt

            unit = a.since[-1]
            num = int(a.since.lstrip("-")[:-1])
            delta = _dt.timedelta(days=num) if unit == "d" else _dt.timedelta(hours=num)
            since = (_dt.datetime.now(_dt.timezone.utc) - delta).isoformat()
    events = metrics.load_events(since=since, metrics_dir=a.metrics_dir)
    if not events:
        print("No metrics yet. Run the gateway (find_tools/call_tool) to collect events.")
        return 1
    rep = metrics.aggregate(events, server=a.server)
    _fmt_stats(rep, a.json)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="toolrag", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("discover", help="list configured MCP servers")
    sp.set_defaults(fn=cmd_discover)

    sp = sub.add_parser("harvest", help="fetch + cache tool inventories")
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--timeout", type=float, default=12.0)
    sp.set_defaults(fn=cmd_harvest)

    sp = sub.add_parser("query", help="retrieve tools for a task")
    sp.add_argument("task")
    sp.add_argument("-k", type=int, default=5)
    sp.add_argument("--server", help="restrict results to one downstream server")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--timeout", type=float, default=12.0)
    sp.set_defaults(fn=cmd_query)

    sp = sub.add_parser("savings", help="report token savings vs native loading")
    sp.add_argument("--timeout", type=float, default=12.0)
    sp.set_defaults(fn=cmd_savings)

    sp = sub.add_parser("stats", help="analyze gateway observability metrics")
    sp.add_argument("--since", help="ISO timestamp or relative window e.g. 7d, 12h")
    sp.add_argument("--server", help="filter call metrics to one server")
    sp.add_argument("--metrics-dir", help="override metrics directory")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(fn=cmd_stats)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
