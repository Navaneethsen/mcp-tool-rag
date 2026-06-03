# toolrag — RAG for your MCP tools

Agentic CLIs inject **every** MCP tool's schema into context on **every** turn.
With dozens of tools this burns thousands of tokens before you ask anything and
degrades tool-selection accuracy. `toolrag` is a clean-room implementation that
**retrieves the right tool on demand** instead of preloading all of them.

Measured on a live setup (96 tools across 2 servers): **~16,700 → ~250 tokens/turn,
a 98.5% reduction**, with the cost staying ~constant as you add more servers.

> Clean-room: no dependency on `toolscope`, `cop`, or any other project — own
> tokenizer, own BM25F, own retrieval, own gateway.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full architecture
(component map, request flow, warm session pool, observability, and efficiency
rationale).

**Setting it up to test?** See [`INSTALL.md`](INSTALL.md) for step-by-step tester
instructions (install the wheel, sanity-check, and the `run-with-toolrag.sh` launcher).

## How it works

A single **gateway MCP server** sits in front of all your real MCP servers. The
model sees only three meta-tools:

| meta-tool | purpose |
|---|---|
| `find_tools(task, k, server=None)` | RAG retrieval — returns top-k tool cards for a task. Call this first. Optional `server=` scopes to one MCP server; an exact tool name or `server/name` in `task` is pinned to the top. |
| `call_tool(server, name, arguments)` | Validates args, proxies the real call; on bad args returns **precise repair guidance** (incl. matching enum values) instead of a raw error. |
| `get_full_schema(name)` | Full schema on demand for tools with huge enums. |
| `get_result(id, path=None)` | Fetch a result a prior `call_tool` **truncated** (by its `_toolrag.spill_id`). `path=[...]` returns just one field. Registered only when the result-guard is on. |

It auto-discovers servers from Copilot CLI (`~/.copilot/mcp-config.json`, `mcp.json`,
plugins) and OpenCode (`opencode.json` `mcp` key), at both **global** and
**project** scope — it walks from the cwd up to the repo root reading
`.mcp.json`, `.copilot/mcp-config.json`, `.cursor/mcp.json`, `.vscode/mcp.json`
(JSONC), and `opencode.json[c]`. A project server overrides a global one of the
same name; `enabled:false` servers and the gateway itself are skipped. It then
harvests `tools/list` (only) and indexes them.

## My optimizations (vs. plain "embed name+desc, cosine top-k")

1. **BM25F field zones** — a query word hitting a tool **name/tags** scores far
   higher than the same word in a long description.
2. **Identifier-aware tokenizer** — splits `find_symbol`/`getStrategyCanvas` into
   subwords so natural language matches identifier-style tool names. Gentle
   stemming that keeps `callers` ≠ `callees` (collapsing them loses the signal).
3. **Synonym-weighted query expansion** — short/vague tasks still retrieve
   (`ticket`→`issue`, `wiki`→`page`, `function`→`symbol`) without flooding long ones.
4. **MMR de-duplication** that never lets a weak item displace a strongly relevant
   one (`min_rel` floor + soft diversity), so near-duplicate tools don't crowd out
   the best match and irrelevant cross-server tools never fill slots.
5. **Working-set priors** — tools used earlier in the session get a small recency
   boost, keeping repeated calls cheap and stable.
6. **Schema slimming with safe-field preservation** — truncates giant enums but
   never drops required fields, types, or arg names; `call_tool` returns matching
   enum values on validation failure (so deferring the enum doesn't break one-shot calls).
7. **Validation-repair loop** — the #1 risk with a generic `call_tool(arguments)`
   is bad arguments; jsonschema validation + actionable errors recover the
   correctness you lose vs native per-tool schemas.
8. **Server filter + exact-name pin** — `find_tools(task, server=...)` is a *hard*
   filter applied before scoring (fixes BM25's asymmetric namespace scoping); an
   unknown server returns a machine-readable `available_servers` list, not a silent
   fallback. An exact tool name or `server/name` in the task is **pinned** to rank-1
   deterministically (so siblings can't bury it), with a guard that never force-pins a
   plain English word that merely happens to be a tool name (`search`, `context`).

## CLI

```bash
uv run toolrag discover                 # list configured MCP servers
uv run toolrag harvest [--force]        # fetch + cache tool inventories
uv run toolrag query "who calls this method" -k 5
uv run toolrag savings                  # token reduction report
```

## Wire the gateway into a CLI

**GitHub Copilot CLI** — disable the raw servers, register only the gateway:

```bash
copilot --disable-mcp-server codeindex --disable-mcp-server agile-studio \
  --additional-mcp-config '{"mcpServers":{"toolrag":{"type":"stdio",
    "command":"'"$(pwd)"'/.venv/bin/toolrag-gateway"}}}'
```

**OpenCode** — set the real servers `enabled:false` and add toolrag in `opencode.json`:

```json
{ "mcp": { "toolrag": { "type": "local",
  "command": ["/abs/path/.venv/bin/toolrag-gateway"], "enabled": true } } }
```

The gateway connects to the real servers itself (it reads the same config), so
they keep working — the model just talks to `toolrag` instead.

## Observability

The gateway emits a fail-open JSONL event stream so you can measure whether it's
actually helping. Every `find_tools` / `call_tool` / `get_full_schema` and the
startup `index_snapshot` is logged to
`~/.cache/toolrag/metrics/events-<date>-<pid>.jsonl` (0600). Privacy by default:
**no raw queries, arguments, or results are stored** — only SHA-256 prefixes,
lengths, top-level arg keys, and token estimates. Observability never touches
stdout and never breaks a tool call (all emits are swallowed on error).

`toolrag stats` aggregates it offline:

```bash
uv run toolrag stats                 # full efficiency report
uv run toolrag stats --since 7d      # last 7 days (also accepts 12h or an ISO ts)
uv run toolrag stats --server codeindex
uv run toolrag stats --json          # machine-readable
```

It reports:

- **Token economics** — estimated schema-exposure savings (baseline vs meta + payloads).
- **Call outcomes** — success / invalid_arguments / unknown_tool / downstream_error rates.
- **Retrieval quality (proxy)** — hit-before-call rate, median chosen rank, MRR,
  finds with no follow-up call. Each call is correlated to the most recent
  `find_tools` within a 5-min window and carries a confidence label
  (`matched_result` / `nearest_previous` / `none`) — it's a proxy, not ground truth.
- **Latency split** — `find_tools`, total `call_tool`, **client-session spin-up**,
  and **downstream execution** separately (p50/p95). The session-spin-up column
  exposes the per-call connect cost.
- **Validation repair** — invalid-argument rate and recovery rate (how often a
  bad call is followed by a successful retry of the same tool).
- **Usage** — top tools/servers, tools retrieved but never called (dead weight).

Knobs: `TOOLRAG_METRICS=0` disables; `TOOLRAG_METRICS_RAW=1` stores raw query
text; `TOOLRAG_METRICS_DIR` overrides the path; `TOOLRAG_METRICS_FSYNC=1` fsyncs
each event (debug only).

## Warm session pool

Every cold downstream call pays ~500–800ms to spawn the server subprocess and run
the MCP `initialize` handshake before any real work happens (measured via the
observability layer). The gateway keeps a **warm `ClientSession` per downstream
server**, so only the FIRST call to a given server pays that cost; subsequent
calls reuse the live connection (`client_session_ms ≈ 0`).

Each connection is owned by exactly one async task that services a queue — this
is the only anyio-safe way to keep an MCP session open (avoids the "cancel scope
in a different task" trap) and naturally serialises writes on one stdio pipe.
Different servers get different tasks, so they still run in parallel. An in-flight
timeout or transport error poisons and evicts the connection (the next call
reconnects lazily); idle connections are swept after a TTL. In-flight failures are
never auto-retried (side-effect duplication risk) — only pre-send open/init
failures are safe to reconnect through.

Each `call_tool` metric records `pool=cold|warm`, `pool_wait_ms`,
`client_session_ms`, and `downstream_call_ms` so the warm/cold split is visible in
`toolrag stats`.

Knobs: `TOOLRAG_NO_POOL=1` disables pooling (per-call cold sessions);
`TOOLRAG_CALL_TIMEOUT` sets the per-call timeout in seconds (default 120 — keep it
generous; long downstream calls must not be mistaken for hangs);
`TOOLRAG_POOL_IDLE_TTL` sets idle-eviction seconds (default 600).

## Inventory refresh

The gateway is long-lived, so its tool inventory can go stale if a downstream
server gains or loses tools mid-session. A single immutable `IndexState` bundle is
captured once per meta-tool call (no torn reads) and rebuilt off to the side by a
centralized `refresh()` that swaps the live reference atomically. Two triggers:

* **Config-watch** — a background timer re-discovers servers and compares the
  **fingerprint set** (content, not file mtimes), so a quiet config costs ~nothing
  per tick and a real change rebuilds only the added/changed servers.
* **`SIGHUP`** — `kill -HUP <gateway-pid>` forces an immediate refresh.

Refresh is delta-only and last-known-good: unchanged servers carry their prior
tools forward, a changed server whose re-harvest fails is marked unavailable
(stale callable cards are *not* kept), removed servers are dropped and their pool
sessions evicted (generation-safe — a concurrently reopened server is never
killed). An `inventory_refresh` metric records what changed.

Knobs: `TOOLRAG_WATCH_INTERVAL` sets the watch tick in seconds (default 10);
`TOOLRAG_NO_WATCH=1` disables the background watch (SIGHUP still works).

## Result-size guard (opt-in)

`find_tools` slims *schemas*, but a single `call_tool` result can still return a
megabyte of text or a base64 image and re-flood the context. The guard bounds what
`call_tool` returns while preserving the native MCP result shape (`content` /
`structuredContent` / `isError`): it always strips inline base64 media, head+tail
truncates long text, previews `structuredContent`, and spills the **full** original
to `~/.cache/toolrag/results/` (0600, atomic, TTL-cleaned) so nothing is lost. It is
**off by default** and has a single-serialization fast path, so an under-budget
result is returned untouched in ~microseconds — only oversized results pay any cost.
Each `call_tool` metric records `result_tokens_est`, `result_returned_tokens_est`,
`result_truncated`, `result_spilled`, and `result_retrievable`.

When a result is spilled, the trimmed view carries an opaque `_toolrag.spill_id`
(never the filesystem path). The model closes the loop with **`get_result(id,
path=None)`** — lossless retrieval of the original, or just one field via
`path=["structuredContent","rows",0,"name"]` (a list of string keys / integer
indices). The reader is hardened: ids are validated (`^[0-9a-f]{1,32}$`, no
traversal), files are opened `O_NOFOLLOW` with an owner + regular-file + size check,
and retrieval refreshes the file's mtime so an in-use result survives TTL sweeps.
`get_result` is registered **only** when the guard is on and spilling — when off it
isn't exposed at all, so it costs zero schema tokens.

Knobs: `TOOLRAG_MAX_RESULT_TOKENS` enables the guard at N tokens (default `0` = off);
`TOOLRAG_RESULT_SPILL=0` disables spill (results then truncate without being
retrievable); `TOOLRAG_RESULT_DIR` overrides the spill directory;
`TOOLRAG_RESULT_TTL` sets spill retention seconds (default 3600).

## Status / roadmap
v1: discovery, harvest+cache, BM25F retrieval, gateway with validation-repair,
token reporting, observability, warm session pool, inventory refresh (config-watch +
SIGHUP), FQN tool identity, opt-in result-size guard. Deferred: optional embedding
rerank, native OpenCode in-process plugin, usage-based routing priors, eval
harness.
