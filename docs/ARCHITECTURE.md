# toolrag — Architecture

`toolrag` is a clean-room **RAG-for-MCP-tools gateway**. It fronts every MCP
server you have configured and exposes only **three meta-tools** to the agent, so
the model's context holds ~250 tokens of tool schema instead of thousands —
regardless of how many downstream tools exist. Tool selection then happens fresh
every turn via BM25F retrieval.

> **How many tools does the model see? Three by default; a fourth only on demand.**
> The steady-state surface is exactly **3** meta-tools — `find_tools`, `call_tool`,
> `get_full_schema`. A **4th**, `get_result`, is registered *only* when the opt-in
> result-guard is configured to spill (`TOOLRAG_MAX_RESULT_TOKENS>0`); with the guard
> OFF (the default) it is never exposed, so it costs zero schema tokens. See §8.17.

Measured on a live setup (96 tools across 2 servers): **~16,700 → ~250
tokens/turn (98.5% reduction)**, cost staying ~constant as servers are added.

---

## 1. Component map

```
                          ┌──────────────────────────────────────────────┐
   Agentic CLI            │                  toolrag gateway              │
 (Copilot / OpenCode)     │                (one MCP server)              │
        │                 │                                              │
        │  sees 3 (+1*)   │   ┌────────────┐   find/get  ┌────────────┐ │
        │  meta-tools     │   │  meta-tools│────────────▶│  ToolIndex │ │
        ├────────────────▶│   │ find_tools │   ranked     │  (BM25F)   │ │
        │  find_tools     │   │ call_tool  │   cards      └─────┬──────┘ │
        │  call_tool      │   │ get_full…  │                    │ built  │
        │  get_full_schema│   │ get_result*│                    │ from   │
        │  get_result*    │   └─────┬──────┘                    │        │
        │                 │         │ proxied call        ┌─────▼──────┐ │
        │                 │         ▼                     │  harvest   │ │
        │                 │   ┌────────────┐  reuse warm  │  + cache   │ │
        │                 │   │  Pool      │◀─────────────┤ tools/list │ │
        │                 │   │ (1 warm    │              └─────▲──────┘ │
        │                 │   │  session   │                    │        │
        │                 │   │  /server)  │              ┌─────┴──────┐ │
        │                 │   └─────┬──────┘              │   config   │ │
        │                 │         │                     │  discover  │ │
        │                 │   ┌─────▼───────┐             └─────▲──────┘ │
        │                 │   │  metrics    │  JSONL            │        │
        │                 │   │ (observab.) │──────────▶ ~/.toolrag/...  │
        │                 │   └─────────────┘                   │        │
        └─────────────────┴───────────────────────────────────┼────────┘
                                                                │
        real MCP servers (stdio subprocess / http) ◀───────────┘
        codeindex, knowledgehub, github, …      global + project config
```

`*` `get_result` is the conditional 4th meta-tool — present only when the result-guard
is spilling (`TOOLRAG_MAX_RESULT_TOKENS>0`). Default surface is 3 (§8.17).

### Modules (`src/toolrag/`)

| module | role |
|---|---|
| `config.py` | Discover server specs from Copilot + OpenCode config, **global and project** scope (cwd→repo-root walk), JSONC-tolerant; project overrides global; skips `enabled:false` and the gateway itself. |
| `harvest.py` | Fetch `tools/list` from each server; cache by spec fingerprint. Sync (`harvest`) and async (`harvest_async_cached`) paths share `_resolve_cache()`. |
| `canonical.py` | Normalise a downstream tool into a `CanonicalTool` (name, desc, schema, tags) + token estimator. |
| `index.py` | BM25F retrieval over field zones (name/tags/desc), MMR de-dup, working-set priors. **FQN identity** (`_by_fqn`/`_by_name`, `get(key, server=None)`, `candidates`, `seed_usage`). |
| `text.py` | Identifier-aware tokenizer + gentle stemming + synonym expansion. |
| `result_guard.py` | **Opt-in result-size guard**: bounds what `call_tool` returns (strip base64, head+tail truncate, preview `structuredContent`), spills the full original to a private cache, and serves it back via `get_result(id, path)` (CCR retrieve loop, §8.17). Default OFF. |
| `gateway.py` | The MCP server. The 3 always-on async meta-tools (plus the conditional 4th, `get_result`, §8.17), arg validation-repair, downstream proxy, index prewarm, **`IndexState` bundle + centralized `refresh()` + config-watch/SIGHUP**. |
| `pool.py` | Warm `ClientSession` per downstream server (owner-task + queue). |
| `metrics.py` | Fail-open JSONL observability emitter + offline aggregator. |
| `cli.py` | `discover`/`harvest`/`query`/`savings`/`stats` commands. |

---

## 2. How it integrates with the CLI

The gateway is registered like any other MCP server, but it's the *only* one the
agent needs to see — point the CLI at it and disable the rest (or let toolrag
discover them and front them).

```jsonc
// Copilot ~/.copilot/mcp-config.json  (or OpenCode opencode.json "mcp")
{
  "mcpServers": {
    "toolrag": { "command": "uv", "args": ["run", "toolrag-gateway"] }
  }
}
```

At startup `run()` **prewarms the index synchronously** (discover → harvest →
build BM25F) *before* the event loop starts, so the first `find_tools` is fast and
there's no harvest-on-a-running-loop clash. It then starts the FastMCP server.

Works identically in **Copilot CLI** and **OpenCode** because it's a standard
stdio MCP server — no host-specific plugin required.

---

## 3. Request flow (what happens internally)

```
turn N:  agent ── find_tools("who calls this method", k=5) ──▶ gateway
                     │  ToolIndex.find()  (BM25F + MMR + priors)
                     ◀── 5 ranked tool cards (~few hundred tokens) ──
         agent ── call_tool("codeindex","callers_of",{name:"foo"}) ──▶ gateway
                     │  1. resolve tool  (unknown → did_you_mean)
                     │  2. jsonschema validate → on bad args, repair guidance
                     │     (incl. matching enum values) — no downstream call
                     │  3. Pool.submit() → warm session → downstream call_tool
                     │  4. guard_result() → bound size (opt-in; off by default)
                     │  5. note_usage()  (working-set prior for next turn)
                     ◀── { tool, result } ──
                     └─ metrics.emit("call_tool", pool=warm, latency split,
                                      result_tokens_est / truncated / spilled…)
```

Two correctness guarantees that make a generic `call_tool` safe:

* **Validation-repair loop** — the biggest risk of a single generic call surface
  is bad arguments. jsonschema validation returns structured, model-actionable
  fixes (required fields, types, nearest enum values) instead of a raw downstream
  error, recovering the correctness you'd otherwise lose vs native per-tool schemas.
* **Schema slimming with safe-field preservation** — giant enums are truncated for
  the card, but required fields/types/arg names are never dropped, and
  `get_full_schema` / the repair path surface full enums on demand.

---

## 4. Warm session pool

**Problem:** each *cold* downstream call pays ~500–800ms to spawn the server
subprocess and run the MCP `initialize` handshake before any real work — measured
via the observability layer (e.g. codeindex cold: `client_session_ms=815ms`).

**Solution:** keep one warm `ClientSession` per downstream server. Only the FIRST
call to a server pays spin-up; later calls reuse the live connection
(`client_session_ms ≈ 0`, verified: warm 2nd call = 0ms).

```
call_tool ─▶ Pool.submit(spec,name,args,timeout)
                │ get/create Entry  (inserted BEFORE awaiting ready,
                │                     so concurrent cold callers share 1 open)
                │ enqueue _Req(future) ──▶ inbox Queue
                ▼
        ┌── owner task per server (_serve) ──────────────┐
        │  async with open(spec) as session:             │
        │     await session.initialize()   (once)        │
        │     loop: req = await inbox.get()              │
        │           res = await session.call_tool(...)    │
        │           req.future.set_result(res)            │
        └────────────────────────────────────────────────┘
```

**Why owner-task-per-connection.** The anyio context managers behind
`stdio_client`/`ClientSession` are task-scoped — entering and exiting them in
different tasks raises "cancel scope exited in a different task", and concurrent
writes corrupt the stdio pipe. So a connection is *only ever touched inside one
long-lived task* that services a queue. Consequences:

* calls on **one** server serialise naturally (safe single writer);
* **different** servers are different tasks → still run in parallel;
* meta-tools are `async def` so they run on FastMCP's own loop (FastMCP awaits
  async tools) — no second thread, no `run_coroutine_threadsafe` bridge.

**Failure / lifecycle policy** (rubber-ducked with GPT-5.5, locked):

| situation | action |
|---|---|
| open/`initialize` fails | pre-send → entry removed; **safe to reconnect** on next call |
| in-flight error or timeout | **poison + evict** the connection; lazy reconnect next call |
| in-flight failure | **never auto-retry** (could duplicate side effects) |
| queued request times out | drop just that request (connection stays warm) |
| idle connection | swept after `TOOLRAG_POOL_IDLE_TTL` (default 600s) |
| shutdown (`atexit`) | cancel owner tasks; each `async with` unwinds in its own task |

Safety traps handled: bounded queue (`MAX_QUEUE_PER_SERVER=32`), generation-safe
removal (`if conns.get(key) is entry`), `fut.done()/cancelled()` guards before
set_result, reject submits when closing.

Knobs: `TOOLRAG_NO_POOL=1` (per-call cold sessions), `TOOLRAG_CALL_TIMEOUT`
(seconds, default **120** — keep generous; a real 52s downstream call must not be
mistaken for a hang), `TOOLRAG_POOL_IDLE_TTL`.

---

## 5. Observability

Every meta-tool call emits a fail-open JSONL event (one file per process under
`~/.toolrag/metrics/`, fail-open so metrics never break a call). Privacy by
default: queries and arg values are **hashed**, not stored, unless
`TOOLRAG_METRICS_RAW=1`.

* `find_tools` → query hash, k, ranked results + scores, token estimates, latency.
* `call_tool` → outcome, validation error count, **latency split**
  (`validation_ms` / `client_session_ms` / `downstream_call_ms`), pool fields
  **`pool=cold|warm`**, **`pool_wait_ms`**, the result-guard fields
  **`result_tokens_est`** / **`result_returned_tokens_est`** /
  **`result_truncated`** / **`result_spilled`** / **`result_retrievable`** (so you
  can see context bytes saved on the *result* side too), plus a find→call
  correlation (sliding 5-min deque) giving a retrieval-quality proxy
  (hit-before-call, MRR).
* `index_snapshot` → server/tool counts, baseline vs meta token estimate, build ms.
* `inventory_refresh` → reason, added/removed/changed/unchanged counts, harvest ms,
  evicted servers (emitted by `refresh()`).

`toolrag stats` aggregates these offline: token economics, call outcomes,
retrieval proxy, latency p50/p95, validation-repair rate, usage distribution, and
the **warm/cold split** so you can see the pool working.

Knobs: `TOOLRAG_METRICS=0` (off), `TOOLRAG_METRICS_RAW=1`, `TOOLRAG_METRICS_DIR`,
`TOOLRAG_METRICS_FSYNC=1`.

---

## 6. Why this is efficient

1. **~Constant context cost.** The model sees 3 meta-tools (~250 tokens) — a 4th,
   `get_result`, appears only when the result-guard spills — instead of every tool's
   schema (~16,700 for 96 tools): a 98.5% reduction that does not grow as you add servers.
2. **Better tool selection.** Fresh per-turn BM25F retrieval surfaces only
   relevant tools, removing the distraction of dozens of irrelevant schemas.
3. **No repeated spin-up.** The warm pool removes ~500–800ms session setup from
   every call after the first to each server (verified: 815ms → 0ms).
4. **Cache + prewarm.** `tools/list` is harvested once and cached by fingerprint;
   the index is prewarmed before serving, so the first call is fast too.
5. **Correctness preserved.** Validation-repair + safe-field schema slimming keep
   one-shot call accuracy comparable to native per-tool schemas.
6. **Measurable.** The observability layer quantifies token savings, latency
   splits, warm/cold ratio, and retrieval quality — so efficiency is verifiable,
   not assumed.

### Context-saving views

`toolrag savings` reports estimated tokens loaded vs the meta-tool baseline;
`toolrag stats` shows per-turn token estimates from real usage. These are
*estimates* of schema token cost, not host-prompt accounting — the host CLI's
exact prompt assembly is opaque, so treat the figures as a faithful model of the
schema bytes removed from context, not a byte-exact host measurement.

---

## 7. Tests

* `tests/smoke.py` — retrieval core against synthetic-but-realistic tools.
* `tests/pool_test.py` — 10 pool cases via an injected fake opener: warm reuse
  (1 open / 2 calls), same-server serialization, different-server parallelism,
  open-fail→reconnect, in-flight-fail→evict, in-flight-timeout→evict,
  shutdown-closes-all + reject-after-close, concurrent-cold-shares-one-open, plus
  **generation-safe eviction** (matching-fp detaches, stale-fp is skipped).
* `tests/identity_test.py` — 19 checks: FQN resolution, bare-name uniqueness,
  ambiguity→`None`, `candidates()`, `seed_usage()` carry-forward.
* `tests/refresh_test.py` — 16 checks (monkeypatched discover/harvest/save_cache/
  pool): added/removed/changed/unchanged delta, last-known-good carry-forward,
  changed-but-failed→unavailable, usage carry, generation-safe eviction, no-op tick.
* `tests/result_guard_test.py` — 59 checks: OFF passthrough, fast-path small,
  base64 strip, head+tail truncation, `structuredContent` preview, atomic 0600
  spill, retrievable/not-retrievable honesty, and the `get_result` CCR retrieve loop
  (full round-trip, path slices, `bad_id`/`not_found`/`bad_path`/`too_large` errors,
  `O_NOFOLLOW` symlink rejection, gateway conditional registration).
* Integration vs live codeindex: cold `client_session_ms=815ms` → warm `0.0ms`,
  with the 120s timeout correctly tolerating a 52s downstream call.

---

## 8. Design decisions & rationale (deep dive)

This section records *why* each decision was made, the alternatives weighed, and
the trade-offs accepted. Line references are to `src/toolrag/`.

### 8.1 Gateway pattern: one MCP server fronting many

**Decision.** Expose a single MCP server with exactly three steady-state meta-tools
(and a conditional 4th, `get_result`, only when the result-guard spills — §8.17) rather
than re-exporting every downstream tool, or running a host-specific plugin.

**Alternatives considered.**
* *Re-export every tool with a slimmer schema.* Still O(N) tool entries in the
  model's context — the per-turn token cost grows with the toolset, which is the
  exact problem we set out to kill.
* *Host plugin (Copilot/OpenCode-specific API).* Tighter integration, but ties us
  to one host's plugin contract and reimplements per host. The MCP server boundary
  is the one interface both hosts already speak.

**Why this.** A fixed 3-tool surface makes context cost ~constant (`~250 tokens`)
regardless of N. It is also host-agnostic: anything that speaks MCP over stdio can
mount it unchanged. The cost is one extra hop (gateway → downstream), which the
warm pool (§4) makes negligible after the first call.

### 8.2 Retrieval: BM25F, not embeddings (`index.py`)

**Decision.** Lexical **BM25F with field zones** (`name 3.0, tags 2.4, guidance
1.6, desc 1.0, args 0.9`; `index.py:30`), `k1=1.4`, `b=0.7`.

**Alternatives considered.**
* *Dense embeddings + cosine top-k.* Needs a model/runtime (network or local GPU/
  CPU cost), an index to persist, and warm-up — heavy for a stdio subprocess that
  must start fast. Tool corpora are tiny (tens–hundreds of items) and **dominated
  by identifiers**, where lexical signal is strong and embeddings add latency for
  marginal recall.
* *Plain BM25 (single field).* Loses the crucial signal that a query word in a
  tool *name* should outweigh the same word buried in a long description.

**Why this.** Zero dependencies, instant startup, deterministic and debuggable,
and field zones encode the prior that names/tags matter most. `k1/b` are standard;
`b=0.7` slightly de-emphasises length normalisation because tool "documents" are
short and uneven. We use the **`log(1 + (N−df+0.5)/(df+0.5))`** idf variant
(`index.py:90`) specifically because the `+1` keeps idf non-negative — the
classic BM25 idf can go negative for very common terms and corrupt ranking on a
small corpus. Embedding rerank is kept as an *optional* future layer, not a
dependency.

**Trade-off.** Pure lexical can miss paraphrase with no shared tokens; §8.4
(synonyms) and §8.3 (subword tokenisation) mitigate the common cases.

### 8.3 Identifier-aware tokenizer (`text.py`)

**Decision.** Split `snake_case` and `camelCase`/digit boundaries into subwords
(`find_symbol → find, symbol`; `text.py:67`), lowercase, drop stopwords, apply
**gentle** stemming.

**Why gentle stemming matters.** `_stem` (`text.py:52`) deliberately does **not**
strip `-er/-ers/-ee`, and only removes a trailing single `s` (not `ss`). This is a
domain-specific call: `callers` vs `callees` are *different tools* in real MCP
servers (e.g. codeindex). Aggressive stemming would collapse them to the same stem
and destroy the only token that distinguishes the two. We accept slightly less
recall on generic plurals to preserve that discriminative signal.

### 8.4 Query expansion: weighted synonyms, capped (`text.py:86`)

**Decision.** Inject a small hand-curated synonym set (`ticket→issue`,
`wiki→page`, `symbol→function/method/class`, …) at **weight 0.45** vs original
terms at `1.0`, capped at `max_extra=8`.

**Rationale.** Short, vague tasks ("make a ticket") must still retrieve tools that
use different vocabulary ("create_issue"). Lower weight means synonyms *break ties*
without overriding a direct lexical hit; the cap stops a long query from being
flooded with low-signal expansions (which would flatten the ranking). Curated >
WordNet/learned here because the domain vocabulary is small and precision matters
more than coverage.

### 8.5 MMR diversity with a relevance floor (`index.py:151`)

**Decision.** Re-rank the top `candidate_pool=40` by
`mmr = λ·rel − (1−λ)·maxJaccard(selected)` with `λ=0.82`, but first drop anything
below `min_rel=0.12` of the top score.

**Problem it solves.** Without diversity, top-k can be five near-identical variants
from one server, starving genuinely different capabilities. Without the `min_rel`
floor, the diversity term could promote a weakly-relevant tool over a strongly
relevant one just because it's "different" — actively harmful. The floor + high
`λ` make diversity a *tie-breaker among relevant items*, never a way for junk to
displace a strong match. A `per_server_cap` exists but defaults off (`0`); when on,
a relax-on-starvation loop (`index.py:173`) prevents returning fewer than `k`.

### 8.6 Schema slimming with safe-field preservation (`canonical.py:104`)

**Decision.** In cards, truncate enums longer than `enum_cap=6` and long property
descriptions, but **never** drop required fields, types, or argument names. Mark
truncation with `x-enum-total`/`x-enum-truncated`/`x-enum-hint`.

**Rationale.** The dominant token bomb in real schemas is giant enum taxonomies
(hundreds of allowed values). Truncating them recovers most of the savings while
keeping the schema *valid and callable*. We never strip structural fields because
that would break one-shot calls. The hint string tells the model exactly how to
recover full values (`get_full_schema`, or just pass intent and let `call_tool`
return matching values on error). `has_big_enum` (`canonical.py:52`) flags tools
where the slim schema is lossy so the model knows a fuller view exists.

### 8.7 Validation-repair loop (`gateway.py:_validate`)

**Decision.** Before proxying, validate args with `jsonschema` Draft7 and, on
failure, return **structured, actionable** problems — including `did_you_mean`
enum candidates ranked by token overlap (`_closest_enum`, `gateway.py:112`).

**Rationale.** The #1 risk of collapsing many typed tools behind one generic
`call_tool(arguments)` is malformed arguments — you lose the per-tool schema the
host would normally show the model. The repair loop buys that correctness back: a
bad call returns the required fields, types, and nearest enum values in one shot,
so the model self-corrects without a wasted downstream round-trip. Validation is
**fail-open** (if `jsonschema` is missing it returns "no problems") so it can never
hard-block a call; the latency is recorded separately as `validation_ms`.

### 8.8 Discovery: project + global, project wins (`config.py:185`)

**Decision.** Discover servers from both global config and a **cwd→repo-root walk**
(`.mcp.json`, `.copilot/*`, `.cursor/mcp.json`, `.vscode/mcp.json`,
`opencode.json[c]`), with **project scope inserted first so it wins** on name
collisions. Skip `enabled:false` and the gateway itself (`_is_self`,
`config.py:149`).

**Rationale.** Teams pin different MCP servers per repo; a tool that ignored
project config would front the wrong inventory. Order encodes precedence: `add()`
(`config.py:189`) is first-write-wins, so walking project paths before global makes
the project definition authoritative — matching how the hosts themselves resolve
config. `_is_self` is essential because the gateway appears in the *same* config
files the host reads (e.g. OpenCode's `mcp` key); without the guard it would
discover and proxy itself, recursing and inflating the inventory. JSONC tolerance
(`_strip_jsonc`) is required because VS Code/Cursor configs routinely contain
comments and trailing commas.

### 8.9 Harvest: `tools/list` only, per-server timeout, fingerprint cache

**Decision.** Harvest **only** calls `list_tools()` — never a functional tool
(`harvest.py` docstring). Each server has a connect+list timeout (default 12s);
a slow/broken server is recorded in `failures` and skipped, not allowed to hang
the whole harvest. Results cache to `~/.cache/toolrag/inventory.json` keyed by a
**spec fingerprint** (`_spec_fingerprint`, `harvest.py:26`), refreshed only when a
spec changes or `--force`.

**Rationale.** Harvesting must be side-effect-free (listing tools must never *run*
one) and robust to one bad server. The fingerprint (transport+command+env+url+
headers) is the correct cache key: it changes exactly when the connection that
determines the toolset changes. The sync (`harvest`) and async
(`harvest_async_cached`) entry points share `_resolve_cache()` so cache semantics
can't drift between the CLI path and the gateway path (DRY).

### 8.10 Async meta-tools + index prewarm (`gateway.py:run`)

**Decision.** Make the three meta-tools `async def`, and **prewarm the index
synchronously inside `run()` before `mcp.run()` starts the loop**. A lazy async
build (`_ensure_index_async`) remains as a guarded fallback.

**Rationale.** FastMCP *awaits* async tools but calls sync tools directly on its
loop — so async tools are what let the pool run on the host loop with no second
thread (§4, §8.11). But making tools async created a hazard: the old sync
`_ensure_index` calls `harvest()` → `asyncio.run()`, which throws inside a running
loop. Prewarming synchronously *before* the loop exists sidesteps that entirely
and makes the first real call fast. The lazy async path only runs if prewarm
fail-opens (e.g. a server was down at startup); it is now wrapped in an
`asyncio.Lock` with a double-check (`gateway.py:_ensure_index_async`) so two
concurrent first-calls can't double-harvest.

### 8.11 Pool concurrency model (`pool.py`)

**Decision.** One owner task + one `asyncio.Queue` + one `ClientSession` per
server; callers submit a `_Req` carrying a future and await it.

**Why not a connection pool of N sessions, or a lock around a shared session?**
The anyio context managers behind `stdio_client`/`ClientSession` are
**task-scoped**: entering them in one task and exiting in another raises "cancel
scope exited in a different task", and concurrent writers corrupt the single stdio
pipe. A lock around a shared session would serialise correctly but still enters/
exits the context across whichever task happens to win — unsafe. The owner-task
model is the only structure where the session is created, used, and torn down
**entirely inside one task**, while a queue provides safe hand-off from arbitrary
caller tasks. Same-server calls serialise naturally (correct for one pipe);
different servers are independent tasks and run in parallel.

**Eviction/retry policy rationale.**
* *In-flight failure/timeout ⇒ evict, never retry.* A half-sent request may have
  already executed downstream; retrying could duplicate a side effect. Once the
  stream is in an unknown state the only safe move is to tear the connection down
  and reconnect lazily.
* *Pre-send failure (open/initialize) ⇒ safe to reconnect.* Nothing was dispatched,
  so the caller can transparently retry on a fresh connection.
* *Insert entry before awaiting `ready`* (`pool.py:submit`) so concurrent first
  callers share one open instead of racing to spawn duplicate subprocesses
  (verified by `concurrent_cold_shares_one_open`).
* *Generation-safe removal* (`if conns.get(key) is entry`) prevents a late teardown
  from evicting a *replacement* connection that reused the same key.
* *Generous default timeout (120s).* Real downstream calls can legitimately take
  tens of seconds (measured: a codeindex call at 52s). A tight timeout would
  mis-classify slow-but-healthy calls as hangs and thrash the pool.

### 8.12 Observability: fail-open JSONL, privacy by default (`metrics.py`)

**Decision.** Append-only JSONL, **one file per process** under
`~/.cache/toolrag/metrics/`, single `os.write` per event, every emit wrapped
fail-open. Queries/args/results are **hashed**, not stored, unless
`TOOLRAG_METRICS_RAW=1`.

**Rationale.** The gateway is an MCP **stdio** subprocess — writing metrics to
stdout/stderr would corrupt the protocol stream, so metrics go only to files and
never to the console. One file per process avoids multi-writer interleaving
without locks; a single `os.write` of a complete line means a hard kill loses at
most the last line. Fail-open is non-negotiable: a metrics bug must never break a
tool call. Privacy-by-default (hashes + lengths + arg *keys* only) makes it safe to
leave on; raw capture is opt-in. Retrieval quality has no ground truth, so we
approximate it with a sliding 5-minute find→call correlation that carries an
explicit **confidence label** (`matched_result`/`nearest_previous`/`none`) rather
than pretending to be exact. Aggregation is **offline** (`toolrag stats`) so the
hot path only appends.

---

### 8.13 Inventory refresh: `IndexState` bundle + centralized `refresh()` (`gateway.py`)

**Decision.** All retrieval state lives in **one immutable `IndexState` bundle**
(`index`, `specs`, `failures`, `built_at`, `usage`). Every meta-tool captures the
live `_STATE` reference **once** at entry and reads only from that snapshot. A
single centralized `refresh(reason, force=False)` rebuilds a *new* bundle off to
the side and swaps the module-level `_STATE` reference atomically. Triggers:
**config-watch** (a background timer that re-`discover()`s and compares the
**fingerprint set**, not mtimes) and **`SIGHUP`** (`kill -HUP <pid>` → forced
refresh). Knobs: `TOOLRAG_WATCH_INTERVAL` (10s), `TOOLRAG_NO_WATCH`.

**Alternatives considered.** (a) Mutate the existing index in place — rejected:
tears reads under concurrent meta-tool calls. (b) Per-file mtime watching —
rejected: noisy, misses content-equal rewrites, and fires on touch-without-change.
(c) Reactive `tools/list_changed` notifications — deferred to v2: server support is
uneven and the signal is lost across reconnects. (d) Blunt TTL polling — deferred:
re-harvests healthy servers for nothing.

**Why.** A long-lived gateway whose inventory is frozen at launch goes stale the
moment a downstream server gains/loses tools. The bundle-swap model makes refresh
**correctness-first**: because each call captures one bundle, there are no torn
reads, and the swap is atomic under single-thread asyncio. The decisive
config-change test is the *fingerprint of the re-discovered spec set* — content,
not filesystem events — so a no-op tick costs only a few small JSON reads and
short-circuits before any harvest.

**Delta-only, last-known-good (corrected).** `_refresh_locked()` fingerprint-diffs
the new spec set into added / removed / changed / unchanged, then harvests **only**
added+changed servers on throwaway connections (`harvest_async`, never the warm
call-lane sessions — that would entangle refresh with in-flight calls). Unchanged
servers **carry their prior tools forward** — last-known-good *by construction*, not
a fallback. A changed server whose re-harvest fails is marked **unavailable with no
tools** (we do *not* keep stale callable cards for a spec we know has changed).
Removed servers are dropped and their pool sessions evicted.

**Generation-safe pool eviction.** Eviction is keyed on the **old fingerprint**:
`pool.evict_servers_sync(expected={name: old_fp})` only detaches an entry whose
`fp` still matches, so a server that was concurrently reopened with a new spec is
not killed by a late refresh. Eviction is **synchronous** (mark-closing + pop from
the registry, no `await`) and happens **before** the `_STATE` swap; the actual task
cancellation (`teardown`) is awaited *after* the swap. This closes the window where
a concurrent `submit()` could grab a connection that's about to be retired.

**Concurrency + shutdown.** A `_REFRESH_LOCK` makes refresh one-at-a-time and
coalesces overlapping requests. `SIGHUP` is installed lazily from `_ensure_watch()`
(which runs on FastMCP's *live* loop via the first meta-tool, not the bootstrap loop
in `run()`), guarded by `_SIGHUP_INSTALLED`. Shutdown cancels the watch/refresh task
**first**, then closes the pool — so no refresh can resurrect a session mid-teardown.

### 8.14 Tool identity: fully-qualified names everywhere (`index.py`)

**Decision.** A tool's identity is its **FQN** `f"{server}/{name}"`. `index.build()`
populates both `_by_fqn` and `_by_name`. `get(key, server=None)` resolves in order:
explicit `server` kwarg → exact `_by_fqn[f"{server}/{key}"]`; else an exact FQN key;
else a **unique** bare name; else `None` when a bare name is ambiguous.
`candidates(name)` returns every match for error reporting.

**Why.** Two servers can legitimately expose the same bare tool name. The old
`idx.get(name)` returned the first hit — a silent wrong-server call, the single most
dangerous failure mode for a proxy. FQN-first resolution makes a wrong-server call
*structurally impossible*: `call_tool` passes the `server`, and `get_full_schema`
now reports `ambiguous_tool` with the candidate list instead of guessing. The maps
also turn the former O(N) per-call scan into an O(1) lookup.

### 8.15 Opt-in result-size guard (`result_guard.py`)

**Decision.** `find_tools` slims *schemas*, but a single `call_tool` result can still
return a megabyte of text or a base64 image and re-flood the context. `guard_result`
bounds what `call_tool` returns. **Default OFF** (`TOOLRAG_MAX_RESULT_TOKENS=0`).
When enabled it keeps the **native** MCP result shape (`content` /
`structuredContent` / `isError`) and adds a `_toolrag` metadata key *inside* it —
no new wrapper level. It **always** strips inline base64 media, **head+tail**
truncates long text (errors/totals often live at the tail), and **previews**
`structuredContent` (top-level keys, array lengths, small samples) rather than
dropping it. The full original is **spilled** to `~/.cache/toolrag/results/` (0600,
atomic write, TTL-cleaned) so it stays retrievable — never project-local (commit-leak
risk). The `retrievable` flag is honest: true only if the spill actually succeeded.
The model view exposes only an opaque `_toolrag.spill_id`; the filesystem path is
**not** shown to the model (it is carried in `call_tool` metrics as server-side
observability). Retrieval itself is §8.17.

**Performance (the key design constraint).** The guard must not tax the common case.
It serializes the result **exactly once** to a single `blob`; if the result is
already under budget (sized via `_toklen(blob)`) and has no big inline media
(`_has_big_media`, a cheap scan), it returns the **original object untouched** — no
deep copy, no re-estimate, no `_toolrag` tag. Only an oversized result pays for the
deep copy (reusing `blob`, not a second `dumps`), trim, and spill. Measured
overhead: OFF or fast-path ≈ **2 µs/call**; a medium under-budget result ≈ 15 µs;
only a genuine 200 KB result costs ≈ 6 ms (including the disk spill) — and that is
precisely the result that would otherwise dump 50k+ tokens into context, so the
trade is strongly positive. Budgeting targets ~80% of the limit because the chars/4
heuristic undercounts JSON/code/base64.

### 8.16 `find_tools` server filter + exact-name pin (`index.py`)

**Decision.** Two targeted, self-contained additions to `find_tools` that close the
*measured* retrieval gaps on the real 96-tool catalog (codeindex 42 + agile-studio 54):

1. **`server=` hard filter.** Empirically, BM25 namespace scoping was asymmetric — a
   server name only ranks tools when it happens to be a *token* in the tool text, so
   `agile-studio` queries scoped well (15/15) but `codeindex` did not (1/15). When the
   caller already knows the server, `server=` filters the candidate set **before**
   scoring/MMR (a hard constraint, not a soft boost). Corpus statistics (`idf`,
   `avg_wlen`) intentionally stay **global** — we restrict *which* docs can be returned,
   not the IDF that ranks them. An unknown server returns **empty results plus a
   machine-readable `available_servers` list** (`error: "unknown_server"`) — never a
   silent fallback to all servers, and never prose-only (a downstream agent must be able
   to branch on the field, per GPT-5.5 review).

2. **Exact-name pin.** Exact-name queries already hit BM25 rank-1 88% / top-5 98%, but a
   handful (e.g. `get_rule`) get *buried* under same-family siblings (`search_rules`,
   `rule_stats`, …) because of token overlap. The pin makes an exact match
   **deterministic**: after normal ranking it promotes the exact match to the front,
   preserving its real BM25 score if present, de-duping, then truncating to `k`.

**The pin rule (the part most likely to bite).** Many tool names are also common English
words (`search`, `context`, `stats`, `outline`, `references`, `hierarchy`). Force-pinning
those on every query would hijack legitimate natural-language retrieval. So:

| Query shape | Pinned? |
|---|---|
| `server/name` (an FQN) | **Always** — unless a conflicting `server=` filter wins |
| bare name, `server=` given | Yes (the server disambiguates intent) |
| bare name, identifier-like (`_`/`-`/`.`/digit, or mixed-case like `CreatePage`) | Yes |
| bare name, plain single word (`search`, `context`) | **No** — let BM25/MMR rank it |
| typo / no exact match | No |

Matching is whole-query (not substring) and case-insensitive (the model often lowercases).
A bare name shared by two servers pins **each** safe match ordered by usage. The pin
overrides nothing in `call_tool` — it only changes ordering of retrieval results.

**Why not the full regex `find_tools` mode we considered?** An empirical battery on the
real catalog showed 98% of exact-name intent is already covered and regex is a rare path;
the full mode added cache/host risk for marginal gain. We shipped only the measured-20%
slice (filter + pin) — cheaper, safer, no new failure surface. The static/adaptive
**hot-tool passthrough** was rejected separately (prompt-cache-miss economics; see plan).

**Observability.** `find_tools` metrics gain `server_filter`, `server_unknown`,
`pin_fired`, `pinned_fqn`. **Robustness:** a non-positive `k` now short-circuits to
`[]` in both `find()` and `_apply_pins()` — previously a negative `k` fell through to
`out[:-1]` slicing that could silently drop results, *including the pinned exact match*.
Tests: `tests/find_filter_test.py` (61 cases — positive rules, the `_identifier_like`
heuristic, server-filter/pin negatives, substring/multi-word non-pinning, fqn typos,
whitespace/empty queries, empty index, non-positive `k`, plus gateway-level
unknown-server payload shape) + real-catalog spot-check. No regression across the other
four suites.


### 8.17 CCR retrieve loop: `get_result` (`result_guard.py`, `gateway.py`)

**Decision.** §8.15 spills the full original and tells the model `retrievable: true`,
but there was **no tool to fetch it back** — a dead-end promise. Inspired by Headroom's
CCR (Compress-Cache-Retrieve), we close the loop with a 4th meta-tool
**`get_result(id, path=None)`** that reads the spilled original by its opaque
`spill_id`. With `path` (a list of string keys / integer indices, e.g.
`["structuredContent","rows",0,"name"]`) it returns just that slice; without it, the
full original **verbatim**.

**Locked with GPT-5.5 (the parts most likely to bite):**

* **No re-guard, but a hard byte cap.** The retrieved result is returned as-is — the
  model asked for it on purpose, and re-truncating would create a spill→retrieve→spill
  loop and break the lossless contract. `path=` is the (advisory) flood-control. A
  `_MAX_READ_BYTES` cap (64 MiB) still bounds catastrophic reads → `error: "too_large"`.
* **Structured `path`, not a dotted string.** A dotted path is ambiguous when object
  keys contain `.` and conflates the `{"0":…}`-vs-`list[0]` case. The arg is a JSON
  list where `str` indexes dicts and `int` indexes lists; booleans and negative indices
  are rejected (no Python wraparound); every miss reports `at` (the failing prefix) and
  `available` (keys or length) so the model self-corrects.
* **Security.** `spill_id` is validated against `^[0-9a-f]{1,32}$` *before* any path
  join (kills traversal). The file is opened `O_NOFOLLOW` (a symlink planted in the
  cache dir is **not** followed), then `fstat`-checked for regular-file + owner-uid +
  size — TOCTOU-safe because we stat the open fd, not the path. Errors never leak file
  contents; a symlink/odd file is reported as `not_found`.
* **TTL race.** A later spill's lazy sweep could delete a result before retrieval. We
  don't over-engineer leases: the default TTL is already 1 h, retrieval **refreshes the
  file mtime** so an in-use result survives subsequent sweeps, and a genuinely-expired
  id returns an honest `not_found` with a "expired or never spilled" message.
* **Conditional registration.** `get_result` is registered **only** when
  `guard_retrievable()` (guard on *and* spilling enabled). When the guard is OFF
  (the default) nothing is ever spilled, so the tool would be permanent dead schema
  tax on every turn — so it simply isn't exposed. This keeps the steady-state surface
  at three tools.

**Error contract** (machine-readable, consistent with the rest of the gateway):
`bad_id`, `not_found`, `bad_path` (`at`/`reason`/`available`), `too_large`, `corrupt`.
**Observability.** `get_result` emits `requested_id`, `has_path`, `found`, `error`,
`file_bytes`, `returned_tokens_est`, `latency_ms`. The blocking file read runs in
`asyncio.to_thread` so it never stalls the event loop. Tests:
`tests/result_guard_test.py` grew to **59** (full round-trip, path slices, every error
branch, `O_NOFOLLOW` symlink rejection, and gateway-level conditional registration).


## 9. Design review & recommendations

A candid self-review. Each item lists severity, the issue, and the recommended
change. Items marked ✅ were fixed in this pass.

### Fixed in this pass
* ✅ **Index build race (concurrency).** `_ensure_index_async` did check→await→
  build with no mutual exclusion; two concurrent first-calls could both harvest if
  the synchronous prewarm had failed. Now guarded by an `asyncio.Lock` with a
  double-check. Low severity in practice (prewarm normally wins) but a real defect.
* ✅ **No inventory refresh in a long-lived gateway.** *(was medium)* Added the
  `IndexState` bundle + centralized `refresh()` with config-watch (fingerprint
  compare) and `SIGHUP` triggers, delta-only last-known-good harvest, and
  generation-safe pool eviction. See §8.13. Tests: `tests/refresh_test.py` (16).
* ✅ **Large downstream results still flood context.** *(was medium)* Added the
  opt-in `result_guard.py` (default OFF): strip base64, head+tail truncate, preview
  `structuredContent`, spill full original retrievably. Single-serialization fast
  path keeps the common case ≈ 2 µs. See §8.15. Tests: `tests/result_guard_test.py`
  (59, incl. the §8.17 retrieve loop).
* ✅ **Spilled results were not retrievable (dead-end promise).** *(was medium)*
  Added the `get_result(id, path)` meta-tool — CCR-style lossless retrieval of a
  spilled original (or a slice), hardened (`O_NOFOLLOW`, id validation, byte cap)
  and conditionally registered only when the guard spills. See §8.17.
* ✅ **`get_full_schema(name)` ambiguous across servers.** *(was low)* `get` now
  takes an optional `server`, prefers an exact FQN, and returns `None` on an
  ambiguous bare name; `get_full_schema` reports `ambiguous_tool` with candidates.
  See §8.14.
* ✅ **`ToolIndex.get` O(N) linear scan.** *(was low)* Replaced with `_by_fqn` /
  `_by_name` dicts built at `build()` time → O(1) lookup. See §8.14.
* ✅ **Cache multi-process safety.** *(promoted by rubber-duck)* `save_cache` now
  writes a per-pid/uuid `.tmp` in the same dir + `os.replace` (atomic); a corrupt
  cache is already treated as a miss.

### Recommended (not yet done — would confirm scope first)

1. **`atexit` pool teardown runs on the wrong loop.** *(Severity: low.)*
   `_shutdown` calls `asyncio.run(pool().aclose())` after FastMCP's loop has
   closed, so the owner tasks (bound to the dead loop) can't be awaited/cancelled
   cleanly — the call is wrapped in try/except, so subprocess reaping currently
   relies on child processes dying with the parent rather than on graceful
   `async with` unwinding. *Recommendation:* drive `aclose()` from a FastMCP
   lifespan/shutdown hook *inside* the running loop instead of `atexit`.

2. **Working-set priors are per-process and not persisted** (`usage`,
   `index.py`). *(Severity: cosmetic.)* Recency boosts reset on every gateway
   restart (refresh now carries them forward in-process via `seed_usage`, but not
   across restarts). Could persist to the cache dir if cross-session stability is
   wanted.

3. **Synonyms are English-only and hand-curated** (`text.py`). *(Severity:
   cosmetic.)* Acceptable given the precision goal; revisit only if non-English or
   highly domain-specific corpora appear, ideally via a config file not code.

### Reviewed and judged correct (no change)
* Single-threaded asyncio means `_usage`/`note_usage` and the metrics deque need no
  locks — there is no true in-process parallelism to race.
* BM25 idf uses the non-negative `+1` variant — correct for a small corpus.
* MMR `min_rel` floor correctly prevents weak-but-diverse items from displacing
  strong matches.
* Harvest is strictly `list_tools()` — no risk of executing a tool during
  discovery.
* Fail-open everywhere on the hot path (validation, metrics, prewarm) — a
  subsystem failure degrades gracefully instead of breaking a call.
