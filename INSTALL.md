# toolrag — Tester Setup Guide

**toolrag** is a RAG gateway for MCP tools. Instead of preloading every tool's
full schema into the model's context every turn, it exposes just **3 meta-tools**
(`find_tools`, `call_tool`, `get_full_schema`) and retrieves the right tool on
demand — cutting per-turn tool-schema tokens by ~98% on a large tool set.

It connects to the MCP servers you already have configured (global **and** project
level), so nothing about your tools changes — the model just talks to `toolrag`.

---

## Prerequisites

- macOS or Linux, **Python 3.11+**
- [`uv`](https://docs.astral.sh/uv/) — `curl -LsSf https://astral.sh/uv/install.sh | sh`
- An existing GitHub Copilot CLI (or OpenCode) with MCP servers already configured.

---

## Step 1 — Install

You'll be given a single file: `toolrag-0.1.0-py3-none-any.whl`.

```bash
uv tool install ./toolrag-0.1.0-py3-none-any.whl
```

This adds two commands to your PATH:

| command | purpose |
|---|---|
| `toolrag` | CLI: discover / harvest / query / savings / stats |
| `toolrag-gateway` | the MCP gateway server (stdio) |

Verify:

```bash
toolrag --help
which toolrag-gateway      # note this path; the wrapper finds it automatically
```

---

## Step 2 — Sanity check (offline, no Copilot needed)

toolrag reads your existing MCP config. Confirm it sees your servers and tools:

```bash
toolrag discover           # lists your configured MCP servers
toolrag harvest            # fetches + caches each server's tool inventory
toolrag savings            # shows the token reduction you'll get
```

Try retrieval directly (this exercises the BM25 ranking + the server filter + the
exact-name pin):

```bash
toolrag query "who calls this method" -k 5
toolrag query "<an exact tool name>" -k 5          # look for the *PINNED tag
toolrag query "find rules" --server <your-server>  # restrict to one server
```

If `discover` shows your servers, the gateway will work.

---

## Step 3 — Run Copilot through toolrag

### Easiest: the wrapper script

`run-with-toolrag.sh` auto-discovers your servers, disables their raw schemas, and
registers only the gateway:

```bash
./run-with-toolrag.sh
# pass any normal copilot args through, e.g.:
./run-with-toolrag.sh -p "find the rule named get_rule"
```

Preview the exact command without launching:

```bash
DRY_RUN=1 ./run-with-toolrag.sh
```

### Manual (equivalent)

```bash
copilot \
  --disable-mcp-server <server1> --disable-mcp-server <server2> \
  --additional-mcp-config '{"mcpServers":{"toolrag":{"type":"stdio","command":"'"$(which toolrag-gateway)"'"}}}'
```

Replace `<serverN>` with the servers `toolrag discover` listed.

### OpenCode

In `opencode.json`, set your real servers `"enabled": false` and add:

```json
{ "mcp": { "toolrag": { "type": "local",
  "command": ["/abs/path/to/toolrag-gateway"], "enabled": true } } }
```

---

## Step 4 — Use it

Inside the session, prompt tasks that need your tools. The model should call
`find_tools` first, then `call_tool`. To test the retrieval features specifically:

- Ask for a tool by its **exact name** → it's *pinned* to the top result.
- Ask to restrict to one server → `find_tools(task, server="...")`.
- Use a bogus server name → response includes `error: "unknown_server"` and a
  machine-readable `available_servers` list.

---

## Step 5 — Confirm it's helping

```bash
toolrag stats --since 12h        # token savings, retrieval quality, latency
```

Live event stream (no raw data — hashes/lengths/token-estimates only):

```bash
tail -f ~/.cache/toolrag/metrics/events-*.jsonl   # watch server_filter / pin_fired
```

---

## Privacy

Metrics are **local only**. By default no raw queries, arguments, or results are
stored — just SHA-256 prefixes, lengths, top-level arg keys, and token estimates.
Set `TOOLRAG_METRICS=0` to disable metrics entirely.

---

## Uninstall

```bash
uv tool uninstall toolrag
rm -rf ~/.cache/toolrag        # cache, metrics, spilled results
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `toolrag-gateway not found` | Re-run Step 1, or `export TOOLRAG_GATEWAY_BIN=/abs/path/to/toolrag-gateway`. |
| `toolrag discover` shows nothing | No MCP servers in your config, or you're not in your project dir (project-level config is read from the cwd up). |
| Model still loads raw schemas | Make sure every real server is in the `--disable-mcp-server` list (the wrapper does this for you). |
| A tool call fails on bad args | `call_tool` returns precise repair guidance (including valid enum values) — read the error and retry. |
| Want to see raw queries in metrics | `export TOOLRAG_METRICS_RAW=1` (stores query text locally). |
