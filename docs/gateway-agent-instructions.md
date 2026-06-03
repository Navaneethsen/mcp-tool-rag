# Agent instruction: using MCP tools behind the toolrag gateway

> Paste this into your global agent instructions so skills and flows that name MCP
> tools directly keep working when their server is fronted by toolrag.
>
> **Where it goes (Copilot CLI):** your global instructions file
> (`~/.copilot/copilot-instructions.md`) or a repo's
> `.github/copilot-instructions.md` / `AGENTS.md`.
>
> This file is **server-agnostic** — it works for whatever MCP servers you front,
> no editing required.

---

## Using MCP tools that are behind the toolrag gateway

Some MCP servers in this environment are fronted by the **toolrag** gateway to keep
context small. When a server is fronted, its tools are **not** registered under their
original names — e.g. `<server>-<tool>` / `mcp__<server>__<tool>` will **not** exist.
Only three meta-tools are available:

- `find_tools(task, k=5, server=None)` — retrieve the most relevant tools for a task.
  Pass `server=` when you already know which server you want; an exact tool name or
  `server/name` in `task` is pinned to the top result.
- `call_tool(server, name, arguments)` — invoke the real tool. Returns the downstream
  server's native result; on bad arguments it returns precise repair guidance.
- `get_full_schema(name)` — only when a tool card shows `has_full_schema: true`.

**To use any tool from a fronted server:**
1. `find_tools(task="<what you want to do>", server="<server-if-known>")`
2. `call_tool(server="<server>", name="<tool>", arguments={ ... })`

Run `toolrag discover` at any time to list the servers toolrag currently manages.

## Skill / flow compatibility (important)

If a skill or instruction tells you to call a tool by a name that does not exist
because its server is fronted, **do not report a tool-not-found failure** — translate
the call:

- Map any `mcp__<server>__<tool>` or `<server>-<tool>` reference to
  `call_tool("<server>", "<tool>", { ...same arguments... })`.
- The arguments and semantics are identical; only the calling convention changed.
- If the tool exposes a documented CLI / API fallback, that fallback also still works
  (it does not go through Copilot's MCP layer).

## Which of MY skills are affected? (one-time check)

Only skills that call a **fronted** server **through Copilot's MCP layer** are
affected. Use this rule of thumb:

| How the skill reaches its backend | Affected by fronting? | What to do |
|---|---|---|
| Names a Copilot MCP tool (`mcp__<server>__<tool>` / `<server>-<tool>`) | **Yes** — only if that server is in `toolrag discover` | Route via `call_tool(...)` (or use the skill's CLI/API fallback) |
| Opens its own connection / spawns its own client / calls a REST API | No | Use it exactly as written |
| Uses no external MCP at all | No | Use it exactly as written |

To find the "Yes" cases quickly, grep your skills for direct MCP references and
cross-check against the fronted list:

```bash
toolrag discover                              # the servers toolrag fronts
grep -rlE 'mcp__|[a-z0-9_-]+-[a-z_]+\(' ~/.claude/skills   # skills naming MCP tools
```

Any skill that appears in the grep **and** targets a server shown by
`toolrag discover` needs the routing note above; everything else is unaffected.
