"""Discover the MCP servers configured in the user's session.

Reads from the hosts we care about, without coupling to any one of them, at both
GLOBAL (user) and PROJECT (cwd + ancestors up to the repo root) scope. Project
scope is discovered first, so a project server overrides a global one of the
same name — matching how the hosts themselves resolve config.

  GLOBAL:
    - GitHub Copilot CLI: ~/.copilot/mcp-config.json, ~/.copilot/mcp.json,
      installed-plugins/**/.mcp.json
    - OpenCode: ~/.config/opencode/opencode.json, `mcp` key
    - toolrag-native: ~/.config/toolrag/servers.json
  PROJECT (walked from cwd up to the dir containing .git):
    - .copilot/mcp-config.json, .copilot/mcp.json   (mcpServers)
    - .mcp.json                                      (mcpServers; Claude/generic)
    - .cursor/mcp.json                               (mcpServers)
    - .vscode/mcp.json                               (servers / mcpServers; JSONC)
    - opencode.json, opencode.jsonc                  (mcp; JSONC)

Returns a uniform server spec the harvester understands.
"""

from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


@dataclass
class ServerSpec:
    name: str
    transport: str  # "stdio" | "http"
    command: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    source: str = ""


def _strip_jsonc(text: str) -> str:
    """Remove // and /* */ comments and trailing commas, while respecting string
    literals (so URLs like https://... and escaped quotes survive)."""
    out: list[str] = []
    i, n = 0, len(text)
    in_str = False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
        elif c == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] not in "\r\n":
                i += 1
            continue
        elif c == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
            continue
        else:
            out.append(c)
        i += 1
    # drop trailing commas:  ,}  ->  }   and   ,]  ->  ]
    return re.sub(r",(\s*[}\]])", r"\1", "".join(out))


def _load_json(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text()
    except Exception:
        return {}
    try:
        return json.loads(text)
    except Exception:
        try:
            return json.loads(_strip_jsonc(text))
        except Exception:
            return {}


def _iter_ancestors(start: Path, max_up: int = 25) -> Iterator[Path]:
    """Yield ``start`` and its ancestors, stopping after the first dir that
    contains a ``.git`` marker (the repo root) or at the filesystem root."""
    try:
        cur = start.resolve()
    except Exception:
        return
    for _ in range(max_up + 1):
        yield cur
        if (cur / ".git").exists():
            break
        if cur.parent == cur:
            break
        cur = cur.parent



def _from_copilot_entry(name: str, v: dict[str, Any], source: str) -> ServerSpec | None:
    t = (v.get("type") or "").lower()
    if t == "http" or v.get("url"):
        return ServerSpec(name, "http", url=v.get("url", ""),
                          headers=v.get("headers", {}) or {},
                          enabled=v.get("enabled", True), source=source)
    cmd = v.get("command")
    if isinstance(cmd, str):
        cmd = [cmd, *(v.get("args", []) or [])]
    elif isinstance(cmd, list):
        cmd = list(cmd)
    else:
        return None
    return ServerSpec(name, "stdio", command=cmd, env=v.get("env", {}) or {},
                      enabled=v.get("enabled", True), source=source)


def _from_opencode_entry(name: str, v: dict[str, Any], source: str) -> ServerSpec | None:
    t = (v.get("type") or "").lower()
    if t == "remote" or v.get("url"):
        return ServerSpec(name, "http", url=v.get("url", ""),
                          headers=v.get("headers", {}) or {},
                          enabled=v.get("enabled", True), source=source)
    cmd = v.get("command")
    if isinstance(cmd, str):
        cmd = [cmd]
    elif not isinstance(cmd, list):
        return None
    return ServerSpec(name, "stdio", command=list(cmd),
                      env=v.get("environment", {}) or {},
                      enabled=v.get("enabled", True), source=source)


def _is_self(spec: ServerSpec) -> bool:
    """True if this spec is the toolrag gateway itself. Prevents the gateway
    from harvesting/proxying itself (it appears in the same config files the
    host reads, e.g. OpenCode's `mcp` key), which would recurse and inflate the
    inventory. Override the reserved name via TOOLRAG_SELF_NAME."""
    self_name = os.environ.get("TOOLRAG_SELF_NAME", "toolrag")
    if spec.name == self_name:
        return True
    blob = " ".join(spec.command)
    return "toolrag-gateway" in blob or "toolrag.gateway" in blob


def _discover_project(add) -> None:
    """Discover project-scoped servers from cwd up to the repo root."""
    for d in _iter_ancestors(Path.cwd()):
        # mcpServers-style files: project Copilot, Claude/generic, Cursor
        for rel in (".copilot/mcp-config.json", ".copilot/mcp.json",
                    ".mcp.json", ".cursor/mcp.json"):
            data = _load_json(d / rel)
            for name, v in (data.get("mcpServers", {}) or {}).items():
                if isinstance(v, dict):
                    add(_from_copilot_entry(name, v, str(d / rel)))
        # VS Code uses a "servers" key (occasionally "mcpServers")
        vds = _load_json(d / ".vscode" / "mcp.json")
        for key in ("servers", "mcpServers"):
            for name, v in (vds.get(key, {}) or {}).items():
                if isinstance(v, dict):
                    add(_from_copilot_entry(name, v, str(d / ".vscode/mcp.json")))
        # OpenCode project config
        for rel in ("opencode.json", "opencode.jsonc"):
            data = _load_json(d / rel)
            for name, v in (data.get("mcp", {}) or {}).items():
                if isinstance(v, dict):
                    add(_from_opencode_entry(name, v, str(d / rel)))


def discover(extra_paths: list[str] | None = None) -> list[ServerSpec]:
    home = Path.home()
    out: dict[str, ServerSpec] = {}

    def add(spec: ServerSpec | None) -> None:
        if not (spec and spec.name and spec.name not in out):
            return
        if not spec.enabled:          # honor an explicit `enabled: false`
            return
        if _is_self(spec):            # never front ourselves
            return
        out[spec.name] = spec

    # PROJECT scope first so it overrides global servers of the same name
    _discover_project(add)

    # Copilot CLI (global)
    for p in [home / ".copilot/mcp-config.json", home / ".copilot/mcp.json"]:
        data = _load_json(p)
        for name, v in (data.get("mcpServers", {}) or {}).items():
            if isinstance(v, dict):
                add(_from_copilot_entry(name, v, str(p)))
    for mcp_file in glob.glob(
        str(home / ".copilot/installed-plugins/**/.mcp.json"), recursive=True
    ):
        data = _load_json(Path(mcp_file))
        for name, v in (data.get("mcpServers", {}) or {}).items():
            if isinstance(v, dict):
                add(_from_copilot_entry(name, v, mcp_file))

    # OpenCode (global)
    data = _load_json(home / ".config/opencode/opencode.json")
    for name, v in (data.get("mcp", {}) or {}).items():
        if isinstance(v, dict):
            add(_from_opencode_entry(name, v, str(home / ".config/opencode/opencode.json")))

    # toolrag-native
    for p in [home / ".config/toolrag/servers.json", *(map(Path, extra_paths or []))]:
        data = _load_json(p)
        for name, v in (data.get("mcpServers", data.get("mcp", {})) or {}).items():
            if isinstance(v, dict):
                add(_from_copilot_entry(name, v, str(p)))

    return list(out.values())
