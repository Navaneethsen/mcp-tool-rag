"""Harvest tool inventories from MCP servers (tools/list only) with caching.

Safety properties (per the design review):
  - Only calls list_tools(); never invokes a functional tool during harvest.
  - Per-server connect+list timeout; a slow/broken server is marked failed and
    skipped rather than hanging the whole harvest.
  - Results cached to ~/.cache/toolrag/inventory.json keyed by a fingerprint of
    the server spec; refresh only when the spec changes or --force.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from .canonical import CanonicalTool, normalize
from .config import ServerSpec, discover

CACHE = Path.home() / ".cache/toolrag/inventory.json"


def _spec_fingerprint(s: ServerSpec) -> str:
    payload = json.dumps(
        [s.transport, s.command, sorted(s.env.items()), s.url, sorted(s.headers.items())],
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


async def _list_one(spec: ServerSpec, timeout: float) -> list[dict[str, Any]]:
    from mcp import ClientSession

    async def _run() -> list[dict[str, Any]]:
        if spec.transport == "http":
            from mcp.client.streamable_http import streamablehttp_client

            async with streamablehttp_client(spec.url, headers=spec.headers) as (r, w, _):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    resp = await session.list_tools()
                    return [t.model_dump() for t in resp.tools]
        else:
            import os

            from mcp import StdioServerParameters
            from mcp.client.stdio import stdio_client

            params = StdioServerParameters(
                command=spec.command[0],
                args=spec.command[1:],
                env={**os.environ, **spec.env},
            )
            async with stdio_client(params) as (r, w):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    resp = await session.list_tools()
                    return [t.model_dump() for t in resp.tools]

    return await asyncio.wait_for(_run(), timeout=timeout)


async def harvest_async(
    specs: list[ServerSpec], *, timeout: float = 12.0
) -> tuple[list[CanonicalTool], dict[str, str]]:
    tools: list[CanonicalTool] = []
    failures: dict[str, str] = {}
    for spec in specs:
        if not spec.enabled:
            failures[spec.name] = "disabled"
            continue
        try:
            raw = await _list_one(spec, timeout)
            for r in raw:
                tools.append(normalize(spec.name, r))
        except asyncio.TimeoutError:
            failures[spec.name] = f"timeout>{timeout}s"
        except Exception as e:  # noqa: BLE001 - record and continue
            failures[spec.name] = f"{type(e).__name__}: {e}"[:200]
    return tools, failures


def load_cache() -> dict[str, Any]:
    try:
        return json.loads(CACHE.read_text())
    except Exception:
        return {"servers": {}, "tools": []}


def save_cache(specs: list[ServerSpec], tools: list[CanonicalTool],
               failures: dict[str, str]) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "ts": time.time(),
        "servers": {s.name: {"fp": _spec_fingerprint(s), "source": s.source}
                    for s in specs},
        "failures": failures,
        "tools": [
            {"server": t.server, "name": t.name, "description": t.description,
             "inputSchema": t.input_schema, "tags": t.tags,
             "use_when": t.use_when, "dont_use_when": t.dont_use_when}
            for t in tools
        ],
    }
    # Atomic write: multiple gateway processes may share this file, so write to a
    # per-process temp in the same dir and rename over the target (rename is
    # atomic on POSIX). A reader thus never sees a half-written file; the worst
    # case is last-writer-wins, which load_cache tolerates (corrupt == miss).
    tmp = CACHE.parent / f".inventory.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, CACHE)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def tools_from_cache(data: dict[str, Any]) -> list[CanonicalTool]:
    return [normalize(t["server"], t) for t in data.get("tools", [])]


def _resolve_cache(
    specs: list[ServerSpec] | None, force: bool
) -> tuple[list[CanonicalTool] | None, dict[str, str], list[ServerSpec]]:
    """Return (cached_tools_or_None, failures, specs). If the first element is
    not None it is a cache HIT and no harvesting is needed."""
    specs = specs if specs is not None else discover()
    cache = load_cache()
    cached_servers = cache.get("servers", {})
    unchanged = all(
        cached_servers.get(s.name, {}).get("fp") == _spec_fingerprint(s) for s in specs
    ) and len(cached_servers) == len(specs)
    if not force and unchanged and cache.get("tools"):
        return tools_from_cache(cache), cache.get("failures", {}), specs
    return None, {}, specs


def harvest(
    specs: list[ServerSpec] | None = None,
    *,
    force: bool = False,
    timeout: float = 12.0,
) -> tuple[list[CanonicalTool], dict[str, str]]:
    """Harvest with cache reuse (sync; for CLI / no running loop)."""
    cached, failures, specs = _resolve_cache(specs, force)
    if cached is not None:
        return cached, failures
    tools, failures = asyncio.run(harvest_async(specs, timeout=timeout))
    save_cache(specs, tools, failures)
    return tools, failures


async def harvest_async_cached(
    specs: list[ServerSpec] | None = None,
    *,
    force: bool = False,
    timeout: float = 12.0,
) -> tuple[list[CanonicalTool], dict[str, str]]:
    """Same cache-aware harvest, but awaitable — for use inside a running loop
    (e.g. the async gateway tools)."""
    cached, failures, specs = _resolve_cache(specs, force)
    if cached is not None:
        return cached, failures
    tools, failures = await harvest_async(specs, timeout=timeout)
    save_cache(specs, tools, failures)
    return tools, failures
