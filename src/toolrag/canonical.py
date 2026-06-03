"""Canonical tool representation + token accounting.

We normalize tools from any MCP server into one shape, capture the fields needed
for retrieval (zoned text) and for argument help (required args, types), compute
a content fingerprint for cache invalidation, and estimate the token cost of the
full schema so we can report savings.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


def estimate_tokens(obj: Any) -> int:
    """Cheap, dependency-free token estimate.

    Serializes to compact JSON/text and uses a ~4 chars/token heuristic with a
    small surcharge for structural punctuation, which tracks real tokenizer
    counts closely enough for relative savings reporting.
    """
    if isinstance(obj, str):
        text = obj
    else:
        text = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    if not text:
        return 0
    punct = sum(text.count(c) for c in '{}[]":,')
    return max(1, round(len(text) / 4) + punct // 3)


def _arg_types(schema: dict[str, Any]) -> dict[str, str]:
    props = (schema or {}).get("properties", {}) or {}
    out: dict[str, str] = {}
    for name, spec in props.items():
        if not isinstance(spec, dict):
            out[name] = "any"
            continue
        t = spec.get("type")
        if isinstance(t, list):
            t = "|".join(str(x) for x in t)
        if not t and "enum" in spec:
            t = "enum"
        if not t and ("anyOf" in spec or "oneOf" in spec):
            t = "union"
        out[name] = str(t or "any")
    return out


def _has_big_enum(schema: dict[str, Any], threshold: int = 25) -> bool:
    props = (schema or {}).get("properties", {}) or {}
    for spec in props.values():
        if isinstance(spec, dict) and isinstance(spec.get("enum"), list):
            if len(spec["enum"]) > threshold:
                return True
    return False


@dataclass
class CanonicalTool:
    server: str
    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    use_when: str = ""
    dont_use_when: str = ""

    # Derived (filled in __post_init__)
    fqn: str = ""
    required: list[str] = field(default_factory=list)
    arg_types: dict[str, str] = field(default_factory=dict)
    fingerprint: str = ""
    full_tokens: int = 0
    has_big_enum: bool = False

    def __post_init__(self) -> None:
        self.fqn = f"{self.server}/{self.name}"
        sch = self.input_schema or {}
        self.required = list(sch.get("required", []) or [])
        self.arg_types = _arg_types(sch)
        self.has_big_enum = _has_big_enum(sch)
        payload = json.dumps(
            {"d": self.description, "s": sch}, sort_keys=True, ensure_ascii=False
        )
        self.fingerprint = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
        # token cost of advertising this tool natively (name+desc+schema)
        self.full_tokens = estimate_tokens(
            {"name": self.name, "description": self.description, "inputSchema": sch}
        )

    # --- retrieval zones (weighted separately by the scorer) ---
    def zones(self) -> dict[str, str]:
        return {
            "name": self.name,
            "tags": " ".join(self.tags),
            "args": " ".join(self.arg_types.keys()),
            "desc": self.description,
            "guidance": f"{self.use_when} {self.dont_use_when}",
        }

    def slim_schema(self, enum_cap: int = 6) -> dict[str, Any]:
        """Schema safe to show by default: keep required/types/constraints, but
        truncate pathological enums (the giant-taxonomy token bomb). Never drops
        required fields, types, or argument names.
        """
        sch = json.loads(json.dumps(self.input_schema or {}))  # deep copy
        props = sch.get("properties", {}) or {}
        for spec in props.values():
            if isinstance(spec, dict) and isinstance(spec.get("enum"), list):
                total = len(spec["enum"])
                if total > enum_cap:
                    spec["x-enum-total"] = total
                    spec["enum"] = spec["enum"][:enum_cap]
                    spec["x-enum-truncated"] = True
                    spec["x-enum-hint"] = (
                        "enum truncated; call get_full_schema or pass intent and "
                        "call_tool will return matching allowed values on error"
                    )
            # trim very long descriptions inside properties
            d = spec.get("description") if isinstance(spec, dict) else None
            if isinstance(d, str) and len(d) > 200:
                spec["description"] = d[:200] + "…"
        return sch

    def card(self, *, slim: bool = True) -> dict[str, Any]:
        """Compact retrieval result shown to the model."""
        return {
            "server": self.server,
            "name": self.name,
            "fqn": self.fqn,
            "description": (self.description or "")[:400],
            "required": self.required,
            "args": self.arg_types,
            "use_when": self.use_when or None,
            "dont_use_when": self.dont_use_when or None,
            "schema": self.slim_schema() if slim else self.input_schema,
            "has_full_schema": self.has_big_enum,
        }


def normalize(server: str, raw: dict[str, Any]) -> CanonicalTool:
    """Normalize a raw MCP tools/list entry into a CanonicalTool."""
    schema = raw.get("inputSchema") or raw.get("input_schema") or {}
    meta = raw.get("_meta") or {}
    return CanonicalTool(
        server=server,
        name=raw.get("name", ""),
        description=raw.get("description", "") or "",
        input_schema=schema if isinstance(schema, dict) else {},
        tags=list(raw.get("tags", []) or meta.get("tags", []) or []),
        use_when=str(meta.get("use_when", "") or ""),
        dont_use_when=str(meta.get("dont_use_when", "") or ""),
    )
