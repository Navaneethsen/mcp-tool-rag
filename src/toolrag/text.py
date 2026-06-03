"""Tokenization tuned for MCP tool identifiers.

Tool names are identifier-style (find_symbol, getStrategyCanvas), so a plain
word tokenizer loses signal. We split snake_case and camelCase into subwords,
lowercase, drop stopwords, and apply light suffix stemming. We also keep a small
domain synonym map so short/ambiguous task queries ("make a ticket") match tools
named with different vocabulary ("create_issue").
"""

from __future__ import annotations

import re

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_NONWORD = re.compile(r"[^a-zA-Z0-9]+")
_DIGITS = re.compile(r"(?<=[a-zA-Z])(?=[0-9])|(?<=[0-9])(?=[a-zA-Z])")

_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "for", "in", "on", "with",
    "is", "are", "be", "this", "that", "it", "as", "by", "from", "at", "into",
    "please", "want", "need", "would", "like", "can", "you", "i", "me", "my",
    "tool", "tools", "mcp", "use", "using", "get", "do", "now", "then",
}

# Domain synonym expansion. Maps a token -> related tokens injected at reduced
# weight. Bidirectional pairs are expanded both ways at load time.
_SYNONYM_PAIRS = [
    ("ticket", "issue"), ("ticket", "bug"), ("issue", "story"),
    ("wiki", "page"), ("wiki", "confluence"), ("page", "document"),
    ("doc", "documentation"), ("repo", "repository"), ("pr", "pull"),
    ("pull", "request"), ("commit", "change"), ("alert", "alarm"),
    ("metric", "telemetry"), ("dashboard", "panel"), ("log", "logs"),
    ("search", "find"), ("find", "lookup"), ("create", "add"),
    ("create", "new"), ("delete", "remove"), ("update", "edit"),
    ("update", "modify"), ("list", "enumerate"), ("caller", "callers"),
    ("symbol", "function"), ("symbol", "method"), ("symbol", "class"),
    ("strategy", "decision"), ("rule", "policy"),
]


def _build_synonyms() -> dict[str, set[str]]:
    m: dict[str, set[str]] = {}
    for a, b in _SYNONYM_PAIRS:
        m.setdefault(a, set()).add(b)
        m.setdefault(b, set()).add(a)
    return m


SYNONYMS = _build_synonyms()


def _stem(tok: str) -> str:
    """Gentle suffix stripping. Deliberately does NOT strip -er/-ers/-ee, so
    distinct identifiers like callers vs callees stay distinct (collapsing them
    destroys the signal that tells the two tools apart)."""
    if tok.endswith("ization") and len(tok) > 9:
        return tok[:-7]
    for suf in ("ing", "ed"):
        if len(tok) > len(suf) + 3 and tok.endswith(suf):
            return tok[: -len(suf)]
    # gentle plural: trailing 's' only (not 'ss'), keeps caller/callee distinct
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def split_identifier(raw: str) -> list[str]:
    """Split one raw token into identifier subwords (find_symbol -> find, symbol)."""
    raw = _CAMEL.sub(" ", raw)
    raw = _DIGITS.sub(" ", raw)
    parts = _NONWORD.sub(" ", raw).split()
    return [p.lower() for p in parts if p]


def tokenize(text: str, *, stem: bool = True) -> list[str]:
    """Full tokenization pipeline used for both documents and queries."""
    out: list[str] = []
    for chunk in _NONWORD.split(text or ""):
        for sub in split_identifier(chunk):
            if sub in _STOP or len(sub) == 1:
                continue
            out.append(_stem(sub) if stem else sub)
    return out


def expand_query(tokens: list[str], *, max_extra: int = 8) -> dict[str, float]:
    """Return term -> weight. Original terms weight 1.0, synonyms weight 0.45.

    Synonyms are stemmed to align with document tokens. Capped so a long query
    is not flooded with low-signal expansions.
    """
    weights: dict[str, float] = {}
    for t in tokens:
        weights[t] = max(weights.get(t, 0.0), 1.0)
    extra = 0
    for t in tokens:
        for syn in SYNONYMS.get(t, ()):  # synonyms keyed on unstemmed forms
            st = _stem(syn)
            if st in weights:
                continue
            weights[st] = max(weights.get(st, 0.0), 0.45)
            extra += 1
            if extra >= max_extra:
                return weights
    return weights
