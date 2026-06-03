"""Clean-room retrieval engine for MCP tools.

Design (my optimizations over a plain "embed name+description, cosine top-k"):

1. BM25F — field-zoned BM25. Tool name, tags, arg names, description and usage
   guidance are separate zones with different weights, so a query word hitting a
   tool *name* counts far more than the same word buried in a long description.
2. Identifier-aware tokenization (find_symbol -> find, symbol) so camelCase /
   snake_case tool names are matchable by natural language.
3. Synonym-weighted query expansion so short, vague tasks still retrieve
   (ticket->issue, wiki->page) without polluting long queries.
4. MMR diversity + per-server cap so top-k isn't five near-identical variants
   from one server — it surfaces genuinely different capabilities.
5. Working-set priors — tools used earlier in the session get a recency/frequency
   boost, so repeated calls stay cheap and stable.

No external retrieval libraries; pure stdlib.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from .canonical import CanonicalTool
from .text import expand_query, tokenize

# Zone weights: a hit in the name/tags is worth much more than in the body.
ZONE_WEIGHTS = {
    "name": 3.0,
    "tags": 2.4,
    "guidance": 1.6,
    "args": 0.9,
    "desc": 1.0,
}

_K1 = 1.4
_B = 0.7


@dataclass
class _Doc:
    tool: CanonicalTool
    # weighted term frequency across zones (BM25F style)
    wtf: Counter
    wlen: float  # weighted document length
    token_set: frozenset  # for MMR similarity


@dataclass
class ToolIndex:
    tools: list[CanonicalTool] = field(default_factory=list)
    _docs: list[_Doc] = field(default_factory=list, init=False)
    _df: Counter = field(default_factory=Counter, init=False)
    _avg_wlen: float = field(default=0.0, init=False)
    # session working set: fqn -> usage count
    _usage: Counter = field(default_factory=Counter, init=False)
    # O(1) identity maps: exact fqn, and bare name -> tools (may collide)
    _by_fqn: dict[str, CanonicalTool] = field(default_factory=dict, init=False)
    _by_name: dict[str, list[CanonicalTool]] = field(default_factory=dict, init=False)
    # case-insensitive variants for the exact-name pin (model may lowercase)
    _by_fqn_lower: dict[str, CanonicalTool] = field(default_factory=dict, init=False)
    _by_name_lower: dict[str, list[CanonicalTool]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.build()

    def build(self) -> None:
        self._docs = []
        self._df = Counter()
        self._by_fqn = {}
        self._by_name = {}
        self._by_fqn_lower = {}
        self._by_name_lower = {}
        total_wlen = 0.0
        for t in self.tools:
            self._by_fqn[t.fqn] = t
            self._by_name.setdefault(t.name, []).append(t)
            self._by_fqn_lower[t.fqn.lower()] = t
            self._by_name_lower.setdefault(t.name.lower(), []).append(t)
            wtf: Counter = Counter()
            all_tokens: set[str] = set()
            for zone, text in t.zones().items():
                w = ZONE_WEIGHTS.get(zone, 1.0)
                toks = tokenize(text)
                all_tokens.update(toks)
                for tok in toks:
                    wtf[tok] += w
            wlen = sum(wtf.values())
            total_wlen += wlen
            for tok in wtf:
                self._df[tok] += 1
            self._docs.append(
                _Doc(tool=t, wtf=wtf, wlen=wlen, token_set=frozenset(all_tokens))
            )
        self._avg_wlen = (total_wlen / len(self._docs)) if self._docs else 0.0

    def _idf(self, term: str) -> float:
        n = len(self._docs)
        df = self._df.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def _bm25f(self, doc: _Doc, qweights: dict[str, float]) -> float:
        if self._avg_wlen == 0:
            return 0.0
        denom_norm = 1 - _B + _B * (doc.wlen / self._avg_wlen)
        score = 0.0
        for term, qw in qweights.items():
            tf = doc.wtf.get(term, 0.0)
            if tf == 0.0:
                continue
            idf = self._idf(term)
            if idf == 0.0:
                continue
            sat = (tf * (_K1 + 1)) / (tf + _K1 * denom_norm)
            score += qw * idf * sat
        return score

    # ---- public API ----
    def note_usage(self, fqn: str) -> None:
        self._usage[fqn] += 1

    def seed_usage(self, prior: Counter | dict[str, int]) -> None:
        """Carry forward working-set priors after a refresh, intersected with the
        tools that still exist (by FQN). Unknown/removed FQNs are dropped."""
        for fqn, count in dict(prior).items():
            if fqn in self._by_fqn and count:
                self._usage[fqn] = count

    @property
    def usage(self) -> Counter:
        return self._usage

    def get(self, key: str, server: str | None = None) -> CanonicalTool | None:
        """Resolve a tool. Prefers exact FQN identity (server+name or a
        ``server/name`` key). Falls back to a bare name ONLY when it is
        unambiguous — a bare name shared by two servers resolves to None so
        callers don't silently hit the wrong server (use ``candidates``)."""
        if server is not None:
            return self._by_fqn.get(f"{server}/{key}")
        if key in self._by_fqn:
            return self._by_fqn[key]
        matches = self._by_name.get(key, [])
        if len(matches) == 1:
            return matches[0]
        return None

    def candidates(self, name: str) -> list[CanonicalTool]:
        """All tools matching a key, for ambiguity reporting. Exact FQN returns
        at most one; a bare name returns every server that defines it."""
        if name in self._by_fqn:
            return [self._by_fqn[name]]
        return list(self._by_name.get(name, []))

    def servers(self) -> list[str]:
        """Sorted unique downstream server names currently indexed."""
        return sorted({t.server for t in self.tools})

    @staticmethod
    def _identifier_like(s: str) -> bool:
        """Heuristic: does this look like a deliberate tool identifier rather
        than a plain English word? True when it contains a non-alpha char
        (``_`` ``-`` ``.`` digit) OR is mixed-case (e.g. ``CreatePage``).
        A single all-lower/all-upper alphabetic word like ``search`` or
        ``context`` returns False so we never force-pin a common word that
        merely happens to also be a tool name."""
        if not s.isalpha():
            return True
        return not s.islower() and not s.isupper()

    def pinned(
        self, query: str, server: str | None = None
    ) -> list[CanonicalTool]:
        """Exact-name pin set for a query, honouring the server filter.

        Rules (rubber-ducked w/ GPT-5.5):
          * an ``fqn`` exact match (query contains ``/``) is ALWAYS pinned;
          * a bare-name exact match is pinned only when ``server=`` is given
            OR the name is identifier-like (avoids pinning words like
            ``search``/``context``/``stats`` that are also tool names);
          * a bare name shared by multiple servers pins each safe match,
            ordered by usage (most-used first).
        Returns [] when nothing should be pinned. The whole stripped query
        must equal the name/fqn (not a substring)."""
        q = (query or "").strip()
        if not q:
            return []
        ql = q.lower()
        if "/" in q:  # fqn-shaped: always pin if it resolves
            t = self._by_fqn_lower.get(ql)
            if t is None:
                return []
            if server is not None and t.server.lower() != server.lower():
                return []  # server filter wins
            return [t]
        matches = list(self._by_name_lower.get(ql, []))
        if not matches:
            return []
        if server is not None:
            sl = server.lower()
            matches = [t for t in matches if t.server.lower() == sl]
        elif not self._identifier_like(q):
            return []  # plain word, no server hint -> let BM25 decide
        return sorted(matches, key=lambda t: -self._usage.get(t.fqn, 0))

    def find(
        self,
        query: str,
        k: int = 5,
        *,
        server: str | None = None,
        mmr_lambda: float = 0.82,
        per_server_cap: int = 0,
        candidate_pool: int = 40,
        min_rel: float = 0.12,
    ) -> list[tuple[CanonicalTool, float]]:
        # Defensive: a non-positive k must never fall through to negative-index
        # slicing (out[:-1]) which would silently drop results — including a pin.
        if k <= 0:
            return []
        # server= is a HARD constraint: filter candidates BEFORE scoring.
        # Corpus stats (idf / avg_wlen) intentionally stay global.
        docs = self._docs
        if server is not None:
            sl = server.lower()
            docs = [d for d in self._docs if d.tool.server.lower() == sl]
            if not docs:
                return []

        pins = self.pinned(query, server)

        qtokens = tokenize(query)
        if not qtokens:
            # no usable query: fall back to most-used then first tools
            ranked = sorted(
                (d.tool for d in docs), key=lambda t: -self._usage.get(t.fqn, 0)
            )
            return self._apply_pins(pins, [(t, 0.0) for t in ranked], k)
        qweights = expand_query(qtokens)

        scored: list[tuple[float, _Doc]] = []
        for doc in docs:
            s = self._bm25f(doc, qweights)
            if s <= 0:
                continue
            # working-set prior: small boost for recently used tools
            s *= 1.0 + 0.15 * math.log1p(self._usage.get(doc.tool.fqn, 0))
            scored.append((s, doc))

        scored.sort(key=lambda x: -x[0])
        pool = scored[:candidate_pool]
        if not pool:
            return self._apply_pins(pins, [], k)

        # MMR re-rank for diversity (de-dup near-identical tools) without ever
        # letting a weak item displace a strongly relevant one.
        selected: list[tuple[float, _Doc]] = []
        server_count: Counter = Counter()
        max_s = pool[0][0] or 1.0
        chosen_sets: list[frozenset] = []
        remaining = [(s, d) for s, d in pool if (s / max_s) >= min_rel]
        cap = per_server_cap if per_server_cap > 0 else 10**9
        while remaining and len(selected) < k:
            best_idx = -1
            best_val = -1e9
            for i, (s, doc) in enumerate(remaining):
                if server_count[doc.tool.server] >= cap:
                    continue
                rel = s / max_s
                div = 0.0
                for cs in chosen_sets:
                    div = max(div, _jaccard(doc.token_set, cs))
                mmr = mmr_lambda * rel - (1 - mmr_lambda) * div
                if mmr > best_val:
                    best_val = mmr
                    best_idx = i
            if best_idx == -1:  # everything left hit the cap; relax it
                cap += 1
                continue
            s, doc = remaining.pop(best_idx)
            selected.append((s, doc))
            chosen_sets.append(doc.token_set)
            server_count[doc.tool.server] += 1

        ranked = [(d.tool, round(s, 4)) for s, d in selected]
        return self._apply_pins(pins, ranked, k)

    @staticmethod
    def _apply_pins(
        pins: list[CanonicalTool],
        ranked: list[tuple[CanonicalTool, float]],
        k: int,
    ) -> list[tuple[CanonicalTool, float]]:
        """Promote exact-match pins to the front, preserving their BM25 score
        if they were also ranked, de-duplicating, then truncating to k."""
        if k <= 0:
            return []
        if not pins:
            return ranked[:k]
        score_by_fqn = {t.fqn: s for t, s in ranked}
        out: list[tuple[CanonicalTool, float]] = []
        seen: set[str] = set()
        for t in pins:
            if t.fqn in seen:
                continue
            out.append((t, score_by_fqn.get(t.fqn, 0.0)))
            seen.add(t.fqn)
        for t, s in ranked:
            if t.fqn in seen:
                continue
            out.append((t, s))
            seen.add(t.fqn)
        return out[:k]


def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)
