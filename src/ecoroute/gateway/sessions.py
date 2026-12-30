"""Per-conversation prompt-cache state: which model probably holds which prefix in its cache.

Each model has its own prompt cache, so the same turn costs cache reads on the model that
served the conversation a moment ago and a cache write on any other. This module keeps,
per conversation and per model, the prefixes the gateway sent with a cache breakpoint and
when they expire, so `choose()` can price the cached prefix as reads on a warm model and
as writes on a cold one. It is a guess about the provider's cache, labelled an estimate.

Rule 3: nothing here holds prompt text or keys. A conversation and a prefix are known only
by a keyed hash (HMAC-SHA256 with a random per-process secret, cut to 16 bytes), so a
stored value cannot be matched against a guessed prompt. Nothing is written to disk; the
state is lost on restart (every model is then assumed cold). Memory is bounded: at most
max_conversations conversations (least recently used dropped first) and max_prefixes
prefixes per model in each.

Cache behaviour followed (https://platform.claude.com/docs/en/build-with-claude/prompt-caching,
read 2026-12-29):
- "By default, the cache has a 5-minute lifetime. The cache is refreshed for no additional
  cost each time the cached content is used. The lifetime is measured from the start of
  the request that writes or reads the cache entry." A 1h breakpoint lives one hour.
- Each breakpoint looks for a prior write at its own position and the earlier ones: "The
  system checks at most 20 positions for each breakpoint, counting the breakpoint itself
  as the first. [...] On the Claude API, a run of consecutive `tool_use` blocks counts as
  one position, and so does a run of consecutive `tool_result` blocks".
- "A request that reads an entry cached with a 5-minute TTL restarts its 5-minute
  lifetime, even if the request now sets "ttl": "1h"." An entry read keeps its own TTL.
- "A hit on an entry cached with a 5-minute TTL doesn't count if a 1-hour cache_control
  block after it is a cache miss." Such a hit is not read: the prefix is written again
  (as 1h through the last 1h breakpoint, "1-hour cache write tokens for (B - A)").
- Models differ in what they keep (thinking blocks): a model's prefixes can be given
  apart from the request's (warm's by_model), see anthropic.strips_thinking.
- "If cache_creation_input_tokens and cache_read_input_tokens are both 0, the prompt
  wasn't cached": the model then holds nothing for the conversation.
Billed usage, when the provider reports it, wins over the guess.

For the switching rule (routing.decision.Router._switch) it also keeps, per conversation,
the names of the models each of the last SWITCH_HISTORY_TURNS turns accepted, when each
turn started (for the conversation's pace) and a keyed hash of the last turn's request
(so a retry of the same request is not counted twice): catalog model names, times and
hashes only, never text, bounded and dropped with the conversation.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from ecoroute.routing.decision import SWITCH_HISTORY_TURNS
from ecoroute.routing.pricing import CACHE_TTL_SECONDS

TTL_SECONDS = CACHE_TTL_SECONDS
# Positions each breakpoint checks for a prior write, the breakpoint itself included.
LOOKBACK_BLOCKS = 20
DIGEST_BYTES = 16


@dataclass(frozen=True)
class Prefixes:
    """A request's prefixes, as keyed hashes (no text).

    points[i]: (hash of the request from its start through block i, estimated tokens
    through block i), blocks in the API's cache order (tools, system, messages).
    marks: (index into points, ttl) of each cache breakpoint.
    positions[i]: the lookback position of block i (a run of consecutive tool_use blocks
    shares one, so does a run of tool_result blocks with their content); empty means one
    position per block."""

    points: tuple[tuple[bytes, int], ...] = ()
    marks: tuple[tuple[int, str], ...] = ()
    positions: tuple[int, ...] = ()


@dataclass
class _Entry:
    expires: float
    ttl: str
    billed: int | None = None  # cached tokens the provider billed through this prefix


class CacheState:
    """Which prefix each model probably has warm, per conversation. Thread-safe."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        max_conversations: int = 1000,
        max_prefixes: int = 16,
    ) -> None:
        self.clock = clock
        self.max_conversations = max_conversations
        self.max_prefixes = max_prefixes
        self._secret = os.urandom(32)
        self._lock = threading.Lock()
        # conversation hash -> model name -> prefix hash -> entry
        self._convs: OrderedDict[bytes, dict[str, OrderedDict[bytes, _Entry]]] = OrderedDict()
        # conversation hash -> the model names each recent turn accepted, oldest first
        self._accepted: OrderedDict[bytes, deque[frozenset[str]]] = OrderedDict()
        # conversation hash -> (start time of each of those turns, hash of the last request)
        self._turns: dict[bytes, tuple[deque[float], bytes | None]] = {}

    def hasher(self) -> hmac.HMAC:
        """A keyed SHA-256 to feed bytes into; .copy().digest() gives running prefix keys."""
        return hmac.new(self._secret, digestmod=hashlib.sha256)

    def digest(self, h: hmac.HMAC) -> bytes:
        return h.digest()[:DIGEST_BYTES]

    def key(self, *parts: bytes) -> bytes:
        h = self.hasher()
        for p in parts:
            h.update(len(p).to_bytes(8, "big") + p)
        return self.digest(h)

    def __len__(self) -> int:
        return len(self._convs)

    def snapshot(self) -> dict[bytes, dict[str, dict[bytes, tuple[float, str, int | None]]]]:
        """A copy of the whole state, for inspection (only hashes, names and numbers)."""
        with self._lock:
            return {
                c: {m: {k: (e.expires, e.ttl, e.billed) for k, e in es.items()}
                    for m, es in models.items()}
                for c, models in self._convs.items()
            }  # fmt: skip

    def history(self, conv: bytes) -> tuple[frozenset[str], ...]:
        """The model names each recent turn of the conversation accepted, oldest first."""
        with self._lock:
            return tuple(self._accepted.get(conv, ()))

    def pace(self, conv: bytes, now: float | None = None) -> float | None:
        """Median seconds between the conversation's recent turns, the gap from the last
        one to `now` included; None before any turn was remembered."""
        with self._lock:
            times = list(self._turns.get(conv, ((), None))[0])
        if not times:
            return None
        times.append(self.clock() if now is None else now)
        gaps = sorted(b - a for a, b in pairwise(times))
        mid = len(gaps) // 2
        return gaps[mid] if len(gaps) % 2 else (gaps[mid - 1] + gaps[mid]) / 2

    def ages(self, conv: bytes, now: float | None = None) -> dict[str, float]:
        """Model name -> seconds since that model last read or wrote the conversation's
        cache (the start of its latest request: each entry expires TTL after it), for
        the models with a live entry. Names and numbers only."""
        with self._lock:
            models = self._convs.get(conv)
            if models is None:
                return {}
            now = self.clock() if now is None else now
            return {
                name: now - max(e.expires - TTL_SECONDS[e.ttl] for e in entries.values())
                for name, entries in models.items()
                if any(e.expires > now for e in entries.values())
            }

    def ttls(self, conv: bytes, now: float | None = None) -> dict[str, str]:
        """Model name -> the TTL of that model's own live cache entries for the
        conversation ("5m" if any of them is a 5-minute entry, else "1h"), for the models
        with a live entry. An entry keeps its own TTL whatever later requests ask for, so
        this, not the request's TTL, says how long a return still finds it. The shortest
        is taken, which errs toward a cold return (a higher cost of moving)."""
        with self._lock:
            models = self._convs.get(conv)
            if models is None:
                return {}
            now = self.clock() if now is None else now
            out = {}
            for name, entries in models.items():
                live = [e.ttl for e in entries.values() if e.expires > now]
                if live:
                    out[name] = min(live, key=lambda t: TTL_SECONDS[t])
            return out

    def remember(
        self,
        conv: bytes,
        accepted: Iterable[str],
        turn: bytes | None = None,
        at: float | None = None,
    ) -> None:
        """Add one turn's accepted model names (Decision.acceptable) to the history.

        turn: a keyed hash of the request (no text); the same hash as the last remembered
        turn is a retry of it and is not counted again. at: when the turn started (the
        clock by default), for pace()."""
        names = frozenset(str(n) for n in accepted)
        at = self.clock() if at is None else at
        with self._lock:
            turns = self._accepted.get(conv)
            times, last = self._turns.get(conv, (None, None))
            if turns is not None and turn is not None and turn == last:
                return
            if turns is None:
                turns = self._accepted[conv] = deque(maxlen=SWITCH_HISTORY_TURNS)
            if times is None:
                times = deque(maxlen=SWITCH_HISTORY_TURNS)
            turns.append(names)
            times.append(at)
            self._turns[conv] = (times, turn)
            self._accepted.move_to_end(conv)
            while len(self._accepted) > self.max_conversations:
                old, _ = self._accepted.popitem(last=False)
                self._turns.pop(old, None)

    def _purge(self, entries: OrderedDict[bytes, _Entry], now: float) -> None:
        for k in [k for k, e in entries.items() if e.expires <= now]:
            del entries[k]

    def _match(self, entries, prefixes: Prefixes, ratio: float = 1.0) -> tuple[int, list[bytes]]:
        """(tokens readable from entries, the entries hit), the longest hit over all
        breakpoints, each looking back LOOKBACK_BLOCKS positions (not blocks). A hit on a
        5m entry does not count when a 1h breakpoint after it is a miss (its own prefix
        is not cached); that breakpoint then finds nothing (no further lookback).
        Tokens are estimates on the Haiku 4.5 basis (characters / 4); a billed cap is in
        the model's own tokens, so it is divided by ratio (the model's tokens per basis
        token) for the comparison only."""
        best, hit = 0, []
        pos = prefixes.positions or range(len(prefixes.points))
        missed_1h = [
            idx for idx, ttl in prefixes.marks
            if ttl == "1h" and prefixes.points[idx][0] not in entries
        ]  # fmt: skip
        for idx, _ttl in prefixes.marks:
            for j in range(idx, -1, -1):
                if pos[idx] - pos[j] >= LOOKBACK_BLOCKS:
                    break
                k, tokens = prefixes.points[j]
                e = entries.get(k)
                if e is not None:
                    if e.ttl == "5m" and any(m > j for m in missed_1h):
                        break
                    hit.append(k)
                    cap = tokens if e.billed is None else round(e.billed / ratio)
                    best = max(best, min(tokens, cap))
                    break
        return best, hit

    def warm(
        self,
        conv: bytes,
        prefixes: Prefixes,
        by_model: Mapping[str, Prefixes] | None = None,
        ratios: Mapping[str, float] | None = None,
    ) -> dict[str, int]:
        """Model name -> tokens of this request's prefix probably in that model's cache
        (estimated tokens on the Haiku 4.5 basis, capped at what the provider billed as
        cached when known, converted to that basis). Models with nothing warm are left
        out. by_model: the prefixes as a given model processes the request, when they
        differ from `prefixes` (same breakpoints). ratios: model name -> its tokens per
        basis token (catalog tokens_per_estimate); a model left out counts as 1.0."""
        if not prefixes.marks:
            return {}
        with self._lock:
            models = self._convs.get(conv)
            if models is None:
                return {}
            self._convs.move_to_end(conv)
            now, out = self.clock(), {}
            for name, entries in list(models.items()):
                self._purge(entries, now)
                if not entries:
                    del models[name]
                    continue
                ratio = float((ratios or {}).get(name) or 1.0)
                tokens, _ = self._match(entries, (by_model or {}).get(name, prefixes), ratio)
                if tokens > 0:
                    out[name] = tokens
            return out

    def record(
        self,
        conv: bytes,
        model: str,
        prefixes: Prefixes,
        usage: Mapping[str, Any] | None,
        started: float,
    ) -> None:
        """After `model` answered a request (status 200) that started at `started`.

        usage: the response's usage. When it has cache_read_input_tokens or
        cache_creation_input_tokens, those billed numbers decide: both 0 means the model
        cached nothing (the conversation is cold on it); reads 0 means the prefixes
        thought warm were not. Without them, the breakpoints are assumed written."""
        if not prefixes.marks:
            return
        read = created = None
        if isinstance(usage, Mapping) and (
            "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage
        ):
            read = _count(usage.get("cache_read_input_tokens"))
            created = _count(usage.get("cache_creation_input_tokens"))
        with self._lock:
            models = self._convs.get(conv)
            if models is None:
                models = self._convs[conv] = {}
            self._convs.move_to_end(conv)
            while len(self._convs) > self.max_conversations:
                self._convs.popitem(last=False)
            if read is not None and read + created == 0:
                models.pop(model, None)  # not cached, e.g. below the model's minimum length
                return
            entries = models.setdefault(model, OrderedDict())
            self._purge(entries, self.clock())
            _, hit = self._match(entries, prefixes)
            read_now = set(hit)
            for k in hit:
                if read == 0:  # billed no reads: what looked warm was not
                    del entries[k]
                else:  # a hit refreshes the entry's lifetime
                    entries[k].expires = started + TTL_SECONDS[entries[k].ttl]
            # Billed cached tokens cover the prefix through the last breakpoint, so they
            # cap what any of this request's breakpoints can be read as next time.
            billed = None if read is None else read + created
            for idx, ttl in prefixes.marks:
                k = prefixes.points[idx][0]
                e = entries.get(k)
                if e is not None and k in read_now:  # refreshed above: keeps its own TTL
                    e.billed = e.billed if billed is None else billed
                else:  # new, or a 5m hit that did not count: written again with this TTL
                    entries[k] = _Entry(started + TTL_SECONDS[ttl], ttl, billed)
                entries.move_to_end(k)
            while len(entries) > self.max_prefixes:
                entries.popitem(last=False)


def _count(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0
