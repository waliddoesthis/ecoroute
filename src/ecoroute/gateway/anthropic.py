"""Anthropic Messages API support, so Claude Code (and any Anthropic SDK app) can route
through EcoRoute by setting ANTHROPIC_BASE_URL to the gateway.

    POST /v1/messages               route, then forward to the chosen model (streaming works)
    POST /v1/messages/count_tokens  forwarded unchanged

Only models whose provider declares `anthropic_base_url` in providers.yaml can be chosen
here: those accept this request format as is, so tool calls, thinking blocks and prompt
caching pass through untouched. Translating an agent's tool calls to another provider's
format is lossy, so it is not done.

Per request:
1. Privacy check over the user's work that will leave the building: what they typed,
   tool inputs and tool results (the client's own system prompt is skipped, see
   scan_blocks). Each block's result is cached by its hash, so a long agent conversation
   is scanned once, not on every turn. Spans no reachable model is cleared for are
   redacted and restored in the answer (redaction.py).
2. The graph scores the last thing the human typed (Claude Code's own reminders are
   removed first), so an agent's follow-up turns (tool results only) share that prompt's
   quality score, and its embedding is computed once. The cost covers the whole request
   (system, tools, every message and tool result), as an estimate (request_tokens). The
   cached prefix is priced as cache reads on a model whose prompt cache is probably warm
   for this conversation and as a cache write on the others (sessions.CacheState, from
   earlier turns and the provider's billed usage). A conversation warm on one model stays
   there unless the expected saving of moving beats the cost of moving, the likely return
   included (routing.decision.Router._switch); clearance and the quality bar come first.
3. When the client asked for the cheapest model on offer (Claude Code's background tasks
   ask for Haiku), that request is kept on it; otherwise the graph chooses freely.
4. If the chosen model rejects the request (400, for example a thinking setting it does
   not support), it is retried once without those settings, then on the model the client
   asked for. Other errors go back unchanged so the client's own retry logic works.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import zlib
from collections import OrderedDict
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx
from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ecoroute.confidentiality import Classification, Detector, Level, NERLayer
from ecoroute.gateway.redaction import (
    PLACEHOLDER,
    Redactor,
    is_reminder,
    restore_message,
    restore_stream,
)
from ecoroute.gateway.sessions import CacheState, Prefixes
from ecoroute.routing import NoAllowedModel
from ecoroute.routing.decision import output_tokens
from ecoroute.routing.pricing import (
    TOKENIZER_BASIS,
    RequestTokens,
    scale_tokens,
    tokens_per_estimate,
)

log = logging.getLogger("ecoroute.gateway")

_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)
# Settings some models refuse; dropped on the retry after a 400.
_OPTIONAL_FIELDS = ("thinking", "output_config", "context_management", "effort")
# Request headers passed on to the provider.
_FORWARD = ("anthropic-version", "anthropic-beta", "x-api-key", "authorization")
# Claude.ai subscription (OAuth) access tokens start with this; API keys with sk-ant-api.
_OAUTH_TOKEN = "sk-ant-oat"
OAUTH_REFUSED = (
    "This EcoRoute gateway is hosted and accepts Anthropic API keys only, sent as x-api-key. "
    "Claude.ai subscription logins (OAuth tokens, Authorization: Bearer) are refused and "
    "were not forwarded. Use an API key, or run the gateway locally to use your own login."
)


NO_CALLER_KEY = (
    "This EcoRoute gateway is hosted: send your own provider API key (x-api-key for "
    "/v1/messages, X-Provider-Key-<provider> for /v1/chat/completions). The server's keys "
    "are never used for callers."
)


def oauth_token(headers: Mapping[str, str]) -> bool:
    """True when any header holds an sk-ant-oat token or anthropic-beta has an oauth-*
    flag. Unlike oauth_credential, a plain Authorization header is not enough: OpenAI-format
    callers send their EcoRoute access key or SDK api_key there. headers: lower-case names."""
    if any(_OAUTH_TOKEN in str(v).lower() for v in headers.values()):
        return True
    betas = str(headers.get("anthropic-beta", "")).lower().split(",")
    return any(b.strip().startswith("oauth-") for b in betas)


def oauth_credential(headers: Mapping[str, str]) -> bool:
    """True when a request carries a Claude.ai subscription credential (OAuth) rather than
    an API key: any Authorization header (Anthropic API keys travel as x-api-key; a Bearer
    token on the Messages API is an OAuth token), an sk-ant-oat token in any header, or an
    oauth-* anthropic-beta flag. headers: lower-case names."""
    return bool(headers.get("authorization")) or oauth_token(headers)


def _refuse(message: str, why: str) -> JSONResponse:
    log.warning("refused a request (hosted mode): %s", why)
    return JSONResponse(
        {"type": "error", "error": {"type": "authentication_error", "message": message}},
        status_code=401,
    )


def refuse_oauth() -> JSONResponse:
    """401 in the Messages API's error format. The token is never echoed or logged."""
    return _refuse(OAUTH_REFUSED, "Claude.ai subscription credential")


def refuse_no_key() -> JSONResponse:
    """401 when a hosted gateway gets no caller key: the server's key is never used."""
    return _refuse(NO_CALLER_KEY, "no caller API key")


def _blocks(content: Any) -> list[Mapping[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [b for b in content or [] if isinstance(b, Mapping)]


def _block_text(block: Mapping[str, Any]) -> str:
    kind = block.get("type")
    if kind == "text":
        return block.get("text", "")
    if kind == "tool_result":
        return "\n".join(_block_text(b) for b in _blocks(block.get("content")))
    if kind == "tool_use":
        return json.dumps(block.get("input", {}), ensure_ascii=False)
    if kind == "document":
        src = block.get("source") or {}
        return src.get("data", "") if src.get("type") == "text" else ""
    return ""


def human_prompt(body: Mapping[str, Any]) -> str:
    """The last thing the human typed: the newest user message with text of its own (not
    only tool results), without Claude Code's <system-reminder> blocks."""
    for msg in reversed(body.get("messages") or []):
        if msg.get("role") != "user":
            continue
        texts = [b.get("text", "") for b in _blocks(msg.get("content")) if b.get("type") == "text"]
        text = _REMINDER.sub("", "\n".join(texts)).strip()
        if text:
            return text
    return ""


def scan_blocks(body: Mapping[str, Any], include_system: bool = False) -> list[tuple[str, bool]]:
    """The text the request sends out that came from the user's work, one entry per block:
    what they typed, tool inputs and tool results (the files the agent read).

    The system prompt and <system-reminder> blocks are the client's own instructions,
    the same on every request, and are skipped unless include_system: they hold session
    IDs and paths that look like secrets and would otherwise block every request.

    Each entry is (text, typed): typed is True for what the human wrote (user text
    blocks), False for the agent's work (tool calls, tool results, model answers)."""
    out = [(_block_text(b), False) for b in _blocks(body.get("system"))] if include_system else []
    for msg in body.get("messages") or []:
        for b in _blocks(msg.get("content")):
            t = _block_text(b)
            if include_system or not (b.get("type") == "text" and is_reminder(t)):
                out.append((t, msg.get("role") == "user" and b.get("type") == "text"))
    return [(t, typed) for t, typed in out if t.strip()]


# Whole-request token estimate (no tokenizer): about 4 characters per token for English
# text and code; an image counts as a flat number of tokens, because its base64 size says
# little about what the provider bills for it.
CHARS_PER_TOKEN = 4
IMAGE_TOKENS = 1600
# A PDF is billed per page, as the page's text plus an image of the page. Estimate (not a
# provider figure): 3,000 text tokens per page, the high end of a dense page, plus one
# image (IMAGE_TOKENS), so an estimate leans high rather than low.
PDF_PAGE_TOKENS = 3000 + IMAGE_TOKENS
# Most pages one PDF is priced at, so a forged page count cannot price a request at
# trillions of tokens. The provider's own limit, from
# https://platform.claude.com/docs/en/build-with-claude/pdf-support (read
# 2026-12-30): "Maximum pages per request 600 (100 when the request's context
# window is under 1M tokens)". A whole request holds at most 600 pages, so one PDF does
# too. Every PDF estimate, the size-based fallback included, is at most
# PDF_MAX_PAGES x PDF_PAGE_TOKENS (2.76M tokens).
PDF_MAX_PAGES = 600
# PDF 1.5 files (LaTeX output, for example) keep their page objects in zlib-compressed
# object streams (/Type /ObjStm). They are inflated to count pages, within these bounds
# (a decompression bomb stops at the budget): at most PDF_MAX_OBJSTMS streams and
# PDF_INFLATE_BUDGET bytes of inflated output in total.
# Each stream's compressed input ends at its `endstream`, or after PDF_OBJSTM_WINDOW
# bytes when there is none, and is fed to zlib in PDF_INFLATE_CHUNK pieces, so the work
# per stream stays bounded however large the rest of the file is.
PDF_MAX_OBJSTMS = 256
PDF_INFLATE_BUDGET = 16 * 1024 * 1024
PDF_OBJSTM_WINDOW = 4 * 1024 * 1024
PDF_INFLATE_CHUNK = 64 * 1024
_PDF_PAGE = re.compile(rb"/Type\s*/Page(?![A-Za-z])")
_PDF_COUNT = re.compile(rb"/Count\s+(\d{1,6})(?!\d)")
_PDF_OBJSTM = re.compile(rb"/Type\s*/ObjStm(?![A-Za-z])")
_PDF_STREAM = re.compile(rb"stream\r?\n")


def _decoded(data: str) -> bytes:
    try:
        return base64.b64decode(data, validate=False)
    except (ValueError, TypeError):
        return b""


def _object_streams(raw: bytes) -> list[bytes]:
    """The inflated contents of raw's /Type /ObjStm streams, within PDF_MAX_OBJSTMS and
    PDF_INFLATE_BUDGET. A stream that is not zlib data is skipped; never raises.

    A stream's input ends at its `endstream` (or PDF_OBJSTM_WINDOW bytes on), and a
    /Type /ObjStm found inside the previous stream's data is not read again."""
    out, budget, view, end, tried = [], PDF_INFLATE_BUDGET, memoryview(raw), 0, 0
    for m in _PDF_OBJSTM.finditer(raw):
        if tried >= PDF_MAX_OBJSTMS or budget <= 0:
            break
        if m.start() < end:
            continue
        tried += 1
        start = _PDF_STREAM.search(raw, m.end(), m.end() + 4096)
        if start is None:
            continue
        begin = start.end()
        end = raw.find(b"endstream", begin, begin + PDF_OBJSTM_WINDOW)
        if end < 0:
            end = min(len(raw), begin + PDF_OBJSTM_WINDOW)
        data = _inflate(view[begin:end], budget)
        if data is None:
            continue
        budget -= len(data)
        out.append(data)
    return out


def _inflate(data: memoryview, budget: int) -> bytes | None:
    """At most `budget` bytes inflated from zlib data, read in PDF_INFLATE_CHUNK pieces;
    None if it is not zlib data."""
    d, parts, size = zlib.decompressobj(), [], 0
    try:
        for i in range(0, len(data), PDF_INFLATE_CHUNK):
            part = d.decompress(data[i : i + PDF_INFLATE_CHUNK], budget - size)
            parts.append(part)
            size += len(part)
            if d.eof or size >= budget:
                break
    except zlib.error:
        return None
    return b"".join(parts)


def _pdf_pages(raw: bytes) -> int:
    """Pages of a PDF, at most PDF_MAX_PAGES: its /Type /Page objects, in the file or in
    its object streams, else the largest /Count of a page tree; 0 if neither is found."""
    try:
        parts = [raw, *_object_streams(raw)]
        pages = sum(len(_PDF_PAGE.findall(p)) for p in parts) or max(
            (int(n) for p in parts for n in _PDF_COUNT.findall(p)), default=0
        )
    except (ValueError, MemoryError):
        return 0
    return min(pages, PDF_MAX_PAGES)


def _document_chars(block: Mapping[str, Any]) -> int:
    """A document block's estimated tokens, as characters (CHARS_PER_TOKEN per token).

    Never its base64 length, which overstates it (a 4 MB PDF would count as 1M tokens):
    - text source: the text itself; content source: its blocks.
    - base64 PDF: pages x PDF_PAGE_TOKENS. Pages are the /Type /Page objects in the file
      or in its compressed object streams, else the largest /Count of a page tree, capped
      at PDF_MAX_PAGES; if neither is readable, the decoded size / 4 (a high bound: the
      file holds at least its text), capped at PDF_MAX_PAGES x PDF_PAGE_TOKENS.
    - other base64 data (plain text): the decoded size.
    - URL source: the URL only, since the file is not fetched here (an underestimate).
    """
    src = block.get("source")
    if not isinstance(src, Mapping):
        return 0
    kind, data = src.get("type"), src.get("data")
    if kind == "text":
        return len(data) if isinstance(data, str) else 0
    if kind == "content":
        return sum(_block_chars(b) for b in _blocks(data))
    if kind == "base64" and isinstance(data, str):
        raw = _decoded(data)
        if src.get("media_type") == "application/pdf":
            pages = _pdf_pages(raw)
            if pages:
                return pages * PDF_PAGE_TOKENS * CHARS_PER_TOKEN
            return min(len(raw), PDF_MAX_PAGES * PDF_PAGE_TOKENS * CHARS_PER_TOKEN)
        return len(raw)
    return len(str(src.get("url") or ""))


def _str_len(value: Any) -> int:
    return len(value) if isinstance(value, str) else 0


def _block_chars(block: Mapping[str, Any]) -> int:
    """Characters a content block (or tool definition) sends, image tokens as characters.
    Missing or null fields count 0 (the estimate never fails on a malformed block: a
    block it cannot read counts 0)."""
    try:
        return _chars(block)
    except (TypeError, ValueError, AttributeError, RecursionError, OverflowError):
        return 0


def _chars(block: Mapping[str, Any]) -> int:
    kind = block.get("type")
    if kind == "text":
        return _str_len(block.get("text"))
    if kind == "image":
        return IMAGE_TOKENS * CHARS_PER_TOKEN
    if kind == "document":
        return _document_chars(block)
    if kind == "tool_result":
        return sum(_block_chars(b) for b in _blocks(block.get("content")))
    if kind == "tool_use":
        return _str_len(block.get("name")) + len(json.dumps(block.get("input") or {}))
    if kind == "thinking":
        return _str_len(block.get("thinking"))
    # Tool definitions, redacted thinking, server tool blocks: their JSON size.
    return len(json.dumps({k: v for k, v in block.items() if k != "cache_control"}, default=str))


def _nested(part: Mapping[str, Any]) -> bool:
    return part.get("type") == "tool_result" and isinstance(part.get("content"), list)


def _leaves(body: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any], int]]:
    """(tag, part, characters) for each block of a request, in the API's cache order:
    tools, system, then every message's blocks, a tool_result's content blocks one by one
    (each can carry its own cache_control breakpoint) and the tool_result itself after
    them. tag says where the block sits (section, message index and role), for the prefix
    hash. Messages that are not objects are skipped."""
    parts: list[tuple[str, Mapping[str, Any]]] = [
        ("tools", t) for t in body.get("tools") or [] if isinstance(t, Mapping)
    ]
    parts += [("system", b) for b in _blocks(body.get("system"))]
    for i, msg in enumerate(body.get("messages") or []):
        if isinstance(msg, Mapping):
            parts += [(f"m{i}:{msg.get('role')}", b) for b in _blocks(msg.get("content"))]
    out = []
    for tag, part in parts:
        if _nested(part):
            out += [(tag + ":in", b, _block_chars(b)) for b in _blocks(part["content"])]
            out.append((tag, part, 0))
        else:
            out.append((tag, part, _block_chars(part)))
    return out


def request_tokens(body: Mapping[str, Any], leaves=None) -> RequestTokens:
    """Estimated input tokens of a whole Messages request: tool definitions, system prompt,
    every message (tool calls, tool results, files read), as characters / 4.

    Tokens up to the last cache_control breakpoint (in the API's order: tools, system,
    messages, including blocks inside a tool_result) are the cached prefix, given as cache
    writes (a cold cache); the router prices them as cache reads on a model whose cache is
    probably warm for this conversation (see sessions.CacheState). A 1h breakpoint makes
    the writes 1h. Only lengths are kept, never the text. leaves: _leaves(body), when the
    caller has already walked the request."""
    total = prefix = 0
    ttl = "5m"
    for _tag, part, chars in _leaves(body) if leaves is None else leaves:
        total += chars
        mark = part.get("cache_control")
        if isinstance(mark, Mapping):
            prefix = total
            if mark.get("ttl") == "1h":
                ttl = "1h"
    if isinstance(body.get("cache_control"), Mapping):  # automatic caching: up to the end
        prefix = total
        ttl = "1h" if body["cache_control"].get("ttl") == "1h" else ttl
    cached = prefix // CHARS_PER_TOKEN
    new = max(0, total // CHARS_PER_TOKEN - cached)
    if cached + new == 0:
        new = 1
    return RequestTokens(
        uncached_in=new, cache_write=cached, cache_ttl=ttl,
        method=(
            "characters / 4 over the whole request (system, tools, every message; "
            f"{TOKENIZER_BASIS} basis)"
        ),
    )  # fmt: skip


def _canonical(part: Mapping[str, Any], drop: tuple[str, ...] = ("cache_control",)) -> bytes:
    """A block as stable bytes to hash (never kept): sorted JSON without cache_control,
    which moves from turn to turn while the content stays the same."""
    text = json.dumps({k: v for k, v in part.items() if k not in drop}, sort_keys=True, default=str)
    return text.encode("utf-8", "surrogatepass")


def _cache_settings(body: Mapping[str, Any], leaves) -> list[tuple[int, bytes]]:
    """(section, bytes) of the request settings that invalidate the prompt cache from that
    section on (0 tools, 1 system, 2 messages), from "What invalidates the cache" in the
    prompt-caching docs (read 2026-12-29):
    - thinking (its type, and budget_tokens in extended mode; display is kept) and
      output_config.effort: "Plan as if any change to the thinking type, the budget, or the
      top-level effort invalidates the whole cache" (thinking context-and-caching docs);
    - speed: "invalidates system and message caches";
    - citations: "Citations toggle [...] Enabling/disabling citations modifies the system
      prompt" (system and messages): whether any block has citations enabled;
    - tool_choice, and whether the prompt has images anywhere: message blocks.
    Tool definitions are hashed as blocks already. An omitted value is not equated with the
    model's default (defaults differ per model), so this can only under-count warmth."""
    thinking = body.get("thinking")
    think = None
    if isinstance(thinking, Mapping):
        think = {"type": thinking.get("type")}
        if thinking.get("type") == "enabled":
            think["budget_tokens"] = thinking.get("budget_tokens")
    config = body.get("output_config")
    effort = config.get("effort") if isinstance(config, Mapping) else None
    images = any(part.get("type") == "image" for _tag, part, _chars in leaves)
    citations = any(
        isinstance(part.get("citations"), Mapping) and bool(part["citations"].get("enabled"))
        for _tag, part, _chars in leaves
    )

    def dump(value: Any) -> bytes:
        return json.dumps(value, sort_keys=True, default=str).encode("utf-8", "surrogatepass")

    return [
        (0, dump({"thinking": think, "effort": effort})),
        (1, dump({"speed": body.get("speed"), "citations": citations})),
        (2, dump({"tool_choice": body.get("tool_choice"), "images": images})),
    ]


def _section(tag: str) -> int:
    return 0 if tag == "tools" else 1 if tag == "system" else 2


def _run_kind(tag: str, part: Mapping[str, Any]) -> str | None:
    """tool_use or tool_result when the block belongs to such a run (a tool_result's own
    content blocks belong to its run), else None."""
    if part.get("type") == "tool_result" or tag.endswith(":in"):
        return "tool_result"
    return "tool_use" if part.get("type") == "tool_use" else None


# Models that keep thinking blocks from earlier turns, from "What invalidates the cache"
# (prompt-caching docs, read 2026-12-29): "On Claude Opus 4.5 and later Opus models, Claude
# Sonnet 4.6 and later Sonnet models, Claude Haiku 5.5, and every Claude Fable and Claude
# Mythos model, thinking blocks are preserved by default, so the cache remains valid".
_CLAUDE_ID = re.compile(r"(?<![a-z0-9])claude-(opus|sonnet|haiku)-(\d+)(?:-(\d{1,2}))?(?=-|@|$)")
_FABLE_MYTHOS = re.compile(r"(?<![a-z0-9])claude-(fable|mythos)(?=-|@|$)")
_KEEPS_FROM = {"opus": (4, 5), "sonnet": (4, 6)}


def strips_thinking(model: Mapping[str, Any]) -> bool:
    """Whether the model strips thinking blocks of earlier turns (the docs: "On other
    models, all previously cached thinking blocks are stripped from context, and any
    messages that follow those thinking blocks are removed from the cache"), e.g. Claude
    Haiku 4.5. A model the docs do not name as keeping them (a later Haiku, a model that
    is not Claude) is assumed to strip: its cache is then priced colder, never warmer."""
    name = str(model.get("api_id") or model.get("name") or "").lower()
    if _FABLE_MYTHOS.search(name):
        return False
    m = _CLAUDE_ID.search(name)
    if m is None:
        return True
    family, version = m.group(1), (int(m.group(2)), int(m.group(3) or 0))
    if family == "haiku":
        return version != (5, 5)
    return version < _KEEPS_FROM[family]


def _message_index(tag: str) -> int | None:
    if not tag.startswith("m"):
        return None
    try:
        return int(tag[1:].split(":", 1)[0])
    except ValueError:
        return None


def stripped_leaves(body: Mapping[str, Any], leaves) -> list | None:
    """The request's leaves as a model that strips earlier thinking processes them: "A
    user message that isn't a tool result removes all the earlier thinking blocks, so the
    cache misses from the first of them" (thinking context-and-caching docs). Thinking
    blocks before the last user message that has anything but tool results are dropped
    (a tool-result message with a text block beside counts as such: colder). Applied
    whether or not the request turns thinking on (also colder). None when nothing is
    dropped."""
    last = -1
    for i, msg in enumerate(body.get("messages") or []):
        if (
            isinstance(msg, Mapping) and msg.get("role") == "user"
            and any(b.get("type") != "tool_result" for b in _blocks(msg.get("content")))
        ):  # fmt: skip
            last = i
    out = [
        leaf for leaf in leaves
        if not (
            leaf[1].get("type") in ("thinking", "redacted_thinking")
            and (i := _message_index(leaf[0])) is not None and i < last
        )
    ]  # fmt: skip
    return out if len(out) < len(leaves) else None


def cache_prefixes(body: Mapping[str, Any], state: CacheState, leaves=None) -> Prefixes:
    """The request's prefixes as keyed hashes (sessions.Prefixes): one running hash per
    block, with the estimated tokens through it (characters / 4, the Haiku 4.5 basis, as in
    request_tokens; the router counts them as each model's own), the lookback position of
    each block (a run of consecutive tool_use blocks counts as one, so does a run of
    tool_result blocks)
    and the indexes of its breakpoints (a top-level cache_control marks the last block).
    The settings that invalidate the cache (_cache_settings) enter the hash ahead of the
    section they invalidate. No text is kept."""
    leaves = _leaves(body) if leaves is None else leaves
    pending = _cache_settings(body, leaves)
    h, points, marks, positions, total = state.hasher(), [], [], [], 0
    run, pos = None, -1
    for tag, part, chars in leaves:
        while pending and pending[0][0] <= _section(tag):
            h.update(b"\1" + pending.pop(0)[1] + b"\0")
        kind = _run_kind(tag, part)
        if kind is None or kind != run:
            pos += 1
        run = kind
        positions.append(pos)
        total += chars
        drop = ("cache_control", "content") if _nested(part) else ("cache_control",)
        h.update(tag.encode() + b"\0" + _canonical(part, drop) + b"\0")
        points.append((state.digest(h.copy()), total // CHARS_PER_TOKEN))
        mark = part.get("cache_control")
        if isinstance(mark, Mapping):
            marks.append((len(points) - 1, "1h" if mark.get("ttl") == "1h" else "5m"))
    top = body.get("cache_control")
    if isinstance(top, Mapping) and points:
        marks.append((len(points) - 1, "1h" if top.get("ttl") == "1h" else "5m"))
    return Prefixes(tuple(points), tuple(marks), tuple(positions))


def stable_prefix(prefixes: Prefixes) -> int:
    """Estimated tokens through the request's first cache breakpoint (in Claude Code the
    tools and system prompt), which a model that served the conversation still reads within
    its cache lifetime however many turns came since: that breakpoint does not move, so its
    lookback always finds it. 0, so a return is priced cold (the dearer case), when there
    is only one breakpoint (it may be the one that moves to the last message each turn) or
    when breakpoints mix TTLs (a 5m hit can then not count, see sessions._match)."""
    if len(prefixes.marks) < 2 or len({ttl for _, ttl in prefixes.marks}) > 1:
        return 0
    return prefixes.points[prefixes.marks[0][0]][1]


def conversation_key(
    body: Mapping[str, Any], incoming: Mapping[str, str], state: CacheState
) -> bytes:
    """A conversation's identity: a keyed hash of the caller's credential (each API key's
    organization has its own cache), the system prompt and the first user message. Only
    the hash is kept, never the credential or the text. incoming: lower-case names."""
    first = next(
        (m for m in body.get("messages") or []
         if isinstance(m, Mapping) and m.get("role") == "user"),
        {},
    )  # fmt: skip
    return state.key(
        str(incoming.get("x-api-key", "")).encode("utf-8", "replace"),
        str(incoming.get("authorization", "")).encode("utf-8", "replace"),
        b"\0".join(_canonical(b) for b in _blocks(body.get("system"))),
        b"\0".join(_canonical(b) for b in _blocks(first.get("content"))),
    )


# Usage comes in message_start and message_delta events, which are small; a larger event
# (a long text delta, say) is skipped rather than buffered.
_USAGE_SCAN_BYTES = 64 * 1024


def _event_usage(event: bytes) -> tuple[str, Mapping[str, Any]] | None:
    """(type, usage) of a message_start or message_delta SSE event ({} when it has no
    usage), else None."""
    if b"message_start" not in event and b"message_delta" not in event:
        return None
    for line in event.split(b"\n"):
        if not line.startswith(b"data:"):
            continue
        try:
            data = json.loads(line[5:])
        except ValueError:
            continue
        if not isinstance(data, Mapping):
            continue
        kind = data.get("type")
        if kind == "message_start":
            message = data.get("message")
            usage = message.get("usage") if isinstance(message, Mapping) else None
        elif kind == "message_delta":
            usage = data.get("usage")
        else:
            continue
        return kind, usage if isinstance(usage, Mapping) else {}
    return None


async def tap_usage(chunks: AsyncIterator[bytes], on_usage) -> AsyncIterator[bytes]:
    """Pass a stream on unchanged and call on_usage(usage) once, when it ends (or is
    closed), with message_start's usage updated by each message_delta's: "The token counts
    shown in the usage field of the message_delta event are cumulative" (streaming docs,
    read 2026-12-29), and a final message_delta can carry the input and cache counts. Only
    the current event is buffered; one over _USAGE_SCAN_BYTES is skipped. If neither
    event came, on_usage is never called."""
    buf, skipping, seen, usage = b"", False, False, {}
    try:
        async for chunk in chunks:
            buf += chunk
            *events, buf = buf.replace(b"\r\n", b"\n").split(b"\n\n")
            if skipping and events:  # the rest of an event too large to read
                events, skipping = events[1:], False
            for event in events:
                found = _event_usage(event)
                if found is not None:
                    kind, values = found
                    seen = seen or kind == "message_start" or bool(values)
                    usage.update({k: v for k, v in values.items() if v is not None})
            if len(buf) > _USAGE_SCAN_BYTES:
                buf, skipping = buf[-3:], True
            yield chunk
    finally:
        if seen:
            on_usage(usage)


class ScanCache:
    """Privacy results per block of text, keyed by hash (the text itself is not kept).

    detector checks what the human typed; work_detector (default: the same) checks tool
    calls, tool results and model answers."""

    def __init__(self, detector, work_detector=None, size: int = 20_000) -> None:
        self.detector, self.size = detector, size
        self.work_detector = work_detector or detector
        self._hits: OrderedDict[bytes, Classification] = OrderedDict()

    def one(self, text: str, typed: bool = True) -> Classification:
        key = hashlib.sha256(text.encode()).digest() + (b"t" if typed else b"w")
        if key in self._hits:
            self._hits.move_to_end(key)
            return self._hits[key]
        # Our own placeholders (after redaction) are blanked, so they are not taken for
        # names or keys; spaces keep every other span where it was.
        masked = PLACEHOLDER.sub(lambda m: " " * len(m.group()), text)
        detector = self.detector if typed else self.work_detector
        result = detector.classify(masked, None)
        self._hits[key] = result
        if len(self._hits) > self.size:
            self._hits.popitem(last=False)
        return result

    def classify(self, blocks: list[tuple[str, bool]], context: Mapping | None) -> Classification:
        parts = [self.one(t, typed) for t, typed in blocks]
        if context:  # caller labels (no text) are checked on their own, never cached
            parts.append(self.detector.classify("", context))
        if not parts:
            return self.detector.classify("", None)
        findings = [f for p in parts for f in p.findings]
        return Classification(max(p.level for p in parts), findings)


def messages_models(
    catalog: list[Mapping[str, Any]], providers: Mapping[str, Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    """Catalog models that accept Anthropic Messages requests."""
    return [
        m for m in catalog if (providers.get(m.get("provider", "")) or {}).get("anthropic_base_url")
    ]


def match_requested(requested: str, models: list[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The catalog model a client asked for: an exact name or provider ID first, then the
    entry whose name or ID plus "-" starts the requested ID, longest first (a dated ID such
    as claude-haiku-4-5-20251001 -> claude-haiku-4-5, never a newer version of the family).
    None when no entry matches: the model is unknown here (see UNKNOWN_MODEL_REASON)."""
    if not requested:
        return None
    for m in models:
        if requested in (m["name"], m.get("api_id")):
            return m
    best, length = None, 0
    for m in models:
        for key in (m["name"], m.get("api_id")):
            if key and len(key) > length and requested.startswith(key + "-"):
                best, length = m, len(key)
    return best


# Requests that let EcoRoute choose (no model, or the OpenAI-style name): routed as usual.
AUTO_MODELS = ("", "ecoroute/auto")
# The X-EcoRoute-Reason value for a model the catalog does not know (D1): sent unchanged,
# not routed, and nothing is said about its cost.
UNKNOWN_MODEL_REASON = (
    "passed through unrouted: {model} is not in the catalog, sent unchanged; no price known"
)
# Highest content level an unknown model may receive: its clearance is not on record.
UNKNOWN_MODEL_CLEARANCE = Level.INTERNAL


def unknown_model(requested: str, models: list[Mapping[str, Any]]) -> bool:
    """True when the client named a model that no catalog entry matches."""
    return requested not in AUTO_MODELS and match_requested(requested, models) is None


def passthrough_model(requested: str, models: list[Mapping[str, Any]]) -> dict[str, Any] | None:
    """A stand-in entry that sends `requested` unchanged, to the Messages provider whose
    model IDs share the longest start with it (the first provider on a tie), among the
    entries cleared for at least UNKNOWN_MODEL_CLEARANCE; None when no entry is."""

    def shared(m: Mapping[str, Any]) -> int:
        key = str(m.get("api_id") or m["name"])
        n = 0
        while n < min(len(key), len(requested)) and key[n] == requested[n]:
            n += 1
        return n

    cleared = [
        m for m in models
        if Level.parse(m.get("clearance", "public")) >= UNKNOWN_MODEL_CLEARANCE
    ]  # fmt: skip
    if not cleared:
        return None
    best = max(cleared, key=shared)
    return {"name": requested, "api_id": requested, "provider": best["provider"]}


def refuse_unknown_model(requested: str, level: Level, no_provider: bool = False) -> JSONResponse:
    """403 in the Messages API's error format. Names the model and the level, never the
    prompt: nothing is sent upstream. no_provider: the content level is allowed, but no
    provider here is cleared for UNKNOWN_MODEL_CLEARANCE."""
    name = requested[:200]
    if no_provider:
        message = (
            f"EcoRoute does not know the model {name!r}, and no provider here is cleared "
            f"for {UNKNOWN_MODEL_CLEARANCE} content, so it is not passed through. Ask for "
            f"a model in the catalog so the clearance check can apply."
        )
    else:
        message = (
            f"EcoRoute does not know the model {name!r}: an unknown model is passed through "
            f"only for content up to {UNKNOWN_MODEL_CLEARANCE}, and this request holds "
            f"{level} content. Ask for a model in the catalog so the clearance check can "
            f"apply."
        )
    log.warning("refused unknown model %r for %s content", name, level)
    return JSONResponse(
        {"type": "error", "error": {"type": "permission_error", "message": message}},
        status_code=403,
    )


_ERROR_TYPE = re.compile(r"[a-z_]{1,64}")


def upstream_error_type(content: bytes) -> str:
    """The `error.type` of an upstream error body (e.g. "invalid_request_error"), for
    logs. Never the message or any other text: an error detail can quote the prompt."""
    try:
        kind = json.loads(content)["error"]["type"]
    except (ValueError, KeyError, TypeError):
        return "unknown error type"
    return kind if isinstance(kind, str) and _ERROR_TYPE.fullmatch(kind) else "unknown error type"


def _is_tool_turn(body: Mapping[str, Any]) -> bool:
    """True when the newest user message carries only tool results (an agent's follow-up
    step, not a new prompt): such turns are not logged again."""
    msgs = body.get("messages") or []
    if not msgs or msgs[-1].get("role") != "user":
        return False
    blocks = _blocks(msgs[-1].get("content"))
    return bool(blocks) and all(b.get("type") == "tool_result" for b in blocks)


def _price(m: Mapping[str, Any]) -> float:
    return float(m.get("price_out_per_mtok") or 0.0)


def strip_optional(body: dict) -> dict:
    return {k: v for k, v in body.items() if k not in _OPTIONAL_FIELDS}


class AnthropicBackend:
    """Sends Messages requests to the chosen provider.

    The caller's own key (x-api-key or Authorization, as Claude Code sends it) is passed
    through. Without one, the provider's key from the server environment is used, unless
    the gateway is hosted for others (caller_keys_only), where callers always pay with
    their own API key (x-api-key), the server's is never used and Authorization is never
    forwarded (Claude.ai logins are refused before this, see oauth_credential).
    """

    def __init__(
        self,
        providers: Mapping[str, Mapping[str, Any]],
        env: Mapping[str, str] | None = None,
        caller_keys_only: bool = False,
        timeout: float = 600.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.providers = providers
        self.env = os.environ if env is None else env
        self.caller_keys_only = caller_keys_only
        self.client = httpx.AsyncClient(timeout=timeout, transport=transport)

    def _headers(self, provider: Mapping[str, Any], incoming: Mapping[str, str]) -> dict:
        h = {"content-type": "application/json"}
        h.update({k: incoming[k] for k in _FORWARD if k in incoming})
        if self.caller_keys_only:
            h.pop("authorization", None)
        h.setdefault("anthropic-version", "2023-06-01")
        if "x-api-key" not in h and "authorization" not in h and not self.caller_keys_only:
            key_env = provider.get("api_key_env")
            if key_env and self.env.get(key_env):
                h["x-api-key"] = self.env[key_env]
        return h

    async def send(
        self,
        model: Mapping[str, Any],
        body: dict,
        incoming: Mapping[str, str],
        path: str = "/v1/messages",
        drop_beta: bool = False,
    ) -> httpx.Response:
        """Open the request (streamed); the caller reads or closes the response."""
        p = self.providers[model["provider"]]
        headers = self._headers(p, incoming)
        if drop_beta:
            headers.pop("anthropic-beta", None)
        url = p["anthropic_base_url"].rstrip("/") + path
        payload = {**body, "model": model["api_id"]}
        req = self.client.build_request("POST", url, headers=headers, json=payload)
        return await self.client.send(req, stream=True)


class EchoMessagesBackend:
    """Dry run: answers in Messages format with the model that would have been called."""

    def _text(self, model: Mapping[str, Any]) -> str:
        return f"[dry run] {model['name']} would answer this."

    async def send(self, model, body, incoming, path="/v1/messages", drop_beta=False):
        if path.endswith("count_tokens"):
            # Estimate: characters / 4 (Haiku 4.5 basis) as the target model's own tokens.
            n = sum(len(t) for t, _ in scan_blocks(body, include_system=True)) // 4
            n = scale_tokens(model, n)
            return httpx.Response(200, json={"input_tokens": max(1, n)})
        text = self._text(model)
        msg = {
            "id": "msg_ecoroute_dry_run",
            "type": "message",
            "role": "assistant",
            "model": model["name"],
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        if not body.get("stream"):
            return httpx.Response(200, json=msg)
        start = {**msg, "content": [], "stop_reason": None}
        events = [
            ("message_start", {"type": "message_start", "message": start}),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "text_delta", "text": text}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                               "usage": {"output_tokens": 1}}),
            ("message_stop", {"type": "message_stop"}),
        ]  # fmt: skip
        sse = "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events)
        return httpx.Response(
            200, content=sse.encode(), headers={"content-type": "text/event-stream"}
        )


async def relay(response: httpx.Response) -> AsyncIterator[bytes]:
    """Pass the provider's bytes on as they arrive (no buffering), then close."""
    try:
        if hasattr(response, "_content"):  # already in memory (dry run, tests)
            yield response.content
        else:
            async for chunk in response.aiter_raw():
                yield chunk
    finally:
        await response.aclose()


# Provider response headers worth passing on (retry hints, rate limits, request IDs).
def passthrough_headers(response: httpx.Response) -> dict[str, str]:
    keep = {}
    for k, v in response.headers.items():
        k = k.lower()
        if k in ("retry-after", "x-should-retry", "request-id") or k.startswith(
            "anthropic-ratelimit"
        ):
            keep[k] = v
    return keep


def _ascii(headers: Mapping[str, str]) -> dict[str, str]:
    return {k: v.encode("ascii", "replace").decode() for k, v in headers.items()}


def register_messages(
    app,
    eco,
    backend,
    providers: Mapping[str, Mapping[str, Any]],
    context_of,
    redact: bool = True,
    include_system: bool = False,
    pii_on_tools: bool = False,
    decision_log=None,
    caller_keys_only: bool = False,
):
    """Add /v1/messages and /v1/messages/count_tokens to the gateway app.

    caller_keys_only (hosted for others, also on when the backend is): only API keys are
    accepted; a request with a Claude.ai subscription credential gets 401 and nothing is
    sent upstream. A local gateway passes the user's own login through unchanged.

    redact: when the request holds text no reachable model is cleared for, replace those
    spans with placeholders and restore them in the answer (see redaction.py) instead of
    refusing the request. Caller labels (X-EcoRoute-Min-Level) are never redacted away.

    pii_on_tools: also run the PII model over tool calls and tool results. Off by default:
    the rules still catch keys, cards and IDs in every file the agent reads, while the PII
    model is slow on whole files (seconds per file on a CPU) and mistakes code for names
    (it tags model IDs such as claude-opus-5-5 as usernames)."""
    pool = messages_models(eco.catalog, providers)
    by_name = {m["name"]: m for m in pool}
    # Each model's tokens per estimated (Haiku 4.5 basis) token, so the cache state can
    # compare its billed counts (the model's own tokens) with the estimates.
    ratios = {m["name"]: tokens_per_estimate(m) or 1.0 for m in pool}
    det = eco.router.detector
    work = det
    if not pii_on_tools:
        work = Detector(
            [layer for layer in det.layers if not isinstance(layer, NERLayer)],
            floor=det.floor, weak_kinds=det.weak_kinds, stop_at_restricted=det.stop_at_restricted,
        )  # fmt: skip
    scans = ScanCache(det, work)
    # Which prefix each model probably has in its prompt cache, per conversation (hashes
    # only, in memory). On app.state so tests can give it a fake clock.
    caches = CacheState()
    app.state.prompt_cache = caches
    decisions: OrderedDict[tuple, Any] = OrderedDict()
    reason = "the models that accept Anthropic Messages requests (Claude Code's format)"
    hosted = caller_keys_only or bool(getattr(backend, "caller_keys_only", False))
    if hosted and hasattr(backend, "caller_keys_only"):
        # One source of truth: a hosted app makes its backend hosted too, so the server's
        # key is never used and Authorization is never forwarded.
        backend.caller_keys_only = True

    def hosted_refusal(incoming: Mapping[str, str]) -> Response | None:
        """In hosted mode: 401 for a Claude.ai login or for no API key at all, before the
        prompt is read, classified or forwarded."""
        if not hosted:
            return None
        if oauth_credential(incoming):
            return refuse_oauth()
        if not incoming.get("x-api-key", "").strip():
            return refuse_no_key()
        return None

    def unknown_target(body: Mapping[str, Any], request: Request):
        """For a model the catalog does not know (D1): (stand-in entry, level) when the
        content may be passed through unchanged, else (None, level): content above
        UNKNOWN_MODEL_CLEARANCE, or no provider cleared for it. Not routed, not redacted,
        no cost estimate."""
        requested = str(body.get("model") or "")
        conf = scans.classify(scan_blocks(body, include_system), context_of(request))
        if conf.level > UNKNOWN_MODEL_CLEARANCE:
            return None, conf.level
        return passthrough_model(requested, pool), conf.level

    async def pass_through(body: dict, request: Request, incoming: Mapping[str, str], path: str):
        requested = str(body.get("model") or "")
        model, level = await run_in_threadpool(unknown_target, body, request)
        if model is None:
            return refuse_unknown_model(
                requested, level, no_provider=level <= UNKNOWN_MODEL_CLEARANCE
            )
        r = await backend.send(model, body, incoming, path=path)
        shown = re.sub(r"[^ -~]", "?", requested)[:200].strip()  # a header-safe model ID
        headers = {
            "X-EcoRoute-Model": shown,
            "X-EcoRoute-Level": str(level),
            "X-EcoRoute-Reason": UNKNOWN_MODEL_REASON.format(model=shown),
        }
        log.info("%s passed through unrouted (unknown model) level=%s", path, level)
        out = {**headers, **passthrough_headers(r)}
        ctype = r.headers.get("content-type", "application/json")
        if body.get("stream") and r.status_code == 200 and not path.endswith("count_tokens"):
            return StreamingResponse(
                relay(r), status_code=200, media_type="text/event-stream", headers=out
            )
        content = await r.aread()
        await r.aclose()
        return Response(content, status_code=r.status_code, media_type=ctype, headers=out)

    def choose(body: dict, request: Request, incoming: Mapping[str, str]):
        if not pool:
            raise HTTPException(503, "no model with an anthropic_base_url provider is deployed")
        requested = str(body.get("model") or "")
        asked = match_requested(requested, pool)
        names, why = [m["name"] for m in pool], reason
        cheapest = min(_price(m) for m in pool)
        if asked is not None and _price(asked) <= cheapest:
            names = [asked["name"]]
            why = f"the client asked for the cheapest model, {asked['name']}, and keeps it"
        context = context_of(request)
        conf = scans.classify(scan_blocks(body, include_system), context)
        prompt = human_prompt(body) or "\n".join(t for t, _ in scan_blocks(body)[-1:])
        clearance = max(Level.parse(m.get("clearance", "public")) for m in pool)
        mapping, kinds = {}, {}
        if redact and conf.level > clearance:
            r = Redactor(scans.one, clearance)
            # A placeholder changes the text around it, and the PII model can then see
            # something new nearby, so repeat until nothing is left (a few rounds at most).
            for _ in range(4):
                body = r.body(body)
                conf = scans.classify(scan_blocks(body, include_system), context)
                if conf.level <= clearance:
                    break
            mapping, kinds = r.mapping, r.kinds
        policy = request.headers.get("x-ecoroute-policy")
        # Cost covers the whole request (after redaction); the quality score reads prompt.
        # A growing agent turn misses this decision cache, but eco keeps the prompt's
        # embedding by hash, so only the cost and p_success are computed again.
        # The cache lifetime runs from the start of the request (prompt-caching docs).
        started = caches.clock()
        leaves = _leaves(body)
        tokens = request_tokens(body, leaves)
        prefixes = cache_prefixes(body, caches, leaves)
        stripped = stripped_leaves(body, leaves)
        by_model = {}
        if stripped is not None:
            sp = cache_prefixes(body, caches, stripped)
            by_model = {m["name"]: sp for m in pool if strips_thinking(m)}
        conv = conversation_key(body, incoming, caches)
        warm = caches.warm(conv, prefixes, by_model, ratios)
        history = caches.history(conv)
        pace = caches.pace(conv, started)
        ages = {m: a for m, a in caches.ages(conv, started).items() if m in warm}
        ttls = {m: t for m, t in caches.ttls(conv, started).items() if m in warm}
        stable = stable_prefix(prefixes)
        out_tokens, out_source = output_tokens(body)
        key = (
            hashlib.sha256(prompt.encode()).digest(), conf.level, tuple(names), policy,
            tokens, out_tokens, out_source, tuple(sorted(warm.items())), history, pace, stable,
            tuple(sorted(ages.items())), tuple(sorted(ttls.items())),
        )  # fmt: skip
        d = decisions.get(key)
        if d is None:
            try:
                d = eco.route(
                    prompt, context=context, policy=policy,
                    out_tokens=out_tokens, out_source=out_source, tokens=tokens,
                    classification=conf, models=names, models_reason=why, warm=warm,
                    history=history, turn_seconds=pace, stable_prefix=stable,
                    warm_age=ages, warm_ttl=ttls,
                )  # fmt: skip
            except NoAllowedModel as e:
                raise HTTPException(403, f"no model reachable here is cleared for this: {e}") from e
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
            decisions[key] = d
            if len(decisions) > 2000:
                decisions.popitem(last=False)
        else:
            decisions.move_to_end(key)
        if len(names) > 1:
            # A turn the client pinned to one model says nothing about which models the
            # conversation accepts; a retry of the same request (same hash of every block)
            # is not counted twice. Either would skew the switching rule's return chance.
            last = prefixes.points[-1][0] if prefixes.points else None
            caches.remember(conv, d.acceptable, turn=last, at=started)
        allowed = {c.name for c in d.candidates if c.allowed}
        asked = asked if asked is not None and asked["name"] in allowed else None

        def sent_prefixes(payload: Mapping[str, Any], model: Mapping[str, Any]) -> Prefixes:
            """The prefixes of the payload actually sent, as the model that answered
            processes it (a retry without optional settings has other prefixes)."""
            if payload is body:
                return by_model.get(model["name"], prefixes)
            lv = _leaves(payload)
            if strips_thinking(model) and (st := stripped_leaves(payload, lv)) is not None:
                lv = st
            return cache_prefixes(payload, caches, lv)

        seen = (conv, sent_prefixes, started)
        return d, asked, body, mapping, kinds, prompt, seen

    @app.post("/v1/messages")
    async def messages(request: Request):
        incoming = {k.lower(): v for k, v in request.headers.items()}
        if (refused := hosted_refusal(incoming)) is not None:
            return refused
        body = await request.json()
        if pool and unknown_model(str(body.get("model") or ""), pool):
            return await pass_through(body, request, incoming, "/v1/messages")
        d, asked, body, mapping, kinds, prompt, seen = await run_in_threadpool(
            choose, body, request, incoming
        )
        conv, sent_prefixes, started = seen
        chosen = by_name[d.model]
        headers = d.headers()
        if decision_log is not None and not _is_tool_turn(body):
            headers["X-EcoRoute-Request-Id"] = decision_log.decision(prompt, d, "messages")
        if kinds:
            headers["X-EcoRoute-Redacted"] = ", ".join(f"{k} x{n}" for k, n in kinds.items())
        attempts = [(chosen, body, False)]
        if asked is None or asked["name"] != chosen["name"]:
            # The client built this request for another model: if ours refuses a setting,
            # drop the optional ones, then fall back to what the client asked for.
            attempts.append((chosen, strip_optional(body), True))
            if asked is not None:
                attempts.append((asked, body, False))
        for i, (model, payload, drop_beta) in enumerate(attempts):
            r = await backend.send(model, payload, incoming, drop_beta=drop_beta)
            if r.status_code != 400 or i == len(attempts) - 1:
                break
            kind = upstream_error_type(await r.aread())
            await r.aclose()
            log.warning("%s refused the request (400 %s); retrying", model["name"], kind)
        if model is not chosen or i > 0:
            headers["X-EcoRoute-Model"] = model["name"]
            headers["X-EcoRoute-Reason"] = (
                f"{chosen['name']} refused the request, sent to {model['name']}"
                + (" without optional settings" if drop_beta else "")
            )
        log.info(
            "messages route %s (asked for %s) level=%s", model["name"], body.get("model"), d.level
        )
        out = {**_ascii(headers), **passthrough_headers(r)}
        ctype = r.headers.get("content-type", "application/json")
        prefixes = None
        if r.status_code == 200:
            prefixes = await run_in_threadpool(sent_prefixes, payload, model)

        def served(usage: Mapping[str, Any] | None) -> None:
            """The model that answered now probably holds this request's prefixes."""
            caches.record(conv, model["name"], prefixes, usage, started)

        if body.get("stream") and r.status_code == 200:
            raw = tap_usage(relay(r), served)
            stream = restore_stream(raw, mapping) if mapping else raw
            return StreamingResponse(
                stream, status_code=200, media_type="text/event-stream", headers=out
            )
        content = await r.aread()
        await r.aclose()
        if r.status_code == 200:
            try:
                usage = json.loads(content).get("usage")
            except (ValueError, AttributeError):
                usage = None
            served(usage if isinstance(usage, Mapping) else None)
        if mapping and r.status_code == 200:
            try:
                content = json.dumps(restore_message(json.loads(content), mapping)).encode()
            except (ValueError, AttributeError):
                pass
        return Response(content, status_code=r.status_code, media_type=ctype, headers=out)

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request):
        incoming = {k.lower(): v for k, v in request.headers.items()}
        if (refused := hosted_refusal(incoming)) is not None:
            return refused
        body = await request.json()
        if not pool:
            raise HTTPException(503, "no model with an anthropic_base_url provider is deployed")
        if unknown_model(str(body.get("model") or ""), pool):
            return await pass_through(body, request, incoming, "/v1/messages/count_tokens")
        model = match_requested(str(body.get("model") or ""), pool) or min(pool, key=_price)
        r = await backend.send(model, body, incoming, path="/v1/messages/count_tokens")
        content = await r.aread()
        await r.aclose()
        return Response(
            content, status_code=r.status_code,
            media_type=r.headers.get("content-type", "application/json"),
        )  # fmt: skip

    return pool
