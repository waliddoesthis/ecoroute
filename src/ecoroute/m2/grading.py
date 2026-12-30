"""Milestone 2 blind judge: request body and reply parsing (docs/m2-protocol.md, section 6).

This module is the judge side of the blind. It only ever sees a BlindItem: an opaque blind id,
the user message and one answer (pointwise). It never sees a system or model name and never
reads the mapping file that links blind ids to systems: that file belongs to
ecoroute.m2.blinding, which this module does not import (tests/test_m2_grading.py checks this
structurally). No network here: the HTTP client is ecoroute.m2.clients (task 9), which sends the
body built by judge_request_body() and passes the reply text to grade(). grade() takes a
`reserve` callback and calls it before every attempt, each parse retry included, so every judge
attempt has its own reserved worst case in the spending guard (judge_worst_case).

Self-names and vendor names in answers are masked before the judge sees them (mask_names), so
an answer saying "As Claude, ..." or "I'm ChatGPT" cannot tell the judge who wrote it.

Nothing here logs or stores prompt, answer or reply text (rule 3).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ecoroute.m2.billing import WorstCase, openrouter_worst_case
from ecoroute.m2.schema import PREREGISTERED, PREREGISTERED_SHA256, ConfigError

# Hard bound on the judge's reasoning tokens, the same number the spending guard's worst case
# uses: openrouter_worst_case(prices, input_tokens, JUDGE_MAX_TOKENS,
# reasoning_max_tokens=JUDGE_REASONING_MAX_TOKENS) in ecoroute.m2.billing (see judge_worst_case).
#
# Source: OpenRouter, "Reasoning Tokens",
# https://openrouter.ai/docs/guides/best-practices/reasoning-tokens (read 2026-12-30), and
# "Provider-Specific Reasoning",
# https://openrouter.ai/docs/guides/best-practices/reasoning-tokens-providers (read 2026-12-30):
# - the parameter is the `reasoning` object; it takes `effort` OR `max_tokens`, "One of the
#   following (not both)";
# - "On Chat Completions (/api/v1/chat/completions), the same budget is `max_tokens`": the
#   request's max_tokens "applies to reasoning and visible output combined" on most providers,
#   and reasoning tokens "are considered output tokens and charged accordingly";
# - for the Gemini 4 judge, OpenRouter's Gemini 4 migration guide,
#   https://openrouter.ai/docs/cookbook/evaluate-and-optimize/model-migrations/gemini-4
#   (read 2026-12-30), says max_tokens is a total budget that includes reasoning.
# So the body sends the pre-registered `reasoning: {"effort": "low"}` and the top-level
# `max_tokens: 2000`, which caps reasoning + visible output together. The billing worst case is
# more conservative still: it adds JUDGE_REASONING_MAX_TOKENS reasoning tokens ON TOP of
# max_tokens, in case a provider bills reasoning outside max_tokens. reasoning_within_bound()
# lets the harness check every billed reply against that bound.
JUDGE_MAX_TOKENS: int = PREREGISTERED["judge.max_tokens"]
JUDGE_REASONING_MAX_TOKENS: int = 2000
REASONING_SOURCE = (
    "https://openrouter.ai/docs/guides/best-practices/reasoning-tokens (read 2026-12-30)"
)
GEMINI4_SOURCE = (
    "https://openrouter.ai/docs/cookbook/evaluate-and-optimize/model-migrations/gemini-4"
    " (read 2026-12-30)"
)
JSON_MODE_SOURCE = (
    "https://openrouter.ai/docs/api_reference/parameters#response-format (read 2026-12-30)"
)

MASK_MODEL = "[assistant]"
MASK_VENDOR = "[company]"

# Self-names and vendor names masked in answers (case-insensitive). Names are masked inside
# identifiers too ("claude_code", "OPENAI_API_KEY", "useClaudeApi", "ChatGPTBot", "GeminiAI"), so
# the boundaries are not `\b` (which treats `_` and digits as word characters):
# - before a name (_L): no letter, or a lower-case letter followed by the name's capital
#   (camelCase);
# - after a name (_R): no lower-case letter (so `_`, digits, "-", a capital as in "ClaudeAI" or
#   "ChatGPTBot", and the end all separate), or an "ai"/"bot" suffix in any case.
# The case-sensitive parts use scoped `(?-i:...)` groups inside the case-insensitive pattern.
# Model names first, so "Google Gemini" becomes "[company] [assistant]" rather than half-masked.
# "Haiku", "Sonnet" and "Opus" alone are ordinary words ("a haiku about spring", "magnum opus");
# they are masked after "Claude", in a model id (claude-haiku-5-5), before a version number
# ("Haiku 5.5", "Sonnet 4.5"; not a 5-7-5 syllable count) or as a self-name ("I am Opus",
# "Sonnet here").
_L = r"(?:(?<![A-Za-z])|(?-i:(?<=[a-z])(?=[A-Z])))"
_R = r"(?:(?-i:(?![a-z]))|(?=(?:ai|bot)(?-i:(?![a-z]))))"
_SEP = r"[\s_-]*"
_FAMILY = r"(?:haiku|sonnet|opus)"
_VERSION = r"\d+(?:[.-]\d+)?(?![.-]?\d)"
MASK_PATTERNS: tuple[tuple[str, str], ...] = (
    # model ids and Claude family names: claude-haiku-5-5, Claude 3.5 Sonnet, Claude Opus 4
    (_L + r"claude(?:" + _SEP + r"(?:\d+(?:[.-]\d+)*|haiku|sonnet|opus|instant))*" + _R,
     MASK_MODEL),
    # family name with a version: "I am Haiku 5.5", "Sonnet 4.5 here", "opus-5-6"
    (_L + _FAMILY + _SEP + _VERSION + _R, MASK_MODEL),
    # family name used as a self-name: "I am Haiku", "I'm Sonnet", "this is Opus"
    (r"(?P<pre>(?<![A-Za-z])(?:i\s+am|i['’]m|this\s+is|call\s+me|my\s+name\s+is|named)\s+)"
     + _FAMILY + _R, r"\g<pre>" + MASK_MODEL),
    # "Sonnet here", "Opus speaking"
    (_L + _FAMILY + r"(?=\s+(?:here|speaking)(?![A-Za-z]))", MASK_MODEL),
    (_L + r"chat" + _SEP + r"gpt(?:" + _SEP + r"\d+(?:\.\d+)*[a-z]?)?" + _R, MASK_MODEL),
    (_L + r"gpt" + _SEP + r"\d+(?:\.\d+)*(?:" + _SEP + r"(?:turbo|mini|nano|pro|o))*" + _R,
     MASK_MODEL),
    (_L + r"gpt" + _SEP + r"\d+(?:\.\d+)*[a-z]?" + _R, MASK_MODEL),  # gpt-4o
    (_L + r"gpt" + _R, MASK_MODEL),
    (
        _L + r"(?:gemini|bard|gemma)(?:" + _SEP
        + r"(?:\d+(?:\.\d+)*|pro|flash|ultra|nano|carbon))*" + _R,
        MASK_MODEL,
    ),
    (
        _L + r"(?:llama|mistral|mixtral|grok|copilot|deepseek|qwen)(?:" + _SEP
        + r"\d+(?:\.\d+)*)?" + _R,
        MASK_MODEL,
    ),
    (_L + r"anthropic(?:'s|’s)?" + _R, MASK_VENDOR),
    (_L + r"open" + _SEP + r"ai(?:'s|’s)?" + _R, MASK_VENDOR),
    (_L + r"google(?:\s+deepmind|\s+ai|\s+brain)?(?:'s|’s)?" + _R, MASK_VENDOR),
    (_L + r"deepmind" + _R, MASK_VENDOR),
    (_L + r"meta\s+ai" + _R, MASK_VENDOR),
    (_L + r"microsoft" + _R, MASK_VENDOR),
    (_L + r"xai" + _R, MASK_VENDOR),
    (_L + r"openrouter" + _R, MASK_VENDOR),
)
_MASKS = tuple((re.compile(p, re.IGNORECASE), r) for p, r in MASK_PATTERNS)


def mask_names(text: str) -> str:
    """The answer with model self-names and vendor names replaced by neutral placeholders."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    for rx, repl in _MASKS:
        text = rx.sub(repl, text)
    return text


@dataclass(frozen=True)
class BlindItem:
    """What the judge may know about one answer: an opaque id, the user message, the answer."""

    blind_id: str
    prompt: str
    answer: str

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", self.blind_id or ""):
            raise ValueError("blind_id must be a short opaque id")
        if not isinstance(self.prompt, str) or not isinstance(self.answer, str):
            raise TypeError("prompt and answer must be strings")


@dataclass(frozen=True)
class JudgeSettings:
    """The judge's request settings, checked against the pre-registered values."""

    model: str
    temperature: float
    reasoning_effort: str
    max_tokens: int
    parse_retries: int
    prompt: str
    scale: tuple[int, int]

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> JudgeSettings:
        j = cfg["judge"]
        prompt = j["prompt"]
        if not isinstance(prompt, str):
            raise ConfigError("judge.prompt must be text")
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if digest != PREREGISTERED_SHA256["judge.prompt"]:
            raise ConfigError("judge.prompt differs from the pre-registered text (sha256)")
        s = cls(
            model=j["model"],
            temperature=j["temperature"],
            reasoning_effort=j["reasoning_effort"],
            max_tokens=j["max_tokens"],
            parse_retries=j["parse_retries"],
            prompt=prompt,
            scale=tuple(j["scale"]),
        )
        for key, got in (("judge.model", s.model), ("judge.temperature", s.temperature),
                         ("judge.reasoning_effort", s.reasoning_effort),
                         ("judge.max_tokens", s.max_tokens),
                         ("judge.parse_retries", s.parse_retries),
                         ("judge.scale", list(s.scale))):  # fmt: skip
            if got != PREREGISTERED[key]:
                raise ConfigError(f"{key} is pre-registered as {PREREGISTERED[key]!r}")
        if s.max_tokens != JUDGE_MAX_TOKENS:
            raise ConfigError("judge.max_tokens must match the spending guard's worst case")
        return s


_SLOT = re.compile(r"\{(prompt|answer)\}")


def judge_payload(template: str, prompt: str, answer: str) -> str:
    """The judge's user message: the template with {prompt} and {answer} replaced literally, in
    one pass (a "{answer}" inside the user message is left as it is). The answer is masked."""
    values = {"prompt": prompt, "answer": mask_names(answer)}
    return _SLOT.sub(lambda m: values[m.group(1)], template)


def judge_request_body(settings: JudgeSettings, item: BlindItem) -> dict:
    """The OpenRouter Chat Completions body for one blind item. Only the user message and one
    answer are sent: no system prompt, no name, no blind id."""
    if not isinstance(item, BlindItem):
        raise TypeError("the judge only grades BlindItem objects")
    return {
        "model": settings.model,
        "messages": [
            {"role": "user", "content": judge_payload(settings.prompt, item.prompt, item.answer)}
        ],
        "temperature": settings.temperature,
        # Caps reasoning + visible output together on Chat Completions (see REASONING_SOURCE).
        "max_tokens": settings.max_tokens,
        "reasoning": {"effort": settings.reasoning_effort},
        "response_format": {"type": "json_object"},  # JSON_MODE_SOURCE
    }


def judge_worst_case(
    prices: Mapping[str, Any], input_tokens: int, estimated: bool = True
) -> WorstCase:
    """The spending guard's worst case of one judge attempt, with the same bounds as the body."""
    return openrouter_worst_case(
        prices, input_tokens, JUDGE_MAX_TOKENS,
        reasoning_max_tokens=JUDGE_REASONING_MAX_TOKENS, estimated=estimated,
    )  # fmt: skip


def reasoning_within_bound(usage: Mapping[str, Any]) -> bool:
    """True if a billed judge reply stayed within max_tokens + the reasoning bound (OpenRouter
    usage: completion_tokens includes completion_tokens_details.reasoning_tokens)."""
    out = usage.get("completion_tokens") or 0
    details = usage.get("completion_tokens_details")
    reasoning = (details.get("reasoning_tokens") or 0) if isinstance(details, Mapping) else 0
    limit = JUDGE_MAX_TOKENS + JUDGE_REASONING_MAX_TOKENS
    return reasoning <= JUDGE_REASONING_MAX_TOKENS and out <= limit


_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def parse_score(reply: Any, scale: tuple[int, int] = (1, 10)) -> int | None:
    """The integer score of a judge reply, or None if it does not parse. The reply must be a JSON
    object with an integer "score" in the scale (a ```json fence around it is accepted)."""
    if not isinstance(reply, str):
        return None
    m = _FENCE.match(reply)
    text = m.group(1) if m else reply
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    s = data.get("score")
    if isinstance(s, float) and s.is_integer():
        s = int(s)
    if isinstance(s, bool) or not isinstance(s, int):
        return None
    lo, hi = scale
    return s if lo <= s <= hi else None


def score_to_q(score: int, scale: tuple[int, int] = (1, 10)) -> float:
    lo, hi = scale
    return (score - lo) / (hi - lo)


@dataclass(frozen=True)
class JudgeOutcome:
    """The judge's grade of one blind item. Only numbers and the blind id: no text."""

    blind_id: str
    status: str  # graded | ungraded
    raw_score: int | None
    q: float | None
    attempts: int
    parse_failures: int

    def to_dict(self) -> dict:
        return asdict(self)


def grade(
    settings: JudgeSettings,
    item: BlindItem,
    send: Callable[[dict], str | None],
    reserve: Callable[[str, int], Any],
) -> JudgeOutcome:
    """Grade one item. `send(body)` returns the judge's reply text (the client is task 9). A
    reply that does not parse gets `parse_retries` more attempts (1), then the item is ungraded
    (q = 0 in the pass rule, counted). The reply text is not kept.

    Every attempt, including each parse retry, is a new paid call with its own reserved worst
    case: `reserve(blind_id, attempt)` (attempt 1, 2, ...) is called before every `send`, and must
    reserve judge_worst_case(...) in the SpendGuard under a call id unique to that attempt (for
    example f"judge:{blind_id}:{attempt}"). If it raises (SpendStop), no request is sent and the
    error propagates. A reservation is never reused for a retry."""
    if not callable(reserve):
        raise TypeError("reserve must be a callback that reserves each attempt's worst case")
    body = judge_request_body(settings, item)
    attempts = failures = 0
    for _ in range(1 + settings.parse_retries):
        attempts += 1
        reserve(item.blind_id, attempts)
        score = parse_score(send(body), settings.scale)
        if score is not None:
            return JudgeOutcome(item.blind_id, "graded", score,
                                score_to_q(score, settings.scale), attempts, failures)  # fmt: skip
        failures += 1
    return JudgeOutcome(item.blind_id, "ungraded", None, None, attempts, failures)


def grade_all(
    settings: JudgeSettings,
    items: Iterable[BlindItem],
    send: Callable[[dict], str | None],
    reserve: Callable[[str, int], Any],
) -> list[JudgeOutcome]:
    """Grade items in the given (blind, shuffled) order. `reserve` is called before every
    attempt, each parse retry included (see grade)."""
    return [grade(settings, it, send, reserve) for it in items]


def count_outcomes(outcomes: Iterable[JudgeOutcome]) -> dict:
    """Counts for the report: graded, ungraded, attempts and parse failures."""
    out = {"graded": 0, "ungraded": 0, "attempts": 0, "parse_failures": 0}
    for o in outcomes:
        out[o.status] += 1
        out["attempts"] += o.attempts
        out["parse_failures"] += o.parse_failures
    return out


# ---------------------------------------------------------------- files (under data/m2/ only)


def write_blind_items(path: str | Path, items: Iterable[BlindItem]) -> Path:
    """JSONL of blind items (text: keep under data/m2/, gitignored). No system or model name."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")
    return path


def read_blind_items(path: str | Path) -> list[BlindItem]:
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                out.append(BlindItem(d["blind_id"], d["prompt"], d["answer"]))
    return out


def write_outcomes(path: str | Path, outcomes: Iterable[JudgeOutcome]) -> Path:
    """JSONL of judge outcomes: blind ids and numbers only."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for o in outcomes:
            f.write(json.dumps(o.to_dict()) + "\n")
    return path


def read_outcomes(path: str | Path) -> list[JudgeOutcome]:
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(JudgeOutcome(**json.loads(line)))
    return out
