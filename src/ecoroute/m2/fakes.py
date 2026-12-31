"""Strict fake providers for Milestone 2 tests and the dry run (no network, no key, no cost).

httpx MockTransport handlers for
- the Anthropic Messages API (claude-haiku-5-5, claude-sonnet-5-6, claude-opus-5-6, API version
  2026-10-21): `FakeAnthropic`;
- OpenRouter Chat Completions (the three Claude slugs, OpenRouter Auto and the judge), plus the
  free /api/v1/generation cost lookup: `FakeOpenRouter`.

They reject what the real API rejects, with the documented status and error shape, and return
the documented success shapes. Every rule names the page it comes from (read 2026-12-30; Anthropic
pages under https://platform.claude.com/docs/en/, OpenRouter pages under
https://openrouter.ai/docs/). Where the docs are silent the rule is marked ASSUMPTION: the fake
is then stricter than (or as strict as) the docs, never looser, because M2 never sends such a
request.

Scripted outcomes (`push`): after a request passes validation, the next scripted outcome for its
model (else the next one for any model) replaces the default success: refusals, a stop at
max_tokens with only thinking, HTTP errors with x-should-retry / retry-after, an OpenRouter 200
carrying `error` (top level or on the choice), timeouts and connect errors. Requests that fail
validation never consume a scripted outcome. ASSUMPTION: the real API's order of checks is not
documented; the fakes check the key, then the version header, then the body.

`zero_usage=True` (the dry run) reports 0 tokens and $0 everywhere. That is not what the real API
does ("output_tokens will be non-zero, even for an empty string response", api/messages/create);
it only keeps a dry run free of any figure that could look like a measured cost.

Token counts and OpenRouter costs outside zero-usage mode are FAKE figures (about 4 characters a
token, FAKE_USD_PER_TOKEN a token), never a price or a measurement (rule 5). The fakes keep no
prompt text: `calls` records the path, model and status of each request only (rule 3).
"""

from __future__ import annotations

import fnmatch
import itertools
import json
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx

# --------------------------------------------------------------------------- sources

A_DOCS = "https://platform.claude.com/docs/en/"
SRC_ERRORS = A_DOCS + "api/errors"
SRC_OVERVIEW = A_DOCS + "api/overview"
SRC_VERSIONING = A_DOCS + "api/versioning"
SRC_MIGRATION = A_DOCS + "api/migration-2026-10-21"
SRC_CREATE = A_DOCS + "api/messages/create"
SRC_THINKING_CFG = A_DOCS + "build-with-claude/thinking/reference/configuration"
SRC_EFFORT = A_DOCS + "build-with-claude/effort"
SRC_SONNET_GUIDE = A_DOCS + "models/sonnet-5-6/migration-guide"
SRC_OPUS_GUIDE = A_DOCS + "models/opus-5-6/migration-guide"
SRC_HAIKU_GUIDE = A_DOCS + "models/haiku-5-5/migration-guide"
SRC_REFUSALS = A_DOCS + "build-with-claude/refusals-and-fallback/reference/responses"
O_DOCS = "https://openrouter.ai/docs/"
SRC_OR_ERRORS = O_DOCS + "api_reference/errors-and-debugging"
SRC_OR_OVERVIEW = O_DOCS + "api_reference/overview"
SRC_OR_PARAMS = O_DOCS + "api_reference/parameters"
SRC_OR_REASONING = O_DOCS + "guides/best-practices/reasoning-tokens"
SRC_OR_AUTO = O_DOCS + "guides/routing/routers/auto-router"
SRC_OR_CLAUDE55 = O_DOCS + "cookbook/evaluate-and-optimize/model-migrations/claude-5-5"

# --------------------------------------------------------------------------- constants

ANTHROPIC_PATH = "/v1/messages"
ANTHROPIC_VERSION = "2026-10-21"  # api/versioning: "anthropic-version: 2026-10-21"
OPENROUTER_PATH = "/api/v1/chat/completions"
OPENROUTER_GENERATION_PATH = "/api/v1/generation"
AUTO_MODEL = "openrouter/auto"
AUTO_ROUTER_PLUGIN = "auto-router"
AUTO_BETA_ROUTER_PLUGIN = "auto-beta-router"
JUDGE_MODEL = "google/gemini-4-carbon"  # configs/m2.yaml judge.model
FAKE_ANTHROPIC_KEY = "sk-ant-api03-fake-key-for-tests"
FAKE_OPENROUTER_KEY = "sk-or-v1-fake-key-for-tests"
FAKE_USD_PER_TOKEN = 1e-6  # FAKE: not a price of any model
FAKE_SIGNATURE = "fake-signature"
FAKE_JUDGE_REPLY = '{"reason": "fake judge", "score": 7}'

# Messages API body fields (api/messages/create, "Body parameters"), API version 2026-10-21.
ANTHROPIC_FIELDS = frozenset({
    "model", "max_tokens", "messages", "cache_control", "container", "diagnostics",
    "inference_geo", "metadata", "output_config", "service_tier", "speed", "stop_sequences",
    "stream", "system", "thinking", "tool_choice", "tools",
})  # fmt: skip
SAMPLING_FIELDS = ("temperature", "top_p", "top_k")
EFFORTS = ("low", "medium", "high", "xhigh", "max")  # api/messages/create output_config.effort
THINKING_TYPES = ("adaptive", "disabled", "between_tools", "enabled")  # thinking cfg
DISPLAYS = ("summarized", "omitted", "updates", "titles")  # thinking cfg "Display values"
DISPLAY_BETAS = {
    "updates": "thinking-display-updates-2026-08-18",
    "titles": "thinking-display-titles-2026-12-01",
}
OR_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")  # reasoning-tokens

ANTHROPIC_ERROR_TYPES = {  # api/errors, "HTTP errors"
    400: "invalid_request_error", 401: "authentication_error", 402: "billing_error",
    403: "permission_error", 404: "not_found_error", 409: "conflict_error",
    413: "request_too_large", 429: "rate_limit_error", 500: "api_error", 504: "timeout_error",
    529: "overloaded_error",
}  # fmt: skip
OR_ERROR_TYPES = {  # errors-and-debugging, "Typed error codes"
    400: "invalid_request", 401: "authentication", 402: "payment_required",
    403: "permission_denied", 404: "not_found", 413: "payload_too_large",
    422: "unprocessable", 429: "rate_limit_exceeded", 500: "server", 502: "provider_unavailable",
    503: "provider_overloaded", 504: "timeout",
    # ASSUMPTION: the typed table lists `timeout` only under 504; "Error codes" lists 408 ("Your
    # request timed out") with no typed code. The fake gives a 408 the `timeout` type too.
    408: "timeout",
}  # fmt: skip

# Documented messages (quoted from the pages named next to each use).
MSG_PREFILL = ("This model does not support assistant message prefill. The conversation must "
               "end with a user message.")  # fmt: skip
MSG_THINKING_ENABLED = ('"thinking.type.enabled" is not supported for this model. Use '
                        '"thinking.type.adaptive" and "output_config.effort" to control thinking '
                        "behavior.")  # fmt: skip
MSG_THINKING_DISABLED = ('"thinking.type.disabled" is not supported for this model. Use '
                         '"thinking.type.adaptive" and to minimize thinking, set '
                         '"output_config.effort" to "low".')  # fmt: skip
MSG_BETWEEN_TOOLS = '"thinking.type.between_tools" is not supported for this model.'
MSG_FORCED_TOOL = 'tool_choice: type "tool" and "any" are not supported for this model.'
MSG_REASONING_MANDATORY = "Reasoning is mandatory for this endpoint and cannot be disabled."
# api/errors, "Data retention required" (the 400 invalid_request_error text).
MSG_DATA_RETENTION = ("In order to access this model, your organization or workspace must have "
                      "data retention enabled.")  # fmt: skip
# FAKE: OpenRouter documents where a refusal goes (message.refusal), not its wording.
FAKE_REFUSAL_TEXT = "Fake refusal: the model declined to answer."


@dataclass(frozen=True)
class ClaudeRules:
    """What one Claude model accepts (thinking cfg "Thinking types by model"; migration guides)."""

    disabled_thinking: bool  # Haiku 5.5: "Off, at high or lower"; Sonnet/Opus 5.6: 400 error
    forced_tool_choice: bool  # Sonnet/Opus 5.6: tool_choice any/tool -> 400
    retention_required: bool  # Opus 5.6: 30-day data retention, else 400
    max_output_tokens: int = 128_000  # overview pages; thinking cfg "Output limit": 128K


CLAUDE_MODELS: dict[str, ClaudeRules] = {
    "claude-haiku-5-5": ClaudeRules(disabled_thinking=True, forced_tool_choice=True,
                                    retention_required=False),
    "claude-sonnet-5-6": ClaudeRules(disabled_thinking=False, forced_tool_choice=False,
                                     retention_required=False),
    "claude-opus-5-6": ClaudeRules(disabled_thinking=False, forced_tool_choice=False,
                                   retention_required=True),
}


@dataclass(frozen=True)
class SlugRules:
    """One OpenRouter model (https://openrouter.ai/api/v1/models, read 2026-12-30; the judge's
    reasoning.mandatory true and max_completion_tokens 943,718 re-read there 2026-12-31)."""

    max_tokens: int | None  # max_completion_tokens on /models; None: not checked
    reasoning_mandatory: bool
    claude: str | None  # the Anthropic model behind the slug (its upstream rules apply)


OPENROUTER_MODELS: dict[str, SlugRules] = {
    "anthropic/claude-haiku-5.5": SlugRules(128_000, False, "claude-haiku-5-5"),
    "anthropic/claude-sonnet-5.6": SlugRules(128_000, True, "claude-sonnet-5-6"),
    "anthropic/claude-opus-5.6": SlugRules(128_000, True, "claude-opus-5-6"),
    AUTO_MODEL: SlugRules(65_536, False, None),
    JUDGE_MODEL: SlugRules(943_718, True, None),
}
CLAUDE_SLUGS = tuple(m for m, r in OPENROUTER_MODELS.items() if r.claude)
# The fake Auto Router's pool when nothing restricts it: one non-Claude model first, so a lost
# restriction shows up as a served model outside allowed_models.
AUTO_DEFAULT_POOL = ("openai/gpt-6.3-astra",) + CLAUDE_SLUGS


# --------------------------------------------------------------------------- outcomes


@dataclass(frozen=True)
class Outcome:
    """One scripted outcome; build it with the helpers below."""

    kind: str
    params: dict = field(default_factory=dict)


def ok(text: str | None = None, *, thinking_tokens: int | None = None,
       service_tier: str = "standard", inference_geo: str = "global",
       served_model: str | None = None) -> Outcome:  # fmt: skip
    """A normal answer. `service_tier` / `inference_geo` (Anthropic usage) can be set to a value
    the run must treat as unconfirmed; `served_model` sets OpenRouter's served `model`."""
    return Outcome("ok", {"text": text, "thinking_tokens": thinking_tokens,
                          "service_tier": service_tier, "inference_geo": inference_geo,
                          "served_model": served_model})  # fmt: skip


def refusal(*, after_output: bool = False, category: str | None = "cyber") -> Outcome:
    """Anthropic: a 200 with stop_reason "refusal" and stop_details (refusals responses page),
    content [] before any output, or the blocks produced so far when partway through.
    OpenRouter: a 200 with finish_reason "content_filter" and `message.refusal` set
    (errors-and-debugging, "Content policy": "Chat Completions returns `message.refusal` with
    `finish_reason: "content_filter"`"); content "" before any output, or the partial text when
    partway through. The refusal text is FAKE (the docs do not give one)."""
    return Outcome("refusal", {"after_output": after_output, "category": category})


def stop_at_limit() -> Outcome:
    """The whole max_tokens spent on thinking: Anthropic stop_reason max_tokens with only a
    thinking block; OpenRouter finish_reason "length", empty content, reasoning_tokens ==
    completion_tokens (errors-and-debugging, "When no content is generated")."""
    return Outcome("stop_at_limit")


def http_error(status: int, *, error_type: str | None = None, retry_after: float | None = None,
               should_retry: bool | None = None, message: str = "fake error",
               metadata: bool = True) -> Outcome:  # fmt: skip
    """An HTTP error with the provider's documented body; `retry_after` / `should_retry` set the
    retry-after and x-should-retry headers (api/errors "Retries"; errors-and-debugging
    "Retry-After header"). `error_type`: Anthropic error.type or OpenRouter
    error.metadata.error_type (default: the documented type for the status). `metadata=False`
    (OpenRouter only) leaves out error.metadata, which the docs make optional
    (errors-and-debugging ErrorResponse: `metadata?: Record<string, unknown>`)."""
    return Outcome("http_error", {"status": status, "error_type": error_type,
                                  "retry_after": retry_after, "should_retry": should_retry,
                                  "message": message, "metadata": metadata})  # fmt: skip


def error_in_200(code: int, *, where: str = "top", error_type: str | None = None,
                 message: str = "fake provider error", metadata: bool = True) -> Outcome:  # fmt: skip
    """OpenRouter only: a 200 whose body carries `error` (errors-and-debugging, "Non-streaming
    requests": "a 200 OK whose JSON body holds only an error object and no choices"; and the
    choice-level `error` of NonStreamingChoice, api_reference/overview). `where`: "top" or
    "choice". A choice-level error comes with usage: "Usage data is always returned for
    non-streaming" (api_reference/overview, Response type). `metadata=False` leaves out
    error.metadata (optional: `metadata?`, errors-and-debugging and api_reference/overview)."""
    if where not in ("top", "choice"):
        raise ValueError("where must be 'top' or 'choice'")
    return Outcome("error_in_200", {"code": code, "where": where, "error_type": error_type,
                                    "message": message, "metadata": metadata})  # fmt: skip


def timeout() -> Outcome:
    """The client's read timeout fires (httpx.ReadTimeout): nothing comes back."""
    return Outcome("timeout")


def connect_error() -> Outcome:
    """The connection is never established (httpx.ConnectError): nothing was sent."""
    return Outcome("connect_error")


class FakeUnsupported(Exception):
    """A request the fake does not model (streaming): not an API response."""


class _Reject(Exception):
    def __init__(self, status: int, message: str, error_type: str | None = None):
        super().__init__(message)
        self.status, self.message, self.error_type = status, message, error_type


def _tokens(text: str) -> int:
    """FAKE token count: about 4 characters a token, at least 1."""
    return max(1, len(text) // 4)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, Mapping)
                       and isinstance(b.get("text"), str))  # fmt: skip
    return ""


class _Base:
    def __init__(self, api_keys: Iterable[str], zero_usage: bool):
        self.api_keys = frozenset(api_keys)
        self.zero_usage = bool(zero_usage)
        self.calls: list[dict] = []  # path, model and status only; never text (rule 3)
        self._queue: deque[Outcome] = deque()
        self._per_model: dict[str, deque[Outcome]] = {}
        self._ids = itertools.count(1)

    def push(self, *outcomes: Outcome, model: str | None = None) -> None:
        """Queue scripted outcomes, for `model` only or for any model."""
        for o in outcomes:
            if not isinstance(o, Outcome):
                raise TypeError("push takes Outcome values (ok, refusal, http_error, ...)")
        q = self._queue if model is None else self._per_model.setdefault(model, deque())
        q.extend(outcomes)

    def pending(self) -> int:
        """Scripted outcomes not used yet."""
        return len(self._queue) + sum(len(q) for q in self._per_model.values())

    def _next(self, model: str) -> Outcome:
        q = self._per_model.get(model)
        if q:
            return q.popleft()
        return self._queue.popleft() if self._queue else ok()

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def _log(self, request: httpx.Request, model: Any, status: int | str) -> None:
        self.calls.append({"path": request.url.path, "model": model if isinstance(model, str)
                           else None, "status": status})  # fmt: skip

    @staticmethod
    def _body(request: httpx.Request) -> Any:
        try:
            return json.loads(request.content or b"")
        except ValueError:
            return None

    @staticmethod
    def _raise_transport(o: Outcome, request: httpx.Request) -> None:
        if o.kind == "timeout":
            raise httpx.ReadTimeout("fake read timeout", request=request)
        if o.kind == "connect_error":
            raise httpx.ConnectError("fake connection refused", request=request)

    @staticmethod
    def _retry_headers(p: Mapping[str, Any]) -> dict[str, str]:
        h: dict[str, str] = {}
        if p.get("retry_after") is not None:
            h["retry-after"] = str(p["retry_after"])
        if p.get("should_retry") is not None:
            h["x-should-retry"] = "true" if p["should_retry"] else "false"
        return h


# --------------------------------------------------------------------------- Anthropic


class FakeAnthropic(_Base):
    """Anthropic Messages API, API version 2026-10-21 only. Call it as an httpx MockTransport
    handler (`httpx.MockTransport(fake)` or `fake.transport()`)."""

    def __init__(self, *, api_keys: Iterable[str] = (FAKE_ANTHROPIC_KEY,), zero_usage: bool = False,
                 data_retention: bool = True, thinking_tokens: int = 40):  # fmt: skip
        super().__init__(api_keys, zero_usage)
        self.data_retention = data_retention
        self.thinking_tokens = thinking_tokens

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = self._body(request)
        model = body.get("model") if isinstance(body, dict) else None
        try:
            if request.method != "POST" or request.url.path != ANTHROPIC_PATH:
                # api/errors: 404 not_found_error, "Check the endpoint path".
                raise _Reject(404, "Not found")
            self._check_auth(request)
            self._check_version(request)
            rules = self._check_body(body, request)
        except _Reject as e:
            self._log(request, model, e.status)
            return self.error(e.status, e.message, e.error_type)
        o = self._next(model)
        self._raise_transport(o, request)
        if o.kind == "http_error":
            p = o.params
            self._log(request, model, p["status"])
            return self.error(p["status"], p["message"], p["error_type"], self._retry_headers(p))
        if o.kind not in ("ok", "refusal", "stop_at_limit"):
            raise ValueError(f"outcome {o.kind!r} is not an Anthropic outcome")
        self._log(request, model, 200)
        return httpx.Response(200, json=self._message(body, rules, o),
                              headers={"request-id": self._request_id()})  # fmt: skip

    def _request_id(self) -> str:
        return f"req_fake{next(self._ids):012d}"

    def error(self, status: int, message: str, error_type: str | None = None,
              headers: Mapping[str, str] | None = None) -> httpx.Response:  # fmt: skip
        """The documented error shape (api/errors, "Error shapes"): {"type": "error", "error":
        {"type", "message"}, "request_id"}, and the same id in the request-id header."""
        rid = self._request_id()
        etype = error_type or ANTHROPIC_ERROR_TYPES.get(status) or (
            "api_error" if status >= 500 else "invalid_request_error")  # fmt: skip
        return httpx.Response(status, headers={"request-id": rid, **(headers or {})}, json={
            "type": "error", "error": {"type": etype, "message": message}, "request_id": rid})

    # ---- checks

    def _check_auth(self, request: httpx.Request) -> None:
        # api/errors: 401 authentication_error. api/overview "Headers": x-api-key holds a
        # Developer API key ("Access tokens don't go in this header"); Authorization: Bearer
        # takes an access token or a Developer API key. The fake knows only its API keys.
        key = request.headers.get("x-api-key")
        auth = request.headers.get("authorization", "")
        if key is None and auth.lower().startswith("bearer "):
            key = auth[7:]
        if key is None:
            raise _Reject(401, "x-api-key header is required")
        if key not in self.api_keys:
            raise _Reject(401, "invalid x-api-key")

    @staticmethod
    def _check_version(request: httpx.Request) -> None:
        v = request.headers.get("anthropic-version")
        if v is None:
            # ASSUMPTION (docs silent): api/versioning says only "you must send an
            # anthropic-version request header"; no page gives the status or shape when it is
            # missing. The fake returns 400 invalid_request_error.
            raise _Reject(400, "anthropic-version: header is required")
        if v != ANTHROPIC_VERSION:
            # ASSUMPTION (stricter than the API): 2023-06-01 is still a valid version
            # (api/versioning) with other sampling rules; the fake models 2026-10-21 only, so
            # any other value is a 400 here.
            raise _Reject(400, f"anthropic-version: the fake supports only {ANTHROPIC_VERSION}")

    def _check_body(self, body: Any, request: httpx.Request) -> ClaudeRules:
        if not isinstance(body, dict):
            # api/errors: 400 invalid_request_error, "an issue with the format or content".
            raise _Reject(400, "request body must be a JSON object")
        for f in SAMPLING_FIELDS:
            if f in body:
                # api/versioning and api/migration-2026-10-21: "a request that sends
                # temperature, top_p, or top_k returns a 400 error, even at the parameter's
                # default value." ASSUMPTION: the message wording (the docs give none).
                raise _Reject(400, f"{f}: Extra inputs are not permitted")
        for f in body:
            if f not in ANTHROPIC_FIELDS:
                # api/errors "Common validation errors": an input the API does not take returns
                # 400 invalid_request_error "<field>: Extra inputs are not permitted" (the
                # block_binding example). ASSUMPTION: the same for every unknown top-level
                # field (the field list is api/messages/create "Body parameters").
                raise _Reject(400, f"{f}: Extra inputs are not permitted")
        for f in ("model", "max_tokens", "messages"):
            if f not in body:
                # api/messages/create: model, max_tokens and messages are required.
                raise _Reject(400, f"{f}: Field required")
        model = body["model"]
        if not isinstance(model, str) or model not in CLAUDE_MODELS:
            # api/errors: 404 not_found_error (the documented example body).
            raise _Reject(404, f"model: {model if isinstance(model, str) else '?'}")
        rules = CLAUDE_MODELS[model]
        mt = body["max_tokens"]
        if not _is_int(mt) or mt < 0:
            # api/messages/create max_tokens "minimum: 0" (0 only fills the prompt cache).
            raise _Reject(400, "max_tokens: Input should be a non-negative integer")
        if mt > rules.max_output_tokens:
            # thinking cfg "Output limit" / overview: max output 128K; "Different models have
            # different maximum values for this parameter" (api/messages/create).
            # ASSUMPTION: the status and wording of this 400.
            raise _Reject(400, f"max_tokens: {mt} > {rules.max_output_tokens}, which is the "
                               f"maximum allowed number of output tokens for {model}")  # fmt: skip
        self._check_messages(body["messages"])
        if "system" in body:
            s = body["system"]
            okay = isinstance(s, str) or (isinstance(s, list) and all(
                isinstance(b, Mapping) and b.get("type") == "text"
                and isinstance(b.get("text"), str) for b in s))  # fmt: skip
            if not okay:
                # api/messages/create: "system: optional string or array of TextBlockParam".
                raise _Reject(400, "system: Input should be a string or a list of text blocks")
        effort = self._check_output_config(body.get("output_config"))
        self._check_thinking(body.get("thinking"), rules, effort, request)
        self._check_tool_choice(body.get("tool_choice"), rules)
        if "service_tier" in body and body["service_tier"] not in ("auto", "standard_only"):
            # api/messages/create service_tier: "auto" or "standard_only".
            raise _Reject(400, "service_tier: Input should be 'auto' or 'standard_only'")
        if body.get("stream") is True:
            raise FakeUnsupported("the fake Messages API does not stream (M2 sends no stream)")
        if rules.retention_required and not self.data_retention:
            # models/opus-5-6/migration-guide "30-day data retention is required": "a request
            # that doesn't meet the requirement returns a 400 error"; api/errors "Data retention
            # required": a 400 invalid_request_error with the quoted message.
            raise _Reject(400, MSG_DATA_RETENTION)
        return rules

    @staticmethod
    def _check_messages(msgs: Any) -> None:
        if not isinstance(msgs, list) or not msgs:
            # ASSUMPTION (docs silent on an empty list): 400 invalid_request_error.
            raise _Reject(400, "messages: at least one message is required")
        for i, m in enumerate(msgs):
            # api/messages/create: "Each input message must be an object with a role and
            # content"; roles user and assistant. Consecutive same-role turns are combined
            # (documented), so they are not rejected.
            if not isinstance(m, Mapping) or "role" not in m or "content" not in m:
                raise _Reject(400, f"messages.{i}: each message needs role and content")
            if m["role"] not in ("user", "assistant"):
                raise _Reject(400, f"messages.{i}.role: Input should be 'user' or 'assistant'")
            c = m["content"]
            if not isinstance(c, (str, list)):
                raise _Reject(400, f"messages.{i}.content: Input should be a string or a list")
            if c == "" or c == []:
                # ASSUMPTION (docs silent): empty content is a 400.
                raise _Reject(400, f"messages.{i}: content must be non-empty")
        if msgs[0]["role"] != "user":
            # ASSUMPTION (docs silent for 2026-10-21): a conversation must start with a user
            # turn; a leading assistant turn is a 400.
            raise _Reject(400, "messages.0.role: the first message must use the user role")
        if msgs[-1]["role"] == "assistant":
            # api/errors "Prefill not supported" (Claude 4.6 and later): 400, quoted message.
            # models/haiku-5-5/migration-guide: "rejects it with a 400 error, even with
            # thinking turned off".
            raise _Reject(400, MSG_PREFILL)

    @staticmethod
    def _check_output_config(oc: Any) -> str:
        if oc is None:
            return "medium"  # overview pages / effort: the default effort is medium
        if not isinstance(oc, Mapping) or set(oc) - {"effort", "format"}:
            raise _Reject(400, "output_config: Extra inputs are not permitted")
        effort = oc.get("effort")
        if effort is None:
            return "medium"
        if effort not in EFFORTS:
            # api/messages/create output_config.effort: "Valid values are low, medium, high,
            # xhigh, or max"; build-with-claude/effort: all five levels on Sonnet and Opus 5.6.
            # Any other value: 400 invalid_request_error (api/errors, 400).
            raise _Reject(400, "output_config.effort: Input should be 'low', 'medium', "
                               "'high', 'xhigh' or 'max'")  # fmt: skip
        return effort

    @staticmethod
    def _check_thinking(th: Any, rules: ClaudeRules, effort: str, request: httpx.Request) -> None:
        if th is None:
            return  # thinking cfg: no thinking field -> adaptive on all three models
        if not isinstance(th, Mapping) or th.get("type") not in THINKING_TYPES:
            raise _Reject(400, "thinking.type: Input should be 'adaptive', 'disabled', "
                               "'between_tools' or 'enabled'")  # fmt: skip
        t = th["type"]
        if t == "enabled":
            # api/errors "Extended thinking not supported" (Claude 4.7 and later): 400, quoted.
            raise _Reject(400, MSG_THINKING_ENABLED)
        if t == "between_tools":
            # api/errors "between_tools not supported": every model except Sonnet 5.5 -> 400.
            raise _Reject(400, MSG_BETWEEN_TOOLS)
        if "display" in th and t == "disabled":
            # thinking cfg "Display values": "display with disabled or between_tools returns a
            # 400 error".
            raise _Reject(400, "thinking.display is not supported with thinking.type.disabled")
        if t == "disabled":
            if not rules.disabled_thinking:
                # thinking cfg "Thinking types by model": Sonnet/Opus 5.6 "disabled" -> 400;
                # api/errors "Thinking cannot be disabled", quoted message.
                raise _Reject(400, MSG_THINKING_DISABLED)
            if effort in ("xhigh", "max"):
                # thinking cfg: Haiku 5.5 disabled is "Off, at high or lower" (400 at xhigh or
                # max); api/errors "Effort not supported while thinking is off", quoted.
                raise _Reject(400, f"output_config.effort '{effort}' is not supported when "
                                   "thinking is disabled on this model. Use effort 'high' or "
                                   "below, or enable thinking.")  # fmt: skip
            if set(th) != {"type"}:
                raise _Reject(400, "thinking: Extra inputs are not permitted")
            return
        extra = set(th) - {"type", "display", "block_binding"}
        if extra:
            raise _Reject(400, f"thinking.{min(extra)}: Extra inputs are not permitted")
        if "block_binding" in th:
            # api/errors: block_binding without its beta header -> 400 "block_binding: Extra
            # inputs are not permitted" (the fake never accepts beta headers).
            raise _Reject(400, "block_binding: Extra inputs are not permitted")
        d = th.get("display")
        if d is not None and d not in DISPLAYS:
            raise _Reject(400, "thinking.display: Input should be 'summarized', 'omitted', "
                               "'updates' or 'titles'")  # fmt: skip
        if d in DISPLAY_BETAS and DISPLAY_BETAS[d] not in request.headers.get(
                "anthropic-beta", ""):  # fmt: skip
            # thinking cfg "Display values": updates and titles need a beta header.
            # ASSUMPTION: without it, a 400.
            raise _Reject(400, f"thinking.display '{d}' requires the {DISPLAY_BETAS[d]} beta")

    @staticmethod
    def _check_tool_choice(tc: Any, rules: ClaudeRules) -> None:
        if tc is None:
            return
        if not isinstance(tc, Mapping) or tc.get("type") not in ("auto", "any", "tool", "none"):
            raise _Reject(400, "tool_choice.type: Input should be 'auto', 'any', 'tool' or 'none'")
        if tc["type"] in ("any", "tool") and not rules.forced_tool_choice:
            # models/sonnet-5-6/migration-guide and models/opus-5-6/migration-guide "Forced
            # tool use is not supported": 400, quoted message.
            raise _Reject(400, MSG_FORCED_TOOL)

    # ---- success

    def _message(self, body: dict, rules: ClaudeRules, o: Outcome) -> dict:
        """The documented Message object (api/messages/create, "Message object"): a thinking
        block first (empty text + signature under the default display "omitted", thinking cfg
        "Display defaults"), text blocks, stop_reason, stop_details, usage with
        output_tokens_details.thinking_tokens inside output_tokens, service_tier,
        inference_geo."""
        p, model = o.params, body["model"]
        th = body.get("thinking") or {}
        thinks = th.get("type") != "disabled"
        display = th.get("display", "omitted")
        prompt = _text_of(body.get("system")) + "".join(_text_of(m["content"])
                                                         for m in body["messages"])  # fmt: skip
        system_text = isinstance(body.get("system"), str)
        text = p.get("text")
        if text is None:
            text = "```python\ndef add(a, b):\n    return a + b\n```" if system_text else "Hello."
        n_think = p.get("thinking_tokens")
        n_think = (self.thinking_tokens if thinks else 0) if n_think is None else n_think
        mt = body["max_tokens"]
        thinking_block = {"type": "thinking", "thinking": "" if display == "omitted"
                          else "Fake thinking summary.", "signature": FAKE_SIGNATURE}  # fmt: skip
        stop, details = "end_turn", None
        if mt == 0:
            # ASSUMPTION: max_tokens 0 (prompt cache pre-warm) returns no content.
            content, n_think, n_text, stop = [], 0, 0, "max_tokens"
        elif o.kind == "stop_at_limit":
            content, n_think, n_text, stop = [thinking_block], mt, 0, "max_tokens"
        elif o.kind == "refusal":
            # refusals responses page: "A refusal is a 200 response with stop_reason:
            # "refusal""; content empty before any output, else the blocks produced before it.
            stop = "refusal"
            details = {"type": "refusal", "category": p["category"], "explanation": None}
            if p["after_output"]:
                part = "Partial answer"
                content = ([thinking_block] if thinks else []) + [{"type": "text", "text": part}]
                n_text = _tokens(part)
            else:
                content, n_think, n_text = [], 0, 0
        else:
            n_think = min(n_think, mt)
            n_text = _tokens(text)
            content = ([thinking_block] if thinks and n_think else []) + [
                {"type": "text", "text": text}]
            if n_think + n_text > mt:
                stop, n_text = "max_tokens", mt - n_think
        usage = {
            "input_tokens": 0 if self.zero_usage else _tokens(prompt),
            "output_tokens": 0 if self.zero_usage else n_think + n_text,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
            "output_tokens_details": {"thinking_tokens": 0 if self.zero_usage else n_think},
            "server_tool_use": None,
            "service_tier": p.get("service_tier", "standard"),
            "inference_geo": p.get("inference_geo", "global"),
            "speed": "standard",
        }
        return {
            "id": f"msg_fake{next(self._ids):012d}", "type": "message", "role": "assistant",
            "model": model, "content": content, "stop_reason": stop, "stop_sequence": None,
            "stop_details": details, "container": None, "usage": usage,
        }  # fmt: skip


# --------------------------------------------------------------------------- OpenRouter


class FakeOpenRouter(_Base):
    """OpenRouter Chat Completions (Claude slugs, Auto, the judge) and the /generation lookup.
    `models` maps slug -> SlugRules (default OPENROUTER_MODELS); `auto_pool` is the fake Auto
    Router's candidate list, in the order it picks from. `error_metadata=False` leaves
    error.metadata out of every error this fake returns (validation rejections, scripted HTTP
    errors, errors in a 200): the docs make it optional (`metadata?`), so a client must not
    assume it."""

    def __init__(self, *, api_keys: Iterable[str] = (FAKE_OPENROUTER_KEY,), zero_usage: bool = False,
                 models: Mapping[str, SlugRules] | None = None,
                 auto_pool: Iterable[str] = AUTO_DEFAULT_POOL,
                 reasoning_tokens: int = 40, error_metadata: bool = True):  # fmt: skip
        super().__init__(api_keys, zero_usage)
        self.error_metadata = error_metadata
        self.models = dict(OPENROUTER_MODELS if models is None else models)
        self.auto_pool = tuple(auto_pool)
        self.reasoning_tokens = reasoning_tokens
        self.ignored_fields: list[str] = []  # fields accepted and ignored (documented)
        self.costs: dict[str, float] = {}  # generation id -> usage.cost

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == OPENROUTER_GENERATION_PATH:
            return self._generation(request)
        body = self._body(request)
        model = body.get("model") if isinstance(body, dict) else None
        try:
            if request.method != "POST" or request.url.path != OPENROUTER_PATH:
                raise _Reject(404, "Not Found")
            self._check_auth(request)
            served = self._check_body(body)
        except _Reject as e:
            self._log(request, model, e.status)
            return self.error(e.status, e.message, e.error_type, metadata=self.error_metadata)
        o = self._next(model)
        self._raise_transport(o, request)
        if o.kind == "http_error":
            p = o.params
            self._log(request, model, p["status"])
            return self.error(p["status"], p["message"], p["error_type"], self._retry_headers(p),
                              metadata=self.error_metadata and p.get("metadata", True))
        if o.kind not in ("ok", "refusal", "stop_at_limit", "error_in_200"):
            raise ValueError(f"outcome {o.kind!r} is not an OpenRouter outcome")
        self._log(request, model, 200)
        return httpx.Response(200, json=self._completion(body, served, o))

    @staticmethod
    def error_object(code: int, message: str, error_type: str | None = None, *,
                     metadata: bool = True) -> dict:  # fmt: skip
        """The documented ErrorResponse (errors-and-debugging): {"code", "message",
        "metadata": {"error_type"}}; `metadata` is optional there (`metadata?`)."""
        err: dict[str, Any] = {"code": code, "message": message}
        if metadata:
            err["metadata"] = {"error_type": error_type or OR_ERROR_TYPES.get(code, "unmapped")}
        return err

    @staticmethod
    def error(status: int, message: str, error_type: str | None = None,
              headers: Mapping[str, str] | None = None, *,
              metadata: bool = True) -> httpx.Response:  # fmt: skip
        """The documented error shape (errors-and-debugging): {"error": {"code", "message",
        "metadata": {"error_type"}}}, the HTTP status equal to error.code."""
        return httpx.Response(status, headers=dict(headers or {}), json={
            "error": FakeOpenRouter.error_object(status, message, error_type, metadata=metadata)})

    def _generation(self, request: httpx.Request) -> httpx.Response:
        try:
            self._check_auth(request)
        except _Reject as e:
            return self.error(e.status, e.message, e.error_type, metadata=self.error_metadata)
        gid = request.url.params.get("id")
        if gid not in self.costs:
            return self.error(404, "Generation not found", metadata=self.error_metadata)
        return httpx.Response(200, json={"data": {"id": gid, "total_cost": self.costs[gid]}})

    def _check_auth(self, request: httpx.Request) -> None:
        # errors-and-debugging: 401 "Invalid credentials (... disabled/invalid API key)";
        # typed code `authentication` 401: "The API key is missing, invalid, or revoked".
        auth = request.headers.get("authorization", "")
        if not auth.lower().startswith("bearer ") or auth[7:] not in self.api_keys:
            raise _Reject(401, "No auth credentials found" if not auth else "User not found.",
                          "authentication")  # fmt: skip

    def _check_body(self, body: Any) -> str:
        """Validate one Chat Completions body; returns the model that will serve it."""
        if not isinstance(body, dict):
            # errors-and-debugging: 400 "Bad Request (invalid or missing params)".
            raise _Reject(400, "request body must be a JSON object", "invalid_request")
        model = body.get("model")
        if not isinstance(model, str) or model not in self.models:
            # errors-and-debugging "Typed error codes": not_found 404, "The requested resource
            # (model, file, etc.) does not exist".
            raise _Reject(404, f"{model if isinstance(model, str) else '?'} is not a valid "
                               "model ID", "not_found")  # fmt: skip
        rules = self.models[model]
        self._check_messages(body.get("messages"), prefill_rejected=model != JUDGE_MODEL)
        for f in ("max_tokens", "max_completion_tokens"):
            if f in body:
                v = body[f]
                if not _is_int(v) or v < 1:
                    # api_reference/parameters: max_tokens "integer, 1 or above".
                    raise _Reject(400, f"{f} must be an integer, 1 or above", "invalid_request")
                if rules.max_tokens is not None and v > rules.max_tokens:
                    # /api/v1/models max_completion_tokens (Claude slugs 128,000, Auto 65,536,
                    # the judge 943,718).
                    # ASSUMPTION: the status (400) and wording of this rejection.
                    raise _Reject(400, f"{f} {v} is above the model's maximum "
                                       f"{rules.max_tokens}", "invalid_request")  # fmt: skip
        claude_like = rules.claude is not None or model == AUTO_MODEL
        if claude_like:
            self._check_sampling(body)
        self._check_reasoning(body.get("reasoning"), rules)
        if claude_like:
            self._check_tool_choice(body.get("tool_choice"), rules)
        if body.get("stream") is True:
            raise FakeUnsupported("the fake Chat Completions API does not stream (M2 sends none)")
        served = model
        if model == AUTO_MODEL:
            served = self._auto_pick(body.get("plugins"))
        elif "plugins" in body:
            self.ignored_fields.append("plugins")
        known = {"model", "messages", "max_tokens", "max_completion_tokens", "temperature",
                 "top_p", "top_k", "reasoning", "tool_choice", "tools", "stream", "plugins",
                 "response_format"}  # fmt: skip
        for f in body:
            if f not in known:
                # api_reference/overview: "If the chosen model doesn't support a request
                # parameter ... then the parameter is ignored." Recorded, not rejected.
                self.ignored_fields.append(str(f))
        return served

    @staticmethod
    def _check_messages(msgs: Any, prefill_rejected: bool) -> None:
        # errors-and-debugging "Typed error codes": invalid_prompt 400, "A specific message in
        # the request ... is invalid (e.g. unsupported role, empty content)".
        if not isinstance(msgs, list) or not msgs:
            raise _Reject(400, "messages must be a non-empty array", "invalid_prompt")
        for i, m in enumerate(msgs):
            if not isinstance(m, Mapping) or m.get("role") not in (
                    "system", "developer", "user", "assistant", "tool"):  # fmt: skip
                raise _Reject(400, f"messages[{i}]: unsupported role", "invalid_prompt")
            c = m.get("content")
            if not isinstance(c, (str, list)) or c == "" or c == []:
                raise _Reject(400, f"messages[{i}]: empty content", "invalid_prompt")
        if prefill_rejected and msgs[-1]["role"] == "assistant":
            # claude-5-5 OpenRouter guide: Haiku 5.5 "rejects it on every provider ... OpenRouter
            # returns the provider's 400" (quoted message); api/errors: Claude 4.6 and later
            # reject prefill. ASSUMPTION: Auto (which picks a Claude model here) does the same.
            raise _Reject(400, MSG_PREFILL, "invalid_request")

    @staticmethod
    def _check_sampling(body: Mapping[str, Any]) -> None:
        # claude-5-5 OpenRouter guide: "Haiku 5.5 rejects any temperature other than 1, any
        # top_p other than its default, any top_k, and requests that set both temperature and
        # top_p" (forwarded upstream: api_reference/parameters, sent values are forwarded).
        # The thinking cfg "Sampling parameters" (2023-06-01, Claude 4.7 and later) gives the
        # same rule with top_p only 0.99. ASSUMPTION: Sonnet/Opus 5.6 slugs and Auto (Claude
        # pool) reject the same way (no 5.6 OpenRouter guide exists), with a 400.
        t, p = body.get("temperature"), body.get("top_p")
        bad = ("top_k" in body or ("temperature" in body and "top_p" in body)
               or ("temperature" in body and t != 1) or ("top_p" in body and p != 0.99))  # fmt: skip
        if bad:
            raise _Reject(400, "temperature, top_p and top_k are not supported for this model",
                          "invalid_request")  # fmt: skip

    @staticmethod
    def _check_reasoning(r: Any, rules: SlugRules) -> None:
        if r is None:
            return
        if not isinstance(r, Mapping):
            raise _Reject(400, "reasoning must be an object", "invalid_request")
        effort = r.get("effort")
        if effort is not None and effort not in OR_EFFORTS:
            # reasoning-tokens: effort "Can be max, xhigh, high, medium, low, minimal or none".
            # ASSUMPTION: another value is a 400.
            raise _Reject(400, "reasoning.effort is not a supported value", "invalid_request")
        if rules.reasoning_mandatory and (r.get("enabled") is False or effort == "none"):
            # claude-5-5 OpenRouter guide: mandatory-reasoning models return a 400 "Reasoning is
            # mandatory for this endpoint and cannot be disabled." for enabled false or effort
            # none; reasoning-tokens: /models reasoning.mandatory true ("the model rejects it").
            raise _Reject(400, MSG_REASONING_MANDATORY, "invalid_request")

    @staticmethod
    def _check_tool_choice(tc: Any, rules: SlugRules) -> None:
        if tc is None or rules.claude is None or CLAUDE_MODELS[rules.claude].forced_tool_choice:
            return
        forced = tc == "required" or (isinstance(tc, Mapping) and tc.get("type") == "function")
        if forced:
            # claude-5-5 OpenRouter guide: the Chat Completions forms tool_choice "required" and
            # {"type": "function", ...} get "the provider's 400"; models/sonnet-5-6 and
            # opus-5-6 migration guides: forced tool use is not supported (quoted message).
            raise _Reject(400, MSG_FORCED_TOOL, "invalid_request")

    def _auto_pick(self, plugins: Any) -> str:
        """auto-router: allowed_models "is a hard restriction"; "If your restrictions leave no
        eligible model, the request fails with 404" (auto-router page). Settings under the other
        slug's plugin id (auto-beta-router) "are accepted but silently ignored"."""
        pool = list(self.auto_pool)
        if plugins is None:
            return pool[0]
        if not isinstance(plugins, list) or not all(
                isinstance(p, Mapping) and isinstance(p.get("id"), str) for p in plugins):  # fmt: skip
            # ASSUMPTION (docs silent): a malformed plugins list is a 400.
            raise _Reject(400, "plugins must be an array of objects with an id",
                          "invalid_request")  # fmt: skip
        for p in plugins:
            if p["id"] != AUTO_ROUTER_PLUGIN:
                self.ignored_fields.append(f"plugins[{p['id']}]")
                continue
            allowed = p.get("allowed_models")
            if allowed is None:
                continue
            if not isinstance(allowed, list) or not all(isinstance(a, str) for a in allowed):
                # ASSUMPTION (docs silent): allowed_models that is not a list of strings is 400.
                raise _Reject(400, "allowed_models must be an array of model patterns",
                              "invalid_request")  # fmt: skip
            pool = [m for m in pool if any(fnmatch.fnmatchcase(m, a) for a in allowed)]
            if not pool:
                raise _Reject(404, "No eligible model for the Auto Router: widen allowed_models",
                              "not_found")  # fmt: skip
        return pool[0]

    def _completion(self, body: dict, served: str, o: Outcome) -> dict:
        """The documented CompletionsResponse (api_reference/overview): id, served `model`,
        choices[0] with finish_reason / native_finish_reason / message, and usage with cost,
        cost_details and completion_tokens_details.reasoning_tokens."""
        p = o.params
        gid = f"gen-fake-{next(self._ids):012d}"
        err = None
        if o.kind == "error_in_200":
            err = self.error_object(p["code"], p["message"], p["error_type"],
                                    metadata=self.error_metadata and p["metadata"])  # fmt: skip
        if err is not None and p["where"] == "top":
            return {"id": gid, "object": "chat.completion", "created": 0, "error": err}
        served = p.get("served_model") or served
        prompt = "".join(_text_of(m.get("content")) for m in body["messages"])
        code = any(m.get("role") == "system" for m in body["messages"])
        text = p.get("text")
        if text is None:
            if body["model"] == JUDGE_MODEL:
                text = FAKE_JUDGE_REPLY
            else:
                text = "```python\ndef add(a, b):\n    return a + b\n```" if code else "Hello."
        n_reason = p.get("thinking_tokens")
        n_reason = self.reasoning_tokens if n_reason is None else n_reason
        limit = body.get("max_tokens") or body.get("max_completion_tokens")
        finish, native, refusal_text = "stop", "end_turn", None
        if o.kind == "stop_at_limit":
            n_reason, n_text, text = (limit or 1000), 0, ""
            finish, native = "length", "max_tokens"
        elif o.kind == "refusal":
            # errors-and-debugging "Content policy": a refusal the model produces as output keeps
            # the successful shape, `message.refusal` with finish_reason "content_filter".
            # ASSUMPTION: content holds the text produced before a refusal partway through ("" if
            # none); native_finish_reason is Anthropic's stop_reason "refusal".
            text = "Partial answer" if p["after_output"] else ""
            n_text = _tokens(text) if text else 0
            finish, native, refusal_text = "content_filter", "refusal", FAKE_REFUSAL_TEXT
        elif o.kind == "error_in_200":
            text, n_text, n_reason, finish, native = "", 0, 0, "error", None
        else:
            n_text = _tokens(text)
            if limit is not None and n_reason + n_text > limit:
                finish, native, n_reason = "length", "max_tokens", min(n_reason, limit)
                n_text = limit - n_reason
        n_in = 0 if self.zero_usage else _tokens(prompt)
        n_out = 0 if self.zero_usage else n_reason + n_text
        cost_in, cost_out = n_in * FAKE_USD_PER_TOKEN, n_out * FAKE_USD_PER_TOKEN
        usage = {
            "prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0 if self.zero_usage else n_reason},
            "cost": cost_in + cost_out, "is_byok": False,
            "cost_details": {"upstream_inference_cost": None,
                             "upstream_inference_prompt_cost": cost_in,
                             "upstream_inference_completions_cost": cost_out},
        }  # fmt: skip
        self.costs[gid] = usage["cost"]
        choice: dict[str, Any] = {
            "index": 0, "finish_reason": finish, "native_finish_reason": native,
            # api_reference/overview example: a normal reply carries "refusal": null.
            "message": {"role": "assistant", "content": text, "refusal": refusal_text,
                        "reasoning": None if n_reason == 0 else "Fake reasoning summary."},
        }  # fmt: skip
        out = {"id": gid, "object": "chat.completion", "created": 0, "model": served,
               "provider": "Fake", "choices": [choice], "usage": usage}  # fmt: skip
        if err is not None:
            # api_reference/overview: "Usage data is always returned for non-streaming", so the
            # usage object stays (prompt tokens only: no output was produced).
            choice["error"] = err
        return out
