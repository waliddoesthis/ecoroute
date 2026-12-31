"""Milestone 2 HTTP clients: Anthropic Messages (the three Claude models) and OpenRouter Chat
Completions (OpenRouter Auto and the judge). docs/m2-protocol.md, sections 5 and 6, D8-D16.

Each client sends ONE attempt per send() call: retries, spending-guard reservations and records
belong to ecoroute.m2.harness. No client ever continues a reply that stopped at its token limit
(F3): there is no continuation call here at all, and a stop at the limit is returned as it is.

Every request body is checked before it is sent (docs/m2-protocol.md, D8; the values are the
pre-registered ones, which load_config checks configs/m2.yaml against):
- Claude and OpenRouter Auto: only the allow-listed fields (calls.request_fields: model,
  max_tokens, messages, system; calls.auto_request_fields: model, max_tokens, messages,
  plugins), so no temperature, top_p, top_k, thinking, output_config (effort), reasoning or
  tools: each model's default applies (adaptive thinking, effort medium); one user turn (code:
  after the system prompt); max_tokens exactly calls.max_tokens for the endpoint (chat without a
  system prompt, code with it), and never above the model's max_output_tokens when the client
  knows it (configs/models.yaml); header anthropic-version calls.anthropic_version;
- the judge: the pre-registered model, temperature 0, `reasoning: {"effort": "low"}`,
  max_tokens exactly 2000 (F2: OpenRouter's Gemini 4 guide says max_tokens is a total budget that
  includes reasoning, so it is the hard bound), JSON mode, one user turn, nothing else;
- every OpenRouter body: no plugin, web search, tool or `:online` model (check_no_auxiliary, F8).
  OpenRouter does not charge an attempt that errors for its model tokens, but auxiliary services
  may still be billed (ecoroute.m2.billing, OPENROUTER_ERROR_SOURCE); M2 uses none, and the only
  plugin entry allowed is Auto's own `auto-router` model restriction (AUTO_ROUTER_PLUGIN).
  OpenRouter calls are Auto or the judge only.

Responses (D9, D10, D16):
- Anthropic: the answer is the `text` blocks only (a thinking block is never kept); stop_reason
  end_turn, max_tokens or refusal; any other stop -> ClientError("unexpected_stop") with the
  usage. A refusal gives text "" (partial blocks discarded), its stop_details.category as a short
  code and the number of content blocks (billing.anthropic_cost: refusal billing).
- OpenRouter: a 200 that carries `error` (top level, choices[0].error, or finish_reason "error")
  -> ClientError whose http_status is error.code, with metadata.error_type as a short code, the
  usage and the generation id; a code that is missing or outside 400-599 is a hard stop. A
  refusal (finish_reason content_filter, or message.refusal set) gives text "". Only
  message.content is the answer, never reasoning or reasoning_details.
- Errors: every HTTP error carries its status, the provider's error type as a short code and the
  outcome of schema.classify_error (retryable, policy_refusal, hard_stop). x-should-retry false
  -> not retryable; retry-after up to RETRY_AFTER_MAX_S seconds is passed on (retry_after_s) for
  the backoff. A connection never established (ConnectError, ConnectTimeout) -> "connect_error",
  retryable, sent False: nothing reached the provider, so the reservation can be cancelled.
- Timeouts per request: answer calls calls.timeout_s, the judge judge.timeout_s. The real
  transports set SO_KEEPALIVE (D8(e); api/errors "Long requests" suggests TCP keep-alive).

Rule 3: keys stay in the request headers. Errors carry an HTTP status and short codes, never a
message, a key, a prompt or an answer; nothing here logs any text.
"""

from __future__ import annotations

import math
import re
import socket
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from ecoroute.m2.schema import HARD_STOP, PREREGISTERED, RETRYABLE, classify_error

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
# D8: "Anthropic recommends using the latest API version whenever possible"
# (https://platform.claude.com/docs/en/api/versioning, read 2026-12-30). On it, any temperature,
# top_p or top_k "returns a 400 error on every model".
ANTHROPIC_VERSION: str = PREREGISTERED["calls.anthropic_version"]
# D8: the only fields an answer body may hold, and its max_tokens per endpoint.
CLAUDE_FIELDS: tuple[str, ...] = tuple(PREREGISTERED["calls.request_fields"])
AUTO_FIELDS: tuple[str, ...] = tuple(PREREGISTERED["calls.auto_request_fields"])
ANSWER_MAX_TOKENS: dict[str, int] = {
    "chat": PREREGISTERED["calls.max_tokens.chat"],
    "code": PREREGISTERED["calls.max_tokens.code"],
}
# D8(e): per-request timeouts (answer calls, non-streaming; the judge keeps 120 s).
ANSWER_TIMEOUT_S: float = float(PREREGISTERED["calls.timeout_s"])
JUDGE_TIMEOUT_S: float = float(PREREGISTERED["judge.timeout_s"])
JUDGE_MODEL: str = PREREGISTERED["judge.model"]
JUDGE_MAX_TOKENS: int = PREREGISTERED["judge.max_tokens"]
# The judge body (grading.judge_request_body) holds exactly these fields.
JUDGE_FIELDS = ("model", "messages", "temperature", "max_tokens", "reasoning", "response_format")
# Judge temperature 0 (pre-registered, unchanged): Google's "What's new in Gemini Carbon"
# (https://ai.google.dev/gemini-api/docs/whats-new-gemini-4-carbon, read 2026-12-31) says
# "Remove `temperature`, `top_p`, and `top_k` from your requests. If provided, they are
# ignored." OpenRouter forwards a sent value (api_reference/parameters) and lists temperature in
# the model's supported_parameters (/api/v1/models, read 2026-12-31). So temperature 0 is accepted
# but has no effect: it does not make the judge deterministic.
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_GENERATION_URL = "https://openrouter.ai/api/v1/generation"
AUTO_MODEL = "openrouter/auto"
# OpenRouter Auto takes its model restriction as a plugin entry {"id": "auto-router",
# "allowed_models": [...]} (https://openrouter.ai/docs/guides/routing/routers/auto-router). The
# exact request shape is re-read on run day (schema.AUTO_SHAPE_CHECKED blocks paid Auto calls
# until then). It is a routing restriction, not an auxiliary billed service.
AUTO_ROUTER_PLUGIN = "auto-router"
STOP_AT_LIMIT = ("max_tokens", "length")  # Anthropic stop_reason, OpenRouter finish_reason
# D9: the stop reasons an answer may have (Anthropic Messages API); any other is a failed attempt.
ANTHROPIC_STOPS = ("end_turn", "max_tokens", "refusal")
# D9(c): OpenRouter's refusal finish reason (errors-and-debugging, "Content policy").
OPENROUTER_REFUSAL_FINISH = "content_filter"
# Calls retry-after honoured up to this many seconds (D10 "Retries"); a longer wait is not passed.
RETRY_AFTER_MAX_S = 60.0
# D8(e): TCP keep-alive on the real transports (Anthropic api/errors "Long requests").
KEEPALIVE_SOCKET_OPTIONS = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]

# Request fields that would turn on an auxiliary (possibly billed) service or a tool.
_AUX_FIELDS = ("web_search_options", "tools", "tool_choice", "mcp_servers")
_SHORT_CODE = re.compile(r"[a-z][a-z0-9_]{0,39}")
UNRECOGNISED = "unrecognised"  # a provider value that is not a short code (never copied)


class ClientError(Exception):
    """One attempt failed. Only short codes and numbers, never a message or any text (rule 3).

    - kind: short code (http_429, timeout, connect_error, network_error, unexpected_stop,
      error_in_200_bad_code, bad_json, bad_response);
    - http_status: the HTTP status, or for an error inside an OpenRouter 200 body its error.code
      (in_200 True); None when no response came back;
    - retryable: may be retried within its round (classify_error RETRYABLE, and x-should-retry
      is not false), or a timeout / a connection never established;
    - outcome: schema.classify_error of the status and error type (retryable, policy_refusal,
      hard_stop); None for a timeout, a connection error or a reply that is not an error status;
    - error_type: the provider's error.type (Anthropic) or error.metadata.error_type
      (OpenRouter) when it is a short code, "unrecognised" otherwise, None when absent; for
      unexpected_stop, the stop reason;
    - retry_after_s: the retry-after header, when it is 0-60 s;
    - usage, generation_id: what an OpenRouter 200-with-error or an unexpected stop reported;
    - sent: False when the connection was never established (nothing reached the provider)."""

    def __init__(self, kind: str, http_status: int | None = None, retryable: bool = False, *,
                 outcome: str | None = None, error_type: str | None = None,
                 retry_after_s: float | None = None, usage: Any = None,
                 generation_id: str | None = None, sent: bool = True,
                 in_200: bool = False):  # fmt: skip
        super().__init__(kind)
        self.kind = kind
        self.http_status = http_status
        self.retryable = retryable
        self.outcome = outcome
        self.error_type = error_type
        self.retry_after_s = retry_after_s
        self.usage = usage
        self.generation_id = generation_id
        self.sent = sent
        self.in_200 = in_200

    @property
    def hard_stop(self) -> bool:
        """D10(d): the whole run stops (400, 401, 403, 404, every other non-retryable 4xx, and
        an OpenRouter 200-with-error whose code is missing or outside 400-599)."""
        return self.outcome == HARD_STOP

    def __repr__(self) -> str:
        return f"ClientError({self.kind!r}, http_status={self.http_status!r})"


class RequestRefused(ValueError):
    """A request body breaks the protocol's call settings; it is never sent."""


@dataclass(frozen=True)
class Reply:
    """One successful response: the text (kept in memory only), billed usage, how it stopped.

    Anthropic refusals also carry refusal_category (stop_details.category as a short code, None
    for a null category, "unrecognised" when missing or not a code) and output_blocks (the
    number of content blocks, 0 = before any output), which billing.anthropic_cost needs."""

    text: str
    usage: Any
    stop: str | None
    served_model: str | None
    http_status: int
    generation_id: str | None = None
    refusal_category: str | None = None
    output_blocks: int | None = None
    refused: bool = False

    @property
    def stopped_at_limit(self) -> bool:
        return self.stop in STOP_AT_LIMIT


def _short(v: Any) -> str | None:
    """A provider code as a short code: None when absent, the value when it is one, else
    "unrecognised" (never a copy of other text, rule 3)."""
    if v is None:
        return None
    return v if isinstance(v, str) and _SHORT_CODE.fullmatch(v) else UNRECOGNISED


def _classify(provider: str, status: Any, error_type: str | None) -> str:
    """schema.classify_error, with every value it refuses (a status outside 400-599, not an
    integer, ...) turned into a hard stop: no ValueError escapes (review advisory (a))."""
    try:
        return classify_error(provider, status, error_type)
    except ValueError:
        return HARD_STOP


def _retry_after(v: str | None) -> float | None:
    """The retry-after header in seconds, when it is 0-60 s; None otherwise (absent, an HTTP
    date, or longer than RETRY_AFTER_MAX_S)."""
    if v is None:
        return None
    try:
        s = float(v.strip())
    except ValueError:
        return None
    return s if math.isfinite(s) and 0 <= s <= RETRY_AFTER_MAX_S else None


def check_no_auxiliary(body: Mapping[str, Any]) -> None:
    """Refuse an OpenRouter body that asks for a plugin, web search or tool (F8)."""
    if not isinstance(body, Mapping):
        raise RequestRefused("OpenRouter request body must be a mapping")
    for key in _AUX_FIELDS:
        if key in body:
            raise RequestRefused(f"M2 sends no {key}: auxiliary services are not used")
    model = str(body.get("model", ""))
    if model.endswith(":online"):
        raise RequestRefused("M2 sends no :online (web search) model")
    plugins = body.get("plugins")
    if plugins is None:
        return
    if model != AUTO_MODEL or not isinstance(plugins, list) or len(plugins) != 1:
        raise RequestRefused("M2 sends no plugin (only Auto's model restriction)")
    p = plugins[0]
    if not isinstance(p, Mapping) or set(p) != {"id", "allowed_models"}:
        raise RequestRefused("M2 sends no plugin (only Auto's model restriction)")
    if p["id"] != AUTO_ROUTER_PLUGIN or not isinstance(p["allowed_models"], list):
        raise RequestRefused("M2 sends no plugin (only Auto's model restriction)")


def _check_fields(body: Any, allowed: Sequence[str], who: str) -> None:
    """D8: refuse any field outside the allow-list, and a body without model, max_tokens or
    messages. Errors name fields only, never a value (rule 3)."""
    if not isinstance(body, Mapping):
        raise RequestRefused(f"{who} request body must be a mapping")
    extra = sorted(str(k) for k in body if k not in allowed)
    if extra:
        raise RequestRefused(f"{who} calls send only {list(allowed)}; refused: {extra}")
    missing = [k for k in ("model", "max_tokens", "messages") if k not in body]
    if missing:
        raise RequestRefused(f"{who} calls need {missing}")


def _check_max_tokens(
    body: Mapping[str, Any], endpoint: str, limit: int | None, who: str
) -> None:
    """D8: max_tokens is exactly the configured value of the endpoint, and never above the
    model's max_output_tokens (`limit`, when known)."""
    mt, want = body.get("max_tokens"), ANSWER_MAX_TOKENS[endpoint]
    if isinstance(mt, bool) or not isinstance(mt, int) or mt != want:
        raise RequestRefused(f"{who} {endpoint} calls use max_tokens {want} "
                             f"(calls.max_tokens.{endpoint})")  # fmt: skip
    if limit is not None and mt > limit:
        raise RequestRefused(f"{who} max_tokens {mt} is above the model's max_output_tokens "
                             f"{limit}")  # fmt: skip


def real_transport() -> httpx.HTTPTransport:
    """The transport of a real (network) client: TCP keep-alive on (D8(e))."""
    return httpx.HTTPTransport(socket_options=KEEPALIVE_SOCKET_OPTIONS)


def _http_client(transport: httpx.BaseTransport | None, timeout_s: float) -> httpx.Client:
    return httpx.Client(timeout=timeout_s, transport=transport or real_transport())


def _post(client: httpx.Client, url: str, headers: dict, body: dict,
          timeout_s: float) -> httpx.Response:  # fmt: skip
    """Send one request. Only short codes come out of a failure (the httpx exception, which may
    name the URL, is dropped)."""
    try:
        return client.post(url, headers=headers, json=body, timeout=timeout_s)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        # The connection was never established: nothing was sent (calls.retry_on connect_error).
        raise ClientError("connect_error", None, retryable=True, sent=False) from None
    except httpx.TimeoutException:
        raise ClientError("timeout", None, retryable=True) from None
    except httpx.HTTPError:
        # The connection broke after it was made: whether the request was billed is unknown.
        raise ClientError("network_error", None, retryable=False) from None


def _json(r: httpx.Response) -> dict:
    try:
        data = r.json()
    except ValueError:
        raise ClientError("bad_json", r.status_code, outcome=HARD_STOP) from None
    if not isinstance(data, dict):
        raise ClientError("bad_json", r.status_code, outcome=HARD_STOP)
    return data


def _no_retry(r: httpx.Response) -> bool:
    """x-should-retry: false (Anthropic api/errors "Retries"; OpenRouter X-Should-Retry)."""
    return (r.headers.get("x-should-retry") or "").strip().lower() == "false"


def _http_error(provider: str, r: httpx.Response) -> ClientError:
    """An HTTP error response: status, the error type as a short code (never the message), the
    classify_error outcome, x-should-retry and retry-after."""
    status = r.status_code
    try:
        data = r.json()
    except ValueError:
        data = None
    err = data.get("error") if isinstance(data, dict) else None
    raw_type = None
    if isinstance(err, Mapping):
        if provider == "anthropic":  # api/errors: {"type": "error", "error": {"type", ...}}
            raw_type = err.get("type")
        else:  # errors-and-debugging: {"error": {"code", "message", "metadata?": {...}}}
            md = err.get("metadata")
            raw_type = md.get("error_type") if isinstance(md, Mapping) else None
    etype = _short(raw_type)
    outcome = _classify(provider, status, etype)
    retryable = outcome == RETRYABLE and not _no_retry(r)
    ra = _retry_after(r.headers.get("retry-after")) if retryable else None
    return ClientError(f"http_{status}", status, retryable, outcome=outcome, error_type=etype,
                       retry_after_s=ra)  # fmt: skip


def _check_key(key: Any, name: str) -> str:
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"{name} is required")
    # Rule 4: subscription (OAuth) credentials are refused; API keys only.
    if key.startswith("sk-ant-oat"):
        raise ValueError(f"{name}: OAuth subscription tokens are refused, use an API key")
    return key


class AnthropicClient:
    """Anthropic Messages API, one attempt per send().

    `max_output_tokens` (api_id -> configs/models.yaml max_output_tokens), when given, makes
    send() refuse a model it has no limit for and a max_tokens above the model's limit.
    `timeout_s` is each request's timeout (calls.timeout_s)."""

    def __init__(
        self,
        api_key: str,
        *,
        timeout_s: float,
        transport: httpx.BaseTransport | None = None,
        url: str = ANTHROPIC_URL,
        max_output_tokens: Mapping[str, int] | None = None,
    ):
        self._key = _check_key(api_key, "ANTHROPIC_API_KEY")
        self._url = url
        self._limits = None if max_output_tokens is None else dict(max_output_tokens)
        self._timeout = float(timeout_s)
        self._http = _http_client(transport, self._timeout)

    def __repr__(self) -> str:  # never show the key
        return "AnthropicClient()"

    @staticmethod
    def body(api_id: str, prompt: str, max_tokens: int, system: str | None = None) -> dict:
        """The pre-registered call (D8): the user turn only (chat), or the fixed system prompt
        and the task (code), max_tokens as the protocol gives it, and nothing else: no
        temperature, top_p, top_k, thinking or effort field, so each model's documented default
        applies (adaptive thinking, effort medium)."""
        b: dict[str, Any] = {
            "model": api_id,
            "max_tokens": int(max_tokens),
            "messages": [{"role": "user", "content": prompt}],
        }
        if system is not None:
            b["system"] = system
        return b

    @staticmethod
    def check(body: Mapping[str, Any], max_output_tokens: int | None = None) -> None:
        """Refuse a body outside the call settings (D8): a field outside calls.request_fields,
        anything but one user turn, a max_tokens other than the endpoint's configured value
        (code: with the system prompt; chat: without), or above `max_output_tokens`."""
        _check_fields(body, CLAUDE_FIELDS, "Claude")
        if not isinstance(body["model"], str) or not body["model"]:
            raise RequestRefused("Claude calls need a model id")
        msgs = body["messages"]
        one_turn = (isinstance(msgs, list) and len(msgs) == 1 and isinstance(msgs[0], Mapping)
                    and msgs[0].get("role") == "user" and isinstance(msgs[0].get("content"), str))
        if not one_turn:
            raise RequestRefused("Claude calls send one user turn (no continuation)")
        if "system" in body and (not isinstance(body["system"], str) or not body["system"]):
            raise RequestRefused("Claude system prompt must be non-empty text")
        endpoint = "code" if "system" in body else "chat"
        _check_max_tokens(body, endpoint, max_output_tokens, "Claude")

    def send(self, body: dict) -> Reply:
        limit = None
        if self._limits is not None:
            model = body.get("model") if isinstance(body, Mapping) else None
            if model not in self._limits:
                raise RequestRefused("no max_output_tokens is known for this model")
            limit = self._limits[model]
        self.check(body, limit)
        headers = {"x-api-key": self._key, "anthropic-version": ANTHROPIC_VERSION}
        r = _post(self._http, self._url, headers, body, self._timeout)
        if r.status_code >= 300 or r.status_code < 200:
            raise _http_error("anthropic", r)
        return self.parse(_json(r), r.status_code)

    @staticmethod
    def parse(data: Mapping[str, Any], http_status: int = 200) -> Reply:
        """A Message object as a Reply (D9): text blocks only; end_turn, max_tokens or refusal;
        a refusal's partial blocks are discarded (text "")."""
        blocks, usage, stop = data.get("content"), data.get("usage"), data.get("stop_reason")
        if not isinstance(blocks, list):
            raise ClientError("bad_response", http_status, outcome=HARD_STOP, usage=usage)
        model = data.get("model") if isinstance(data.get("model"), str) else None
        if stop not in ANTHROPIC_STOPS:
            # D9: any other stop reason (tool_use, pause_turn, stop_sequence, ...) is a failed
            # attempt; its usage comes along for billing.
            raise ClientError("unexpected_stop", http_status, error_type=_short(stop), usage=usage)
        if stop == "refusal":
            sd = data.get("stop_details")
            # A null category is documented (refusal pricing); a missing stop_details is not, so
            # it is "unrecognised" (billed and flagged by billing.anthropic_cost).
            category = (_short(sd.get("category")) if isinstance(sd, Mapping) and "category" in sd
                        else UNRECOGNISED)  # fmt: skip
            return Reply("", usage, stop, model, http_status, None, category, len(blocks), True)
        text = "".join(b["text"] for b in blocks if isinstance(b, Mapping)
                       and b.get("type") == "text" and isinstance(b.get("text"), str))  # fmt: skip
        return Reply(text, usage, stop, model, http_status, None, None, len(blocks))

    def close(self) -> None:
        self._http.close()


class OpenRouterClient:
    """OpenRouter Chat Completions (Auto and the judge), one attempt per send().

    `timeout_s` is the answer calls' timeout (calls.timeout_s, Auto); `judge_timeout_s` the
    judge's (judge.timeout_s)."""

    def __init__(
        self,
        api_key: str,
        *,
        timeout_s: float,
        judge_timeout_s: float = JUDGE_TIMEOUT_S,
        transport: httpx.BaseTransport | None = None,
        url: str = OPENROUTER_URL,
        generation_url: str = OPENROUTER_GENERATION_URL,
    ):
        self._key = _check_key(api_key, "OPENROUTER_API_KEY")
        self._url = url
        self._gen_url = generation_url
        self._timeout = float(timeout_s)
        self._judge_timeout = float(judge_timeout_s)
        self._http = _http_client(transport, self._timeout)

    def __repr__(self) -> str:
        return "OpenRouterClient()"

    @staticmethod
    def auto_body(
        allowed_models: Sequence[str], prompt: str, max_tokens: int, system: str | None = None
    ) -> dict:
        """OpenRouter Auto restricted to `allowed_models`, with the settings of the Claude calls
        (D8): the same messages and max_tokens, and no temperature, top_p, top_k or reasoning
        field ("When a sampling parameter is absent from your request, OpenRouter omits it
        upstream", https://openrouter.ai/docs/api_reference/parameters, read 2026-12-30)."""
        if not allowed_models or any(not isinstance(m, str) or not m for m in allowed_models):
            raise RequestRefused("OpenRouter Auto needs the confirmed allowed_models slugs")
        msgs = [{"role": "user", "content": prompt}]
        if system is not None:
            msgs.insert(0, {"role": "system", "content": system})
        return {
            "model": AUTO_MODEL,
            "messages": msgs,
            "max_tokens": int(max_tokens),
            "plugins": [{"id": AUTO_ROUTER_PLUGIN, "allowed_models": list(allowed_models)}],
        }

    @staticmethod
    def check_auto(body: Mapping[str, Any]) -> None:
        """Refuse an Auto body outside the call settings (D8): a field outside
        calls.auto_request_fields, no allowed_models restriction, anything but one user turn
        (after the system prompt for code), or a max_tokens other than the endpoint's value."""
        _check_fields(body, AUTO_FIELDS, "Auto")
        plugins = body.get("plugins")
        p = plugins[0] if isinstance(plugins, list) and len(plugins) == 1 else None
        allowed = p.get("allowed_models") if isinstance(p, Mapping) else None
        restricted = (
            isinstance(p, Mapping) and set(p) == {"id", "allowed_models"}
            and p["id"] == AUTO_ROUTER_PLUGIN and isinstance(allowed, list) and bool(allowed)
            and all(isinstance(m, str) and m for m in allowed)
        )  # fmt: skip
        if body["model"] != AUTO_MODEL or not restricted:
            # Rule 2: Auto may only pick from the cleared pool, so the restriction is required.
            raise RequestRefused("Auto calls use openrouter/auto with one auto-router "
                                 "allowed_models restriction")  # fmt: skip
        msgs = body["messages"]
        shaped = isinstance(msgs, list) and all(
            isinstance(m, Mapping) and set(m) == {"role", "content"}
            and isinstance(m["content"], str) for m in msgs
        )  # fmt: skip
        roles = [m["role"] for m in msgs] if shaped else None
        if roles not in (["user"], ["system", "user"]):
            raise RequestRefused("Auto calls send one user turn, after the system prompt for code "
                                 "(no continuation)")  # fmt: skip
        _check_max_tokens(body, "code" if roles[0] == "system" else "chat", None, "Auto")

    @staticmethod
    def check_judge(body: Mapping[str, Any], model: str, max_tokens: int) -> None:
        """The judge body: pre-registered model, temperature 0, reasoning effort low and the
        hard max_tokens 2000 (F2); no field outside JUDGE_FIELDS; when present, messages is one
        user turn and response_format is JSON mode."""
        if not isinstance(body, Mapping):
            raise RequestRefused("judge request body must be a mapping")
        extra = sorted(str(k) for k in body if k not in JUDGE_FIELDS)
        if extra:
            raise RequestRefused(f"judge calls send only {list(JUDGE_FIELDS)}; refused: {extra}")
        t = body.get("temperature")
        if body.get("model") != model or isinstance(t, bool) or t != 0:
            raise RequestRefused("judge calls use the pre-registered model at temperature 0")
        if body.get("reasoning") != {"effort": "low"}:
            raise RequestRefused("judge calls use reasoning effort low")
        mt = body.get("max_tokens")
        if isinstance(mt, bool) or mt != max_tokens or max_tokens != 2000:
            raise RequestRefused("judge max_tokens is 2000, a hard total including reasoning")
        if "messages" in body:
            msgs = body["messages"]
            one_turn = (isinstance(msgs, list) and len(msgs) == 1
                        and isinstance(msgs[0], Mapping) and set(msgs[0]) == {"role", "content"}
                        and msgs[0]["role"] == "user" and isinstance(msgs[0]["content"], str))  # fmt: skip
            if not one_turn:
                raise RequestRefused("judge calls send one user turn (no continuation)")
        if "response_format" in body and body["response_format"] != {"type": "json_object"}:
            raise RequestRefused("judge calls use JSON mode")

    def send(self, body: dict) -> Reply:
        check_no_auxiliary(body)
        model = body.get("model")
        if model == AUTO_MODEL:
            self.check_auto(body)
            timeout = self._timeout
        elif model == JUDGE_MODEL:
            self.check_judge(body, JUDGE_MODEL, JUDGE_MAX_TOKENS)
            if "messages" not in body or "response_format" not in body:
                raise RequestRefused("judge calls need messages and response_format")
            timeout = self._judge_timeout
        else:
            raise RequestRefused("M2 sends OpenRouter only Auto and judge calls")
        headers = {"Authorization": f"Bearer {self._key}"}
        r = _post(self._http, self._url, headers, body, timeout)
        if r.status_code >= 300 or r.status_code < 200:
            raise _http_error("openrouter", r)
        try:
            return self.parse(_json(r), r.status_code)
        except ClientError as e:
            if e.retryable and _no_retry(r):  # X-Should-Retry false also holds for a 200 body
                e.retryable = False
            raise

    @staticmethod
    def parse(data: Mapping[str, Any], http_status: int = 200) -> Reply:
        """A CompletionsResponse as a Reply (D9): an `error` in the body (top level, on the
        choice, or finish_reason "error") raises ClientError; a refusal gives text ""; the
        answer is message.content only."""
        gid = data.get("id") if isinstance(data.get("id"), str) else None
        usage = data.get("usage")
        if data.get("error") is not None:
            raise OpenRouterClient._error_in_200(data["error"], usage, gid)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise ClientError("bad_response", http_status, outcome=HARD_STOP, usage=usage,
                              generation_id=gid)  # fmt: skip
        c0 = choices[0]
        finish = c0.get("finish_reason")
        if c0.get("error") is not None or finish == "error":
            raise OpenRouterClient._error_in_200(c0.get("error"), usage, gid)
        msg = c0.get("message")
        msg = msg if isinstance(msg, Mapping) else {}
        refused = finish == OPENROUTER_REFUSAL_FINISH or msg.get("refusal") not in (None, "")
        content = msg.get("content")  # never reasoning or reasoning_details
        text = "" if refused or not isinstance(content, str) else content
        served = data.get("model") if isinstance(data.get("model"), str) else None
        return Reply(text, usage, finish if isinstance(finish, str) else None, served,
                     http_status, gid, refused=refused)  # fmt: skip

    @staticmethod
    def _error_in_200(err: Any, usage: Any, gid: str | None) -> ClientError:
        """D9(d): the error's code is its status. A code that is missing or outside 400-599 is
        not an error status classify_error knows: a hard stop (review advisory (a))."""
        code = err.get("code") if isinstance(err, Mapping) else None
        md = err.get("metadata") if isinstance(err, Mapping) else None
        etype = _short(md.get("error_type")) if isinstance(md, Mapping) else None
        valid = isinstance(code, int) and not isinstance(code, bool) and 400 <= code <= 599
        if not valid:
            return ClientError("error_in_200_bad_code", 200, False, outcome=HARD_STOP,
                               error_type=etype, usage=usage, generation_id=gid,
                               in_200=True)  # fmt: skip
        outcome = _classify("openrouter", code, etype)
        return ClientError(f"http_{code}", code, outcome == RETRYABLE, outcome=outcome,
                           error_type=etype, usage=usage, generation_id=gid,
                           in_200=True)  # fmt: skip

    def generation_cost(self, generation_id: str) -> float | None:
        """total_cost of one generation from /api/v1/generation (the protocol's cross-check of
        usage.cost), or None if it cannot be read. Free: it is not a model call."""
        try:
            r = self._http.get(self._gen_url, params={"id": generation_id},
                               headers={"Authorization": f"Bearer {self._key}"})  # fmt: skip
            data = r.json() if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None
        d = data.get("data") if isinstance(data, dict) else None
        cost = d.get("total_cost") if isinstance(d, Mapping) else None
        ok = isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost >= 0
        return float(cost) if ok else None

    def close(self) -> None:
        self._http.close()
