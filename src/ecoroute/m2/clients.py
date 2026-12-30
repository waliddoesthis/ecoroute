"""Milestone 2 HTTP clients: Anthropic Messages (the three Claude models) and OpenRouter Chat
Completions (OpenRouter Auto and the judge). docs/m2-protocol.md, sections 5 and 6.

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
- the judge: the pre-registered model, temperature 0, `reasoning: {"effort": "low"}` and
  max_tokens exactly 2000 (F2: OpenRouter's Gemini 4 guide says max_tokens is a total budget that
  includes reasoning, so it is the hard bound);
- every OpenRouter body: no plugin, web search, tool or `:online` model (check_no_auxiliary, F8).
  OpenRouter does not charge an attempt that errors for its model tokens, but auxiliary services
  may still be billed (ecoroute.m2.billing, OPENROUTER_ERROR_SOURCE); M2 uses none, and the only
  plugin entry allowed is Auto's own `auto-router` model restriction (AUTO_ROUTER_PLUGIN).

Rule 3: keys stay in the request headers. Errors carry an HTTP status and a short code, never a
message, a key, a prompt or an answer; nothing here logs any text.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from ecoroute.m2.schema import PREREGISTERED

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
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_GENERATION_URL = "https://openrouter.ai/api/v1/generation"
AUTO_MODEL = "openrouter/auto"
# OpenRouter Auto takes its model restriction as a plugin entry {"id": "auto-router",
# "allowed_models": [...]} (https://openrouter.ai/docs/guides/routing/routers/auto-router). The
# exact request shape is re-read on run day (schema.AUTO_SHAPE_CHECKED blocks paid Auto calls
# until then). It is a routing restriction, not an auxiliary billed service.
AUTO_ROUTER_PLUGIN = "auto-router"
STOP_AT_LIMIT = ("max_tokens", "length")  # Anthropic stop_reason, OpenRouter finish_reason

# Request fields that would turn on an auxiliary (possibly billed) service or a tool.
_AUX_FIELDS = ("web_search_options", "tools", "tool_choice", "mcp_servers")


class ClientError(Exception):
    """One attempt failed. `kind` is a short code (http_429, timeout, network_error, ...)."""

    def __init__(self, kind: str, http_status: int | None = None, retryable: bool = False):
        super().__init__(kind)
        self.kind = kind
        self.http_status = http_status
        self.retryable = retryable


class RequestRefused(ValueError):
    """A request body breaks the protocol's call settings; it is never sent."""


@dataclass(frozen=True)
class Reply:
    """One successful response: the text (kept in memory only), billed usage, how it stopped."""

    text: str
    usage: Any
    stop: str | None
    served_model: str | None
    http_status: int
    generation_id: str | None = None

    @property
    def stopped_at_limit(self) -> bool:
        return self.stop in STOP_AT_LIMIT


def check_no_auxiliary(body: Mapping[str, Any]) -> None:
    """Refuse an OpenRouter body that asks for a plugin, web search or tool (F8)."""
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


def _post(client: httpx.Client, url: str, headers: dict, body: dict) -> dict:
    try:
        r = client.post(url, headers=headers, json=body)
    except httpx.TimeoutException:
        raise ClientError("timeout", None, retryable=True) from None
    except httpx.HTTPError:
        raise ClientError("network_error", None, retryable=False) from None
    if r.status_code == 429 or r.status_code >= 500:
        raise ClientError(f"http_{r.status_code}", r.status_code, retryable=True)
    if r.status_code >= 400:
        raise ClientError(f"http_{r.status_code}", r.status_code, retryable=False)
    try:
        data = r.json()
    except ValueError:
        raise ClientError("bad_json", r.status_code) from None
    if not isinstance(data, dict):
        raise ClientError("bad_json", r.status_code)
    data["_http_status"] = r.status_code
    return data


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
    send() refuse a model it has no limit for and a max_tokens above the model's limit."""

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
        self._http = httpx.Client(timeout=timeout_s, transport=transport)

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
        data = _post(self._http, self._url, headers, body)
        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise ClientError("bad_response", data["_http_status"])
        text = "".join(
            b.get("text", "") for b in blocks if isinstance(b, Mapping) and b.get("type") == "text"
        )
        return Reply(text, data.get("usage"), data.get("stop_reason"), data.get("model"),
                     data["_http_status"])  # fmt: skip

    def close(self) -> None:
        self._http.close()


class OpenRouterClient:
    """OpenRouter Chat Completions (Auto and the judge), one attempt per send()."""

    def __init__(
        self,
        api_key: str,
        *,
        timeout_s: float,
        transport: httpx.BaseTransport | None = None,
        url: str = OPENROUTER_URL,
        generation_url: str = OPENROUTER_GENERATION_URL,
    ):
        self._key = _check_key(api_key, "OPENROUTER_API_KEY")
        self._url = url
        self._gen_url = generation_url
        self._http = httpx.Client(timeout=timeout_s, transport=transport)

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
        hard max_tokens 2000 (F2)."""
        if body.get("model") != model or body.get("temperature") != 0:
            raise RequestRefused("judge calls use the pre-registered model at temperature 0")
        if body.get("reasoning") != {"effort": "low"}:
            raise RequestRefused("judge calls use reasoning effort low")
        if body.get("max_tokens") != max_tokens or max_tokens != 2000:
            raise RequestRefused("judge max_tokens is 2000, a hard total including reasoning")

    def send(self, body: dict) -> Reply:
        check_no_auxiliary(body)
        if body.get("model") == AUTO_MODEL:
            self.check_auto(body)
        headers = {"Authorization": f"Bearer {self._key}"}
        data = _post(self._http, self._url, headers, body)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise ClientError("bad_response", data["_http_status"])
        msg = choices[0].get("message") or {}
        text = msg.get("content") if isinstance(msg, Mapping) else None
        gid = data.get("id") if isinstance(data.get("id"), str) else None
        return Reply(text if isinstance(text, str) else "", data.get("usage"),
                     choices[0].get("finish_reason"), data.get("model"), data["_http_status"],
                     gid)  # fmt: skip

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
