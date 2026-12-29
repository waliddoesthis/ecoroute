"""OpenAI-compatible gateway: apps change base_url and use model="ecoroute/auto".

    POST /v1/chat/completions  route, then forward to the chosen provider (streaming works)
    POST /v1/messages          the same in Anthropic's format, for Claude Code (anthropic.py)
    POST /route                decision and explanation only, no model is called
    GET  /v1/models            the models this gateway can route to
    GET  /health               liveness check

Request headers the caller may set:
    X-EcoRoute-Sensitivity   the data's sensitivity label (e.g. "Confidential")
    X-EcoRoute-Min-Level     public / internal / confidential / restricted
    X-EcoRoute-Policy        eco / balanced / quality
    X-EcoRoute-Api           "messages": /route picks only among models /v1/messages can reach

Asking for a specific model instead of ecoroute/auto skips the quality ranking but never
the confidentiality check: an uncleared model is refused with 403.
"""

from __future__ import annotations

import hmac
import logging
from collections.abc import Collection, Mapping
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ecoroute.gateway.anthropic import oauth_token, refuse_no_key, refuse_oauth, register_messages
from ecoroute.gateway.backends import Backend
from ecoroute.gateway.logs import DecisionLog
from ecoroute.routing import NoAllowedModel
from ecoroute.routing.decision import output_tokens

log = logging.getLogger("ecoroute.gateway")
AUTO = "ecoroute/auto"


def _text(content: Any) -> str:
    """Message content as plain text (handles OpenAI's list-of-parts form)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def split_messages(messages: list[Mapping[str, Any]]) -> tuple[str, str]:
    """(last user message, whole conversation). The predictor scores the question being
    asked; the confidentiality check reads everything that will leave the building."""
    texts = [_text(m.get("content")) for m in messages]
    users = [_text(m.get("content")) for m in messages if m.get("role") == "user"]
    return (users[-1] if users else "\n".join(texts)), "\n".join(texts)


def _context(request: Request) -> dict:
    ctx = {}
    if label := request.headers.get("x-ecoroute-sensitivity"):
        ctx["sensitivity_label"] = label
    if level := request.headers.get("x-ecoroute-min-level"):
        ctx["min_level"] = level
    return ctx


def create_app(
    eco,
    backend: Backend,
    messages_backend=None,
    providers: Mapping[str, Mapping[str, Any]] | None = None,
    redact: bool = True,
    pii_on_tools: bool = False,
    decision_log: DecisionLog | None = None,
    caller_keys: bool = False,
    access_keys: Collection[str] = (),
) -> FastAPI:
    """eco: an EcoRoute (or anything with .route(), .router and .catalog) whose catalog is
    already limited to deployable models. With messages_backend (and providers), the
    Anthropic Messages endpoints are added too.

    caller_keys (a gateway hosted for others): OpenAI-format callers send their provider
    keys as X-Provider-Key-<provider> headers (X-Provider-Key-OpenAI: sk-...), and only
    those providers' models are routed to. access_keys: when set,
    every request but /health must carry one, as X-EcoRoute-Key or, for OpenAI-format
    endpoints, as the Authorization bearer token (an OpenAI SDK's api_key).

    Hosted mode is on when caller_keys is set or either backend has caller_keys_only, and
    then applies everywhere: both backends are switched to caller_keys_only (the server's
    keys are never used), Claude.ai subscription tokens are refused with 401, and so is a
    request with no caller key at all, before its prompt is classified or forwarded."""
    app = FastAPI(title="EcoRoute gateway")
    caller_keys = (
        caller_keys
        or bool(getattr(backend, "caller_keys_only", False))
        or bool(getattr(messages_backend, "caller_keys_only", False))
    )
    if caller_keys:
        for b in (backend, messages_backend):
            if hasattr(b, "caller_keys_only"):
                b.caller_keys_only = True
    providers = providers or {}
    allowed_keys = [k for k in access_keys if k]

    if allowed_keys:

        @app.middleware("http")
        async def require_access_key(request: Request, call_next):
            if request.url.path == "/health":
                return await call_next(request)
            given = request.headers.get("x-ecoroute-key", "")
            auth = request.headers.get("authorization", "")
            if (
                not given
                and auth.lower().startswith("bearer ")
                and not request.url.path.startswith("/v1/messages")
            ):
                given = auth[7:]
            if not any(hmac.compare_digest(given.encode(), k.encode()) for k in allowed_keys):
                return JSONResponse({"detail": "missing or wrong X-EcoRoute-Key"}, status_code=401)
            return await call_next(request)

    def caller_provider_keys(request: Request) -> dict[str, str]:
        prefix = "x-provider-key-"
        return {
            k[len(prefix) :]: v
            for k, v in request.headers.items()
            if k.lower().startswith(prefix) and v.strip()
        }

    def keyed_models(request: Request) -> list[str]:
        keys = caller_provider_keys(request)
        # Hosted: only providers the caller pays for. Keyless (self-hosted) models are
        # left out, since they would run on the host's hardware.
        return [m["name"] for m in eco.catalog if m["provider"].lower() in keys]

    by_name = {m["name"]: m for m in eco.catalog}
    messages_pool = None
    if messages_backend is not None:
        messages_pool = register_messages(
            app,
            eco,
            messages_backend,
            providers,
            _context,
            redact=redact,
            pii_on_tools=pii_on_tools,
            decision_log=decision_log,
            caller_keys_only=caller_keys,
        )

    @app.get("/health")
    def health():
        return {"status": "ok", "models": len(by_name)}

    @app.post("/feedback")
    async def feedback(request: Request):
        """How a routed answer went, for retraining (gateway/logs.py)."""
        if decision_log is None:
            raise HTTPException(404, "feedback needs the gateway started with --log-dir")
        try:
            decision_log.feedback(await request.json())
        except (ValueError, AttributeError) as e:
            raise HTTPException(400, str(e)) from e
        return {"ok": True}

    def decide(body: dict, request: Request):
        messages = body.get("messages") or [{"role": "user", "content": body.get("prompt", "")}]
        prompt, conversation = split_messages(messages)
        extra = {}
        if request.headers.get("x-ecoroute-api") == "messages" and messages_pool is not None:
            extra = {
                "models": [m["name"] for m in messages_pool],
                "models_reason": "the models Claude Code's format can reach",
            }
        elif caller_keys:
            extra = {
                "models": keyed_models(request),
                "models_reason": "the providers whose keys you sent (X-Provider-Key-...)",
            }
        try:
            out_tokens, out_source = output_tokens(body)
            return eco.route(
                prompt,
                context=_context(request),
                policy=request.headers.get("x-ecoroute-policy"),
                out_tokens=out_tokens,
                out_source=out_source,
                scan_text=conversation,
                **extra,
            )
        except NoAllowedModel as e:
            raise HTTPException(403, f"no deployed model is cleared for this prompt: {e}") from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/v1/models")
    def models():
        data = [{"id": AUTO, "object": "model", "owned_by": "ecoroute"}]
        data += [
            {"id": n, "object": "model", "owned_by": m["provider"]} for n, m in by_name.items()
        ]
        return {"object": "list", "data": data}

    @app.post("/route")
    async def route(request: Request):
        d = decide(await request.json(), request)
        return JSONResponse(
            {
                "model": d.model,
                "level": str(d.level),
                "difficulty": d.difficulty,
                "below_quality_floor": d.below_floor,
                "explanation": d.steps,
                "candidates": [
                    {
                        "name": c.name,
                        "p_success": c.p_success,
                        "cost_usd": c.cost_usd,
                        "energy_wh": c.energy_wh,
                        "allowed": c.allowed,
                        "qualifies": c.qualifies,
                        "excluded_because": c.excluded_because,
                    }
                    for c in d.candidates
                ],
            },
            headers=d.headers(),
        )

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        if caller_keys:
            # Before the prompt is read: no Claude.ai login, and the caller's own key only.
            incoming = {k.lower(): v for k, v in request.headers.items()}
            if oauth_token(incoming):
                return refuse_oauth()
            if not caller_provider_keys(request):
                return refuse_no_key()
        body = await request.json()
        d = decide(body, request)
        headers = d.headers()
        if decision_log is not None:
            prompt = split_messages(body.get("messages") or [])[0] or body.get("prompt", "")
            headers["X-EcoRoute-Request-Id"] = decision_log.decision(prompt, d, "chat")
        target = body.get("model", AUTO)
        if target not in (AUTO, None, ""):
            if target not in by_name:
                raise HTTPException(404, f"unknown model {target!r}")
            cand = next(c for c in d.candidates if c.name == target)
            if not cand.allowed:
                raise HTTPException(
                    403, f"{target} is not cleared for {d.level} content ({cand.excluded_because})"
                )
            headers["X-EcoRoute-Model"] = target
            headers["X-EcoRoute-Reason"] = (
                f"caller asked for {target}; confidentiality check passed"
            )
        chosen = by_name[headers["X-EcoRoute-Model"]]
        # Headers carry only ASCII-safe text.
        headers = {k: v.encode("ascii", "replace").decode() for k, v in headers.items()}
        log.info("route %s level=%s", chosen["name"], d.level)
        kw = {"keys": caller_provider_keys(request)} if caller_keys else {}
        if body.get("stream"):
            return StreamingResponse(
                backend.stream(chosen, body, **kw), media_type="text/event-stream", headers=headers
            )
        try:
            result = await backend.complete(chosen, body, **kw)
        except Exception as e:
            fallback = _fallback(eco, d, chosen["name"])
            if fallback is None:
                raise HTTPException(502, f"{chosen['name']} failed: {_failure(e)}") from e
            log.warning(
                "%s failed (%s); falling back to %s", chosen["name"], _failure(e), fallback["name"]
            )
            result = await backend.complete(fallback, body, **kw)
            headers["X-EcoRoute-Model"] = fallback["name"]
            headers["X-EcoRoute-Reason"] = (
                f"{chosen['name']} failed; fell back to {fallback['name']}"
            )
        return JSONResponse(result, headers=headers)

    return app


def _failure(e: Exception) -> str:
    """What failed, for a log line or an error message: the exception type and the
    upstream status, never the exception text, which can carry an upstream error body."""
    status = getattr(getattr(e, "response", None), "status_code", None)
    return type(e).__name__ + (f" {status}" if isinstance(status, int) else "")


def _fallback(eco, decision, failed: str):
    """Most likely allowed model other than the one that failed (never an uncleared one)."""
    options = [c for c in decision.candidates if c.allowed and c.name != failed]
    if not options:
        return None
    best = max(options, key=lambda c: c.p_success or 0)
    return next(m for m in eco.catalog if m["name"] == best.name)
