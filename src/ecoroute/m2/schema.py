"""Milestone 2 config loader and record schema (docs/m2-protocol.md, sections 6 and 9).

load_config() reads configs/m2.yaml, checks that the pre-registered values were not changed
(deviations D8-D16 of 2026-12-30 included) and that the three models exist in the catalog with a
clearance that may receive public prompts and a max_output_tokens the call settings fit in.
run_blockers() lists what still stops a paid stage (OpenRouter ids or Auto request shape not
confirmed, no passing preflight, prices too old, size not chosen). The pass rule (section 10 with
D12 and D14) is verdict(), endpoint_verdict(), overall_verdict() and scenario_verdict().
classify_error() says what one error response means for the run (D10, D16): retried, its item
dropped for every system (a documented content-policy error), or a hard stop.

CallRecord is one attempt of one API call (answer or judge). It stores billed usage, never text:
prompts and answers appear only as sha256 hashes (rule 3). A record with status "ok" and no billed
usage is rejected, so a cost can never be filled in from an estimate.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = 1

# Values fixed by the protocol before any data. Changing one in configs/m2.yaml makes
# load_config() fail: a change needs a dated Deviation in docs/m2-protocol.md and a code change.
PREREGISTERED: dict[str, Any] = {
    "seed": 20261230,
    "models": ["claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6"],
    "always_row": "claude-haiku-5-5",
    "prompt_level": "public",
    "systems.primary": "fixed_router",
    "systems.fixed_router.profile": "balanced",
    "systems.unchanged_router.tau": 0.91,
    "systems.openrouter_auto.model": "openrouter/auto",
    "judge.model": "google/gemini-4-carbon",
    "judge.temperature": 0,
    "judge.reasoning_effort": "low",
    "judge.parse_retries": 1,
    "judge.scale": [1, 10],
    # D8 (2026-12-30, before any data): answer-call settings. No temperature, top_p, top_k,
    # thinking or effort field is sent (calls.temperature and calls.extended_thinking were
    # removed): each model's default applies. Bodies hold only the allow-listed fields.
    "calls.request_fields": ["model", "max_tokens", "messages", "system"],
    "calls.auto_request_fields": ["model", "max_tokens", "messages", "plugins"],
    "calls.thinking": "model_default",
    "calls.effort": "model_default",
    "calls.max_tokens.chat": 16000,
    "calls.max_tokens.code": 21333,
    "calls.anthropic_version": "2026-10-21",
    "calls.timeout_s": 600,
    "judge.timeout_s": 120,
    # D10: what is retried (at most calls.max_retries per round); any other 4xx is a hard stop.
    "calls.retry_on": [408, 409, 429, "5xx", "timeout", "connect_error"],
    "calls.max_retries": 2,
    # D11: the preflight stage gates these stages.
    "preflight.required_for": ["pilot", "tune", "main"],
    # D13: the code dataset (chosen by the user) and its own, new manifest file.
    "datasets.code.name": "mbppplus",
    # D17 (the user's decision, 2026-12-31): the validated code split, in a new file; it
    # supersedes D13's reports/m2/manifest-code.json (kept unchanged).
    "paths.manifest_code": "reports/m2/manifest-code-valid.json",
    # D12 and D14: the pass rule's changes.
    "pass_rule.inconclusive_if_f_star_not_shown_equal": True,
    "pass_rule.unconfirmed_cost_scenarios": ["zero", "worst_case"],
    # D15 (the user's decision): a judge reply that still does not parse after its parse retry
    # is pending, never q = 0 (pass_rule.ungraded_score now applies to no case).
    "judge.unparsed_reply": "pending",
    # D16 (the user's decision): the documented content-policy error of each provider; a match
    # drops the item for every system (classify_error). Anthropic documents none (None), so
    # every 400 and 403 from the Anthropic API stays a hard stop.
    "calls.policy_refusal.anthropic": None,
    "calls.policy_refusal.openrouter": {
        "status": 403,
        "error_types": ["content_policy_violation", "refusal"],
    },
    "split.seed": 20261230,
    "split.pilot": {"chat": 10, "code": 3},
    "split.tuning": {"chat": 60, "code": 20},
    "split.test_order": {"chat": 400, "code": 100},
    "pass_rule.delta": 0.05,
    "pass_rule.cost_ratio_max": 0.75,
    "pass_rule.ci_level": 0.90,
    "pass_rule.bootstrap_resamples": 10000,
    "pass_rule.bootstrap_seed": 20261230,
    "pass_rule.fixed_order": ["claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6"],
    "pass_rule.fallback_f_star": "claude-opus-5-6",
    "pass_rule.primary_endpoint": "chat",
    "pass_rule.ungraded_score": 0.0,
    "mde.factor": 2.487,
    "mde.chat_sd": [0.5, 0.3, 0.25],
    "mde.code_discordant": [0.5, 0.3, 0.2],
    "systems.unchanged_router.profile": "balanced",
    "systems.unchanged_router.artifact": "artifacts/router.pt",
    "systems.unchanged_router.artifact_sha256": (
        "ab4061007be425d25f161450a7b9c4e8bed6be4d5df67a43809694d4decc3226"
    ),
    "judge.max_tokens": 2000,
    # U6: the fix space and tuning objective of the fixed router.
    "fixed_router.tau_grid": {"start": 0.80, "stop": 0.95, "step": 0.01},
    "fixed_router.calibration": ["none", "isotonic", "isotonic_context"],
    "fixed_router.context_features": ["log_prompt_chars", "has_code", "language_fr"],
    "fixed_router.context_ridge_alpha": 1.0,
    "fixed_router.low_spread_s_grid": {"start": 0.02, "stop": 0.10, "step": 0.01},
    "fixed_router.low_spread_off": True,
    "fixed_router.objective_margin": 0.025,
    # U4: dataset filters and overlap thresholds.
    "datasets.chat.name": "allenai/WildChat-1M",
    "datasets.chat.languages": ["en", "fr"],
    "datasets.chat.min_chars": 20,
    "datasets.chat.max_chars": 2000,
    "datasets.chat.first_user_turn_only": True,
    "datasets.chat.drop_toxic": True,
    "datasets.chat.drop_redacted": True,
    "datasets.chat.drop_openai_moderation_flagged": True,
    "datasets.chat.detoxify_toxicity_max": 0.1,
    "datasets.chat.local_keyword_filter": True,
    "datasets.overlap_check.against": ["SPROUT", "BigCodeBench", "RouterArena"],
    "datasets.overlap_check.exact_hash": True,
    "datasets.overlap_check.ngram": 8,
    "datasets.overlap_check.jaccard_max": 0.5,
    "datasets.overlap_check.embed_model": "BAAI/bge-small-en-v1.5",
    "datasets.overlap_check.cosine_max": 0.90,
}

# D8: the only settings `calls` may hold. Anything else (e.g. the removed calls.temperature and
# calls.extended_thinking, or a top_p) is refused, so no config can suggest a sampling or
# thinking setting that the clients never send.
CALLS_KEYS = frozenset({
    "request_fields", "auto_request_fields", "thinking", "effort", "max_tokens",
    "anthropic_version", "retry_on", "max_retries", "policy_refusal", "timeout_s",
    "code_system_prompt",
})  # fmt: skip

# Long pre-registered texts, checked by the sha256 of their UTF-8 bytes (same refusal as above).
PREREGISTERED_SHA256: dict[str, str] = {
    "judge.prompt": "5e2029e6358baae98ae6b2d9347b97f9d5ecc117fa99354ed727b63802a33bf4",
    "calls.code_system_prompt": "19522c64ff25b3982fbac01ead048ac7856ad02c9a9327774009e1ccf028484d",
    # D11: the preflight's fixed prompt and the fixed answer its judge probe grades.
    "preflight.prompt": "d6330a927091d688a2ac18edf29c532cea69e77facaf3c651eb74b32c9ccf93a",
    "preflight.judge_answer": "52ef41715ccdb6865f41ee553803832e5b74566ac31c4587f31ca0995f504f35",
}

STAGES = ("dry-run", "preflight", "pilot", "tune", "main")
# Paid stages that call OpenRouter Auto: the preflight's Auto probe, the pilot and the test split
# (never tuning).
AUTO_STAGES = ("preflight", "pilot", "main")
# Date the OpenRouter Auto request shape (the `auto-router` allowed_models entry, see
# ecoroute.m2.clients) was re-read on https://openrouter.ai/docs/guides/routing/routers/auto-router.
# None until the run-day check (plan task 12): run_blockers lists it for the Auto stages, and
# ecoroute.m2.harness.Harness refuses a paid Auto stage while it is None.
AUTO_SHAPE_CHECKED: str | None = None
# D11: what run_blockers lists for a stage in preflight.required_for until the caller has checked
# that the stage's own --state holds a passing, not invalidated preflight for the current hashes.
PREFLIGHT_BLOCKER = (
    "no passing preflight for the current protocol and config hashes in this stage's --state "
    "(run the preflight stage first; it needs the user's separate approval)"
)
SPLITS = ("preflight", "pilot", "tuning", "test")
ENDPOINTS = ("chat", "code")
ROLES = ("answer", "judge")
PROVIDERS = ("anthropic", "openrouter")
STATUSES = ("ok", "timeout_unconfirmed", "error")
USAGE_SOURCES = {"anthropic": "anthropic.usage", "openrouter": "openrouter.usage"}
GRADERS = ("judge", "tests", "ungraded")
OUTCOMES = ("PASS", "FAIL", "INCONCLUSIVE")

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class ConfigError(ValueError):
    """configs/m2.yaml is invalid, or the run is not allowed yet."""


class RecordError(ValueError):
    """A record does not follow the schema."""


def _get(cfg: dict, dotted: str) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"configs/m2.yaml: missing {dotted}")
        node = node[part]
    return node


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
    return a == b


def load_config(path: str | Path = "configs/m2.yaml", catalog: str | Path | None = None) -> dict:
    """Read and check configs/m2.yaml. `catalog` overrides the config's catalog path."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ConfigError(f"{path}: not a mapping")
    for key, want in PREREGISTERED.items():
        got = _get(cfg, key)
        if not _same(got, want):
            raise ConfigError(f"{path}: {key} is pre-registered as {want!r}, found {got!r}")
    for key, want in PREREGISTERED_SHA256.items():
        got = _get(cfg, key)
        digest = hashlib.sha256(got.encode("utf-8")).hexdigest() if isinstance(got, str) else None
        if digest != want:
            raise ConfigError(f"{path}: {key} is pre-registered (sha256 {want}); the text changed")
    extra = sorted(set(cfg["calls"]) - CALLS_KEYS)
    if extra:
        raise ConfigError(f"{path}: calls has unknown setting(s) {extra} (D8: no sampling, "
                          "thinking or effort setting is sent)")  # fmt: skip
    if set(cfg["calls"]["policy_refusal"]) != set(PROVIDERS):
        raise ConfigError(f"{path}: calls.policy_refusal needs exactly one entry per provider "
                          f"{list(PROVIDERS)} (D16)")  # fmt: skip

    cat_path = Path(catalog) if catalog is not None else path.parent.parent / cfg["catalog"]
    cat = yaml.safe_load(Path(cat_path).read_text(encoding="utf-8"))
    levels = list(cat["levels"])
    need = levels.index(cfg["prompt_level"])
    entries = {m["name"]: m for m in cat["models"]}
    for name in cfg["models"]:
        m = entries.get(name)
        if m is None:
            raise ConfigError(f"model {name} is not in {cat_path}")
        if m.get("enabled") is False:
            raise ConfigError(f"model {name} is disabled in {cat_path}")
        if m.get("provider") != "anthropic" or not m.get("api_id"):
            raise ConfigError(f"model {name} needs provider anthropic and an api_id")
        if m.get("clearance") not in levels or levels.index(m["clearance"]) < need:
            raise ConfigError(f"model {name} is not cleared for {cfg['prompt_level']} prompts")
        if not m.get("prices_checked"):
            raise ConfigError(f"model {name} has no prices_checked date")
        # D8: max_tokens covers thinking and text, and may not pass the model's max output.
        limit = m.get("max_output_tokens")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ConfigError(f"model {name} needs max_output_tokens (an integer >= 1)")
        if not m.get("max_output_tokens_source") or not m.get("max_output_tokens_checked"):
            raise ConfigError(f"model {name}: max_output_tokens needs its source and date")
        for ep, mt in cfg["calls"]["max_tokens"].items():
            if mt > limit:
                raise ConfigError(
                    f"calls.max_tokens.{ep} = {mt} is above {name}'s max_output_tokens {limit}"
                )
    if cfg["always_row"] not in cfg["models"]:
        raise ConfigError("always_row must be one of models")
    auto = cfg["systems"]["openrouter_auto"]["allowed_models"]
    if len(auto) != len(cfg["models"]):
        raise ConfigError("openrouter_auto.allowed_models needs one slug per model")
    code = cfg["datasets"]["code"]
    if code["name"] is not None and code["name"] not in code["choices"]:
        raise ConfigError(f"datasets.code.name must be one of {sorted(code['choices'])} or null")
    size = cfg["split"]["size"]
    if size is not None and str(size) not in cfg["split"]["sizes"]:
        raise ConfigError(f"split.size must be one of {sorted(cfg['split']['sizes'])} or null")
    cfg["_catalog_entries"] = {n: entries[n] for n in cfg["models"]}
    return cfg


def run_blockers(
    cfg: dict, stage: str, today: dt.date | None = None, *, preflight_passed: bool = False
) -> list[str]:
    """What still stops `stage`. An empty list means the config allows it.

    The preflight stage needs the Auto slugs, the Auto request-shape check and fresh prices; it
    uses no dataset item. Every stage in preflight.required_for (pilot, tune, main) also needs a
    passing preflight (D11): pass preflight_passed=True only after checking that the stage's own
    --state holds a passing, not invalidated preflight for the current hashes; otherwise
    PREFLIGHT_BLOCKER is listed."""
    if stage not in STAGES:
        raise ConfigError(f"unknown stage {stage!r}; expected one of {STAGES}")
    if stage == "dry-run":
        return []
    out = []
    if stage != "preflight" and cfg["datasets"]["code"]["name"] is None:
        out.append("datasets.code.name is not set (pre-registered as mbppplus, D13)")
    if stage in AUTO_STAGES and None in cfg["systems"]["openrouter_auto"]["allowed_models"]:
        out.append("systems.openrouter_auto.allowed_models: OpenRouter slugs not confirmed")
    if stage in AUTO_STAGES and AUTO_SHAPE_CHECKED is None:
        out.append("OpenRouter Auto request shape (allowed_models) not re-read on run day")
    if stage in cfg["preflight"]["required_for"] and not preflight_passed:
        out.append(PREFLIGHT_BLOCKER)
    if stage == "main" and cfg["split"]["size"] is None:
        out.append("split.size is not set: chosen by the user after the pilot")
    today = today or dt.date.today()
    limit = cfg["max_price_age_days"]
    for name, m in cfg["_catalog_entries"].items():
        checked = dt.date.fromisoformat(str(m["prices_checked"]))
        if (today - checked).days > limit:
            out.append(f"{name}: prices checked {checked}, older than {limit} days")
    return out


def require_run_ready(
    cfg: dict, stage: str, today: dt.date | None = None, *, preflight_passed: bool = False
) -> None:
    blockers = run_blockers(cfg, stage, today, preflight_passed=preflight_passed)
    if blockers:
        raise ConfigError("run refused: " + "; ".join(blockers))


# ---------------------------------------------------------------- pass rule (protocol section 10)

Interval = tuple[float, float]


def _interval(name: str, ci: Any) -> Interval:
    lo, hi = ci
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError(f"{name}: bad interval {ci!r}")
    return float(lo), float(hi)


def select_reference(
    d_ci: dict[str, Interval],
    fixed_order: list[str] | tuple[str, ...] = tuple(PREREGISTERED["pass_rule.fixed_order"]),
    delta: float = PREREGISTERED["pass_rule.delta"],
    fallback: str = PREREGISTERED["pass_rule.fallback_f_star"],
) -> str:
    """F*: the cheapest fixed model NOT shown worse than E, i.e. lower(D_F) <= +delta, where
    D_F = mean(q_E - q_F). If every fixed model is shown worse than E by more than delta, F* is
    `fallback`, the highest-quality fixed model. `fixed_order` is cheapest first."""
    for name in fixed_order:
        lo, _ = _interval(f"D_{name}", d_ci[name])
        if lo <= delta:
            return name
    return fallback


def verdict(
    d_ci: Interval,
    r_ci: Interval,
    delta: float = PREREGISTERED["pass_rule.delta"],
    cost_ratio_max: float = PREREGISTERED["pass_rule.cost_ratio_max"],
    inconclusive_if_not_shown_equal: bool = PREREGISTERED[
        "pass_rule.inconclusive_if_f_star_not_shown_equal"
    ],
) -> str:
    """One endpoint's outcome against F*, from the 90% CIs of D_F* and R_F*.

    PASS iff lower(D) >= -delta and upper(R) <= cost_ratio_max. FAIL iff upper(D) < -delta (a
    quality FAIL) or lower(R) > cost_ratio_max (a cost FAIL). D12: a FAIL becomes INCONCLUSIVE
    when F* is not shown equal, lower(D) <= +delta < upper(D). A quality FAIL never meets that
    condition (upper(D) < -delta), so only a cost FAIL can change; PASS is unchanged.
    INCONCLUSIVE otherwise."""
    d_lo, d_hi = _interval("D_F*", d_ci)
    r_lo, r_hi = _interval("R_F*", r_ci)
    if d_lo >= -delta and r_hi <= cost_ratio_max:
        return "PASS"
    if d_hi < -delta:
        return "FAIL"
    if r_lo > cost_ratio_max:
        if inconclusive_if_not_shown_equal and d_lo <= delta < d_hi:
            return "INCONCLUSIVE"
        return "FAIL"
    return "INCONCLUSIVE"


def endpoint_verdict(
    d_ci: dict[str, Interval],
    r_ci: dict[str, Interval],
    fixed_order: list[str] | tuple[str, ...] = tuple(PREREGISTERED["pass_rule.fixed_order"]),
    delta: float = PREREGISTERED["pass_rule.delta"],
    cost_ratio_max: float = PREREGISTERED["pass_rule.cost_ratio_max"],
    fallback: str = PREREGISTERED["pass_rule.fallback_f_star"],
    inconclusive_if_not_shown_equal: bool = PREREGISTERED[
        "pass_rule.inconclusive_if_f_star_not_shown_equal"
    ],
) -> tuple[str, str]:
    """(F*, outcome) for one endpoint, from the CIs of D_F and R_F for every fixed model.

    Both dicts must have exactly the models of `fixed_order` as keys, and `fallback` must be one of
    them: a missing or unknown model raises instead of silently changing F*. The fallback F*
    (every fixed model shown worse, lower(D) > +delta) never meets the D12 condition."""
    order = list(fixed_order)
    if not order or len(set(order)) != len(order):
        raise ValueError(f"fixed_order must be non-empty and without repeats: {order!r}")
    if fallback not in order:
        raise ValueError(f"fallback {fallback!r} is not in fixed_order")
    for name, ci in (("d_ci", d_ci), ("r_ci", r_ci)):
        if not isinstance(ci, dict) or set(ci) != set(order):
            got = sorted(ci) if isinstance(ci, dict) else type(ci).__name__
            raise ValueError(f"{name} must have exactly the fixed models {order!r}, got {got!r}")
    f_star = select_reference(d_ci, fixed_order, delta, fallback)
    out = verdict(d_ci[f_star], r_ci[f_star], delta, cost_ratio_max,
                  inconclusive_if_not_shown_equal)  # fmt: skip
    return f_star, out


def overall_verdict(chat: str, code: str) -> str:
    """Chat is primary; code can only block a pass by failing. Each input must be one of
    OUTCOMES: anything else raises instead of becoming INCONCLUSIVE."""
    for name, v in (("chat", chat), ("code", code)):
        if not isinstance(v, str) or v not in OUTCOMES:
            raise ValueError(f"{name} outcome must be one of {OUTCOMES}, got {v!r}")
    if chat == "FAIL" or code == "FAIL":
        return "FAIL"
    if chat == "PASS":
        return "PASS"
    return "INCONCLUSIVE"


COST_SCENARIOS: tuple[str, ...] = tuple(PREREGISTERED["pass_rule.unconfirmed_cost_scenarios"])


def scenario_verdict(by_scenario: dict[str, str]) -> str:
    """D14: one verdict from the same analysis run once per cost scenario (`zero`: every
    unconfirmed attempt at $0; `worst_case`: at its reserved worst case). The verdict is kept
    only if both scenarios give it, else INCONCLUSIVE. Use it for each endpoint's outcome and,
    separately, for the overall verdict (each scenario's overall_verdict of its own endpoint
    outcomes). The keys must be exactly COST_SCENARIOS and each value one of OUTCOMES."""
    if not isinstance(by_scenario, dict) or set(by_scenario) != set(COST_SCENARIOS):
        got = sorted(by_scenario) if isinstance(by_scenario, dict) else type(by_scenario).__name__
        raise ValueError(f"need one outcome per cost scenario {COST_SCENARIOS}, got {got!r}")
    for name, v in by_scenario.items():
        if not isinstance(v, str) or v not in OUTCOMES:
            raise ValueError(f"{name} outcome must be one of {OUTCOMES}, got {v!r}")
    outcomes = {by_scenario[s] for s in COST_SCENARIOS}
    return outcomes.pop() if len(outcomes) == 1 else "INCONCLUSIVE"


# ---------------------------------------------------------------- error responses (D10, D16)

RETRYABLE, POLICY_REFUSAL, HARD_STOP = "retryable", "policy_refusal", "hard_stop"
ERROR_CLASSES = (RETRYABLE, POLICY_REFUSAL, HARD_STOP)
# D16: the documented content-policy error of each provider (None: the provider documents none).
POLICY_REFUSAL_RULES: dict[str, dict[str, Any] | None] = {
    p: PREREGISTERED[f"calls.policy_refusal.{p}"] for p in PROVIDERS
}
_RETRY_STATUSES = frozenset(s for s in PREREGISTERED["calls.retry_on"] if isinstance(s, int))
_RETRY_5XX = "5xx" in PREREGISTERED["calls.retry_on"]


def classify_error(provider: str, status: int, error_type: str | None = None) -> str:
    """D10 and D16: what one error response means for the run, from its status and its
    documented error type only (never its message).

    `status` is the HTTP status or, for an error inside an OpenRouter 200 body (top level or
    choices[0].error, D9(d)), that error's `code`. `error_type` is OpenRouter's
    `error.metadata.error_type` (None when the body has none); Anthropic documents no type or code
    that marks a policy rejection, so there it never changes the outcome. Returns
    - RETRYABLE: a status in calls.retry_on (408, 409, 429, 5xx). Retried within its round unless
      the response says x-should-retry false; still failing after its round, the request is
      pending until a resume (D10(a), (b));
    - POLICY_REFUSAL: the provider's documented content-policy error (calls.policy_refusal; only
      OpenRouter has one: 403 with error_type content_policy_violation or refusal). The item is
      dropped for every system in its split (D16);
    - HARD_STOP: every other 4xx, 400, 401, 403 and 404 included. The whole run stops (D10(d)).
    Raises ValueError for an unknown provider, a status outside 400-599 (not an error response)
    or an error_type that is not a string."""
    if provider not in PROVIDERS:
        raise ValueError(f"provider must be one of {PROVIDERS}, got {provider!r}")
    if isinstance(status, bool) or not isinstance(status, int) or not 400 <= status <= 599:
        raise ValueError(f"status must be an HTTP error status (400-599), got {status!r}")
    if error_type is not None and not isinstance(error_type, str):
        raise ValueError(f"error_type must be a string or None, got {type(error_type).__name__}")
    if status in _RETRY_STATUSES or (_RETRY_5XX and status >= 500):
        return RETRYABLE
    rule = POLICY_REFUSAL_RULES[provider]
    if rule is not None and status == rule["status"] and error_type in rule["error_types"]:
        return POLICY_REFUSAL
    return HARD_STOP


# ---------------------------------------------------------------- records


def _nonneg_int(name: str, v: Any) -> None:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise RecordError(f"{name} must be a non-negative integer")


def _nonneg_num(name: str, v: Any) -> None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        raise RecordError(f"{name} must be a non-negative finite number")


def _hex64(name: str, v: Any) -> None:
    if not isinstance(v, str) or not _HEX64.match(v):
        raise RecordError(f"{name} must be a lowercase sha256 hex digest")


def _date(name: str, v: Any) -> None:
    try:
        dt.date.fromisoformat(v)
    except (TypeError, ValueError):
        raise RecordError(f"{name} must be an ISO date (YYYY-MM-DD)") from None


def _choice(name: str, v: Any, allowed: tuple[str, ...]) -> None:
    if v not in allowed:
        raise RecordError(f"{name} must be one of {allowed}")


def _text(name: str, v: Any) -> None:
    if not isinstance(v, str) or not v.strip():
        raise RecordError(f"{name} must be a non-empty string")


def _strict(cls, data: dict) -> None:
    if not isinstance(data, dict):
        raise RecordError(f"{cls.__name__} must be a mapping")
    known = {f.name for f in fields(cls)}
    extra = set(data) - known
    if extra:
        # Also what stops prompt or answer text from being stored in a record.
        raise RecordError(f"{cls.__name__}: unknown field(s) {sorted(extra)}")


@dataclass(frozen=True)
class Usage:
    """Billed usage, copied from the provider's response (never estimated)."""

    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int = 0
    cache_creation_5m_input_tokens: int = 0
    cache_creation_1h_input_tokens: int = 0
    reasoning_tokens: int = 0

    def __post_init__(self) -> None:
        for f in fields(self):
            _nonneg_int(f"usage.{f.name}", getattr(self, f.name))

    @classmethod
    def from_dict(cls, data: dict) -> Usage:
        _strict(cls, data)
        for req in ("input_tokens", "output_tokens"):
            if req not in data:
                raise RecordError(f"usage.{req} is required")
        return cls(**data)


@dataclass(frozen=True)
class CallRecord:
    """One attempt of one API call. Each retry is a new record with attempt + 1."""

    run_id: str
    call_id: str  # stable across resumes: same item, model, role and attempt -> same id
    item_id: str
    item_sha256: str  # sha256 of the exact prompt text sent (UTF-8)
    split: str
    endpoint: str
    role: str  # answer | judge
    provider: str  # anthropic | openrouter
    model: str  # requested: catalog name, openrouter/auto, or the judge's id
    attempt: int  # 1 + earlier attempts; 1 + calls.max_retries per round, later rounds go on (D10)
    status: str  # ok | timeout_unconfirmed | error
    started_at: str  # ISO 8601 timestamp, UTC
    prices_checked: str  # date the prices used for cost_usd were read from the official page
    worst_case_usd: float  # what the spending guard reserved for this attempt
    usage: Usage | None = None
    usage_source: str | None = None  # anthropic.usage | openrouter.usage
    cost_usd: float | None = None  # billed usage x prices (None while unconfirmed)
    provider_cost_usd: float | None = None  # OpenRouter usage.cost, kept for the cross-check
    served_model: str | None = None  # OpenRouter: the response's `model` attribute
    answer_sha256: str | None = None  # answer calls with status ok
    target_call_id: str | None = None  # judge calls: the answer call being graded
    http_status: int | None = None
    error_kind: str | None = None  # short code only (e.g. "http_429", "timeout"), never a message
    latency_s: float | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise RecordError(f"schema_version must be {SCHEMA_VERSION}")
        for name in ("run_id", "call_id", "item_id", "model", "started_at"):
            _text(name, getattr(self, name))
        _hex64("item_sha256", self.item_sha256)
        _choice("split", self.split, SPLITS)
        _choice("endpoint", self.endpoint, ENDPOINTS)
        _choice("role", self.role, ROLES)
        _choice("provider", self.provider, PROVIDERS)
        _choice("status", self.status, STATUSES)
        _date("prices_checked", self.prices_checked)
        _nonneg_num("worst_case_usd", self.worst_case_usd)
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, int) or self.attempt < 1:
            raise RecordError("attempt must be an integer >= 1")
        if self.usage is not None and not isinstance(self.usage, Usage):
            raise RecordError("usage must be a Usage")
        for name in ("cost_usd", "provider_cost_usd", "latency_s"):
            if getattr(self, name) is not None:
                _nonneg_num(name, getattr(self, name))
        if self.answer_sha256 is not None:
            _hex64("answer_sha256", self.answer_sha256)
        if self.error_kind is not None and not re.fullmatch(r"[a-z0-9_]{1,40}", self.error_kind):
            raise RecordError("error_kind must be a short code like http_429 (no message text)")
        if self.role == "judge" and not self.target_call_id:
            raise RecordError("judge records need target_call_id")
        if self.role == "judge" and self.endpoint != "chat":
            raise RecordError("only chat answers are graded by the judge")

        billed = self.usage is not None
        if billed:
            if self.usage_source != USAGE_SOURCES[self.provider]:
                raise RecordError(
                    f"usage_source must be {USAGE_SOURCES[self.provider]!r} for {self.provider}"
                )
            if self.cost_usd is None:
                raise RecordError("billed usage needs cost_usd (usage x prices)")
        elif self.usage_source is not None or self.cost_usd is not None:
            raise RecordError("usage_source and cost_usd need billed usage")

        if self.status == "ok":
            if not billed:
                raise RecordError("status ok needs billed usage from the provider response")
            if self.provider == "openrouter" and self.provider_cost_usd is None:
                raise RecordError("OpenRouter records need provider_cost_usd (usage.cost)")
            if self.role == "answer" and self.answer_sha256 is None:
                raise RecordError("answer records with status ok need answer_sha256")
            if self.model == "openrouter/auto" and not self.served_model:
                raise RecordError("OpenRouter Auto records need served_model")
        elif self.status == "timeout_unconfirmed":
            if billed:
                raise RecordError("timeout_unconfirmed has no usage (held at worst_case_usd)")
        elif self.http_status is None and self.error_kind is None:
            raise RecordError("error records need http_status or error_kind")

    @property
    def counted_usd(self) -> float:
        """What the run counts for this attempt: billed cost, or the worst case if unconfirmed."""
        if self.status == "timeout_unconfirmed":
            return float(self.worst_case_usd)
        return float(self.cost_usd or 0.0)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> CallRecord:
        _strict(cls, data)
        data = dict(data)
        if data.get("usage") is not None:
            data["usage"] = Usage.from_dict(data["usage"])
        try:
            return cls(**data)
        except TypeError as e:  # a required field is missing
            raise RecordError(f"CallRecord: {e}") from None


@dataclass(frozen=True)
class ScoreRecord:
    """Quality q in [0, 1] of one system's answer to one item."""

    run_id: str
    item_id: str
    split: str
    endpoint: str
    model: str  # the answering model, or openrouter/auto
    grader: str  # judge | tests | ungraded (D15: the protocol reads ungraded as pending, never 0)
    score: float | None  # None only when ungraded
    raw_score: int | None = None  # judge: 1-10
    judge_call_id: str | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise RecordError(f"schema_version must be {SCHEMA_VERSION}")
        for name in ("run_id", "item_id", "model"):
            _text(name, getattr(self, name))
        _choice("split", self.split, SPLITS)
        _choice("endpoint", self.endpoint, ENDPOINTS)
        _choice("grader", self.grader, GRADERS)
        if self.grader == "ungraded":
            if self.score is not None or self.raw_score is not None:
                raise RecordError("ungraded records have no score")
            return
        _nonneg_num("score", self.score)
        if self.score > 1:
            raise RecordError("score must be in [0, 1]")
        if self.grader == "judge":
            if self.endpoint != "chat" or not self.judge_call_id:
                raise RecordError("judge scores are for chat and need judge_call_id")
            r = self.raw_score
            if isinstance(r, bool) or not isinstance(r, int) or not 1 <= r <= 10:
                raise RecordError("raw_score must be an integer 1-10")
            if not math.isclose(self.score, (r - 1) / 9, abs_tol=1e-9):
                raise RecordError("score must be (raw_score - 1) / 9")
        else:
            if self.endpoint != "code" or self.score not in (0, 1):
                raise RecordError("test scores are pass@1 (0 or 1) on code items")

    @property
    def q(self) -> float:
        return 0.0 if self.score is None else float(self.score)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ScoreRecord:
        _strict(cls, data)
        try:
            return cls(**data)
        except TypeError as e:
            raise RecordError(f"ScoreRecord: {e}") from None
