"""The routing decision and its explanation (Graph A in the design doc).

The decision is a short path through fixed steps, and each step's outcome is kept so the
explanation is the decision itself, not a story told afterwards:

1. Confidentiality: classify the prompt; drop models without enough clearance (hard rule).
2. Quality floor: keep allowed models whose predicted P(correct) >= tau.
3. Cost and energy: among those, take the lowest cost + lambda_energy * energy.
   If none reaches tau, take the allowed model most likely to succeed, or the cheapest
   one within the profile's fallback margin of it.
4. Switching (a conversation already warm on a model): stay on the warm model unless the
   expected saving of moving beats the cost of moving (see Router._switch). Staying only
   picks among the models step 2 or 3 accepted, after the clearance rule.

P(correct) per model comes from a predictor; this module does not care which one.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from ecoroute.confidentiality import Classification, Detector, Level
from ecoroute.routing.pricing import (
    CACHE_TTL_SECONDS,
    TOKENIZER_BASIS,
    RequestCost,
    RequestTokens,
    model_tokens,
    request_cost,
    scale_tokens,
    tokenizer_note,
)


class NoAllowedModel(RuntimeError):
    """No model in the catalog is cleared for this prompt; the request must not be sent."""


@dataclass(frozen=True)
class Policy:
    tau: float  # quality floor on predicted P(correct)
    lambda_energy: float  # USD charged per Wh when ranking, to favour efficient models
    # When no model reaches tau, models whose P is within this of the most likely one
    # count as equally good and the cheapest is taken. The predictor rarely separates
    # models by a few points on prompts it finds hard (coding prompts sit at P 0.69-0.74
    # for every model), so paying the top price for a 0.03 edge mostly buys nothing.
    fallback_margin: float = 0.0

    @classmethod
    def parse(cls, value: str | Policy, profiles: Mapping[str, Policy] | None = None) -> Policy:
        if isinstance(value, Policy):
            return value
        profiles = PROFILES if profiles is None else profiles
        try:
            return profiles[value]
        except KeyError:
            raise ValueError(f"unknown policy profile {value!r}; use {sorted(profiles)}") from None


# These taus are fallbacks: a trained router stores the tau that each profile's accuracy
# target needs on held-out data (see tuned_profiles), and those replace them.
# lambda_energy prices energy in the ranking. balanced uses about $0.25 per kWh, roughly
# electricity plus the social cost of its carbon (about $0.2/kg CO2 at 0.4 kg/kWh); eco
# weighs energy ten times more; quality ignores it.
PROFILES = {
    "eco": Policy(tau=0.6, lambda_energy=0.0025),
    "balanced": Policy(tau=0.7, lambda_energy=0.00025),
    "quality": Policy(tau=0.85, lambda_energy=0.0),
}


# Accuracy each profile may give up against always using the most accurate model.
PROFILE_TOLERANCE = {"eco": 0.03, "balanced": 0.01, "quality": 0.0}


def tuned_profiles(
    taus: Mapping[str, float] | None, margins: Mapping[str, float] | None = None
) -> dict[str, Policy]:
    """PROFILES with tau (and fallback margin) replaced by the values a trained router
    measured for them.

    A stricter profile never gets a lower floor than a looser one (eco <= balanced <=
    quality), even when only some taus were measured.
    """
    taus, margins = taus or {}, margins or {}
    out, floor = {}, 0.0
    for name in PROFILE_TOLERANCE:
        floor = max(floor, taus.get(name, PROFILES[name].tau))
        margin = margins.get(name, PROFILES[name].fallback_margin)
        out[name] = replace(PROFILES[name], tau=floor, fallback_margin=margin)
    return out


@dataclass
class Candidate:
    name: str
    p_success: float | None
    cost_usd: float
    energy_wh: float
    energy_estimated: bool
    allowed: bool
    qualifies: bool = False
    excluded_because: str | None = None
    # The token-price part of cost_usd, with what it rests on (pricing.RequestCost).
    cost: RequestCost | None = None
    # The input tokens this model was priced on: the request's, with the part of the cached
    # prefix probably warm in this model's cache moved from cache writes to cache reads.
    # Estimates stay on the Haiku 4.5 basis here; the price counts them as the model's own
    # tokens (pricing.model_tokens).
    tokens: RequestTokens | None = None
    # Cache reads assumed because this model's cache is probably warm (an estimate, basis
    # tokens).
    warm_reads: int = 0
    # Output tokens this model was priced on, in its own tokens (the assumed default
    # answer length scaled by its tokenizer ratio; a max_tokens limit as given).
    out_tokens: int | None = None

    def score(self, policy: Policy) -> float:
        return self.cost_usd + policy.lambda_energy * self.energy_wh


@dataclass(frozen=True)
class SwitchCheck:
    """The switching rule's numbers for one turn (USD, estimates; see Router._switch).

    current: the model whose cache is probably warm for this conversation; target: the
    model the choice would move to. saving: expected saving over `turns` turns on target;
    move: cost of moving, target's cache write (write) plus the expected cost of the
    return to current: at p_soon, within current's cache lifetime, rewriting what follows
    its first breakpoint (ret_soon); at p_return - p_soon, later, a cold rewrite (ret).
    stayed: the rule kept current. forced: why the move was made whatever it costs
    ("clearance" or "quality"). run: earlier turns in a row, newest first, that accepted
    target; away / seen: earlier turns that did not accept target, of those looked at.
    window: turns on target after which a return still finds current warm, from
    gap_seconds a turn (observed, or SWITCH_TURN_SECONDS assumed), age_seconds since
    current's cache was last read or written (observed, or one gap assumed) and the
    cache ttl."""

    current: str
    target: str
    stayed: bool
    forced: str | None = None
    saving: float = 0.0
    move: float = 0.0
    write: float = 0.0
    ret: float = 0.0
    p_return: float = 0.0
    turns: float = 0.0
    away: int = 0
    seen: int = 0
    run: int = 0
    p_soon: float = 0.0
    ret_soon: float = 0.0
    window: int = 0
    gap_seconds: float = 0.0
    gap_observed: bool = False
    ttl: str = "5m"
    age_seconds: float = 0.0
    age_observed: bool = False


@dataclass
class Decision:
    model: str
    level: Level
    difficulty: float | None
    policy: Policy
    candidates: list[Candidate]
    confidentiality: Classification
    steps: list[str] = field(default_factory=list)
    below_floor: bool = False
    # Milliseconds per stage of the decision, filled in by EcoRoute.route().
    timings_ms: dict[str, float] = field(default_factory=dict)
    # The models this request accepted (cleared, and meeting the quality bar or in the
    # below-floor fallback set): names only, kept as the conversation's history.
    acceptable: tuple[str, ...] = ()
    # The switching rule's numbers, when the conversation was warm on another model.
    switch: SwitchCheck | None = None

    @property
    def chosen(self) -> Candidate:
        return next(c for c in self.candidates if c.name == self.model)

    def explain(self) -> str:
        return "\n".join(f"{i}. {s}" for i, s in enumerate(self.steps, 1))

    def headers(self) -> dict[str, str]:
        """Response headers the gateway attaches (see docs, section 2c)."""
        h = {
            "X-EcoRoute-Model": self.model,
            "X-EcoRoute-Level": str(self.level),
            "X-EcoRoute-Reason": self.steps[-1] if self.steps else "",
        }
        if self.difficulty is not None:
            h["X-EcoRoute-Difficulty"] = (
                f"{self.difficulty:.2f} ({difficulty_label(self.difficulty)})"
            )
        if self.timings_ms:
            h["X-EcoRoute-Time-Ms"] = ", ".join(f"{k}={v:.1f}" for k, v in self.timings_ms.items())
        return h


def difficulty_label(d: float) -> str:
    return "easy" if d < 0.3 else "hard" if d > 0.6 else "medium"


class Router:
    def __init__(
        self,
        catalog: list[Mapping[str, Any]],
        detector: Detector | None = None,
        policy: str | Policy = "balanced",
        default_wh_per_1k_out: float = 0.3,
        usd_per_kwh: float = 0.15,
        profiles: Mapping[str, Policy] | None = None,
    ) -> None:
        self.catalog = [m for m in catalog if m.get("enabled", True)]
        self.detector = detector or Detector()
        self.profiles = dict(PROFILES if profiles is None else profiles)
        self.policy = Policy.parse(policy, self.profiles)
        # Used when a model's energy is not known yet; such numbers are flagged as estimates.
        self.default_wh_per_1k_out = default_wh_per_1k_out
        # Electricity price for self-hosted models (an API's price already includes it).
        self.usd_per_kwh = usd_per_kwh

    @classmethod
    def from_yaml(cls, path: str | Path, **kw) -> Router:
        return cls(yaml.safe_load(Path(path).read_text())["models"], **kw)

    def decide(
        self,
        prompt: str,
        p_success: Mapping[str, float],
        context: Mapping | None = None,
        in_tokens: int | None = None,
        out_tokens: int | None = None,
        policy: str | Policy | None = None,
        scan_text: str | None = None,
        classification: Classification | None = None,
        models: Collection[str] | None = None,
        models_reason: str | None = None,
        tokens: RequestTokens | None = None,
        out_source: str | None = None,
        warm: Mapping[str, int] | None = None,
        history: Sequence[Collection[str]] | None = None,
        turn_seconds: float | None = None,
        stable_prefix: int | None = None,
        warm_age: Mapping[str, float] | None = None,
        warm_ttl: Mapping[str, str] | None = None,
    ) -> Decision:
        """Choose a model for `prompt` given predicted P(correct) per catalog model.

        out_tokens: output tokens assumed for the cost; None means DEFAULT_OUT_TOKENS.
        out_source: where out_tokens came from, for the explanation: the request field it
        was read from ("max_tokens", "max_completion_tokens", taken as all used), or None
        (the default when out_tokens is None, else "given by the caller").

        tokens: the request's input tokens (whole request, cache split, how counted); it
        replaces in_tokens. Without either, input is estimated as characters / 4 of the
        scanned text. Every cost in the explanation is labelled an estimate.

        warm: model name -> tokens of the request's cached prefix probably still in that
        model's prompt cache (gateway.sessions, an estimate). Those tokens are priced as
        cache reads on that model; every other model pays the cached prefix as a cache write
        (a cold cache). None means the cache state is not tracked (all assumed cold); {}
        means it is tracked and no model is warm. It changes prices only: clearance and
        the quality floor are applied exactly as without it.

        history: the models each earlier turn of this conversation accepted
        (Decision.acceptable, oldest first), for the switching rule's chance of a return.
        None or empty means no history: a return is then taken as likely, so the rule stays.
        turn_seconds: the conversation's observed seconds between turns (None: the
        SWITCH_TURN_SECONDS assumption), for whether a return finds the warm model's cache
        still alive. stable_prefix: tokens of the cached prefix through the request's first
        breakpoint (the system prompt in Claude Code), which a return within the cache
        lifetime still reads; None or 0 prices any return as a cold rewrite. warm_age:
        model name -> seconds since that model last read or wrote this conversation's cache
        (gateway.sessions); a model left out is assumed refreshed one turn gap ago.
        warm_ttl: model name -> the TTL of that model's own cache entries ("5m" or "1h",
        gateway.sessions); a model left out is assumed to hold the request's TTL.

        models limits the choice to those catalog names (for example the models an API
        format can reach); models_reason says why, for the explanation.

        scan_text is what the confidentiality check reads when it differs from the prompt
        (for a chat, the whole conversation rather than the last question). Models missing
        from p_success can still be chosen as a last resort but never qualify on quality.
        Raises NoAllowedModel when nothing is cleared for the prompt.
        """
        pol = Policy.parse(policy, self.profiles) if policy is not None else self.policy
        # The default answer length is an assumption on the Haiku 4.5 basis, scaled per
        # model; a max_tokens limit is already in the model's own tokens.
        out_default = out_tokens is None
        out_tokens, out_note = output_basis(out_tokens, out_source)
        text = prompt if scan_text is None else scan_text
        if tokens is None:
            if in_tokens is None:  # rough: about 4 characters per token
                tokens = RequestTokens(
                    max(1, len(text) // 4),
                    method=f"characters / 4 of the prompt ({TOKENIZER_BASIS} basis)",
                )
            else:
                tokens = RequestTokens(in_tokens, estimated=False, method="given by the caller")
        # A caller may pass a classification it computed alongside the prediction.
        conf = classification or self.detector.classify(text, context)
        pool = self.catalog
        steps = []
        if models is not None:
            keep = set(models)
            pool = [m for m in self.catalog if m["name"] in keep]
            if models_reason:
                steps.append(f"Choice limited to {len(pool)} models: {models_reason}.")
        cands = [
            self._candidate(m, conf.level, p_success, tokens, out_tokens, warm, out_default)
            for m in pool
        ]
        allowed = [c for c in cands if c.allowed]
        steps.insert(0, _confidentiality_step(conf, len(allowed), len(cands)))
        if not allowed:
            raise NoAllowedModel(steps[0])

        for c in allowed:
            c.qualifies = c.p_success is not None and c.p_success >= pol.tau
            if not c.qualifies:
                c.excluded_because = (
                    "no quality prediction"
                    if c.p_success is None
                    else f"P(correct) {c.p_success:.2f} < tau {pol.tau:.2f}"
                )
        qualified = [c for c in allowed if c.qualifies]
        steps.append(
            f"Quality floor tau={pol.tau:.2f}: {len(qualified)} of {len(allowed)} allowed "
            f"models are predicted to succeed."
        )

        steps.append(_cost_step(tokens, out_tokens, warm, cands, out_default))
        if qualified:
            acceptable = qualified
            best = min(qualified, key=lambda c: (c.score(pol), -(c.p_success or 0)))
            head = _choice_step(best, allowed)
        else:
            top = max(allowed, key=lambda c: (c.p_success or -1, -c.score(pol)))
            best, acceptable = top, [top]
            if top.p_success is not None and pol.fallback_margin > 0:
                acceptable = [
                    c for c in allowed
                    if c.p_success is not None
                    and c.p_success >= top.p_success - pol.fallback_margin - 1e-12
                ]  # fmt: skip
                best = min(acceptable, key=lambda c: (c.score(pol), -(c.p_success or 0)))
            if best is top:
                head = (
                    f"No allowed model reaches tau, so {best.name} was chosen as the most "
                    f"likely to succeed (P={_fmt_p(best.p_success)}, {_fmt_cost(best.cost_usd)})."
                )
            else:
                head = (
                    f"No allowed model reaches tau. {best.name} (P={_fmt_p(best.p_success)}, "
                    f"{_fmt_cost(best.cost_usd)}) was chosen as the cheapest within "
                    f"{pol.fallback_margin:.2f} of the most likely, {top.name} "
                    f"(P={_fmt_p(top.p_success)}, {_fmt_cost(top.cost_usd)})."
                )
        check = self._switch(
            best, acceptable, cands, tokens, out_tokens, history, turn_seconds, stable_prefix,
            warm_age, warm_ttl, out_default,
        )  # fmt: skip
        if check is not None and check.stayed:
            best = next(c for c in cands if c.name == check.current)
            head = _switch_text(check, best)
        elif check is not None:
            head += " " + _switch_text(check, best)
        steps.append(head + _basis(best, tokens, out_tokens, out_note))

        known = [p for p in p_success.values() if p is not None]
        difficulty = 1 - sum(known) / len(known) if known else None
        return Decision(
            model=best.name,
            level=conf.level,
            difficulty=difficulty,
            policy=pol,
            candidates=cands,
            confidentiality=conf,
            steps=steps,
            below_floor=not qualified,
            acceptable=tuple(c.name for c in acceptable),
            switch=check,
        )

    def _switch(
        self,
        target: Candidate,
        acceptable: list[Candidate],
        cands: list[Candidate],
        tokens: RequestTokens,
        out_tokens: int,
        history: Sequence[Collection[str]] | None,
        turn_seconds: float | None = None,
        stable_prefix: int | None = None,
        warm_age: Mapping[str, float] | None = None,
        warm_ttl: Mapping[str, str] | None = None,
        out_default: bool = False,
    ) -> SwitchCheck | None:
        """The switching rule: stay on the model the conversation is warm on, or move.

        Token counts (tokens, warm reads, stable_prefix) are on the Haiku 4.5 basis; each
        cost below counts them as that model's own tokens (pricing.model_tokens), and the
        output cap SWITCH_OUT_TOKENS too, so A and B are compared in their own tokens.

        current (A) = the candidate with the most cache reads assumed warm. None (no rule,
        the normal choice stands) when no candidate is warm or A is already the choice
        (target, B). Forced moves, whatever they cost: A is not cleared for this request
        (rule 2), or A is not among the acceptable models (the quality bar, or the
        below-floor fallback set). Otherwise, per-turn USD costs, output capped at
        SWITCH_OUT_TOKENS:
            a_warm, a_cold: A with its warm reads / with the cached prefix written cold
            a_soon: A reading only the stable prefix (through its first breakpoint)
            b_now: B this turn (its cache as it is); b_warm: B warm on A's prefix
            r        = earlier turns in a row (newest first, of the last
                       SWITCH_HISTORY_TURNS) that accepted B
            q        = 1 / (r + 2)          (chance a turn needs A again; rule of
                                             succession, a uniform prior: r = 0 gives 1/2)
            W        = ceil((TTL - age) / gap) - 1
                                            (turns on B after which a return still finds
                                             A's cache alive, clamped to 0..H; see below)
            p_soon   = 1 - (1 - q)^W        (the return comes within A's cache lifetime)
            p_return = 1 - (1 - q)^H        (B is left again within H turns)
            turns    = (1 - (1 - q)^H) / q  (expected turns on B, this one included)
            saving   = turns * (a_warm - b_warm)
            move     = (b_now - b_warm) + p_soon * (a_soon - a_warm)
                       + (p_return - p_soon) * (a_cold - a_warm)
            move to B only if r >= SWITCH_MIN_RUN and saving > SWITCH_MARGIN * move;
            otherwise stay on A.
        H = SWITCH_HORIZON_TURNS. A's cache was last read or written age seconds ago and
        lives TTL seconds (the TTL of A's own entries, warm_ttl[A]: an entry keeps the TTL
        it was written with, so a 1h request reading A's 5m entries still finds them gone
        5 minutes on; without warm_ttl, the request's cache TTL), so a return after j turns
        on B finds it alive when age + j * gap < TTL; with age >= TTL, W = 0 and any return
        is cold.
        age = warm_age[A] (observed by the gateway) or, without it, one gap (assumed: the
        previous turn read A, so W = ceil(TTL / gap) - 2). gap = turn_seconds (observed by
        the gateway) or SWITCH_TURN_SECONDS (assumed). A pause before this turn thus
        shortens W: a user who resumes just before A expires finds little of its lifetime
        left for a return. Within that lifetime only the stable
        prefix is taken as still readable: the breakpoint on the last message looks back
        only 20 positions, which a few turns on B can outgrow, so what follows the first
        breakpoint is priced as rewritten (this errs toward a higher move cost). Tokens the
        turns on B add are written on A whether it stays or returns, so they are not part of
        the move. Later than the lifetime, the return is a cold rewrite. Every number is
        an estimate."""
        hot = [c for c in cands if c.warm_reads > 0]
        if not hot:
            return None
        cur = max(hot, key=lambda c: (c.warm_reads, -c.cost_usd))
        if cur.name == target.name:
            return None
        if not cur.allowed:
            return SwitchCheck(cur.name, target.name, stayed=False, forced="clearance")
        if cur.name not in {c.name for c in acceptable}:
            return SwitchCheck(cur.name, target.name, stayed=False, forced="quality")
        entries = {m["name"]: m for m in self.catalog}

        def usd(c: Candidate, t: RequestTokens) -> float:
            m = entries[c.name]
            mine = _model_out(m, out_tokens, out_default)
            out = min(mine, scale_tokens(m, SWITCH_OUT_TOKENS))
            t = model_tokens(m, t)
            price = request_cost(
                m, t.uncached_in, t.cache_read, t.cache_write, out, cache_ttl=t.cache_ttl
            ).usd
            return self._full_cost(m, price, out)[0]

        def reading(n: int) -> RequestTokens:
            n = max(0, min(n, tokens.cache_write))
            return replace(
                tokens, cache_read=tokens.cache_read + n, cache_write=tokens.cache_write - n
            )

        reads = min(cur.warm_reads, tokens.cache_write)
        a_warm, a_cold = usd(cur, cur.tokens or tokens), usd(cur, tokens)
        a_soon = usd(cur, reading(min(stable_prefix or 0, reads)))
        b_now, b_warm = usd(target, target.tokens or tokens), usd(target, reading(reads))
        past = list(history or [])[-SWITCH_HISTORY_TURNS:]
        away = sum(1 for names in past if target.name not in names)
        run = 0
        for names in reversed(past):
            if target.name not in names:
                break
            run += 1
        q = 1 / (run + 2)
        observed = turn_seconds is not None and turn_seconds > 0
        gap = float(turn_seconds) if observed else SWITCH_TURN_SECONDS
        ttl = (warm_ttl or {}).get(cur.name) or tokens.cache_ttl
        ttl = ttl if ttl in CACHE_TTL_SECONDS else "5m"
        aged = (warm_age or {}).get(cur.name)
        age_observed = aged is not None and aged >= 0
        age = float(aged) if age_observed else gap
        left = CACHE_TTL_SECONDS[ttl] - age
        window = max(0, min(SWITCH_HORIZON_TURNS, math.ceil(left / gap) - 1)) if left > 0 else 0
        p_soon = 1 - (1 - q) ** window
        p_return = 1 - (1 - q) ** SWITCH_HORIZON_TURNS
        turns = p_return / q
        write = max(0.0, b_now - b_warm)
        ret, ret_soon = max(0.0, a_cold - a_warm), max(0.0, a_soon - a_warm)
        saving = turns * (a_warm - b_warm)
        move = write + p_soon * ret_soon + (p_return - p_soon) * ret
        pays = saving > 0 and saving > SWITCH_MARGIN * move
        return SwitchCheck(
            cur.name, target.name, stayed=not (pays and run >= SWITCH_MIN_RUN),
            saving=saving, move=move, write=write, ret=ret, p_return=p_return, turns=turns,
            away=away, seen=len(past), run=run, p_soon=p_soon, ret_soon=ret_soon,
            window=window, gap_seconds=gap, gap_observed=observed, ttl=ttl,
            age_seconds=age, age_observed=age_observed,
        )  # fmt: skip

    def _candidate(
        self, m, level, p_success, tokens: RequestTokens, out_tokens, warm=None,
        out_default: bool = False,
    ) -> Candidate:  # fmt: skip
        reads = min(max(0, int((warm or {}).get(m["name"], 0))), tokens.cache_write)
        if reads:
            tokens = replace(
                tokens, cache_read=tokens.cache_read + reads,
                cache_write=tokens.cache_write - reads,
            )  # fmt: skip
        # Same request for every model, counted in each model's own tokens.
        mine, out = model_tokens(m, tokens), _model_out(m, out_tokens, out_default)
        price = request_cost(
            m, mine.uncached_in, mine.cache_read, mine.cache_write, out,
            cache_ttl=mine.cache_ttl, tokens_estimated=mine.estimated,
        )  # fmt: skip
        if tokens.estimated:
            price = replace(price, basis=(tokenizer_note(m), *price.basis))
        cost, energy, estimated = self._full_cost(m, price.usd, out)
        clearance = Level.parse(m.get("clearance", "public"))
        allowed = clearance >= level
        return Candidate(
            name=m["name"],
            p_success=p_success.get(m["name"]),
            cost_usd=cost,
            energy_wh=energy,
            energy_estimated=estimated,
            allowed=allowed,
            excluded_because=None if allowed else f"clearance {clearance} < prompt level {level}",
            cost=price,
            tokens=tokens,
            warm_reads=reads,
            out_tokens=out,
        )

    def true_cost(
        self, m: Mapping[str, Any], in_tokens: int, out_tokens: int, estimated: bool = False
    ):
        """(USD, Wh, energy_is_estimate) for one answer from model m.

        estimated: in_tokens is an estimate on the Haiku 4.5 basis (characters / 4), so it
        is counted as m's own tokens first (pricing.model_tokens); by default it is taken
        as m's tokens already (billed or given) and not rescaled. out_tokens is m's own.

        No model is free. An API model costs its token price (pricing.request_cost, all
        input uncached, with its price tier for long prompts). A self-hosted model (one with
        a `hosting` block) costs the electricity its GPU draws while generating, plus the
        hardware's hourly cost spread over that time:
            seconds = out_tokens / tokens_per_second
            Wh      = gpu_watts * seconds / 3600
            USD     = Wh / 1000 * usd_per_kwh + gpu_usd_per_hour * seconds / 3600
        Measured Wh per 1K tokens, when present, replaces the wattage estimate.
        """
        if estimated:
            in_tokens = scale_tokens(m, in_tokens)
        return self._full_cost(m, request_cost(m, in_tokens, out=out_tokens).usd, out_tokens)

    def _full_cost(self, m: Mapping[str, Any], price: float, out_tokens: int):
        """true_cost from the token price already computed: adds hosting and energy."""
        energy_cfg = m.get("energy") or {}
        wh_per_1k = energy_cfg.get("wh_per_1k_out")
        measured = wh_per_1k is not None and energy_cfg.get("source") == "measured"
        host = m.get("hosting")
        if host:
            seconds = out_tokens / float(host["tokens_per_second"])
            wh = wh_per_1k * out_tokens / 1000 if measured else host["gpu_watts"] * seconds / 3600
            cost = (
                price
                + wh / 1000 * self.usd_per_kwh
                + host.get("gpu_usd_per_hour", 0.0) * seconds / 3600
            )
            return cost, wh, not measured
        wh = (
            (wh_per_1k if wh_per_1k is not None else self.default_wh_per_1k_out) * out_tokens / 1000
        )
        return price, wh, not measured


# Output tokens assumed when the request sets no limit (max_tokens or the like).
DEFAULT_OUT_TOKENS = 500

# The switching rule (Router._switch). Each value is an assumption, not a measurement;
# billed usage from Milestone 2 is what can replace them.
# The saving must exceed the cost of moving by this factor before a warm conversation
# moves: token counts are estimated as characters / 4 (off by tens of percent on code)
# and the turns and return chance are guesses, so a smaller edge counts as unclear
# ("when the saving is unclear, stay"). 2.0 was picked on simulated sessions (tests/
# test_switching.py, estimated prices, not billed usage): against 1.5 it cut moves in
# mixed easy/hard sessions at about the same estimated total cost. Not measured.
SWITCH_MARGIN = 2.0
# At most this many further turns are counted as saving after a move (an agent task runs
# a handful to tens of requests); fewer are expected when a return is likely.
SWITCH_HORIZON_TURNS = 10
# Earlier turns of the conversation kept for the chance of a return. The chance falls with
# the run of recent turns that accepted the new model (q = 1 / (run + 2)), so this bounds
# how low it can go: 1 / 52 after 50 turns in a row. Names only, per conversation.
SWITCH_HISTORY_TURNS = 50
# Earlier turns in a row that must have accepted the new model before a warm conversation
# moves by choice. With fewer (no history, or one of the last two turns needed another
# model) the return is likely and the saving unclear, so it stays: this is what stops a
# session that alternates easy and hard turns from moving on every easy one. 2 rather
# than 1 was picked on the same simulated sessions as SWITCH_MARGIN (an assumption, not
# measured): a lone easy turn between hard ones no longer triggers a move.
SWITCH_MIN_RUN = 2
# Seconds between turns assumed when the conversation has no observed timing yet (an agent
# loop sends a request every few seconds; a person types for longer). A larger gap means
# fewer turns inside the cache lifetime, so a dearer return.
SWITCH_TURN_SECONDS = 60.0
# Output tokens counted in the saving: max_tokens is a ceiling, not what an answer uses,
# and a saving that needs the whole ceiling would be overstated. The default is used.
SWITCH_OUT_TOKENS = DEFAULT_OUT_TOKENS
# Request fields an output count can be read from; each is a ceiling, assumed all used.
OUTPUT_LIMIT_FIELDS = ("max_tokens", "max_completion_tokens")


def output_basis(out_tokens: int | None, source: str | None = None) -> tuple[int, str]:
    """(output tokens, where they came from as text) for the price basis (rule 1)."""
    if out_tokens is None:
        return DEFAULT_OUT_TOKENS, "default; no max_tokens given"
    if source in OUTPUT_LIMIT_FIELDS:
        return out_tokens, f"{source}, all used"
    return out_tokens, source or "given by the caller"


def _model_out(m: Mapping[str, Any], out_tokens: int, out_default: bool) -> int:
    """Output tokens model m is priced on: the default answer length (an assumption on
    the Haiku 4.5 basis) as m's own tokens; a limit the request set (max_tokens, already
    in m's tokens) or a caller's count unchanged."""
    return scale_tokens(m, out_tokens) if out_default else out_tokens


def output_tokens(body: Mapping[str, Any]) -> tuple[int | None, str | None]:
    """(out_tokens, out_source) read from a request body: the first output limit it sets
    (as int(), so a bad value raises ValueError as before), or (None, None) for the
    default."""
    for name in OUTPUT_LIMIT_FIELDS:
        if body.get(name):
            return int(body[name]), name
    return None, None


def _fmt_p(p: float | None) -> str:
    return "unknown" if p is None else f"{p:.2f}"


def _fmt_cost(usd: float) -> str:
    return f"estimated ${usd:.5f}"


def _cost_step(
    tokens: RequestTokens,
    out_tokens: int,
    warm: Mapping[str, int] | None = None,
    cands: list[Candidate] | None = None,
    out_default: bool = False,
) -> str:
    """The baseline every cost in the explanation rests on (rule 1: estimates say so)."""
    text = (
        f"Costs are estimates, not measured: each model is priced on the same request, "
        f"{tokens.describe()}, plus {out_tokens:,} output tokens assumed, at catalog prices."
    )
    if tokens.estimated or out_default:
        scaled = [what for what, on in (("input", tokens.estimated), ("output", out_default)) if on]
        text += (
            f" Estimated {' and '.join(scaled)} tokens are on the {TOKENIZER_BASIS} basis and "
            f"counted for each model as its own tokens (x its tokenizer ratio from the "
            f"catalog; x1.0 where the ratio is unknown)."
        )
    if not tokens.cache_write:
        return text
    hot = [c for c in cands or [] if c.warm_reads]
    if warm is None:
        text += (
            " The model's cache state is not known, so the cached prefix is priced as a "
            "cold cache write on every model."
        )
    elif not hot:
        text += (
            " No model has served this conversation's cached prefix within the cache "
            "lifetime, so the cache is assumed cold and the prefix is priced as a cold "
            "cache write on every model."
        )
    else:
        names = ", ".join(f"{c.name} ({c.warm_reads:,} tokens)" for c in hot)
        text += (
            f" Cache state estimated from this conversation's earlier turns: cache warm on "
            f"{names} (estimated), priced there as cache reads; every other model is priced "
            f"with a cold cache write for the cached prefix."
        )
    return text


def _basis(c: Candidate, tokens: RequestTokens, out_tokens: int, out_note: str) -> str:
    """What the chosen model's price rests on, short enough for X-EcoRoute-Reason (the
    header carries only this step, so it repeats the main assumptions of _cost_step)."""
    how = "estimated as characters / 4 (Haiku 4.5 basis)" if tokens.estimated else tokens.method
    if c.out_tokens is not None and c.out_tokens != out_tokens:
        out_note += f"; {c.out_tokens:,} in its tokens"
    priced = c.tokens or tokens
    if c.warm_reads:
        cache = f"cache warm on {c.name} (estimated): {c.warm_reads:,} cache reads"
        if priced.cache_write:
            cache += f", {priced.cache_write:,} cache writes"
    elif priced.cache_read:
        cache = f"{priced.cache_read:,} cache reads assumed"
    else:
        cache = "cache assumed cold"
    parts = [
        f"{tokens.total:,} input tokens {how}",
        f"assumes {out_tokens:,} output tokens ({out_note})",
        cache,
    ]
    if c.cost is not None:
        parts += c.cost.basis
    # Output tokens are always assumed, so the price is always an estimate.
    return f" Price basis (estimate): {'; '.join(parts)}."


def _confidentiality_step(conf: Classification, n_allowed: int, n_total: int) -> str:
    why = "; ".join(conf.reasons()[:3]) or "no sensitive content found"
    return f"Confidentiality: {conf.level} ({why}). {n_allowed} of {n_total} models are cleared."


def _switch_text(s: SwitchCheck, chosen: Candidate) -> str:
    """The switching rule's outcome as text (estimates, with their baseline)."""
    if s.forced == "clearance":
        return (
            f"Moved off {s.current} (cache probably warm): it is not cleared for this "
            f"content, and clearance is absolute, so the move is made whatever it costs."
        )
    if s.forced == "quality":
        return (
            f"Moved off {s.current} (cache probably warm): it does not meet the quality "
            f"bar, and a warm model is kept only when it does."
        )
    pays = s.saving > 0 and s.saving > SWITCH_MARGIN * s.move
    gap = (
        f"{s.gap_seconds:.0f} s a turn, {'observed' if s.gap_observed else 'assumed'}; "
        f"last read {s.age_seconds:.0f} s ago, {'observed' if s.age_observed else 'assumed'}"
    )
    numbers = (
        f"estimated saving ${s.saving:.5f} over {s.turns:.1f} likely turns on {s.target} "
        f"(output counted as at most {SWITCH_OUT_TOKENS:,} basis tokens, x each tokenizer ratio) "
        f"{'exceeds' if pays else 'is not above'} {SWITCH_MARGIN:g} x the estimated "
        f"move cost ${s.move:.5f} ({s.target} cache write ${s.write:.5f} + return to "
        f"{s.current} at p={s.p_return:.2f}: within its {s.ttl} cache lifetime, p={s.p_soon:.2f} "
        f"({s.window} turns at {gap}), rewriting past its first breakpoint ${s.ret_soon:.5f}, "
        f"later cold ${s.ret:.5f}; the last {s.run} earlier turns in a row accepted {s.target})"
    )
    if s.run < SWITCH_MIN_RUN:
        few = (
            f"no earlier turn in a row accepted {s.target}"
            if s.run == 0
            else f"only {s.run} earlier turn{'s' if s.run != 1 else ''} in a row accepted {s.target} "
            f"(the rule asks for {SWITCH_MIN_RUN})"
        )
        numbers = f"{few}, so a return is likely and the saving unclear ({numbers})"
    why = f"{numbers}. Baseline: staying on {s.current}."
    if s.stayed:
        return (
            f"Stayed on {s.current}, cache warm (estimated; P={_fmt_p(chosen.p_success)}, "
            f"{_fmt_cost(chosen.cost_usd)}), rather than move to {s.target}: {why}"
        )
    return f"Moved from warm {s.current}: {why}"


def _choice_step(best: Candidate, allowed: list[Candidate]) -> str:
    est = " (estimated)" if best.energy_estimated else ""
    text = (
        f"Chose {best.name}: cheapest qualifying model "
        f"(P={_fmt_p(best.p_success)}, {_fmt_cost(best.cost_usd)}, {best.energy_wh:.3f} Wh{est})."
    )
    priciest = max(allowed, key=lambda c: c.cost_usd)
    if priciest is not best and priciest.cost_usd > 0:
        saved = 100 * (1 - best.cost_usd / priciest.cost_usd)
        text += (
            f" Estimated {saved:.0f}% cheaper than the priciest allowed model, {priciest.name} "
            f"({_fmt_cost(priciest.cost_usd)}), for this same request; an estimate, "
            f"not a measured saving."
        )
    return text
