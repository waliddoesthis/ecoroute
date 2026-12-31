"""Milestone 2 preflight stage (docs/m2-protocol.md, D11). The CLI is
`python scripts/m2_run.py --preflight --approve-preflight --max-usd X --state <stage state>`.

Paid: it runs only with the user's own approval (--approve-preflight, separate from any other
stage's approval) and a cap. Five probes, one after another, one attempt each, no retry:
Haiku 5.5, Sonnet 5.6 and Opus 5.6 directly and OpenRouter Auto with its allowed_models pool,
each through the production code builder (AnthropicClient.body / OpenRouterClient.auto_body with
calls.code_system_prompt and calls.max_tokens.code, 21,333) with `preflight.prompt` (ours, never
dataset text), and the judge (grading.judge_request_body on a fixed BlindItem of
`preflight.prompt` and `preflight.judge_answer`). The clients send them with the production
headers and timeouts. Each probe reserves its worst case (the harness's basis: chars/4 x tokenizer
ratio + FRAMING_TOKENS input, max_tokens output) in the SpendGuard of the --state file of the
stage it opens, so its spend counts toward that stage's cap.

Any error stops it (exit 5, no pass recorded, an earlier pass in the state invalidated): a
non-2xx status or an OpenRouter 200 with `error`; a transport error or timeout; a body the
client refuses; missing or invalid usage or cost, or a service tier / inference geo other than
standard / global; a stop reason other than end_turn (Claude) or stop (OpenRouter), a refusal
included; an empty answer or one without a Python code block (Claude, Auto); Auto served by a
model outside allowed_models; a judge reply over its reasoning bound or that does not parse; a
billed input above the reserved worst-case input. The cap stops it with exit 3.

A pass is recorded in the guard state (SpendGuard.record_preflight) with its key (preflight_key:
the sha256 of the protocol, of configs/m2.yaml, of each of the three catalog entries and of the
probe bodies with the API version) and each probe's input, output and thinking tokens, billed
cost and served model. The pilot, tune and main stages run only when their own --state holds a
passing, not invalidated preflight with the current key (passed_in_state); a hard stop in the
harness invalidates it (D10(d)).

Rule 3: no key, prompt or answer text in logs, errors, records or the guard state; only hashes,
token counts, costs and short codes.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ecoroute.m2 import schema as m2_schema
from ecoroute.m2.billing import (
    OPENROUTER_CARD_FEE_MIN_USD,
    TIER_GEO_FLAGS,
    SpendCapError,
    SpendGuard,
    SpendStop,
    WorstCase,
    anthropic_worst_case,
    estimate_tokens,
    max_prices,
    openrouter_worst_case,
    usage_cost,
    validate_preflight,
)
from ecoroute.m2.clients import (
    ANTHROPIC_VERSION,
    AUTO_MODEL,
    AnthropicClient,
    ClientError,
    OpenRouterClient,
    Reply,
    RequestRefused,
)
from ecoroute.m2.grading import (
    BlindItem,
    JudgeSettings,
    judge_payload,
    judge_request_body,
    judge_worst_case,
    parse_score,
    reasoning_within_bound,
)
from ecoroute.m2.sandbox import extract_code
from ecoroute.m2.schema import CallRecord

EXIT_OK, EXIT_STOPPED, EXIT_REFUSED, EXIT_STOP = 0, 3, 4, 5
JUDGE_PROBE = "judge"
BLIND_ID = "preflight-1"
RUN_ID = "m2-preflight"
ITEM_ID = "preflight/add"
TARGET_CALL_ID = "preflight:fixed-judge-answer"  # the judge grades the fixed answer, no probe's
# Estimate basis of the preflight (rule 1): never a measurement.
ESTIMATE_OUTPUT_TOKENS = 2000  # answer probes: about 1,000 text + 1,000 thinking (D8 code central)
ESTIMATE_JUDGE_OUTPUT_TOKENS = 700
ESTIMATE_BASIS = (
    "estimate, not measured: each answer probe its reserved input plus "
    f"{ESTIMATE_OUTPUT_TOKENS:,} output tokens (text and thinking, D8 code central), Auto at the "
    f"dearest allowed model, the judge its reserved input plus {ESTIMATE_JUDGE_OUTPUT_TOKENS} "
    "output tokens at the judge prices; OpenRouter card fee as the guard counts it"
)
WORST_BASIS = (
    "estimate, worst case: each probe's reservation (input chars/4 x tokenizer ratio + framing "
    "tokens, max_tokens output; judge 2,000 + 2,000 reasoning), all five billed at their worst "
    "case, plus the OpenRouter card fee as the guard counts it"
)


class PreflightStop(Exception):
    """A probe failed: `code` is a short code (never a message or any text)."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Probe:
    name: str  # a catalog model name, openrouter/auto, or "judge"
    provider: str  # anthropic | openrouter
    role: str  # answer | judge
    body: dict
    worst: WorstCase
    entry: Mapping[str, Any] | None  # catalog entry (Claude)
    prices: Mapping[str, Any]  # for the estimate
    prices_checked: str


def _judge_prices() -> dict:
    from ecoroute.m2.harness import JUDGE_PRICES  # one source of the judge prices

    return JUDGE_PRICES


def _framing() -> int:
    from ecoroute.m2.harness import FRAMING_TOKENS

    return FRAMING_TOKENS


def build_probes(cfg: Mapping[str, Any]) -> list[Probe]:
    """The five probes, built by the production builders with the production max_tokens. Raises
    RequestRefused while the Auto slugs are not confirmed."""
    pre, calls = cfg["preflight"], cfg["calls"]
    prompt, system = pre["prompt"], calls["code_system_prompt"]
    mt = int(calls["max_tokens"]["code"])
    slugs = list(cfg["systems"]["openrouter_auto"]["allowed_models"])
    if None in slugs:
        raise RequestRefused("OpenRouter Auto needs the confirmed allowed_models slugs")
    n_in = estimate_tokens(system + prompt) + _framing()
    entries = cfg["_catalog_entries"]
    out = []
    for name in cfg["models"]:
        e = entries[name]
        body = AnthropicClient.body(e["api_id"], prompt, mt, system)
        out.append(Probe(name, "anthropic", "answer", body, anthropic_worst_case(e, n_in, mt), e,
                         e, str(e["prices_checked"])))  # fmt: skip
    auto_prices = max_prices([entries[m] for m in cfg["models"]])
    body = OpenRouterClient.auto_body(slugs, prompt, mt, system)
    worst = openrouter_worst_case(auto_prices, n_in, mt, reasoning_max_tokens=0)
    out.append(Probe(AUTO_MODEL, "openrouter", "answer", body, worst, None, auto_prices,
                     str(auto_prices["prices_checked"])))  # fmt: skip
    judge = JudgeSettings.from_config(cfg)
    bi = BlindItem(BLIND_ID, prompt, pre["judge_answer"])
    body = judge_request_body(judge, bi)
    OpenRouterClient.check_judge(body, judge.model, judge.max_tokens)
    jp = _judge_prices()
    worst = judge_worst_case(jp, estimate_tokens(judge_payload(judge.prompt, bi.prompt, bi.answer))
                             + _framing())  # fmt: skip
    out.append(Probe(JUDGE_PROBE, "openrouter", "judge", body, worst, None, jp,
                     str(jp["prices_checked"])))  # fmt: skip
    return out


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canon(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


# A dry-run pass (strict fakes, $0) carries this extra key component, so its key can never
# equal a real stage's key, and a real stage refuses any state file holding such a record.
DRY_RUN_KEY_NAME = "dry_run"
DRY_RUN_KEY_MARK = hashlib.sha256(b"ecoroute-m2-preflight-dry-run-not-a-pass").hexdigest()


def preflight_key(cfg: Mapping[str, Any], root: str | Path, config_path: str | Path,
                  probes: list[Probe] | None = None, *, dry_run: bool = False
                  ) -> dict[str, str]:  # fmt: skip
    """The key a pass is bound to: sha256 of the protocol document, of the config file, of each
    catalog entry of the three models and of the five probe bodies with the API version. A dry
    run's key also carries the DRY_RUN_KEY_NAME marker (real stages never accept it)."""
    probes = build_probes(cfg) if probes is None else probes
    key = {
        "protocol": _sha((Path(root) / cfg["protocol_doc"]).read_bytes()),
        "config": _sha(Path(config_path).read_bytes()),
    }
    for name in cfg["models"]:
        key[f"catalog.{name}"] = _sha(_canon(cfg["_catalog_entries"][name]))
    key["probes"] = probes_sha256(probes)
    if dry_run:
        key[DRY_RUN_KEY_NAME] = DRY_RUN_KEY_MARK
    return key


def is_dry_run_record(rec: Any) -> bool:
    """True if a preflight record (or anything shaped like one) comes from a dry run."""
    key = rec.get("key") if isinstance(rec, Mapping) else None
    return isinstance(key, Mapping) and DRY_RUN_KEY_NAME in key


def probes_sha256(probes: list[Probe]) -> str:
    """sha256 of the probe bodies with the anthropic-version header they are sent with."""
    return _sha(_canon({"anthropic_version": ANTHROPIC_VERSION,
                        "bodies": {p.name: p.body for p in probes}}))  # fmt: skip


def current_key(cfg: Mapping[str, Any], root: str | Path, config_path: str | Path
                ) -> dict[str, str] | None:  # fmt: skip
    """preflight_key, or None while the probes cannot be built (Auto slugs not confirmed)."""
    try:
        return preflight_key(cfg, root, config_path)
    except RequestRefused:
        return None


def dry_run_in_state(state_path: str | Path | None) -> bool:
    """True if the guard state file holds a dry-run preflight record (read only). A real stage
    refuses such a file: a dry run only ever writes its own fresh state."""
    if state_path is None or not Path(state_path).is_file():
        return False
    try:
        data = json.loads(Path(state_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and is_dry_run_record(data.get("preflight"))


def passed_in_state(state_path: str | Path | None, key: Mapping[str, str] | None) -> bool:
    """True only if the guard state file holds a passing, not invalidated, real (not dry-run)
    preflight with `key`, and `key` is a real stage's key. Read only: the file is never created
    or written here."""
    if state_path is None or key is None or DRY_RUN_KEY_NAME in key:
        return False
    path = Path(state_path)
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        pre = data.get("preflight") if isinstance(data, dict) else None
        rec = None if pre is None else validate_preflight(pre)
    except (OSError, ValueError, SpendCapError):
        return False
    if rec is None or is_dry_run_record(rec):
        return False
    return rec["invalidated"] is None and rec["key"] == dict(key)


def _fee(openrouter_usd: float, rate: float, fee_min: float) -> float:
    return 0.0 if openrouter_usd <= 0 else max(fee_min, rate * openrouter_usd)


def plan(probes: list[Probe], fee_rate: float, fee_min_usd: float = OPENROUTER_CARD_FEE_MIN_USD
         ) -> dict:  # fmt: skip
    """The labelled estimate and worst case of the five probes, the largest single reservation
    and the smallest cap that lets every probe reserve even if each one bills its worst case."""
    est = {"anthropic": 0.0, "openrouter": 0.0}
    worst = {"anthropic": 0.0, "openrouter": 0.0}
    largest = 0.0
    for p in probes:
        pr = p.prices
        r = float(pr.get("tokens_per_estimate") or 1.0) if p.role == "answer" else 1.0
        n_out = ESTIMATE_OUTPUT_TOKENS * r if p.role == "answer" else ESTIMATE_JUDGE_OUTPUT_TOKENS
        est[p.provider] += (p.worst.input_tokens * float(pr["price_in_per_mtok"])
                            + n_out * float(pr["price_out_per_mtok"])) / 1e6  # fmt: skip
        worst[p.provider] += p.worst.usd
        single = p.worst.usd + (_fee(p.worst.usd, fee_rate, fee_min_usd)
                                if p.provider == "openrouter" else 0.0)  # fmt: skip
        largest = max(largest, single)
    e = est["anthropic"] + est["openrouter"] + _fee(est["openrouter"], fee_rate, fee_min_usd)
    w = worst["anthropic"] + worst["openrouter"] + _fee(worst["openrouter"], fee_rate, fee_min_usd)
    return {"estimate_usd": e, "worst_usd": w, "largest_reservation_usd": largest,
            "smallest_workable_cap_usd": w, "estimate_basis": ESTIMATE_BASIS,
            "worst_basis": WORST_BASIS, "probes": len(probes)}  # fmt: skip


def print_plan(p: Mapping[str, Any], cap_usd: float, remaining_usd: float | None,
               say: Callable[[str], None] = print) -> None:  # fmt: skip
    say(f"preflight: {p['probes']} probes, one attempt each, no retry")
    say(f"preflight estimate: ${p['estimate_usd']:.4f} ({p['estimate_basis']})")
    say(f"preflight worst case: ${p['worst_usd']:.4f} ({p['worst_basis']})")
    say(f"largest single reservation: ${p['largest_reservation_usd']:.4f} (estimate, worst case "
        "of one probe, card fee included for OpenRouter)")  # fmt: skip
    say(f"smallest workable cap: ${p['smallest_workable_cap_usd']:.4f} (estimate: every probe "
        "billed at its worst case)")  # fmt: skip
    rem = "" if remaining_usd is None else f", remaining in this state ${remaining_usd:.4f}"
    say(f"cap (--max-usd): ${cap_usd:.4f}{rem}")


def _next_n(guard: SpendGuard, name: str) -> int:
    n = 1
    while guard.status_of(f"preflight:{name}:a{n}") is not None:
        n += 1
    return n


def _billed_input(u: Any) -> int:
    return (u.input_tokens + u.cache_read_input_tokens + u.cache_creation_5m_input_tokens
            + u.cache_creation_1h_input_tokens)  # fmt: skip


def _settle_error(guard: SpendGuard, res: Any, probe: Probe, err: ClientError) -> dict:
    """Settle, hold or cancel one failed probe as the harness does (nothing is ever settled
    below what may have been billed). Returns the record fields of a confirmed billed usage."""
    if not err.sent:
        guard.cancel(res)
        return {}
    if err.http_status is None:
        guard.hold(res, "timeout" if err.kind == "timeout" else "network_error")
        return {}
    if not err.in_200 and err.http_status >= 400:
        guard.settle_error(res, err.http_status)
        return {}
    if err.usage is None:
        guard.hold(res, "error_no_usage")
        return {}
    billed = usage_cost(probe.provider, err.usage, probe.entry)
    shows = billed.usage is not None and (billed.usage.input_tokens or billed.usage.output_tokens)
    if probe.provider == "openrouter" and billed.usd == 0 and shows:
        guard.hold(res, "error_in_200_unbilled")  # tokens billed but $0: not confirmed
        return {}
    guard.settle(res, billed)  # unconfirmed: held at worst case, the guard stops
    if not billed.confirmed or billed.usage is None:
        return {}
    out = {"usage": billed.usage, "usage_source": billed.usage_source, "cost_usd": billed.usd}
    if probe.provider == "openrouter":
        out["provider_cost_usd"] = billed.provider_cost_usd
    return out


def _check_reply(probe: Probe, reply: Reply, slugs: list[str]) -> str | None:
    """The stop code of a usable-looking reply, or None if the probe passed."""
    if probe.role == "judge":
        if not reasoning_within_bound(reply.usage or {}):
            return "judge_reasoning_over_bound"
        if reply.refused:
            return "refusal"
        if reply.stop != "stop":
            return "stop_at_limit" if reply.stopped_at_limit else "unexpected_stop"
        if parse_score(reply.text) is None:
            return "judge_unparseable"
        return None
    if reply.refused or reply.stop == "refusal":
        return "refusal"
    want = "end_turn" if probe.provider == "anthropic" else "stop"
    if reply.stop != want:
        return "stop_at_limit" if reply.stopped_at_limit else "unexpected_stop"
    if probe.name == AUTO_MODEL and reply.served_model not in slugs:
        return "auto_served_outside_allowed_models"
    if not reply.text or extract_code(reply.text) is None:
        return "no_python_block"
    return None


class Preflight:
    """The five probes against injected clients (tests and the dry run use the strict fakes)."""

    def __init__(self, cfg: dict, guard: SpendGuard, *, anthropic: Any, openrouter: Any,
                 key: Mapping[str, str], records_path: str | Path | None = None,
                 dry_run: bool = False, printer: Callable[[str], None] = print,
                 today: dt.date | None = None):  # fmt: skip
        self.cfg, self.guard = cfg, guard
        self.anthropic, self.openrouter = anthropic, openrouter
        self.key = dict(key)
        self.records_path = None if records_path is None else Path(records_path)
        self.dry_run = dry_run
        self.say = printer
        self.today = today
        self.slugs = list(cfg["systems"]["openrouter_auto"]["allowed_models"])
        self.prompt_sha = _sha(cfg["preflight"]["prompt"].encode("utf-8"))
        self.results: dict[str, dict] = {}

    # -------------------------------------------------- records (split preflight, no text)
    def _record(self, probe: Probe, cid: str, n: int, started: str, **kw: Any) -> None:
        if self.records_path is None:
            return
        rec = CallRecord(
            run_id=RUN_ID, call_id=cid, item_id=ITEM_ID, item_sha256=self.prompt_sha,
            split="preflight", endpoint="chat" if probe.role == "judge" else "code",
            role=probe.role, provider=probe.provider,
            model=probe.name if probe.role == "answer" else probe.body["model"], attempt=n,
            started_at=started, prices_checked=probe.prices_checked,
            worst_case_usd=probe.worst.usd,
            target_call_id=TARGET_CALL_ID if probe.role == "judge" else None, **kw,
        )  # fmt: skip
        self.records_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.records_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec.to_dict(), sort_keys=True) + "\n")

    def _fail(self, code: str) -> PreflightStop:
        self.guard.invalidate_preflight(code if len(code) <= 40 else "preflight_failed")
        return PreflightStop(code)

    # -------------------------------------------------- one probe
    def _probe(self, probe: Probe) -> None:
        n = _next_n(self.guard, probe.name)
        cid = f"preflight:{probe.name}:a{n}"
        res = self.guard.reserve(cid, probe.worst, provider=probe.provider, role=probe.role)
        client = self.anthropic if probe.provider == "anthropic" else self.openrouter
        started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        t0 = time.monotonic()
        try:
            reply = client.send(probe.body)
        except RequestRefused:
            self.guard.cancel(res)  # checked before sending: nothing was sent
            self._record(probe, cid, n, started, status="error", error_kind="request_refused")
            raise self._fail("request_refused") from None
        except ClientError as err:
            lat = time.monotonic() - t0
            billed = _settle_error(self.guard, res, probe, err)
            status = "timeout_unconfirmed" if err.sent and err.http_status is None else "error"
            self._record(probe, cid, n, started, status=status, http_status=err.http_status,
                         error_kind=err.kind, latency_s=lat, **billed)  # fmt: skip
            raise self._fail(err.kind) from None
        except BaseException:
            self.guard.hold(res, "client_exception")
            raise
        lat = time.monotonic() - t0
        refusal = {}
        if probe.provider == "anthropic":
            refusal = {"stop_reason": reply.stop, "refusal_category": reply.refusal_category,
                       "output_blocks": reply.output_blocks}  # fmt: skip
        billed = usage_cost(probe.provider, reply.usage, probe.entry, **refusal)
        if not billed.confirmed or billed.usage is None:
            code = ("unconfirmed_tier_geo" if TIER_GEO_FLAGS.intersection(billed.flags)
                    else "missing_usage" if not billed.confirmed
                    else "missing_token_counts")  # fmt: skip
            self.guard.settle(res, billed)  # unconfirmed: held at its worst case
            self._record(probe, cid, n, started, status="error", http_status=reply.http_status,
                         error_kind=code, latency_s=lat)  # fmt: skip
            raise self._fail(code)
        self.guard.settle(res, billed)
        code = _check_reply(probe, reply, self.slugs)
        if code is None and _billed_input(billed.usage) > probe.worst.input_tokens:
            code = "billed_input_above_worst_case"
        answer_sha = _sha(reply.text.encode("utf-8")) if probe.role == "answer" else None
        self._record(
            probe, cid, n, started, status="ok" if code is None else "error",
            http_status=reply.http_status, usage=billed.usage, usage_source=billed.usage_source,
            cost_usd=billed.usd, provider_cost_usd=billed.provider_cost_usd,
            served_model=reply.served_model,
            answer_sha256=answer_sha,
            error_kind=code, latency_s=lat,
        )  # fmt: skip
        if code is not None:
            raise self._fail(code)
        u = billed.usage
        self.results[probe.name] = {
            "input_tokens": _billed_input(u), "output_tokens": u.output_tokens,
            "thinking_tokens": u.reasoning_tokens, "cost_usd": float(billed.usd),
            "served_model": reply.served_model,
        }  # fmt: skip
        self.say(f"  probe {probe.name}: ok, {_billed_input(u)} input / {u.output_tokens} output "
                 f"({u.reasoning_tokens} thinking) tokens, billed ${billed.usd:.6f}")  # fmt: skip

    # -------------------------------------------------- run
    def run(self) -> int:
        if None in self.slugs:
            self.say("refused: preflight blocked: OpenRouter Auto slugs not confirmed")
            return EXIT_REFUSED
        if not self.dry_run and m2_schema.AUTO_SHAPE_CHECKED is None:
            self.say("refused: preflight blocked: OpenRouter Auto request shape not re-read on "
                     "run day")  # fmt: skip
            return EXIT_REFUSED
        probes = build_probes(self.cfg)
        if probes_sha256(probes) != self.key.get("probes"):
            # the key must describe exactly the bodies about to be sent
            self.say("refused: the preflight key does not match the probe bodies")
            return EXIT_REFUSED
        if self.dry_run != (DRY_RUN_KEY_NAME in self.key):
            # a dry-run pass is always marked as one, and a real pass never is
            self.say("refused: the preflight key's dry-run marker does not match the run")
            return EXIT_REFUSED
        try:
            for probe in probes:
                self._probe(probe)
        except PreflightStop as stop:
            s = self.guard.summary()
            self.say(f"preflight stopped: {stop.code}; no pass recorded, "
                     f"${s['spent_usd']:.6f} billed, ${s['held_usd']:.6f} held at worst case "
                     "(estimate, unconfirmed)")  # fmt: skip
            return EXIT_STOP
        except SpendStop as stop:
            self.guard.invalidate_preflight("preflight_cap")
            s = self.guard.summary()
            what = "stopped at cap" if str(stop.reason).startswith("cap reached") else \
                "stopped by the spending guard"
            self.say(f"preflight {what}, ${s['spent_usd']:.6f} billed; no pass recorded")
            return EXIT_STOPPED
        date = (self.today or dt.date.today()).isoformat()
        self.guard.record_preflight({"key": self.key, "date": date, "probes": self.results,
                                     "invalidated": None})  # fmt: skip
        s = self.guard.summary()
        self.say(f"preflight passed: {len(self.results)} probes, ${s['spent_usd']:.6f} billed "
                 "(provider usage); recorded in the guard state")  # fmt: skip
        return EXIT_OK
