"""Milestone 2 run harness: answers, code tests, blind judge, under the hard spending guard
(docs/m2-protocol.md, sections 5-7 and 9). The CLI is scripts/m2_run.py.

Stages: `pilot` (pilot ids only), `tune` (tuning ids only, no OpenRouter Auto), `main` (the test
prefix of the chosen size) and `dry-run` (fake providers end to end, $0). OpenRouter Auto runs
on the pilot and the test split only (protocol, section 2), never on tuning.

Every attempt reserves its own worst case in the SpendGuard first: each HTTP retry (408, 409,
429, 5xx, timeout or a connection never established, at most 2 per round, D10(a); retry-after
honoured up to 60 s) and each judge parse retry, through the reserve(blind_id, attempt) callback
of ecoroute.m2.grading.grade (F4). A timeout stays held at its worst case
(`timeout_unconfirmed`); a connection never established sent nothing, so its reservation is
cancelled. A reply that stopped at its token limit is kept as it is and never continued (F3); a
refusal is an ok answer with text "" (error_kind refusal), graded like any answer (D9(a)).

Failed requests are pending, never scored (D10(b), D15): a request (answer or judge) whose round
fails writes no ScoreRecord; the stage ends with exit 6 while any request is pending, and each
resume is a new round (attempt numbers go on, each attempt its own record and reservation).

Hard stops (exit 5, no new attempt anywhere, the preflight pass invalidated): HTTP 400, 401,
403, 404 and every other non-retryable 4xx on any call, also inside an OpenRouter 200 body, and
a 200 body that cannot be used (an error with a bad or missing code, no content) (D9(d), D10(d));
a judge reply over the reasoning bound (F2, D7(c)); an Auto reply served by a model outside
allowed_models (D7(d)). Each is recorded with status "error" and a short code (no text is kept
for the Auto reply), never judged, and a resume stops again before any call. An OpenRouter
content-policy 403 (D16) drops its item for every system instead. A sandbox error stops the
stage (exit 4) with no score. The stats settings come only from load_config through
settings_from_config (F1).

Resumable: one JSONL of records per run (records.jsonl, CallRecord and ScoreRecord lines) under
data/m2/ (gitignored). A call id is stable (run, item, system, role, attempt), so a resumed run
skips every attempt already recorded, and every attempt the guard state already knows, and never
bills one twice. Answer text goes only to the content-addressed cache texts/<sha256>.txt next to
the records (for the judge and the human check); records hold ids, usage, cost and scores only.

Rule 3: no key, prompt or answer text in logs, errors or records.
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import logging
import os
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from ecoroute.m2 import fakes as m2_fakes
from ecoroute.m2 import schema as m2_schema
from ecoroute.m2.billing import (
    OPENROUTER_CARD_FEE_MIN_USD,
    TIER_GEO_FLAGS,
    SpendGuard,
    SpendStop,
    WorstCase,
    anthropic_worst_case,
    estimate_tokens,
    max_prices,
    openrouter_worst_case,
    usage_cost,
)
from ecoroute.m2.blinding import AnswerRef, make_blind_set, write_mapping
from ecoroute.m2.clients import (
    ANSWER_MAX_TOKENS,
    AUTO_MODEL,
    RETRY_AFTER_MAX_S,
    ClientError,
    Reply,
    RequestRefused,
)
from ecoroute.m2.grading import (
    JUDGE_MAX_TOKENS,
    JUDGE_REASONING_MAX_TOKENS,
    BlindItem,
    JudgeSettings,
    grade,
    judge_payload,
    judge_request_body,
    judge_worst_case,
    reasoning_within_bound,
)
from ecoroute.m2.sandbox import (
    DockerUnavailable,
    SandboxError,
    SandboxResult,
    extract_code,
    parse_tests,
)
from ecoroute.m2.schema import POLICY_REFUSAL, CallRecord, ScoreRecord, run_blockers
from ecoroute.m2.stats import settings_from_config
from ecoroute.routing.pricing import tokens_per_estimate

log = logging.getLogger(__name__)

EXIT_OK, EXIT_USAGE, EXIT_STOPPED, EXIT_REFUSED, EXIT_HARD_STOP = 0, 2, 3, 4, 5
EXIT_PENDING = 6  # D10(b): requests remain pending; run the same command again
# Code grading (the local Docker sandbox, $0) runs on its own pool of this size, whatever the
# API --workers flag says.
CODE_GRADE_WORKERS = 4
STAGE_SPLIT = {"pilot": "pilot", "tune": "tuning", "main": "test", "dry-run": "pilot"}
AUTO_STAGES = ("pilot", "main", "dry-run")

# U3 judge prices: https://openrouter.ai/google/gemini-4-carbon (read 2026-12-30): "Gemini 4
# Carbon costs $4.00/M input tokens and $20.00/M output tokens"; api/v1/models internal_reasoning
# 0.00002 $/token. No tokens_per_estimate: the ratio is unknown, so estimates use x1.0 (F7).
JUDGE_PRICES: dict[str, Any] = {
    "name": "google/gemini-4-carbon",
    "price_in_per_mtok": 4.0,
    "price_out_per_mtok": 20.0,
    "price_reasoning_per_mtok": 20.0,
    "prices_checked": "2026-12-30",
    "price_source": "https://openrouter.ai/google/gemini-4-carbon",
}
# Estimate: input tokens on top of the text estimate (message framing and the tokens the API
# adds, which are not documented), counted in every worst-case input.
FRAMING_TOKENS = 1000
GENERATION_TOLERANCE = 0.01

# Pre-run estimate basis (.agent/PLAN.md, "Cost estimates"): tokens per call before the
# tokenizer ratio, Auto priced as the dearest allowed model, judge per graded chat answer.
ESTIMATE_TOKENS = {"chat": (250, 700), "code": (500, 1000)}
ESTIMATE_JUDGE_TOKENS = (1400, 700)
ESTIMATE_BASIS = (
    "estimate, not measured: Claude and Auto chat 250 in / 700 out, code 500 / 1,000 tokens, "
    "x tokenizer ratio from configs/models.yaml; Auto priced as the dearest allowed model; judge "
    "1,400 in / 700 out per chat answer at the judge prices (ratio unknown, x1.0); OpenRouter "
    "card fee as the guard counts it; code graded by tests ($0)"
)
# D8(g): assumed thinking tokens per answer (model tokens, billed as output; low / central /
# high) and the input the API adds while thinking (model tokens). Assumptions, not measured
# (.agent/PLAN.md, D8 decisions); the pilot measures them.
ESTIMATE_THINKING_LEVELS = ("low", "central", "high")
ESTIMATE_THINKING_TOKENS = {"chat": (100, 500, 2000), "code": (200, 1000, 4000)}
ESTIMATE_API_INPUT_TOKENS = 300
THINKING_BASIS = (
    "estimate, not measured: thinking tokens per answer assumed (D8(g)) chat 100 / 500 / 2,000, "
    "code 200 / 1,000 / 4,000 (low / central / high) at the output price; plus "
    f"{ESTIMATE_API_INPUT_TOKENS} input tokens the API adds per answer (assumed, not documented)"
    "; the pilot measures both"
)
WORST_BASIS = (
    "estimate, worst case of the first attempt of every planned call: max_tokens output, thinking "
    f"included (D8: chat {ANSWER_MAX_TOKENS['chat']:,} / code {ANSWER_MAX_TOKENS['code']:,}; "
    f"judge {JUDGE_MAX_TOKENS:,} + {JUDGE_REASONING_MAX_TOKENS:,} reasoning), input chars/4 x "
    "tokenizer ratio + "
    f"{FRAMING_TOKENS} framing tokens (judge: ratio unknown, x1.0, answer counted at its "
    "max_tokens); each retry reserves its own worst case on top"
)


# Hard stops (protocol D7(c), D7(d), D10(d)). The attempt is recorded with status "error" and
# the code as error_kind, so a resume finds it and stops again before any call (exit 5). A
# request error that stops the run (D10(d)) is recorded as HARD_PREFIX + the client's short
# code, e.g. "hard_http_400" or "hard_error_in_200_bad_code".
HARD_JUDGE_OVER_BOUND = "judge_reasoning_over_bound"
HARD_AUTO_OUTSIDE = "auto_served_outside_allowed_models"
HARD_STOP_KINDS = (HARD_JUDGE_OVER_BOUND, HARD_AUTO_OUTSIDE)
HARD_PREFIX = "hard_"
# D16: an attempt rejected with a content-policy error; its item is dropped for every system.
POLICY_REFUSAL_KIND = "policy_refusal"
# D9(a): a refusal is an ok answer with text ""; error_kind "refusal", or "refusal_<category>"
# for an Anthropic refusal with a category (stop_details.category, a short code).
REFUSAL_KIND = "refusal"


def is_hard_stop_kind(kind: str | None) -> bool:
    """True for the error_kind of a recorded hard stop (a resume stops again before any call)."""
    return kind is not None and (kind in HARD_STOP_KINDS or kind.startswith(HARD_PREFIX))


def refusal_kind(category: str | None) -> str:
    """The error_kind of a refusal: "refusal" (no category) or "refusal_<category>"."""
    if category is None:
        return REFUSAL_KIND
    kind = f"{REFUSAL_KIND}_{category}"
    return kind if len(kind) <= 40 else f"{REFUSAL_KIND}_unrecognised"


class HardStop(RuntimeError):
    """A condition that must stop the whole run (not a cap): `code` is a short code."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class JudgeUnavailable(Exception):
    """Every HTTP attempt of one judge call failed: the grade is pending (D10(b))."""


class _Dropped(Exception):
    """The item was dropped by a content-policy error (D16): no further call for it."""


class _Cancelled(Exception):
    pass


# ---------------------------------------------------------------- items


@dataclass(frozen=True)
class WorkItem:
    """One manifest item with its text (memory only) and, for code, its hidden-test row."""

    item_id: str
    split: str
    endpoint: str
    text: str
    sha256: str
    rank: int = 0
    private: Mapping[str, Any] = field(default_factory=dict)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_items(
    cfg: Mapping, manifest: Mapping, cache_dir: str | Path, stage: str, size: str | None = None
) -> list[WorkItem]:
    """The items of a stage from the manifest and the local text cache: pilot ids for the pilot,
    tuning ids for tune, the first `size` test items (by rank) for main. Each text must match
    its manifest sha256."""
    split = STAGE_SPLIT[stage]
    out = []
    for ep in ("chat", "code"):
        sec = (manifest.get("endpoints") or {}).get(ep)
        if sec is None:
            raise ValueError(f"the manifest has no {ep} items (choose and select the dataset)")
        want = {str(r["id"]): r for r in sec["items"] if r["split"] == split}
        if stage == "main":
            n = int(cfg["split"]["sizes"][str(size)][ep])
            want = {k: r for k, r in want.items() if int(r["rank"]) < n}
        path = Path(cache_dir) / f"{ep}_items.jsonl"
        found = {}
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                m = want.get(str(row["id"]))
                if m is None:
                    continue
                if sha256_text(row["text"]) != m["sha256"]:
                    raise ValueError(f"cache text of {row['id']} does not match the manifest")
                found[str(row["id"])] = WorkItem(str(row["id"]), split, ep, row["text"],
                                                 m["sha256"], int(m["rank"]),
                                                 row.get("private") or {})  # fmt: skip
        missing = sorted(set(want) - set(found))
        if missing:
            raise ValueError(f"{len(missing)} {ep} item(s) missing from {path.name}")
        out.extend(sorted(found.values(), key=lambda it: it.rank))
    return out


def stage_blockers(
    cfg: Mapping, stage: str, size: str | None = None, today: dt.date | None = None
) -> list[str]:
    """run_blockers (which includes the Auto request shape, schema.AUTO_SHAPE_CHECKED) plus what
    the harness itself needs: judge prices no older than max_price_age_days, --size = split.size."""
    out = run_blockers(cfg, stage, today)
    if stage == "dry-run":
        return out
    today = today or dt.date.today()
    limit = cfg["max_price_age_days"]
    checked = dt.date.fromisoformat(JUDGE_PRICES["prices_checked"])
    if (today - checked).days > limit:
        out.append(f"judge prices checked {checked}, older than {limit} days")
    if stage == "main" and cfg["split"]["size"] is not None and str(cfg["split"]["size"]) != size:
        out.append(f"--size {size} differs from split.size {cfg['split']['size']}")
    return out


# ---------------------------------------------------------------- files


class Records:
    """Thread-safe JSONL of CallRecord and ScoreRecord lines, flushed after every line."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._calls: dict[str, CallRecord] = {}
        self._scores: dict[tuple[str, str], ScoreRecord] = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        d = json.loads(line)
                        if "grader" in d:
                            s = ScoreRecord.from_dict(d)
                            self._scores[(s.item_id, s.model)] = s
                        else:
                            c = CallRecord.from_dict(d)
                            self._calls[c.call_id] = c
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8", newline="\n")  # noqa: SIM115

    def _write(self, d: dict) -> None:
        self._fh.write(json.dumps(d, sort_keys=True) + "\n")
        self._fh.flush()

    def add_call(self, rec: CallRecord) -> None:
        with self._lock:
            if rec.call_id in self._calls:
                raise ValueError(f"call {rec.call_id} already recorded")
            self._calls[rec.call_id] = rec
            self._write(rec.to_dict())

    def add_score(self, rec: ScoreRecord) -> None:
        with self._lock:
            key = (rec.item_id, rec.model)
            old = self._scores.get(key)
            if old is not None and old.grader != "ungraded":  # D15(c): ungraded = pending
                raise ValueError(f"score of {rec.model} on {rec.item_id} already recorded")
            self._scores[key] = rec
            self._write(rec.to_dict())

    def call(self, call_id: str) -> CallRecord | None:
        with self._lock:
            return self._calls.get(call_id)

    def score(self, item_id: str, model: str) -> ScoreRecord | None:
        with self._lock:
            return self._scores.get((item_id, model))

    def graded(self, item_id: str, model: str) -> ScoreRecord | None:
        """The real grade (judge or tests); an `ungraded` record, which only older code wrote,
        counts as pending (D15(c)) and gives None."""
        s = self.score(item_id, model)
        return None if s is None or s.grader == "ungraded" else s

    def calls(self) -> list[CallRecord]:
        with self._lock:
            return list(self._calls.values())

    def scores(self) -> list[ScoreRecord]:
        with self._lock:
            return list(self._scores.values())

    def flush(self) -> None:
        with self._lock:
            self._fh.flush()
            os.fsync(self._fh.fileno())

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.flush()
                self._fh.close()


class TextStore:
    """Answer text by sha256 (texts/<sha256>.txt), for the judge and the human check only."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def put(self, text: str) -> str:
        sha = sha256_text(text)
        path = self.root / f"{sha}.txt"
        if not path.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{sha}.{threading.get_ident()}.tmp")
            tmp.write_text(text, encoding="utf-8", newline="")
            os.replace(tmp, path)
        return sha

    def get(self, sha: str) -> str:
        return (self.root / f"{sha}.txt").read_text(encoding="utf-8")


# ---------------------------------------------------------------- one call


@dataclass(frozen=True)
class CallSpec:
    item: WorkItem
    system: str  # the answering system: a catalog name or openrouter/auto
    role: str  # answer | judge
    provider: str  # anthropic | openrouter
    model: str  # requested model, as recorded
    body: dict
    worst: WorstCase
    entry: Mapping[str, Any] | None  # catalog entry (cost of Claude answers)
    prefix: str  # call ids are f"{prefix}{n}"
    target_call_id: str | None = None


_RETRY_STATUSES = frozenset(s for s in m2_schema.PREREGISTERED["calls.retry_on"]
                            if isinstance(s, int))  # fmt: skip


def _retryable(rec: CallRecord) -> bool:
    """D10(a) on a recorded failed attempt: 408, 409, 429, 5xx, a timeout or a connection never
    established (calls.retry_on). On resume every pending request gets a new round (D10(b));
    a hard stop or a content-policy drop is never retried."""
    if rec.status == "ok" or is_hard_stop_kind(rec.error_kind):
        return False
    if rec.error_kind == POLICY_REFUSAL_KIND:
        return False
    if rec.status == "timeout_unconfirmed":
        return rec.error_kind in ("timeout", "in_flight_at_resume")
    if rec.status == "error" and rec.error_kind == "connect_error":
        return True  # calls.retry_on connect_error: nothing was sent
    s = rec.http_status
    return s is not None and (s in _RETRY_STATUSES or 500 <= s <= 599)


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class Harness:
    """One stage of the M2 run. Clients are injected (tests and the dry run use fakes)."""

    def __init__(
        self,
        cfg: dict,
        stage: str,
        items: Sequence[WorkItem],
        guard: SpendGuard,
        out_dir: str | Path,
        *,
        anthropic: Any,
        openrouter: Any,
        sandbox: Any = None,
        workers: int = 4,
        run_id: str | None = None,
        backoff_s: float = 1.0,
        fee_rate: float | None = None,
        fee_min_usd: float = OPENROUTER_CARD_FEE_MIN_USD,
        printer: Callable[[str], None] = print,
        sleep: Callable[[float], None] | None = None,
    ):
        if stage not in STAGE_SPLIT:
            raise ValueError(f"unknown stage {stage!r}")
        if not 1 <= int(workers) <= 16:
            raise ValueError("workers must be 1-16")
        split = STAGE_SPLIT[stage]
        for it in items:
            if it.split != split:  # pilot only pilot ids, tune only tuning ids, main only test
                raise ValueError(f"stage {stage} takes {split} items only, got {it.split}")
        self.cfg = cfg
        self.stats_settings = settings_from_config(cfg)  # F1: the only way, no override
        self.judge = JudgeSettings.from_config(cfg)
        self.stage, self.items, self.guard = stage, list(items), guard
        self.out = Path(out_dir)
        self.anthropic, self.openrouter, self.sandbox = anthropic, openrouter, sandbox
        self.workers = int(workers)
        self.run_id = run_id or f"m2-{stage}"
        self.backoff_s = backoff_s
        self.fee_rate = cfg["systems"]["openrouter_auto"]["card_fee"] if fee_rate is None else fee_rate
        self.fee_min = fee_min_usd
        self.say = printer
        self.entries = cfg["_catalog_entries"]
        self.models = list(cfg["models"])
        self.slugs = list(cfg["systems"]["openrouter_auto"]["allowed_models"])
        self.auto = stage in AUTO_STAGES
        if self.auto and (None in self.slugs or len(self.slugs) != len(self.models)):
            raise ValueError("OpenRouter Auto needs the confirmed allowed_models slugs")
        if stage in m2_schema.AUTO_STAGES and m2_schema.AUTO_SHAPE_CHECKED is None:
            # every path to a paid Auto call goes through here, not only the CLI's blockers
            raise ValueError("refused: OpenRouter Auto request shape not re-read on run day")
        self.calls_cfg = cfg["calls"]
        self.max_attempts = 1 + int(self.calls_cfg["max_retries"])
        self.prices_checked = {n: str(e["prices_checked"]) for n, e in self.entries.items()}
        self.auto_prices = max_prices([self.entries[m] for m in self.models])
        self.auto_entry = dict(zip(self.slugs, (self.entries[m] for m in self.models)))
        self.records = Records(self.out / "records.jsonl")
        self.texts = TextStore(self.out / "texts")
        self.counts: Counter = Counter()
        self._count_lock = threading.Lock()
        self._halt = threading.Event()
        # the backoff wait (tests inject one that never sleeps); looked up at call time
        self._sleep = sleep if sleep is not None else (lambda s: time.sleep(s))
        self._retry_after: dict[str, float] = {}  # call id -> retry-after seconds (<= 60)
        # D16: item id -> {system, role, category} of the call that dropped it
        self.dropped: dict[str, dict[str, Any]] = {}
        self._drop_lock = threading.Lock()

    # -------------------------------------------------- helpers
    def systems(self) -> list[str]:
        return self.models + ([AUTO_MODEL] if self.auto else [])

    def _count(self, key: str, n: int = 1) -> None:
        with self._count_lock:
            self.counts[key] += n

    def _max_tokens(self, ep: str) -> int:
        return int(self.calls_cfg["max_tokens"][ep])

    def _system_prompt(self, ep: str) -> str | None:
        return self.calls_cfg["code_system_prompt"] if ep == "code" else None

    def _in_tokens(self, ep: str, text: str) -> int:
        return estimate_tokens((self._system_prompt(ep) or "") + text) + FRAMING_TOKENS

    def answer_spec(self, item: WorkItem, system: str) -> CallSpec:
        ep, mt, sp = item.endpoint, self._max_tokens(item.endpoint), self._system_prompt(item.endpoint)
        prefix = f"{self.run_id}:{item.item_id}:{system}:answer:a"
        if system == AUTO_MODEL:
            body = self.openrouter.auto_body(self.slugs, item.text, mt, sp)
            worst = openrouter_worst_case(self.auto_prices, self._in_tokens(ep, item.text), mt,
                                          reasoning_max_tokens=0)  # fmt: skip
            return CallSpec(item, system, "answer", "openrouter", AUTO_MODEL, body, worst, None,
                            prefix)  # fmt: skip
        e = self.entries[system]
        body = self.anthropic.body(e["api_id"], item.text, mt, sp)
        worst = anthropic_worst_case(e, self._in_tokens(ep, item.text), mt)
        return CallSpec(item, system, "answer", "anthropic", system, body, worst, e, prefix)

    def _judge_spec(self, item: WorkItem, system: str, bi: BlindItem, target: str) -> CallSpec:
        body = judge_request_body(self.judge, bi)
        self.openrouter.check_judge(body, self.judge.model, self.judge.max_tokens)  # F2
        n_in = estimate_tokens(judge_payload(self.judge.prompt, bi.prompt, bi.answer))
        worst = judge_worst_case(JUDGE_PRICES, n_in + FRAMING_TOKENS)
        prefix = f"{self.run_id}:{item.item_id}:{system}:judge:j"
        return CallSpec(item, system, "judge", "openrouter", self.judge.model, body, worst, None,
                        prefix, target)  # fmt: skip

    def _record(self, spec: CallSpec, n: int, started: str, **kw: Any) -> CallRecord:
        checked = (JUDGE_PRICES["prices_checked"] if spec.role == "judge"
                   else self.prices_checked[spec.system] if spec.system in self.prices_checked
                   else self.auto_prices["prices_checked"])  # fmt: skip
        rec = CallRecord(
            run_id=self.run_id, call_id=f"{spec.prefix}{n}", item_id=spec.item.item_id,
            item_sha256=spec.item.sha256, split=spec.item.split, endpoint=spec.item.endpoint,
            role=spec.role, provider=spec.provider, model=spec.model, attempt=n,
            status=kw.pop("status"), started_at=started, prices_checked=checked,
            worst_case_usd=spec.worst.usd, target_call_id=spec.target_call_id, **kw,
        )  # fmt: skip
        self.records.add_call(rec)
        return rec

    def _hard_stop(self, code: str) -> HardStop:
        """D10(d): no new attempt anywhere. Halt the workers and stop the guard, which wakes
        every reservation waiting in it with SpendStop. Called on every hard stop path, before
        the attempt that caused it is settled or cancelled, so the room that frees is never
        used. Returns the HardStop to raise."""
        self._halt.set()
        self.guard.stop(f"hard stop: {code}")
        self.guard.invalidate_preflight(code)  # D10(d), D11: the preflight pass no longer holds
        return HardStop(code)

    def _drop(self, item_id: str, system: str, role: str, category: str | None) -> None:
        """D16: the item leaves every system; the first call that dropped it is kept."""
        with self._drop_lock:
            if item_id not in self.dropped:
                self.dropped[item_id] = {"system": system, "role": role, "category": category}
                self._count("dropped_items")

    def _is_dropped(self, item_id: str) -> bool:
        with self._drop_lock:
            return item_id in self.dropped

    def _backoff(self, h: int, retry_after: float | None) -> None:
        """Wait before HTTP retry h (1, 2): backoff_s x h, or the retry-after of the failed
        attempt when longer (capped at 60 s, D10(a))."""
        wait = self.backoff_s * h
        if retry_after is not None:
            wait = max(wait, min(float(retry_after), RETRY_AFTER_MAX_S))
        self._sleep(wait)

    def _check_running(self) -> None:
        if self._halt.is_set():
            raise _Cancelled()

    def _known(self, spec: CallSpec, n: int) -> CallRecord | None:
        """The record of attempt n, or None if it was never attempted. An attempt the guard
        knows without a record (in flight when an earlier process ended) is recorded now as
        timeout_unconfirmed (in_flight_at_resume) and never sent again."""
        cid = f"{spec.prefix}{n}"
        rec = self.records.call(cid)
        if rec is not None:
            return rec
        if self.guard.status_of(cid) is not None:
            return self._record(spec, n, _now(), status="timeout_unconfirmed",
                                error_kind="in_flight_at_resume")  # fmt: skip
        return None

    def _reserve(self, spec: CallSpec, n: int):
        self._check_running()
        cid = f"{spec.prefix}{n}"
        return self.guard.reserve(cid, spec.worst, provider=spec.provider, role=spec.role)

    def _attempt(
        self, spec: CallSpec, n: int, res: Any = None
    ) -> tuple[Reply | None, CallRecord, bool]:
        """Reserve (unless `res` is already reserved), send and record ONE attempt.
        Returns (reply, record, retryable)."""
        cid = f"{spec.prefix}{n}"
        if res is None:
            res = self._reserve(spec, n)
        if self._halt.is_set():  # a hard stop came while reserve() waited: never send
            self.guard.cancel(res)
            raise _Cancelled()
        client =self.anthropic if spec.provider == "anthropic" else self.openrouter
        started, t0 = _now(), time.monotonic()
        self._count("attempts")
        try:
            reply = client.send(spec.body)
        except ClientError as err:
            return self._failed(spec, n, res, err, started, time.monotonic() - t0)
        except RequestRefused:
            self._hard_stop("request_refused")  # before the cancel frees room for a waiter
            self.guard.cancel(res)  # checked before sending: nothing was sent
            raise HardStop("request_refused") from None
        except BaseException:
            self.guard.hold(res, "client_exception")
            raise
        lat = time.monotonic() - t0
        entry = spec.entry
        if spec.system == AUTO_MODEL and spec.role == "answer":
            entry = self.auto_entry.get(reply.served_model or "")
        refusal = {}
        if spec.provider == "anthropic":  # D9(a): a refusal before any output may be $0
            refusal = {"stop_reason": reply.stop, "refusal_category": reply.refusal_category,
                       "output_blocks": reply.output_blocks}  # fmt: skip
        billed = usage_cost(spec.provider, reply.usage, entry, **refusal)
        if not billed.confirmed or billed.usage is None:
            kind = ("unconfirmed_tier_geo" if TIER_GEO_FLAGS.intersection(billed.flags)
                    else "missing_usage" if not billed.confirmed
                    else "missing_token_counts")  # fmt: skip
            rec = self._record(spec, n, started, status="error", http_status=reply.http_status,
                               error_kind=kind, latency_s=lat)  # fmt: skip
            self.guard.settle(res, billed)  # unconfirmed: held at worst case, the guard stops
            if billed.confirmed:
                return None, rec, False
            raise SpendStop(f"billed cost of {cid} unknown ({kind})", self.guard.summary())
        hard = None  # D7(c), D7(d): billed, recorded as an error (never usable), whole run stops
        if spec.role == "judge" and not reasoning_within_bound(reply.usage or {}):
            hard = HARD_JUDGE_OVER_BOUND  # F2: hard stop, not a flag
        elif spec.system == AUTO_MODEL and spec.role == "answer" and reply.served_model not in self.slugs:
            hard = HARD_AUTO_OUTSIDE  # clearance: the text is dropped, never stored or judged
        if hard is not None:
            self._hard_stop(hard)  # D10(d): before the settle frees room for a waiter
        answer_sha = None
        if spec.role == "answer" and hard is None:
            answer_sha = self.texts.put(reply.text)
        stop_kind = None
        if hard is None and (reply.refused or reply.stop == "refusal"):
            # D9(a): the system's answer, text "", judged or tested like any answer
            stop_kind = refusal_kind(reply.refusal_category)
            self._count("refusals")
            self._count(f"refusals:{reply.refusal_category or 'none'}")
        elif reply.stopped_at_limit and hard is None:  # F3: kept as it is, never continued
            stop_kind = "stop_at_limit"
            self._count("stopped_at_limit")
            if not reply.text:
                self._count("stopped_at_limit_without_text")  # D9(b)
        rec = self._record(
            spec, n, started, status="ok" if hard is None else "error",
            http_status=reply.http_status, usage=billed.usage, usage_source=billed.usage_source,
            cost_usd=billed.usd, provider_cost_usd=billed.provider_cost_usd,
            served_model=reply.served_model, answer_sha256=answer_sha,
            error_kind=hard or stop_kind, latency_s=lat,
        )  # fmt: skip
        self.guard.settle(res, billed)
        if spec.provider == "openrouter" and reply.generation_id:
            gc = self.openrouter.generation_cost(reply.generation_id)
            if gc is None:
                self._count("generation_check_unavailable")
            elif abs(gc - billed.usd) > max(1e-9, GENERATION_TOLERANCE * max(gc, billed.usd)):
                self._count("generation_cost_mismatch")
        if hard is not None:
            raise HardStop(hard)
        return reply, rec, False

    def _failed(
        self, spec: CallSpec, n: int, res: Any, err: ClientError, started: str, lat: float
    ) -> tuple[None, CallRecord, bool]:
        """Settle (or cancel or hold) and record one failed attempt. A hard stop (D10(d)) halts
        every worker before the attempt is settled, records it and raises HardStop; a
        content-policy error (D16) drops the item. Returns (None, record, retryable)."""
        cid = f"{spec.prefix}{n}"
        log.info("attempt %s failed: %s", cid, err.kind)
        if not err.sent:  # connect_error: never connected, nothing sent, nothing billed
            self.guard.cancel(res)
            self._count("connect_errors")
            rec = self._record(spec, n, started, status="error",
                               error_kind=err.kind, latency_s=lat)  # fmt: skip
            return None, rec, err.retryable
        if err.http_status is None:  # timeout or connection lost: billing unknown
            self.guard.hold(res, err.kind)
            self._count("timeouts_unconfirmed" if err.kind == "timeout" else "network_errors")
            rec = self._record(spec, n, started, status="timeout_unconfirmed",
                               error_kind=err.kind, latency_s=lat)  # fmt: skip
            return None, rec, err.retryable
        hard = HARD_PREFIX + err.kind if err.hard_stop else None
        if hard is not None:
            self._hard_stop(hard)  # D10(d): before the settle frees room for a waiter
        policy = err.outcome == POLICY_REFUSAL
        billed = self._settle_failed(spec, res, err)
        kind = hard or (POLICY_REFUSAL_KIND if policy else err.kind)
        rec = self._record(spec, n, started, status="error", http_status=err.http_status,
                           error_kind=kind, latency_s=lat, **billed)  # fmt: skip
        if hard is not None:
            self._count("hard_stops")
            raise HardStop(hard)
        if policy:  # D16: no further call for this item, for any system
            self._count("policy_refusals")
            self._drop(spec.item.item_id, spec.system, spec.role, err.error_type)
            return None, rec, False
        self._count("unexpected_stops" if err.kind == "unexpected_stop" else "http_errors")
        if err.retry_after_s is not None:
            self._retry_after[cid] = float(err.retry_after_s)
        return None, rec, err.retryable

    def _settle_failed(self, spec: CallSpec, res: Any, err: ClientError) -> dict[str, Any]:
        """Settle a failed attempt that got a response. An HTTP error status: guard.settle_error
        (OpenRouter $0, F8; Anthropic held at its worst case). A 200 (an unexpected stop, a body
        that cannot be used, an error inside an OpenRouter 200 body, D9(d)): its billed usage;
        for OpenRouter usage.cost, else the /api/v1/generation cost, else held at its worst
        case, and never $0 while its usage shows billed tokens. Returns the record fields of the
        billed usage ({} when none is confirmed)."""
        if not err.in_200 and err.http_status >= 400:
            self.guard.settle_error(res, err.http_status)
            return {}
        if spec.provider == "anthropic":
            if err.usage is None:
                self.guard.hold(res, "error_no_usage")
                return {}
            billed = usage_cost("anthropic", err.usage, spec.entry)
            self.guard.settle(res, billed)  # unconfirmed: held at worst case, the guard stops
            if not billed.confirmed or billed.usage is None:
                return {}
            return {"usage": billed.usage, "usage_source": billed.usage_source,
                    "cost_usd": billed.usd}  # fmt: skip
        billed = usage_cost("openrouter", err.usage) if err.usage is not None else None
        shows_billing = isinstance(err.usage, Mapping) and any(
            isinstance(err.usage.get(k), int) and not isinstance(err.usage.get(k), bool)
            and err.usage.get(k) > 0 for k in ("prompt_tokens", "completion_tokens"))  # fmt: skip
        usd = billed.usd if billed is not None else None
        if usd == 0 and shows_billing:
            usd = None  # tokens billed but a $0 cost: not confirmed
        if usd is None and err.generation_id:
            gc = self.openrouter.generation_cost(err.generation_id)
            if gc is not None and not (gc == 0 and shows_billing):
                usd = gc
        if usd is None:
            self.guard.hold(res, "error_in_200_unbilled")
            self._count("error_in_200_held")
            return {}
        self.guard.settle(res, usd)
        if billed is None or billed.usage is None:
            return {}
        return {"usage": billed.usage, "usage_source": billed.usage_source, "cost_usd": usd,
                "provider_cost_usd": billed.provider_cost_usd}  # fmt: skip

    def _answer(self, spec: CallSpec) -> CallRecord | None:
        """One answer call: its ok record, or None while it is pending (D10(b)) or its item was
        dropped (D16). The recorded attempts come first; without an ok one, this process runs a
        new round of 1 + max_retries attempts, numbered after the recorded ones."""
        n = 1
        while (known := self._known(spec, n)) is not None:
            if is_hard_stop_kind(known.error_kind):
                raise self._hard_stop(known.error_kind)
            if known.error_kind == POLICY_REFUSAL_KIND:
                self._drop(spec.item.item_id, spec.system, spec.role, None)
                return None
            if known.status == "ok":
                if spec.system == AUTO_MODEL and known.served_model not in self.slugs:
                    # never judged, whatever its status
                    raise self._hard_stop(HARD_AUTO_OUTSIDE)
                return known
            n += 1
        prev = None
        for h in range(self.max_attempts):
            if self._is_dropped(spec.item.item_id):
                return None
            if h:
                self._count("retries")
                self._backoff(h, self._retry_after.pop(prev, None))
            _, rec, retry = self._attempt(spec, n + h)
            if rec.status == "ok":
                return rec
            if not retry:
                break
            prev = rec.call_id
        if not self._is_dropped(spec.item.item_id):
            self._count("answers_pending")
        return None

    def _next_judge_n(self, spec: CallSpec) -> int:
        n = 1
        while self._known(spec, n) is not None:
            n += 1
        return n

    def _judge_one(self, bi: BlindItem, entry: Mapping[str, Any], by_id: Mapping) -> None:
        """One judge grade. A graded reply writes the ScoreRecord; a round whose HTTP attempts
        all fail (D10(b)) or whose reply does not parse after its parse retry (D15) writes none:
        the grade is pending, and each resume is a new round (attempt numbers go on)."""
        item, system = by_id[entry["item_id"]], entry["system"]
        if self.records.graded(item.item_id, system) is not None:
            return
        if self._is_dropped(item.item_id):
            return
        spec = self._judge_spec(item, system, bi, entry["answer_call_id"])
        for c in self.records.calls():
            if c.call_id.startswith(spec.prefix) and is_hard_stop_kind(c.error_kind):
                raise self._hard_stop(c.error_kind)  # D7(c): no further judge attempt on resume
        last_ok: dict[str, str] = {}
        pending: dict[str, Any] = {}

        def reserve(blind_id: str, attempt: int) -> None:
            # F4: grade() calls this before every parse attempt; it reserves that attempt's
            # worst case in the SpendGuard under a fresh call id (SpendStop: nothing is sent).
            if attempt > 1:
                self._count("judge_parse_retries")
            n = self._next_judge_n(spec)
            pending["first"] = (n, self._reserve(spec, n))

        def send(body: dict) -> str:
            prev = None
            for h in range(self.max_attempts):
                if h == 0:
                    n, res = pending.pop("first")
                else:  # an HTTP retry: its own reservation, inside _attempt
                    self._count("retries")
                    self._backoff(h, self._retry_after.pop(prev, None))
                    n, res = self._next_judge_n(spec), None
                reply, rec, retry = self._attempt(spec, n, res)
                if reply is not None:
                    last_ok["cid"] = rec.call_id
                    return reply.text
                if rec.error_kind == POLICY_REFUSAL_KIND:
                    raise _Dropped()
                if not retry:
                    break
                prev = rec.call_id
            raise JudgeUnavailable()

        try:  # D15(b): every round has its full parse retry
            outcome = grade(self.judge, bi, send, reserve)
        except JudgeUnavailable:
            self._count("judge_pending_http")
            return
        except _Dropped:
            return
        if outcome.status == "graded":
            self.records.add_score(ScoreRecord(
                self.run_id, item.item_id, item.split, "chat", system, "judge", outcome.q,
                outcome.raw_score, last_ok["cid"]))  # fmt: skip
        else:
            self._count("judge_pending_unparsed")
            self._count(f"judge_unparsed:{system}")

    def _grade_code(self, item: WorkItem, system: str, rec: CallRecord | None) -> None:
        """Hidden tests in the sandbox ($0). No ok answer (pending) or a dropped item: nothing.
        A SandboxError stops the stage (exit 4) with no score."""
        if self.records.graded(item.item_id, system) is not None:
            return
        if rec is None or self._is_dropped(item.item_id):
            return
        self._check_running()
        tests = parse_tests(self.cfg["datasets"]["code"]["name"], item.private)
        res = self.sandbox.grade(self.texts.get(rec.answer_sha256), tests)
        self.records.add_score(ScoreRecord(self.run_id, item.item_id, item.split, "code", system,
                                           "tests", res.q))  # fmt: skip

    def _pool(self, fn: Callable, tasks: Sequence[tuple], workers: int | None = None) -> list:
        """Run fn(*task) on a bounded pool (`workers`, default the API workers). The first
        HardStop or SpendStop halts the rest (no new attempt starts) and is re-raised after
        every worker has finished."""
        results: list = [None] * len(tasks)
        errors: list[BaseException] = []

        def run(i: int, task: tuple) -> None:
            try:
                results[i] = fn(*task)
            except _Cancelled:
                pass
            except BaseException as err:  # noqa: BLE001 - re-raised below
                self._halt.set()
                errors.append(err)

        with ThreadPoolExecutor(max_workers=workers or self.workers) as ex:
            for f in [ex.submit(run, i, t) for i, t in enumerate(tasks)]:
                f.result()
        if errors:
            for kind in (HardStop, SpendStop):
                for err in errors:
                    if isinstance(err, kind):
                        raise err
            raise errors[0]
        return results

    # -------------------------------------------------- plan
    def _fee(self, opr: float) -> float:
        return 0.0 if opr <= 0 else max(self.fee_min, self.fee_rate * opr)

    def plan(self) -> dict:
        """The labelled pre-run estimate and worst case of the work not done yet. The estimate
        is given low / central / high for the thinking assumption (D8(g)), the API-added input
        included; `estimate_usd` is the central one."""
        levels = ESTIMATE_THINKING_LEVELS
        est = {lv: {"anthropic": 0.0, "openrouter": 0.0} for lv in levels}
        worst = {"anthropic": 0.0, "openrouter": 0.0}
        jin, jout = ESTIMATE_JUDGE_TOKENS
        judge_est = (jin * JUDGE_PRICES["price_in_per_mtok"]
                     + jout * JUDGE_PRICES["price_out_per_mtok"]) / 1e6  # fmt: skip
        tmpl = estimate_tokens(self.judge.prompt)
        n_calls = n_judge = 0
        largest = 0.0  # the largest single first-attempt reservation, card fee included
        largest_call = 0.0  # the same without the card fee (one of several in flight)
        for it in self.items:
            tin, tout = ESTIMATE_TOKENS[it.endpoint]
            if self._is_dropped(it.item_id):
                continue
            for system in self.systems():
                if self.records.graded(it.item_id, system) is not None:
                    continue
                spec = self.answer_spec(it, system)
                done = self._done(spec)
                prices = self.auto_prices if system == AUTO_MODEL else self.entries[system]
                if not done:
                    r = tokens_per_estimate(prices) or 1.0
                    p_in = float(prices["price_in_per_mtok"])
                    p_out = float(prices["price_out_per_mtok"])
                    for lv, think in zip(levels, ESTIMATE_THINKING_TOKENS[it.endpoint]):
                        est[lv][spec.provider] += ((tin * r + ESTIMATE_API_INPUT_TOKENS) * p_in
                                                   + (tout * r + think) * p_out) / 1e6
                    worst[spec.provider] += spec.worst.usd
                    largest = max(largest, spec.worst.usd + (self._fee(spec.worst.usd)
                                  if spec.provider == "openrouter" else 0.0))  # fmt: skip
                    largest_call = max(largest_call, spec.worst.usd)
                    n_calls += 1
                if it.endpoint == "chat":
                    for lv in levels:
                        est[lv]["openrouter"] += judge_est
                    n_in = tmpl + estimate_tokens(it.text) + self._max_tokens("chat")
                    jwc = judge_worst_case(JUDGE_PRICES, n_in + FRAMING_TOKENS).usd
                    worst["openrouter"] += jwc
                    largest = max(largest, jwc + self._fee(jwc))
                    largest_call = max(largest_call, jwc)
                    n_judge += 1
        e = {lv: est[lv]["anthropic"] + est[lv]["openrouter"] + self._fee(est[lv]["openrouter"])
             for lv in levels}  # fmt: skip
        w = worst["anthropic"] + worst["openrouter"] + self._fee(worst["openrouter"])
        jw = judge_worst_case(JUDGE_PRICES, 1400).label()
        return {"estimate_usd": e["central"], "estimate_low_usd": e["low"],
                "estimate_high_usd": e["high"], "worst_usd": w, "answer_calls": n_calls,
                "judge_calls": n_judge, "estimate_openrouter_usd":
                    {lv: est[lv]["openrouter"] for lv in levels},
                "worst_openrouter_usd": worst["openrouter"], "largest_reservation_usd": largest,
                "largest_call_usd": largest_call,
                "estimate_basis": ESTIMATE_BASIS, "thinking_basis": THINKING_BASIS,
                "worst_basis": WORST_BASIS, "judge_worst_label": jw}  # fmt: skip

    def _done(self, spec: CallSpec) -> bool:
        """True when the answer call has an ok record (a pending one gets a new round)."""
        n = 1
        while (rec := self.records.call(f"{spec.prefix}{n}")) is not None:
            if rec.status == "ok":
                return True
            n += 1
        return False

    def pending(self) -> dict[str, list[tuple[str, str]]]:
        """D10(b), D15: (item, system) pairs without an ok answer, and with an ok answer but no
        grade, over the items not dropped (D16)."""
        answers, grades = [], []
        ok = {(c.item_id, c.model) for c in self.records.calls()
              if c.role == "answer" and c.status == "ok"}  # fmt: skip
        for it in self.items:
            if self._is_dropped(it.item_id):
                continue
            for s in self.systems():
                if (it.item_id, s) not in ok:
                    answers.append((it.item_id, s))
                elif self.records.graded(it.item_id, s) is None:
                    grades.append((it.item_id, s))
        return {"answers": answers, "grades": grades}

    # -------------------------------------------------- run
    def summary(self) -> dict:
        calls = self.records.calls()
        scores = self.records.scores()
        g = self.guard.summary()
        p = self.pending()
        return {
            "run_id": self.run_id,
            "stage": self.stage,
            "attempts": len(calls),
            "retries": sum(1 for c in calls if c.attempt > 1),
            "timeouts_unconfirmed": sum(1 for c in calls if c.status == "timeout_unconfirmed"),
            "connect_errors": sum(1 for c in calls if c.error_kind == "connect_error"),
            "http_errors": sum(1 for c in calls
                               if c.status == "error" and (c.http_status or 0) >= 400),
            "stopped_at_limit": sum(1 for c in calls if c.error_kind == "stop_at_limit"),
            "refusals": sum(1 for c in calls if c.status == "ok" and c.error_kind is not None
                            and (c.error_kind == REFUSAL_KIND
                                 or c.error_kind.startswith(REFUSAL_KIND + "_"))),
            "hard_stops": sum(1 for c in calls if is_hard_stop_kind(c.error_kind)),
            "policy_refusals": sum(1 for c in calls if c.error_kind == POLICY_REFUSAL_KIND),
            "scores": len(scores),
            "ungraded": sum(1 for s in scores if s.grader == "ungraded"),
            "pending_answers": len(p["answers"]),
            "pending_grades": len(p["grades"]),
            "pending": len(p["answers"]) + len(p["grades"]),
            "dropped": {k: dict(v) for k, v in sorted(self.dropped.items())},
            "billed_usd": g["spent_usd"],
            "held_usd": g["held_usd"],
            "committed_usd": g["committed_usd"],
            "max_usd": g["max_usd"],
            "counts": dict(self.counts),
        }

    def close(self) -> None:
        self.records.close()

    def run(self) -> int:
        try:
            return self._run()
        except SpendStop as stop:
            self.records.flush()
            s = self.guard.summary()
            if str(stop.reason).startswith("cap reached"):
                self.say(f"stopped at cap, ${s['spent_usd']:.6f} billed")
            else:
                self.say(f"stopped by the spending guard, ${s['spent_usd']:.6f} billed")
            self.say(f"held at worst case (estimate, unconfirmed): ${s['held_usd']:.6f}; "
                     "no extrapolation of the remaining work")  # fmt: skip
            return EXIT_STOPPED
        except HardStop as stop:
            self.records.flush()
            s = self.guard.summary()
            self.say(f"hard stop: {stop.code}, ${s['spent_usd']:.6f} billed")
            return EXIT_HARD_STOP
        except SandboxError as err:  # no score from a sandbox that failed
            self.records.flush()
            self.say(f"code grading stopped: sandbox error ({type(err).__name__}); check "
                     "`docker info`, then run the same command again")  # fmt: skip
            return EXIT_REFUSED
        finally:
            self.records.close()

    def _run(self) -> int:
        for c in self.records.calls():  # a resume after a hard stop stops again, before any call
            if is_hard_stop_kind(c.error_kind):
                raise self._hard_stop(c.error_kind)
            if c.error_kind == POLICY_REFUSAL_KIND:  # D16: dropped for good, on resume too
                self._drop(c.item_id, c.model, c.role, None)
        p = self.plan()
        self.say(f"pre-run estimate: ${p['estimate_usd']:.2f} central (low "
                 f"${p['estimate_low_usd']:.2f}, high ${p['estimate_high_usd']:.2f}; "
                 f"{p['estimate_basis']}; {p['thinking_basis']})")  # fmt: skip
        self.say(f"worst case: ${p['worst_usd']:.2f} ({p['worst_basis']})")
        self.say(f"judge worst case per attempt at 1,400 input tokens: {p['judge_worst_label']}")
        remaining = self.guard.summary()["remaining_usd"]
        if p["estimate_usd"] > remaining:
            self.say(f"refused: the estimate ${p['estimate_usd']:.2f} is above the remaining "
                     f"cap ${remaining:.2f}")  # fmt: skip
            return EXIT_REFUSED
        if p["worst_usd"] > remaining:
            self.say("note: the worst case is above the remaining cap; the guard stops the run "
                     "at the cap if it is reached")  # fmt: skip
        if any(it.endpoint == "code" for it in self.items):
            try:
                if self.sandbox is None:
                    raise DockerUnavailable("no sandbox")
                self.sandbox.check()
            except DockerUnavailable:
                self.say("code stage refused: Docker is not available; start Docker Desktop, "
                         "check `docker info`, then run again")  # fmt: skip
                return EXIT_REFUSED

        tasks = [(self.answer_spec(it, s),) for it in self.items for s in self.systems()]
        oks = self._pool(self._answer, tasks)
        ok_by = {(t[0].item.item_id, t[0].system): r for t, r in zip(tasks, oks)}

        code = [(it, s, ok_by[(it.item_id, s)]) for it in self.items if it.endpoint == "code"
                for s in self.systems()]  # fmt: skip
        self._pool(self._grade_code, code, workers=CODE_GRADE_WORKERS)

        refs = []
        for it in self.items:
            if it.endpoint != "chat" or self._is_dropped(it.item_id):
                continue
            for s in self.systems():
                rec = ok_by[(it.item_id, s)]
                if rec is None:  # pending (D10(b)): no score, retried on resume
                    continue
                model = rec.served_model if s == AUTO_MODEL else s
                refs.append(AnswerRef(it.item_id, s, model or s, it.text,
                                      self.texts.get(rec.answer_sha256), rec.call_id))  # fmt: skip
        if refs:
            blind, mapping = make_blind_set(refs, int(self.cfg["seed"]))
            write_mapping(self.out / "blind_mapping.json", mapping)
            by_id = {it.item_id: it for it in self.items}
            self._pool(self._judge_one, [(b, mapping["entries"][b.blind_id], by_id) for b in blind])

        s = self.summary()
        self.records.flush()
        self.say(f"done: {s['attempts']} attempts, {s['retries']} retries, "
                 f"{s['timeouts_unconfirmed']} unconfirmed timeouts, {s['pending']} pending, "
                 f"{s['stopped_at_limit']} stopped at max_tokens (kept as is), "
                 f"{s['refusals']} refusals, {len(s['dropped'])} items dropped "
                 "(content-policy error)")  # fmt: skip
        self.say(f"billed ${s['billed_usd']:.6f} (provider usage); held at worst case "
                 f"${s['held_usd']:.6f} (estimate, unconfirmed)")  # fmt: skip
        if s["pending"]:
            self.say(f"{s['pending']} request(s) pending ({s['pending_answers']} answers, "
                     f"{s['pending_grades']} grades): run the same command again")  # fmt: skip
            return EXIT_PENDING
        return EXIT_OK


# ---------------------------------------------------------------- dry run (fake providers, $0)

# The strict fakes' Claude slugs (ecoroute.m2.fakes.CLAUDE_SLUGS), in the order of cfg models.
DRY_RUN_SLUGS = m2_fakes.CLAUDE_SLUGS
DRY_RUN_CODE = "```python\ndef add(a, b):\n    return a + b\n```"
DRY_RUN_KEY = "dry-run-key"  # the only key the dry run's fakes accept (not a real key)


def dry_run_items() -> list[WorkItem]:
    """One synthetic chat item and one synthetic code item (no dataset text)."""
    chat = "Dry run: reply with one word."
    code = ("Dry run: write add(a, b) returning the sum.\nYour code should pass this test:\n"
            "assert add(1, 2) == 3")  # fmt: skip
    return [
        WorkItem("dry-run/chat-1", "pilot", "chat", chat, sha256_text(chat)),
        WorkItem("dry-run/code-1", "pilot", "code", code, sha256_text(code), 0,
                 {"test": "assert add(1, 2) == 3", "test_imports": []}),
    ]  # fmt: skip


def dry_run_config(cfg: dict) -> dict:
    """The loaded config with fake Auto slugs and a code dataset name, for the dry run only."""
    out = copy.deepcopy(cfg)
    out["systems"]["openrouter_auto"]["allowed_models"] = list(DRY_RUN_SLUGS)
    out["datasets"]["code"]["name"] = out["datasets"]["code"]["name"] or "mbppplus"
    return out


def dry_run_transports() -> tuple[httpx.MockTransport, httpx.MockTransport]:
    """httpx MockTransports for Anthropic and OpenRouter: the strict fakes of ecoroute.m2.fakes
    (they reject what the real APIs reject) in zero-usage mode ($0, 0 tokens), accepting only
    DRY_RUN_KEY."""
    anthropic = m2_fakes.FakeAnthropic(api_keys=(DRY_RUN_KEY,), zero_usage=True)
    openrouter = m2_fakes.FakeOpenRouter(api_keys=(DRY_RUN_KEY,), zero_usage=True)
    return anthropic.transport(), openrouter.transport()


class DryRunSandbox:
    """Stand-in for the Docker sandbox in the dry run only: it runs nothing, anywhere, and
    passes an answer that has a Python code block."""

    def check(self) -> str:
        return "dry-run"

    def grade(self, answer: str, tests: Any) -> SandboxResult:
        if extract_code(answer) is None:
            return SandboxResult("no_code", 0, tests.n_cases())
        return SandboxResult("pass", tests.n_cases(), tests.n_cases())
