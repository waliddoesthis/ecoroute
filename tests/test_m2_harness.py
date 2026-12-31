"""Milestone 2 run harness, clients and CLI (task 9), with follow-ups F1-F8.

Fake providers only (httpx MockTransport); sockets are blocked and counted. No paid API, no key.
"""

from __future__ import annotations

import copy
import importlib.util
import inspect
import json
import logging
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from ecoroute.m2 import clients as m2_clients
from ecoroute.m2 import harness as hs
from ecoroute.m2 import schema as m2_schema
from ecoroute.m2.billing import (
    SpendCapError,
    SpendGuard,
    anthropic_worst_case,
    openrouter_worst_case,
)
from ecoroute.m2.clients import (
    AnthropicClient,
    OpenRouterClient,
    RequestRefused,
    check_no_auxiliary,
)
from ecoroute.m2.grading import BlindItem, JudgeSettings, judge_worst_case
from ecoroute.m2.sandbox import DockerUnavailable, SandboxResult
from ecoroute.m2.schema import ConfigError, load_config
from ecoroute.m2.stats import Settings, settings_from_config

ROOT = Path(__file__).resolve().parent.parent
HAIKU, SONNET, OPUS = "claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6"
SLUGS = ["test/haiku", "test/sonnet", "test/opus"]
MARKER_KEY = "sk-or-MARKERKEY-0123456789"
MARKER_PROMPT = "PROMPTMARKER-7f3a"
MARKER_ANSWER = "ANSWERMARKER-91bc"


def _load_script():
    spec = importlib.util.spec_from_file_location("m2_run", ROOT / "scripts" / "m2_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m2_run = _load_script()


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    calls = []

    def refuse(*a, **k):
        calls.append(1)
        raise OSError("network blocked in tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    yield calls
    assert calls == [], "a test tried to open a network connection"


@pytest.fixture(autouse=True)
def auto_shape_checked(monkeypatch):
    # The Auto request shape is re-read on run day (schema.AUTO_SHAPE_CHECKED); the fake
    # providers stand for that day here. Tests of the refusal set it back to None.
    monkeypatch.setattr(m2_schema, "AUTO_SHAPE_CHECKED", "2026-12-30")


@pytest.fixture(scope="module")
def base_cfg():
    return load_config(ROOT / "configs" / "m2.yaml")


@pytest.fixture
def cfg(base_cfg):
    c = copy.deepcopy(base_cfg)
    c["systems"]["openrouter_auto"]["allowed_models"] = list(SLUGS)
    c["datasets"]["code"]["name"] = "mbppplus"
    return c


# ---------------------------------------------------------------- fakes


def chat_item(i, split="pilot", text=None):
    text = text or f"Question {i}: explain item {i} briefly."
    return hs.WorkItem(f"chat-{i}", split, "chat", text, hs.sha256_text(text), i)


def code_item(i, split="pilot"):
    text = f"Write add(a, b) #{i}.\nYour code should pass this test:\nassert add(1, 2) == 3"
    return hs.WorkItem(f"code-{i}", split, "code", text, hs.sha256_text(text), i,
                       {"test": "assert add(1, 2) == 3", "test_imports": []})  # fmt: skip


def anth_ok(body, text="Fine answer.", out=50, stop="end_turn"):
    return httpx.Response(200, json={
        "model": body["model"], "stop_reason": stop,
        "content": [{"type": "text", "text": text}],
        "usage": {"input_tokens": 30, "output_tokens": out, "service_tier": "standard",
                  "inference_geo": "global"},
    })  # fmt: skip


def or_ok(body, text, model, usage=None, finish="stop"):
    usage = usage or {"prompt_tokens": 30, "completion_tokens": 50, "cost": 0.0001}
    return httpx.Response(200, json={
        "id": "gen-1", "model": model,
        "choices": [{"message": {"content": text}, "finish_reason": finish}], "usage": usage,
    })  # fmt: skip


ANSWERS = {HAIKU: "Short answer.", SONNET: "Medium answer.", OPUS: "Long answer."}
JUDGE_USAGE = {"prompt_tokens": 500, "completion_tokens": 300, "cost": 0.008,
               "completion_tokens_details": {"reasoning_tokens": 200}}  # fmt: skip


class Fake:
    """Both providers. `anth(body, n)` and `judge(body, n)` / `auto(body, n)` may override the
    default reply; n counts the requests for the same (model, prompt) so far (1-based)."""

    def __init__(self, anth=None, auto=None, judge=None, delay=0.0):
        self.anth, self.auto, self.judge, self.delay = anth, auto, judge, delay
        self.bodies: list[tuple[str, dict]] = []
        self.headers: list[dict] = []
        self.seen: dict = {}
        self.lock = threading.Lock()

    def _n(self, kind, body):
        key = (kind, body["model"], json.dumps(body["messages"]))
        with self.lock:
            self.seen[key] = self.seen.get(key, 0) + 1
            self.bodies.append((kind, body))
            return self.seen[key]

    def count(self, kind=None, model=None):
        return sum(1 for k, b in self.bodies if (kind is None or k == kind)
                   and (model is None or b["model"] == model))  # fmt: skip

    def anthropic(self, request):
        self.headers.append(dict(request.headers))
        body = json.loads(request.content)
        n = self._n("anthropic", body)
        time.sleep(self.delay)
        r = self.anth(body, n) if self.anth else None
        if isinstance(r, Exception):
            raise r
        if r is not None:
            return r
        text = "```python\ndef add(a, b):\n    return a + b\n```" if "system" in body else None
        return anth_ok(body, text or ANSWERS.get(body["model"], "Fine."))

    def openrouter(self, request):
        if request.method == "GET":
            return httpx.Response(404, json={})
        self.headers.append(dict(request.headers))
        body = json.loads(request.content)
        kind = "auto" if body["model"] == "openrouter/auto" else "judge"
        n = self._n(kind, body)
        time.sleep(self.delay)
        fn = self.auto if kind == "auto" else self.judge
        r = fn(body, n) if fn else None
        if isinstance(r, Exception):
            raise r
        if r is not None:
            return r
        if kind == "auto":
            code = any(m["role"] == "system" for m in body["messages"])
            text = "```python\ndef add(a, b):\n    return a + b\n```" if code else "Auto answer."
            return or_ok(body, text, SLUGS[0])
        return or_ok(body, '{"reason": "ok", "score": 8}', body["model"], dict(JUDGE_USAGE))


class FakeSandbox:
    def __init__(self, docker=True):
        self.docker, self.graded = docker, 0

    def check(self):
        if not self.docker:
            raise DockerUnavailable("Docker daemon is not running")
        return "fake"

    def grade(self, answer, tests):
        self.graded += 1
        return SandboxResult("pass" if "def add" in answer else "fail", 1, 1)


def make(tmp_path, cfg, items, fake, *, cap=50, workers=2, stage="pilot", sandbox=None,
         state=None, out=None, key="test-key", fee=True, lines=None, sleep=None):  # fmt: skip
    kw = {} if fee else {"openrouter_fee_rate": 0, "openrouter_fee_min_usd": 0}
    guard = SpendGuard(cap, state or tmp_path / "state.json", **kw)
    a = AnthropicClient(key, timeout_s=5, transport=httpx.MockTransport(fake.anthropic))
    o = OpenRouterClient(key, timeout_s=5, transport=httpx.MockTransport(fake.openrouter))
    hkw = {} if fee else {"fee_rate": 0, "fee_min_usd": 0}
    if sleep is not None:
        hkw["sleep"] = sleep
    return hs.Harness(cfg, stage, items, guard, out or tmp_path / "run", anthropic=a,
                      openrouter=o, sandbox=sandbox or FakeSandbox(), workers=workers,
                      backoff_s=0, printer=(lines if lines is not None else []).append,
                      **hkw)  # fmt: skip


def records(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x]


def calls_of(path, **match):
    return [r for r in records(path) if "grader" not in r
            and all(r.get(k) == v for k, v in match.items())]  # fmt: skip


# ---------------------------------------------------------------- CLI: --max-usd, --state


class SpyEnv(dict):
    def __init__(self):
        super().__init__()
        self.read = []

    def get(self, k, default=None):
        self.read.append(k)
        return super().get(k, default)

    def __getitem__(self, k):
        self.read.append(k)
        return super().__getitem__(k)


@pytest.fixture
def no_clients(monkeypatch):
    built = []

    def refuse(self, *a, **k):
        built.append(1)
        raise AssertionError("an HTTP client was built")

    monkeypatch.setattr(httpx.Client, "__init__", refuse)
    return built


@pytest.mark.parametrize("argv", [
    ["--pilot"], ["--pilot", "--max-usd", "0"], ["--pilot", "--max-usd", "-1"],
    ["--pilot", "--max-usd", "nan"], ["--pilot", "--max-usd", "inf"],
    ["--pilot", "--max-usd", "abc"], ["--tune", "--max-usd", ""], ["--max-usd", "5"],
    ["--main", "--max-usd", "5", "--state", "s.json"], ["--dry-run"],
])  # fmt: skip
def test_missing_or_bad_max_usd_exits_2_before_any_client(argv, no_clients, capsys):
    env = SpyEnv()
    with pytest.raises(SystemExit) as e:
        m2_run.main(argv, environ=env)
    assert e.value.code == 2
    assert no_clients == [] and env.read == []


def test_f5_state_is_required_for_paid_stages(no_clients):
    for argv in (["--pilot", "--max-usd", "5"], ["--tune", "--max-usd", "5"],
                 ["--main", "--size", "100", "--max-usd", "5"]):  # fmt: skip
        with pytest.raises(SystemExit) as e:
            m2_run.main(argv, environ=SpyEnv())
        assert e.value.code == 2
    assert no_clients == []


def test_paid_stages_refused_while_blockers_exist(tmp_path, no_clients, capsys):
    for argv in (["--pilot"], ["--tune"], ["--main", "--size", "100"]):
        env = SpyEnv()
        code = m2_run.main([*argv, "--max-usd", "5", "--state", str(tmp_path / "s.json")],
                           environ=env)  # fmt: skip
        out = capsys.readouterr().out
        assert code == hs.EXIT_REFUSED and "refused" in out
        assert m2_schema.PREFLIGHT_BLOCKER in out  # D11: no passing preflight yet
        assert env.read == [] and no_clients == []
    assert not (tmp_path / "s.json").exists()


def test_stage_blockers_cover_prices_auto_shape_and_size(cfg, monkeypatch):
    import datetime as dt

    today = dt.date(2026, 12, 31)
    monkeypatch.setattr(m2_schema, "AUTO_SHAPE_CHECKED", None)
    for stage in ("pilot", "main"):
        assert any("request shape" in b for b in hs.stage_blockers(cfg, stage, "100", today))
        assert any("request shape" in b for b in m2_schema.run_blockers(cfg, stage, today))
    assert not any("request shape" in b for b in hs.stage_blockers(cfg, "tune", today=today))
    monkeypatch.setattr(m2_schema, "AUTO_SHAPE_CHECKED", "2026-12-31")
    # D11: pilot, tune and main also wait for a passing preflight (checked by the caller).
    assert hs.stage_blockers(cfg, "pilot", today=today) == [m2_schema.PREFLIGHT_BLOCKER]
    assert hs.stage_blockers(cfg, "preflight", today=today) == []
    late = dt.date(2027, 1, 10)
    for stage in ("pilot", "preflight"):
        got = hs.stage_blockers(cfg, stage, today=late)
        assert any("judge prices" in b for b in got) and any("prices checked" in b for b in got)
    assert any("split.size is not set" in b for b in hs.stage_blockers(cfg, "main", "100", today))
    cfg["split"]["size"] = "200"
    assert any("differs" in b for b in hs.stage_blockers(cfg, "main", "100", today))
    assert hs.stage_blockers(cfg, "main", "200", today) == [m2_schema.PREFLIGHT_BLOCKER]
    assert hs.stage_blockers(cfg, "dry-run") == []


def test_dry_run_cli_end_to_end_bills_nothing(tmp_path, capsys, no_network, monkeypatch):
    monkeypatch.setattr(m2_run, "ANSWER_ROOT", tmp_path)  # test-only answer root
    # $2: with D8's max_tokens one Opus or Auto code attempt reserves about $0.43, and the four
    # workers can hold up to about $1.4 at once (the fakes bill $0, the guard reserves anyway).
    code = m2_run.main(["--dry-run", "--max-usd", "2", "--data-dir", str(tmp_path / "d")],
                       environ=SpyEnv())  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0, out
    assert "billed $0.000000" in out and "pre-run estimate" in out and "worst case" in out
    recs = records(tmp_path / "d" / "records.jsonl")
    assert sum(1 for r in recs if r.get("role") == "answer") == 8  # 2 items x (3 + Auto)
    assert sum(1 for r in recs if r.get("role") == "judge") == 4  # one chat item x 4 systems
    assert sum(1 for r in recs if "grader" in r) == 8
    state = tmp_path / "d" / "guard_state.json"
    g = SpendGuard(2, state, openrouter_fee_rate=0, openrouter_fee_min_usd=0).summary()
    assert g["spent_usd"] == 0 and g["held_usd"] == 0


# ---------------------------------------------------------------- the run


def test_pilot_flow_and_call_settings(tmp_path, cfg):
    fake = Fake()
    sbx = FakeSandbox()
    lines = []
    h = make(tmp_path, cfg, [chat_item(1), chat_item(2), code_item(1)], fake, sandbox=sbx,
             lines=lines)  # fmt: skip
    assert h.run() == hs.EXIT_OK, lines
    assert any(x.startswith("pre-run estimate: $") and "estimate, not measured" in x for x in lines)
    assert any(x.startswith("worst case: $") for x in lines)
    recs = records(tmp_path / "run" / "records.jsonl")
    scores = [r for r in recs if "grader" in r]
    assert len(scores) == 12 and sbx.graded == 4
    assert {s["grader"] for s in scores} == {"judge", "tests"}
    # D8: Claude and Auto send only the allow-listed fields (no temperature, top_p, top_k,
    # thinking, effort or tools: each model's default), max_tokens per endpoint, one user turn.
    never = {"temperature", "top_p", "top_k", "thinking", "output_config", "reasoning", "tools",
             "tool_choice", "stream", "stop_sequences"}  # fmt: skip
    for kind, b in fake.bodies:
        if kind == "anthropic":
            assert set(b) == {"model", "max_tokens", "messages"} | ({"system"} & set(b))
            assert not never & set(b)
            assert b["max_tokens"] == (21333 if "system" in b else 16000)
            assert len(b["messages"]) == 1
        elif kind == "auto":
            assert set(b) == {"model", "max_tokens", "messages", "plugins"} and not never & set(b)
            assert b["plugins"] == [{"id": "auto-router", "allowed_models": SLUGS}]
            code = b["messages"][0]["role"] == "system"
            assert b["max_tokens"] == (21333 if code else 16000)
        else:  # judge (F2), unchanged by D8
            assert b["model"] == "google/gemini-4-carbon" and b["max_tokens"] == 2000
            assert b["reasoning"] == {"effort": "low"} and b["temperature"] == 0
    # D8: API version 2026-10-21, the key in x-api-key, no beta header.
    anth_headers = [h for h in fake.headers if "anthropic-version" in h]
    assert len(anth_headers) == fake.count("anthropic") == 9
    for h in anth_headers:
        assert h["anthropic-version"] == "2026-10-21" and h["x-api-key"] == "test-key"
        assert "anthropic-beta" not in h
    assert fake.count("judge") == 8  # 2 chat items x (3 Claude + Auto); code by tests
    auto = calls_of(tmp_path / "run" / "records.jsonl", model="openrouter/auto")
    assert all(r["served_model"] == SLUGS[0] for r in auto)
    assert (tmp_path / "run" / "blind_mapping.json").exists()


def test_tune_uses_no_auto_and_stage_split_is_enforced(tmp_path, cfg):
    fake = Fake()
    h = make(tmp_path, cfg, [chat_item(1, "tuning")], fake, stage="tune")
    assert h.systems() == [HAIKU, SONNET, OPUS]
    assert h.run() == 0 and fake.count("auto") == 0
    for stage, split in (("pilot", "tuning"), ("tune", "test"), ("main", "pilot")):
        with pytest.raises(ValueError, match="takes"):
            make(tmp_path / stage, cfg, [chat_item(1, split)], Fake(), stage=stage)


def _fixture_manifest(tmp_path):
    items = {"chat": [], "code": []}
    rows = {"chat": [], "code": []}
    plan = {"chat": [("pilot", 2), ("tuning", 2), ("test", 102)],
            "code": [("pilot", 1), ("tuning", 1), ("test", 32)]}  # fmt: skip
    for ep, parts in plan.items():
        for split, n in parts:
            for r in range(n):
                iid = f"{ep}-{split}-{r}"
                text = f"{ep} {split} {r}"
                items[ep].append({"id": iid, "sha256": hs.sha256_text(text), "split": split,
                                  "rank": r})  # fmt: skip
                rows[ep].append({"id": iid, "text": text, "private": {"test": "assert 1"}})
    cache = tmp_path / "cache"
    cache.mkdir()
    for ep, ep_rows in rows.items():
        (cache / f"{ep}_items.jsonl").write_text(
            "\n".join(json.dumps(r) for r in ep_rows) + "\n", encoding="utf-8")
    return {"endpoints": {ep: {"items": items[ep]} for ep in items}}, cache


def test_load_items_takes_only_the_stage_ids_and_the_size_prefix(tmp_path, cfg):
    manifest, cache = _fixture_manifest(tmp_path)
    pilot = hs.load_items(cfg, manifest, cache, "pilot")
    assert {i.split for i in pilot} == {"pilot"} and len(pilot) == 3
    tune = hs.load_items(cfg, manifest, cache, "tune")
    assert {i.split for i in tune} == {"tuning"} and len(tune) == 3
    main = hs.load_items(cfg, manifest, cache, "main", "100")
    chat = [i for i in main if i.endpoint == "chat"]
    code = [i for i in main if i.endpoint == "code"]
    assert len(chat) == 100 and len(code) == 30 and {i.split for i in main} == {"test"}
    assert max(i.rank for i in chat) == 99 and max(i.rank for i in code) == 29
    bad = json.loads(json.dumps(manifest))
    bad["endpoints"]["chat"]["items"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="does not match"):
        hs.load_items(cfg, bad, cache, "pilot")


def test_cap_stop_with_4_workers(tmp_path, cfg):
    # Every reply bills its full max_tokens, so the run costs far more than the estimate.
    fake = Fake(
        anth=lambda b, n: anth_ok(b, "x", out=b["max_tokens"]),
        judge=lambda b, n: or_ok(b, '{"reason": "ok", "score": 5}', b["model"],
                                 {"prompt_tokens": 600, "completion_tokens": 1900, "cost": 0.04,
                                  "completion_tokens_details": {"reasoning_tokens": 900}}),
        delay=0.01,
    )  # fmt: skip
    lines = []
    items = [chat_item(i, "tuning") for i in range(12)]
    h = make(tmp_path, cfg, items, fake, cap=2.5, workers=4, stage="tune", lines=lines)
    est = h.plan()["estimate_usd"]
    assert est < 2.5 < h.plan()["worst_usd"]
    assert h.run() == hs.EXIT_STOPPED
    assert any(x.startswith("stopped at cap, $") and x.endswith(" billed") for x in lines)
    g = SpendGuard(2.5, tmp_path / "state.json").summary()
    assert g["spent_usd"] <= 2.5 and g["committed_usd"] <= 2.5
    assert h.guard.peak_committed_usd <= 2.5
    recs = records(tmp_path / "run" / "records.jsonl")  # flushed and parseable
    assert recs and any("no extrapolation" in x for x in lines)


def test_retries_and_timeouts_are_counted_and_reserved(tmp_path, cfg):
    def anth(body, n):
        if body["model"] == HAIKU:
            if n == 1:
                return httpx.Response(429, json={"error": "slow down"})
            if n == 2:
                return httpx.ReadTimeout("timed out")
        if body["model"] == OPUS:
            return httpx.Response(503, json={"error": "overloaded"})
        return None

    fake = Fake(anth=anth)
    lines = []
    item = chat_item(1, "tuning")
    h = make(tmp_path, cfg, [item], fake, stage="tune", lines=lines)
    assert h.run() == hs.EXIT_PENDING  # D10(b): Opus is pending after its round
    path = tmp_path / "run" / "records.jsonl"
    haiku = sorted(calls_of(path, model=HAIKU, role="answer"), key=lambda r: r["attempt"])
    assert [(r["attempt"], r["status"], r["error_kind"]) for r in haiku] == [
        (1, "error", "http_429"), (2, "timeout_unconfirmed", "timeout"), (3, "ok", None)]
    opus = calls_of(path, model=OPUS, role="answer")
    assert len(opus) == 3 and {r["http_status"] for r in opus} == {503}  # max 2 retries
    assert fake.count("anthropic", HAIKU) == 3 and fake.count("anthropic", OPUS) == 3
    s = h.summary()
    assert s["retries"] == 4 and s["timeouts_unconfirmed"] == 1 and s["http_errors"] == 4
    assert s["pending_answers"] == 1 and s["pending_grades"] == 0 and s["pending"] == 1
    g = SpendGuard(50, tmp_path / "state.json").summary()
    assert g["attempts"] == 7 + 2  # 7 answer attempts + 2 judge (Haiku and Sonnet answered)
    assert g["held_usd"] > 0  # the timeout (and Anthropic errors) stay at worst case
    scores = [r for r in records(path) if "grader" in r]
    assert {r["model"] for r in scores} == {HAIKU, SONNET}  # no score for the failed request
    assert not [r for r in scores if r["grader"] == "ungraded"]
    assert any("1 unconfirmed timeouts" in x for x in lines)
    assert any("1 request(s) pending" in x and "run the same command again" in x for x in lines)

    # The resume is a new round: attempts 4-6, each with a new reservation, then ok.
    again = Fake(anth=lambda b, n: httpx.Response(503, json={}) if b["model"] == OPUS and n < 3
                 else None)  # fmt: skip
    h2 = make(tmp_path, cfg, [item], again, stage="tune")
    assert h2.run() == hs.EXIT_OK
    assert again.count("anthropic", OPUS) == 3 and again.count("anthropic", HAIKU) == 0
    opus = sorted(calls_of(path, model=OPUS, role="answer"), key=lambda r: r["attempt"])
    assert [(r["attempt"], r["status"]) for r in opus] == [
        (1, "error"), (2, "error"), (3, "error"), (4, "error"), (5, "error"), (6, "ok")]
    entries = _state_entries(tmp_path / "state.json")
    prefix = f"m2-tune:{item.item_id}:{OPUS}:answer:a"
    assert all(f"{prefix}{n}" in entries for n in range(1, 7))
    assert entries[f"{prefix}6"]["status"] == "settled"
    scores = [r for r in records(path) if "grader" in r]
    assert {r["model"] for r in scores} == {HAIKU, SONNET, OPUS}
    assert h2.summary()["pending"] == 0


def test_resume_skips_completed_calls_and_never_rebills(tmp_path, cfg):
    items = [chat_item(1, "tuning"), chat_item(2, "tuning")]
    first = Fake(judge=lambda b, n: RuntimeError("process ended"))
    h1 = make(tmp_path, cfg, items, first, stage="tune", workers=1)
    with pytest.raises(RuntimeError):  # the process ends during the first judge request
        h1.run()
    assert first.count("anthropic") == 6 and first.count("judge") == 1
    before = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))["entries"]

    second = Fake()
    h2 = make(tmp_path, cfg, items, second, stage="tune", workers=2)
    assert h2.run() == 0
    assert second.count("anthropic") == 0  # every answer was already recorded
    assert second.count("judge") == 6  # 5 not judged yet + the interrupted one under a new id
    judge = calls_of(tmp_path / "run" / "records.jsonl", role="judge", attempt=1)
    assert [r["error_kind"] for r in judge if r["status"] != "ok"] == ["in_flight_at_resume"]
    after = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))["entries"]
    assert set(before) <= set(after)
    for cid, e in before.items():
        assert after[cid]["billed"] == e["billed"]  # nothing settled twice
    third = Fake()
    h3 = make(tmp_path, cfg, items, third, stage="tune")
    assert h3.run() == 0 and third.bodies == []
    recs = records(tmp_path / "run" / "records.jsonl")
    ids = [r["call_id"] for r in recs if "grader" not in r]
    assert len(ids) == len(set(ids))


def test_resume_after_a_crash_in_flight_never_resends_that_attempt(tmp_path, cfg):
    g = SpendGuard(50, tmp_path / "state.json")
    g.reserve("m2-tune:chat-1:claude-haiku-5-5:answer:a1", 0.1, provider="anthropic")
    del g  # the process ended while a1 was in flight
    fake = Fake()
    h = make(tmp_path, cfg, [chat_item(1, "tuning")], fake, stage="tune")
    assert h.run() == 0
    haiku = sorted(calls_of(tmp_path / "run" / "records.jsonl", model=HAIKU, role="answer"),
                   key=lambda r: r["attempt"])  # fmt: skip
    assert [(r["attempt"], r["status"], r["error_kind"]) for r in haiku] == [
        (1, "timeout_unconfirmed", "in_flight_at_resume"), (2, "ok", None)]
    assert fake.count("anthropic", HAIKU) == 1
    assert SpendGuard(50, tmp_path / "state.json").summary()["held_usd"] >= 0.1


def test_connect_error_is_retried_with_its_reservation_cancelled(tmp_path, cfg):
    # Task 20: a connection never established sent nothing: the reservation is cancelled
    # (not held at the worst case) and the attempt is retryable.
    item = chat_item(1, "tuning")
    fake = Fake(anth=lambda b, n: httpx.ConnectError("refused")
                if b["model"] == HAIKU and n < 3 else None)  # fmt: skip
    h = make(tmp_path, cfg, [item], fake, stage="tune", workers=1)
    assert h.run() == 0
    recs = sorted(calls_of(tmp_path / "run" / "records.jsonl", model=HAIKU, role="answer"),
                  key=lambda r: r["attempt"])  # fmt: skip
    assert [(r["attempt"], r["status"], r["http_status"], r["error_kind"]) for r in recs] == [
        (1, "error", None, "connect_error"), (2, "error", None, "connect_error"),
        (3, "ok", 200, None)]  # fmt: skip
    assert fake.count("anthropic", HAIKU) == 3
    prefix = f"m2-tune:{item.item_id}:{HAIKU}:answer:a"
    entries = _state_entries(tmp_path / "state.json")
    assert f"{prefix}1" not in entries and f"{prefix}2" not in entries
    assert entries[f"{prefix}3"]["status"] == "settled"
    g = SpendGuard(50, tmp_path / "state.json").summary()
    assert g["held_usd"] == 0 and g["reserved_usd"] == 0
    s = h.summary()
    assert s["connect_errors"] == 2 and s["retries"] == 2
    assert s.get("timeouts_unconfirmed", 0) == 0 and s.get("network_errors", 0) == 0


def test_resume_retries_after_a_recorded_connect_error(tmp_path, cfg):
    item = chat_item(1, "tuning")

    def anth(b, n):
        if b["model"] != HAIKU:
            return None
        return httpx.ConnectError("refused") if n == 1 else RuntimeError("process ended")

    with pytest.raises(RuntimeError):
        make(tmp_path, cfg, [item], Fake(anth=anth), stage="tune", workers=1).run()
    fake = Fake()
    assert make(tmp_path, cfg, [item], fake, stage="tune", workers=1).run() == 0
    recs = sorted(calls_of(tmp_path / "run" / "records.jsonl", model=HAIKU, role="answer"),
                  key=lambda r: r["attempt"])  # fmt: skip
    assert [(r["attempt"], r["status"], r["error_kind"]) for r in recs] == [
        (1, "error", "connect_error"), (2, "timeout_unconfirmed", "in_flight_at_resume"),
        (3, "ok", None)]  # fmt: skip
    assert fake.count("anthropic", HAIKU) == 1


def test_marker_key_prompt_and_answer_never_logged_or_recorded(tmp_path, cfg, caplog):
    caplog.set_level(logging.DEBUG)

    def anth(body, n):
        if body["model"] == OPUS and n == 1:
            return httpx.Response(500, json={"error": f"echo {MARKER_PROMPT} {MARKER_KEY}"})
        return anth_ok(body, f"Answer {MARKER_ANSWER}.")

    fake = Fake(anth=anth, auto=lambda b, n: or_ok(b, f"Auto {MARKER_ANSWER}", SLUGS[1]))
    items = [chat_item(1, text=f"Please explain {MARKER_PROMPT} to me.")]
    lines = []
    h = make(tmp_path, cfg, items, fake, key=MARKER_KEY, lines=lines)
    assert h.run() == 0
    assert any(MARKER_KEY in (hd.get("x-api-key", "") + hd.get("authorization", ""))
               for hd in fake.headers)  # the key was really used  # fmt: skip
    run = tmp_path / "run"
    texts = [
        caplog.text,
        "\n".join(lines),
        (run / "records.jsonl").read_text(encoding="utf-8"),
        (tmp_path / "state.json").read_text(encoding="utf-8"),
        (run / "blind_mapping.json").read_text(encoding="utf-8"),
        repr(h.anthropic) + repr(h.openrouter),
    ]
    for t in texts:
        for marker in (MARKER_KEY, MARKER_PROMPT, MARKER_ANSWER):
            assert marker not in t
    cached = "".join(p.read_text(encoding="utf-8") for p in (run / "texts").glob("*.txt"))
    assert MARKER_ANSWER in cached  # answer text only in the gitignored text cache


def test_code_stage_refused_without_docker(tmp_path, cfg):
    fake = Fake()
    lines = []
    h = make(tmp_path, cfg, [chat_item(1), code_item(1)], fake,
             sandbox=FakeSandbox(docker=False), lines=lines)  # fmt: skip
    assert h.run() == hs.EXIT_REFUSED
    assert any("start Docker Desktop" in x for x in lines)
    assert fake.bodies == []


def test_refused_when_the_estimate_is_above_the_cap(tmp_path, cfg):
    fake = Fake()
    lines = []
    h = make(tmp_path, cfg, [chat_item(i) for i in range(20)], fake, cap=1, lines=lines)
    assert h.run() == hs.EXIT_REFUSED and fake.bodies == []
    assert any(x.startswith("refused: the estimate") for x in lines)


def test_oauth_tokens_refused():
    with pytest.raises(ValueError, match="OAuth"):
        AnthropicClient("sk-ant-oat01-abc", timeout_s=1)
    with pytest.raises(ValueError):
        OpenRouterClient("", timeout_s=1)


# ---------------------------------------------------------------- D8: request bodies


def test_d8_bodies_hold_only_the_allow_listed_fields(cfg):
    calls = cfg["calls"]
    assert m2_clients.ANTHROPIC_VERSION == calls["anthropic_version"] == "2026-10-21"
    assert m2_clients.CLAUDE_FIELDS == tuple(calls["request_fields"])
    assert m2_clients.AUTO_FIELDS == tuple(calls["auto_request_fields"])
    for system, ep in ((None, "chat"), (calls["code_system_prompt"], "code")):
        for model in (HAIKU, SONNET, OPUS):
            b = AnthropicClient.body(cfg["_catalog_entries"][model]["api_id"], "q",
                                     calls["max_tokens"][ep], system)  # fmt: skip
            assert "temperature" not in b
            assert set(b) == {"model", "max_tokens", "messages"} | ({"system"} if system else set())
            AnthropicClient.check(b, cfg["_catalog_entries"][model]["max_output_tokens"])
        a = OpenRouterClient.auto_body(SLUGS, "q", calls["max_tokens"][ep], system)
        assert "temperature" not in a and set(a) == set(calls["auto_request_fields"])
        OpenRouterClient.check_auto(a)


@pytest.mark.parametrize("change", [
    {"temperature": 0}, {"temperature": 1}, {"top_p": 0.99}, {"top_k": 5},
    {"thinking": {"type": "disabled"}}, {"thinking": {"type": "enabled", "budget_tokens": 1024}},
    {"thinking": {"type": "adaptive"}}, {"output_config": {"effort": "medium"}}, {"tools": []},
    {"tool_choice": {"type": "auto"}}, {"stream": False}, {"stop_sequences": ["x"]},
    {"metadata": {}}, {"service_tier": "auto"}, {"max_tokens": 2048}, {"max_tokens": 21333},
    {"max_tokens": 128001}, {"max_tokens": "16000"}, {"max_tokens": True}, {"system": ""},
    {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "{"}]},
])  # fmt: skip
def test_d8_claude_check_refuses_anything_outside_the_call_settings(change):
    ok = AnthropicClient.body(HAIKU, "q", 16000)
    AnthropicClient.check(ok)
    with pytest.raises(RequestRefused):
        AnthropicClient.check({**ok, **change})
    sent = []
    client = AnthropicClient("k", timeout_s=1, transport=httpx.MockTransport(
        lambda r: sent.append(r) or httpx.Response(500)))  # fmt: skip
    with pytest.raises(RequestRefused):
        client.send({**ok, **change})
    assert sent == []  # refused before anything is sent


def test_d8_code_bodies_use_the_code_max_tokens_and_the_catalog_limit(cfg):
    sp = cfg["calls"]["code_system_prompt"]
    code = AnthropicClient.body(OPUS, "q", 21333, sp)
    AnthropicClient.check(code, cfg["_catalog_entries"][OPUS]["max_output_tokens"])
    for wrong in (16000, 4096, 21334):
        with pytest.raises(RequestRefused, match="calls.max_tokens.code"):
            AnthropicClient.check({**code, "max_tokens": wrong})
    with pytest.raises(RequestRefused, match="max_output_tokens"):
        AnthropicClient.check(code, 21332)
    sent = []
    limits = {e["api_id"]: e["max_output_tokens"] for e in cfg["_catalog_entries"].values()}
    client = AnthropicClient("k", timeout_s=1, max_output_tokens={**limits, OPUS: 21332},
                             transport=httpx.MockTransport(
                                 lambda r: sent.append(r) or httpx.Response(500)))  # fmt: skip
    with pytest.raises(RequestRefused, match="max_output_tokens"):
        client.send(code)
    with pytest.raises(RequestRefused, match="no max_output_tokens"):
        client.send({**code, "model": "claude-unknown-model"})
    assert sent == []


@pytest.mark.parametrize("change", [
    {"temperature": 0}, {"top_p": 1}, {"top_k": 1}, {"reasoning": {"effort": "low"}},
    {"max_tokens": 2048}, {"max_tokens": 21333}, {"max_tokens": 65537}, {"stream": False},
    {"provider": {"order": ["anthropic"]}}, {"model": "anthropic/claude-haiku-5.5"},
    {"messages": [{"role": "system", "content": "s"}]}, {"plugins": None}, {"plugins": []},
    {"plugins": [{"id": "auto-router", "allowed_models": []}]},
    {"plugins": [{"id": "auto-router", "allowed_models": [""]}]},
])  # fmt: skip
def test_d8_auto_check_refuses_anything_outside_the_call_settings(change):
    ok = OpenRouterClient.auto_body(SLUGS, "q", 16000)
    OpenRouterClient.check_auto(ok)
    with pytest.raises(RequestRefused):
        OpenRouterClient.check_auto({**ok, **change})
    code = OpenRouterClient.auto_body(SLUGS, "q", 21333, "Solve it.")
    OpenRouterClient.check_auto(code)
    with pytest.raises(RequestRefused, match="calls.max_tokens.code"):
        OpenRouterClient.check_auto({**code, "max_tokens": 16000})
    sent = []
    client = OpenRouterClient("k", timeout_s=1, transport=httpx.MockTransport(
        lambda r: sent.append(r) or httpx.Response(500)))  # fmt: skip
    if change.get("model") is None:  # an Auto body: refused before anything is sent
        with pytest.raises(RequestRefused):
            client.send({**ok, **change})
        assert sent == []


# ---------------------------------------------------------------- F1-F8


def test_f1_stats_settings_only_from_load_config(cfg, base_cfg):
    assert settings_from_config(base_cfg) == Settings()
    with pytest.raises(ConfigError, match="overrides refused"):
        settings_from_config(base_cfg, resamples=100)
    import yaml

    raw = yaml.safe_load((ROOT / "configs" / "m2.yaml").read_text(encoding="utf-8"))
    with pytest.raises(ConfigError, match="load_config"):
        settings_from_config(raw)
    bad = copy.deepcopy(base_cfg)
    bad["pass_rule"]["delta"] = 0.10
    with pytest.raises(ConfigError, match="delta"):
        settings_from_config(bad)
    bad = copy.deepcopy(base_cfg)
    bad["split"]["sizes"]["100"]["chat"] = 50
    with pytest.raises(ConfigError, match="sizes"):
        settings_from_config(bad)
    params = inspect.signature(hs.Harness).parameters
    assert not any("setting" in p or "resample" in p for p in params)


def test_f1_harness_builds_its_stats_settings_from_the_config(tmp_path, cfg):
    h = make(tmp_path, cfg, [chat_item(1)], Fake())
    assert h.stats_settings == Settings()
    h.close()
    bad = copy.deepcopy(cfg)
    bad["pass_rule"]["bootstrap_resamples"] = 100
    with pytest.raises(ConfigError):
        make(tmp_path / "b", bad, [chat_item(1)], Fake())


def test_f2_judge_body_is_hard_bounded(cfg):
    js = JudgeSettings.from_config(cfg)
    ok = {"model": js.model, "temperature": 0, "reasoning": {"effort": "low"}, "max_tokens": 2000}
    OpenRouterClient.check_judge(ok, js.model, 2000)
    for change in ({"max_tokens": 2001}, {"reasoning": {"effort": "high"}}, {"temperature": 0.5},
                   {"reasoning": {"max_tokens": 4000}}):  # fmt: skip
        with pytest.raises(RequestRefused):
            OpenRouterClient.check_judge({**ok, **change}, js.model, 2000)
    with pytest.raises(RequestRefused):
        OpenRouterClient.check_judge({**ok, "max_tokens": 4000}, js.model, 4000)


def test_f2_reasoning_over_bound_is_a_hard_stop(tmp_path, cfg):
    over = {"prompt_tokens": 500, "completion_tokens": 2500, "cost": 0.06,
            "completion_tokens_details": {"reasoning_tokens": 2100}}  # fmt: skip
    fake = Fake(judge=lambda b, n: or_ok(b, '{"reason": "x", "score": 9}', b["model"], over))
    lines = []
    h = make(tmp_path, cfg, [chat_item(1, "tuning"), chat_item(2, "tuning")], fake,
             stage="tune", workers=1, lines=lines)  # fmt: skip
    assert h.run() == hs.EXIT_HARD_STOP
    assert any(x.startswith("hard stop: judge_reasoning_over_bound") for x in lines)
    assert fake.count("judge") == 1  # nothing after the stop
    judge = calls_of(tmp_path / "run" / "records.jsonl", role="judge")
    assert len(judge) == 1
    assert judge[0]["status"] == "error" and judge[0]["error_kind"] == "judge_reasoning_over_bound"
    assert judge[0]["cost_usd"] == 0.06  # billed, recorded
    assert not [r for r in records(tmp_path / "run" / "records.jsonl") if "grader" in r
                and r["grader"] == "judge"]  # fmt: skip


def test_f2_resume_after_the_reasoning_hard_stop_stops_again(tmp_path, cfg):
    # D7(c): the over-bound reply stops the whole run; a resume sends no new judge attempt.
    over = {"prompt_tokens": 500, "completion_tokens": 4500, "cost": 0.09,
            "completion_tokens_details": {"reasoning_tokens": 2500}}  # fmt: skip
    items = [chat_item(1, "tuning"), chat_item(2, "tuning")]
    first = Fake(judge=lambda b, n: or_ok(b, '{"score": 5}', b["model"], dict(over)))
    assert make(tmp_path, cfg, items, first, stage="tune", workers=1).run() == hs.EXIT_HARD_STOP
    assert first.count("anthropic") == 6 and first.count("judge") == 1
    before = (tmp_path / "state.json").read_text(encoding="utf-8")
    for _ in range(2):
        again, lines = Fake(), []
        h = make(tmp_path, cfg, items, again, stage="tune", workers=2, lines=lines)
        assert h.run() == hs.EXIT_HARD_STOP
        assert again.bodies == []  # no answer, no judge attempt
        assert any(x.startswith("hard stop: judge_reasoning_over_bound") for x in lines)
    assert (tmp_path / "state.json").read_text(encoding="utf-8") == before
    assert not [r for r in records(tmp_path / "run" / "records.jsonl") if "grader" in r]


def test_f3_a_reply_stopped_at_max_tokens_is_never_continued(tmp_path, cfg):
    fake = Fake(anth=lambda b, n: anth_ok(b, "cut", out=b["max_tokens"], stop="max_tokens"),
                auto=lambda b, n: or_ok(b, "cut", SLUGS[2], finish="length"))  # fmt: skip
    lines = []
    h = make(tmp_path, cfg, [chat_item(1)], fake, lines=lines)
    assert h.run() == 0
    assert fake.count("anthropic") == 3 and fake.count("auto") == 1  # one request each
    ans = calls_of(tmp_path / "run" / "records.jsonl", role="answer")
    assert len(ans) == 4
    assert all(r["status"] == "ok" and r["error_kind"] == "stop_at_limit" for r in ans)
    for _, b in fake.bodies:
        assert sum(1 for m in b["messages"] if m["role"] == "assistant") == 0
    judged = [r for r in records(tmp_path / "run" / "records.jsonl") if r.get("grader") == "judge"]
    assert len(judged) == 4  # graded as they are
    assert any("4 stopped at max_tokens" in x for x in lines)
    with pytest.raises(RequestRefused, match="continuation"):
        AnthropicClient.check({"model": HAIKU, "max_tokens": 16000, "messages": [
            {"role": "user", "content": "q"}, {"role": "assistant", "content": "partial"}]})
    with pytest.raises(RequestRefused, match="continuation"):
        OpenRouterClient.check_auto({**OpenRouterClient.auto_body(SLUGS, "q", 16000), "messages": [
            {"role": "user", "content": "q"}, {"role": "assistant", "content": "partial"}]})


def _judge_entries(state):
    entries = json.loads(Path(state).read_text(encoding="utf-8"))["entries"]
    return {k: v for k, v in entries.items() if v["role"] == "judge"}


def test_f4_every_parse_retry_and_http_retry_reserves_its_own_worst_case(tmp_path, cfg):
    def judge(body, n):
        if n == 1:
            return or_ok(body, "not json", body["model"], dict(JUDGE_USAGE))
        if n == 2:
            return httpx.Response(503, json={})
        return None

    fake = Fake(judge=judge)
    h = make(tmp_path, cfg, [chat_item(1, "tuning")], fake, stage="tune", workers=1)
    assert h.run() == 0
    entries = _judge_entries(tmp_path / "state.json")
    # Per answer: parse attempt 1 (j1, unparsable), parse attempt 2 = HTTP 503 (j2) + retry (j3).
    assert len(entries) == 9 and fake.count("judge") == 9
    assert {k.rsplit(":", 1)[1] for k in entries} == {"j1", "j2", "j3"}
    scores = [r for r in records(tmp_path / "run" / "records.jsonl") if r.get("grader") == "judge"]
    assert len(scores) == 3 and {s["raw_score"] for s in scores} == {8}
    assert all(s["judge_call_id"].endswith(":j3") for s in scores)


def test_f4_a_parse_retry_the_cap_refuses_is_never_sent(tmp_path, cfg):
    usage = {"prompt_tokens": 500, "completion_tokens": 300, "cost": 0.08}
    # The cap admits each answer's worst case (Opus: 16,000 max_tokens at $20/M, D8), but the
    # answers bill 10,000 output tokens each, so after them and one judge attempt less than a
    # judge attempt's worst case is left: the parse retry is refused before it is sent.
    fake = Fake(anth=lambda b, n: anth_ok(b, "x", out=10000),
                judge=lambda b, n: or_ok(b, "not json", b["model"], dict(usage)))  # fmt: skip
    lines = []
    item = chat_item(1, "tuning")
    h = make(tmp_path, cfg, [item], fake, stage="tune", workers=1, cap=0.45, fee=False,
             lines=lines)  # fmt: skip
    haiku_sonnet_billed = (30 * (0.1 + 2) + 10000 * (0.5 + 10)) / 1e6  # sent before Opus
    answers_billed = haiku_sonnet_billed + (30 * 4 + 10000 * 20) / 1e6
    assert haiku_sonnet_billed + h.answer_spec(item, OPUS).worst.usd <= 0.45  # Opus's fits
    assert h.plan()["estimate_usd"] < 0.45
    assert h.run() == hs.EXIT_STOPPED
    assert fake.count("anthropic") == 3
    assert fake.count("judge") == 1  # the parse retry was refused before sending
    (j1,) = [c for c in h.records.calls() if c.role == "judge"]
    assert answers_billed + 0.08 + j1.worst_case_usd > 0.45  # what the retry would have needed
    assert any(x.startswith("stopped at cap, $") for x in lines)


def test_f6_guard_state_entries_are_validated(tmp_path):
    good = {"provider": "anthropic", "role": "answer", "worst": "0.1", "status": "settled",
            "billed": "0.05", "flags": []}  # fmt: skip
    path = tmp_path / "s.json"
    SpendGuard(5, path)
    base = json.loads(path.read_text(encoding="utf-8"))
    base["entries"] = {"c1": good}
    path.write_text(json.dumps(base), encoding="utf-8")
    assert SpendGuard(5, path).summary()["spent_usd"] == 0.05
    bad_entries = [
        {**good, "status": "paid"}, {**good, "provider": "openai"}, {**good, "role": "x"},
        {**good, "billed": "-0.01"}, {**good, "worst": "0"}, {**good, "worst": "-1"},
        {**good, "billed": None}, {**good, "status": "held"}, {**good, "worst": "nan"},
        {**good, "flags": ["Has Text"]},
    ]  # fmt: skip
    for e in bad_entries:
        base["entries"] = {"c1": e}
        path.write_text(json.dumps(base), encoding="utf-8")
        with pytest.raises(SpendCapError):
            SpendGuard(5, path)


def test_f7_judge_worst_case_label_says_ratio_unknown():
    w = judge_worst_case(hs.JUDGE_PRICES, 1400)
    assert "ratio unknown, x1.0" in w.label() and "estimate" in w.label()
    assert w.input_tokens == 1400  # x1.0
    ratio = openrouter_worst_case({**hs.JUDGE_PRICES, "tokens_per_estimate": 1.3}, 1000, 10,
                                  reasoning_max_tokens=0)  # fmt: skip
    assert "ratio 1.3" in ratio.label() and "unknown" not in ratio.label()
    counted = openrouter_worst_case(hs.JUDGE_PRICES, 1000, 10, reasoning_max_tokens=0,
                                    estimated=False)  # fmt: skip
    assert "input counted" in counted.label()
    cfg = load_config(ROOT / "configs" / "m2.yaml")
    claude = anthropic_worst_case(cfg["_catalog_entries"][HAIKU], 1000, 2048)
    assert "tokenizer ratio" in claude.label() and "unknown" not in claude.label()


def test_f8_error_billing_quote_is_complete_and_no_auxiliary_service_is_sent(tmp_path):
    src = (ROOT / "src" / "ecoroute" / "m2" / "billing.py").read_text(encoding="utf-8")
    assert ('"An attempt that errors is not charged for its\n# model tokens ... auxiliary '
            'services ... may still be billed"') in src
    auto = OpenRouterClient.auto_body(SLUGS, "q", 16000)
    check_no_auxiliary(auto)
    check_no_auxiliary({"model": "google/gemini-4-carbon", "messages": []})
    bad = [
        {**auto, "plugins": [{"id": "web"}]},
        {**auto, "plugins": [{"id": "auto-router", "allowed_models": SLUGS}, {"id": "web"}]},
        {**auto, "plugins": [{"id": "auto-router", "allowed_models": SLUGS, "max_results": 5}]},
        {"model": "google/gemini-4-carbon", "plugins": [{"id": "auto-router",
                                                         "allowed_models": SLUGS}]},
        {**auto, "web_search_options": {"search_context_size": "low"}},
        {**auto, "tools": [{"type": "function"}]},
        {"model": "google/gemini-4-carbon:online", "messages": []},
    ]  # fmt: skip
    for body in bad:
        with pytest.raises(RequestRefused):
            check_no_auxiliary(body)
    sent = []
    client = OpenRouterClient("k", timeout_s=1, transport=httpx.MockTransport(
        lambda r: sent.append(r) or httpx.Response(200, json={})))  # fmt: skip
    with pytest.raises(RequestRefused):
        client.send({**auto, "plugins": [{"id": "web"}]})
    assert sent == []


def test_missing_usage_stops_the_run_and_is_held(tmp_path, cfg):
    def anth(body, n):
        if body["model"] == SONNET:
            return httpx.Response(200, json={"model": SONNET, "stop_reason": "end_turn",
                                             "content": [{"type": "text", "text": "x"}]})
        return None

    lines = []
    h = make(tmp_path, cfg, [chat_item(1, "tuning")], Fake(anth=anth), stage="tune",
             workers=1, lines=lines)
    assert h.run() == hs.EXIT_STOPPED
    assert any(x.startswith("stopped by the spending guard, $") for x in lines)
    rec = calls_of(tmp_path / "run" / "records.jsonl", model=SONNET)
    assert [r["error_kind"] for r in rec] == ["missing_usage"]
    assert SpendGuard(50, tmp_path / "state.json").summary()["held_usd"] > 0


UNCLEARED = "UNCLEAREDMARKER-5d2e"


def test_auto_served_outside_allowed_models_is_a_hard_stop(tmp_path, cfg):
    fake = Fake(auto=lambda b, n: or_ok(b, f"hi {UNCLEARED}", "openai/some-model"))
    lines = []
    h = make(tmp_path, cfg, [chat_item(1)], fake, lines=lines)
    assert h.run() == hs.EXIT_HARD_STOP
    assert any("auto_served_outside_allowed_models" in x for x in lines)
    run = tmp_path / "run"
    auto = calls_of(run / "records.jsonl", model="openrouter/auto")
    assert len(auto) == 1 and auto[0]["status"] == "error"
    assert auto[0]["error_kind"] == "auto_served_outside_allowed_models"
    assert auto[0]["answer_sha256"] is None and auto[0]["cost_usd"] == 0.0001  # billed, no text
    assert SpendGuard(50, tmp_path / "state.json").summary()["spent_usd"] >= 0.0001
    for t in (run / "texts").glob("*.txt"):
        assert UNCLEARED not in t.read_text(encoding="utf-8")  # the reply text is not kept
    assert fake.count("judge") == 0


def test_resume_after_auto_served_outside_allowed_models_stops_again(tmp_path, cfg):
    # Clearance: the uncleared reply is never usable, so a resume must not judge or score it.
    first = Fake(auto=lambda b, n: or_ok(b, "hi", "openai/some-model"))
    assert make(tmp_path, cfg, [chat_item(1)], first).run() == hs.EXIT_HARD_STOP
    before = (tmp_path / "state.json").read_text(encoding="utf-8")
    for _ in range(2):
        again, lines = Fake(), []
        h = make(tmp_path, cfg, [chat_item(1)], again, lines=lines)
        assert h.run() == hs.EXIT_HARD_STOP
        assert any("auto_served_outside_allowed_models" in x for x in lines)
        assert again.bodies == []  # nothing sent: no answer, no judge
    assert (tmp_path / "state.json").read_text(encoding="utf-8") == before
    scores = [r for r in records(tmp_path / "run" / "records.jsonl") if "grader" in r]
    assert not [r for r in scores if r["model"] == "openrouter/auto"]
    assert not [r for r in scores if r["grader"] == "judge"]


def test_an_ok_auto_record_of_a_model_outside_the_pool_is_never_judged(tmp_path, cfg):
    # An "ok" Auto record whose served model is not in allowed_models (e.g. the pool changed
    # between runs) is never used: the resume stops (exit 5) before judging it.
    wide = copy.deepcopy(cfg)
    wide["systems"]["openrouter_auto"]["allowed_models"] = [*SLUGS[:2], "openai/some-model"]
    first = Fake(auto=lambda b, n: or_ok(b, "hi", "openai/some-model"),
                 judge=lambda b, n: RuntimeError("process ended"))  # fmt: skip
    with pytest.raises(RuntimeError):
        make(tmp_path, wide, [chat_item(1, "test")], first, stage="main", workers=1).run()
    ok = calls_of(tmp_path / "run" / "records.jsonl", model="openrouter/auto", status="ok")
    assert [r["served_model"] for r in ok] == ["openai/some-model"]
    again, lines = Fake(), []
    h = make(tmp_path, cfg, [chat_item(1, "test")], again, stage="main", lines=lines)
    assert h.run() == hs.EXIT_HARD_STOP and again.count("judge") == 0
    assert not [r for r in records(tmp_path / "run" / "records.jsonl") if "grader" in r
                and r["model"] == "openrouter/auto"]  # fmt: skip


def test_harness_refuses_paid_auto_stages_until_the_request_shape_is_checked(
    tmp_path, cfg, monkeypatch
):
    monkeypatch.setattr(m2_schema, "AUTO_SHAPE_CHECKED", None)
    for stage, split in (("pilot", "pilot"), ("main", "test")):
        with pytest.raises(ValueError, match="request shape"):
            make(tmp_path / stage, cfg, [chat_item(1, split)], Fake(), stage=stage)
    h = make(tmp_path / "tune", cfg, [chat_item(1, "tuning")], Fake(), stage="tune")
    h.close()  # tuning has no Auto


# ---------------------------------------------------------------- HTTP retries reserve in full


def _http_error(kind):
    if kind == "timeout":
        return httpx.ReadTimeout("timed out")
    return httpx.Response(int(kind), json={})


def _state_entries(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))["entries"]


def _squeeze_before_retry(monkeypatch, h, worst_of):
    """Before the first HTTP retry (at its backoff sleep), another worker takes all but half
    the retry's worst case, so the guard must refuse a retry that reserves its full worst case."""
    done = []

    def sleep(_s):
        if not done:
            done.append(1)
            worst = worst_of()
            rem = h.guard.summary()["remaining_usd"]
            h.guard.reserve("other-worker", rem - worst / 2, provider="anthropic")

    monkeypatch.setattr(hs, "time", SimpleNamespace(sleep=sleep, monotonic=time.monotonic))


@pytest.mark.parametrize("kind", ["429", "503", "timeout"])
def test_answer_http_retries_each_reserve_the_full_worst_case(tmp_path, cfg, kind):
    item = chat_item(1, "tuning")
    fake = Fake(anth=lambda b, n: _http_error(kind) if b["model"] == HAIKU and n < 3 else None)
    h = make(tmp_path, cfg, [item], fake, stage="tune", workers=1)
    worst = h.answer_spec(item, HAIKU).worst.usd
    assert h.run() == 0
    assert fake.count("anthropic", HAIKU) == 3
    entries = _state_entries(tmp_path / "state.json")
    prefix = f"m2-tune:{item.item_id}:{HAIKU}:answer:a"
    for n in (1, 2, 3):
        assert float(entries[f"{prefix}{n}"]["worst"]) == pytest.approx(worst, rel=1e-6)
    recs = sorted(calls_of(tmp_path / "run" / "records.jsonl", model=HAIKU, role="answer"),
                  key=lambda r: r["attempt"])  # fmt: skip
    assert [r["attempt"] for r in recs] == [1, 2, 3] and recs[-1]["status"] == "ok"


@pytest.mark.parametrize("kind", ["429", "503", "timeout"])
def test_answer_http_retry_the_cap_refuses_is_never_sent(tmp_path, cfg, kind, monkeypatch):
    item = chat_item(1, "tuning")
    fake = Fake(anth=lambda b, n: _http_error(kind) if b["model"] == HAIKU else None)
    lines = []
    h = make(tmp_path, cfg, [item], fake, stage="tune", workers=1, fee=False, lines=lines)
    _squeeze_before_retry(monkeypatch, h, lambda: h.answer_spec(item, HAIKU).worst.usd)
    assert h.run() == hs.EXIT_STOPPED
    assert fake.count("anthropic", HAIKU) == 1  # the retry was refused before sending
    assert fake.count("anthropic") == 1
    entries = _state_entries(tmp_path / "state.json")
    assert f"m2-tune:{item.item_id}:{HAIKU}:answer:a2" not in entries
    assert any(x.startswith("stopped at cap, $") for x in lines)


@pytest.mark.parametrize("kind", ["429", "503", "timeout"])
def test_judge_http_retries_each_reserve_the_full_worst_case(tmp_path, cfg, kind):
    fake = Fake(judge=lambda b, n: _http_error(kind) if n < 3 else None)
    h = make(tmp_path, cfg, [chat_item(1, "tuning")], fake, stage="tune", workers=1)
    assert h.run() == 0
    assert fake.count("judge") == 9  # 3 answers x (1 attempt + 2 HTTP retries)
    entries = _judge_entries(tmp_path / "state.json")
    recs = {r["call_id"]: r for r in calls_of(tmp_path / "run" / "records.jsonl", role="judge")}
    assert set(entries) == set(recs) and len(recs) == 9
    by_prefix: dict = {}
    for cid, e in entries.items():
        assert float(e["worst"]) == pytest.approx(recs[cid]["worst_case_usd"], rel=1e-6)
        by_prefix.setdefault(cid.rsplit(":", 1)[0], []).append(float(e["worst"]))
    for worsts in by_prefix.values():  # j1, j2, j3 of one judge call reserve the same
        assert len(worsts) == 3 and max(worsts) == pytest.approx(min(worsts), rel=1e-9)
        assert min(worsts) > 0.05  # judge worst case: 2,000 + 2,000 tokens at $20/M
    scores = [r for r in records(tmp_path / "run" / "records.jsonl") if r.get("grader") == "judge"]
    assert len(scores) == 3 and all(s["judge_call_id"].endswith(":j3") for s in scores)


@pytest.mark.parametrize("kind", ["429", "503", "timeout"])
def test_judge_http_retry_the_cap_refuses_is_never_sent(tmp_path, cfg, kind, monkeypatch):
    fake = Fake(judge=lambda b, n: _http_error(kind))
    lines = []
    h = make(tmp_path, cfg, [chat_item(1, "tuning")], fake, stage="tune", workers=1, fee=False,
             lines=lines)  # fmt: skip

    def judge_worst():
        (rec,) = [c for c in h.records.calls() if c.role == "judge"]
        return rec.worst_case_usd

    _squeeze_before_retry(monkeypatch, h, judge_worst)
    assert h.run() == hs.EXIT_STOPPED
    assert fake.count("anthropic") == 3 and fake.count("judge") == 1  # retry never sent
    assert len(_judge_entries(tmp_path / "state.json")) == 1
    assert any(x.startswith("stopped at cap, $") for x in lines)


# ---------------------------------------------------------------- CLI: answer text only in data/m2/


def test_paid_stage_refuses_a_data_dir_outside_data_m2(tmp_path, no_clients, capsys):
    for data_dir in (tmp_path / "elsewhere", m2_run.ANSWER_ROOT / ".." / "outside"):
        env = SpyEnv()
        code = m2_run.main(["--pilot", "--max-usd", "5", "--state", str(tmp_path / "s.json"),
                            "--data-dir", str(data_dir)], environ=env)  # fmt: skip
        out = capsys.readouterr().out
        assert code == hs.EXIT_USAGE and "inside data/m2/" in out
        assert env.read == [] and no_clients == []
        assert not data_dir.exists()
    assert not (tmp_path / "s.json").exists()
    assert m2_run.inside_answer_root(m2_run.ROOT / "data" / "m2" / "answers" / "pilot")
    assert not m2_run.inside_answer_root(m2_run.ROOT / "data" / "m2x")


def test_paid_stage_accepts_a_data_dir_inside_the_answer_root(
    tmp_path, no_clients, capsys, monkeypatch
):
    monkeypatch.setattr(m2_run, "ANSWER_ROOT", tmp_path / "m2")  # test-only answer root
    code = m2_run.main(["--tune", "--max-usd", "5", "--state", str(tmp_path / "s.json"),
                        "--data-dir", str(tmp_path / "m2" / "tune")], environ=SpyEnv())
    out = capsys.readouterr().out
    assert code == hs.EXIT_REFUSED and "is blocked" in out  # past the path check
    assert not m2_run.inside_answer_root(m2_run.ROOT / "data" / "m2" / "x")


# ---------------------------------------------------------------- review fix: hard stop vs waiters

HARD_TIMEOUT_S = 15.0


class _BoundedCondition(threading.Condition):
    """A guard wait without a timeout fails after HARD_TIMEOUT_S instead of hanging."""

    def wait(self, timeout=None):
        if timeout is not None:
            return super().wait(timeout)
        if not super().wait(HARD_TIMEOUT_S):
            raise AssertionError("SpendGuard.reserve() still waiting after the hard timeout")
        return True


def _bounded(guard):
    guard._cond = _BoundedCondition(guard._lock)
    return guard


def _start(fn):
    box = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as err:  # noqa: BLE001 - checked by the test
            box["error"] = err

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, box


def _until(cond):
    deadline = time.monotonic() + HARD_TIMEOUT_S
    while not cond():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.001)


def _join(t):
    t.join(HARD_TIMEOUT_S)
    assert not t.is_alive(), "thread still blocked after the hard timeout"


OVER_BOUND = {"prompt_tokens": 500, "completion_tokens": 2500, "cost": 0.06,
              "completion_tokens_details": {"reasoning_tokens": 2100}}  # fmt: skip


@pytest.mark.parametrize("hard", ["auto_outside", "judge_over_bound", "request_refused"])
def test_a_hard_stop_wakes_a_waiting_worker_and_no_attempt_follows(tmp_path, cfg, hard):
    # The reviewer's scenario: worker A's attempt is in flight; worker B waits in reserve()
    # because A's worst case leaves no room; A ends in a hard stop and settles (or cancels)
    # far below its worst case. B must not get the freed room: no new attempt anywhere.
    gate = threading.Event()

    def held(reply):
        def fn(body, n):
            assert gate.wait(HARD_TIMEOUT_S)
            return reply(body)
        return fn

    fake = Fake(auto=held(lambda b: or_ok(b, "hi", "openai/some-model")),
                judge=held(lambda b: or_ok(b, '{"score": 9}', b["model"], dict(OVER_BOUND))))
    h = make(tmp_path, cfg, [chat_item(1)], fake, fee=False)
    item = h.items[0]
    spec_a = h.answer_spec(item, hs.AUTO_MODEL)
    if hard == "judge_over_bound":
        spec_a = h._judge_spec(item, HAIKU, BlindItem("b1", item.text, "An answer."),
                               f"{h.run_id}:{item.item_id}:{HAIKU}:answer:a1")  # fmt: skip
    if hard == "request_refused":
        def refused(body):
            assert gate.wait(HARD_TIMEOUT_S)
            raise RequestRefused("refused before sending")
        h.openrouter.send = refused
    spec_b = h.answer_spec(item, HAIKU)
    wa, wb = spec_a.worst.usd, spec_b.worst.usd
    cap = max(wa, wb) + 0.5 * min(wa, wb)  # each fits alone, both together do not
    h.guard = _bounded(SpendGuard(cap, tmp_path / "tight.json", openrouter_fee_rate=0,
                                  openrouter_fee_min_usd=0))  # fmt: skip
    ta, box_a = _start(lambda: h._attempt(spec_a, 1))
    _until(lambda: h.guard.summary()["reserved_usd"] > 0)  # A is in flight
    tb, box_b = _start(lambda: h._answer(spec_b))
    _until(lambda: h.guard.waiting == 1)  # B waits for A
    gate.set()
    _join(ta)
    _join(tb)
    assert isinstance(box_a.get("error"), hs.HardStop)
    assert isinstance(box_b.get("error"), (hs.SpendStop, hs._Cancelled)), box_b
    assert fake.count("anthropic") == 0  # B's attempt was never sent
    assert h.guard.status_of(f"{spec_b.prefix}1") is None
    assert h.guard.summary()["reserved_usd"] == 0
    assert h.guard.stopped == f"hard stop: {box_a['error'].code}"


def test_a_reservation_granted_as_the_run_halts_is_cancelled_unsent(tmp_path, cfg):
    fake = Fake()
    h = make(tmp_path, cfg, [chat_item(1)], fake)
    spec = h.answer_spec(h.items[0], HAIKU)
    reserve = h.guard.reserve

    def reserve_then_halt(*args, **kwargs):
        res = reserve(*args, **kwargs)
        h._halt.set()  # a hard stop elsewhere while reserve() was returning
        return res

    h.guard.reserve = reserve_then_halt
    with pytest.raises(hs._Cancelled):
        h._attempt(spec, 1)
    assert fake.count() == 0 and h.guard.status_of(f"{spec.prefix}1") is None
    assert h.guard.summary()["reserved_usd"] == 0


@pytest.mark.parametrize("usage", [
    {"input_tokens": 30, "output_tokens": 5, "service_tier": "standard", "inference_geo": "us"},
    {"input_tokens": 30, "output_tokens": 5, "service_tier": "priority", "inference_geo": "global"},
    {"input_tokens": 30, "output_tokens": 5, "service_tier": None, "inference_geo": None},
    {"input_tokens": 30, "output_tokens": 5},
])  # fmt: skip
def test_unconfirmed_tier_or_geo_has_its_own_kind_and_stops(tmp_path, cfg, usage):
    def anth(body, n):
        if body["model"] == SONNET:
            return httpx.Response(200, json={"model": SONNET, "stop_reason": "end_turn",
                                             "content": [{"type": "text", "text": "x"}],
                                             "usage": usage})  # fmt: skip
        return None

    fake = Fake(anth=anth)
    h = make(tmp_path, cfg, [chat_item(1, "tuning"), chat_item(2, "tuning")], fake,
             stage="tune", workers=1)  # fmt: skip
    assert h.run() == hs.EXIT_STOPPED
    rec = calls_of(tmp_path / "run" / "records.jsonl", model=SONNET)
    assert [r["error_kind"] for r in rec] == ["unconfirmed_tier_geo"]
    assert fake.count("anthropic", SONNET) == 1
    assert SpendGuard(50, tmp_path / "state.json").summary()["held_usd"] > 0


@dataclass(frozen=True)
class _RefusalReply(m2_clients.Reply):
    refusal_category: str | None = None
    output_blocks: int | None = None


@pytest.mark.parametrize("category, blocks, free", [
    ("cyber", 0, True), (None, 0, True), ("bio", 0, False), ("cyber", 2, False),
])  # fmt: skip
def test_a_refusal_is_billed_per_the_refusal_table(tmp_path, cfg, category, blocks, free):
    fake = Fake()
    h = make(tmp_path, cfg, [chat_item(1)], fake)
    spec = h.answer_spec(h.items[0], HAIKU)
    usage = {"input_tokens": 1000, "output_tokens": 40, "service_tier": "standard",
             "inference_geo": "global"}  # fmt: skip
    h.anthropic.send = lambda body: _RefusalReply("", usage, "refusal", HAIKU, 200, None,
                                                  category, blocks)  # fmt: skip
    _, rec, _ = h._attempt(spec, 1)
    assert (rec.cost_usd == 0.0) == free
    assert h.guard.summary()["spent_usd"] == rec.cost_usd


# ---------------------------------------------------------------- task 22: pending and hard stops

PF_KEY = {"protocol": "a" * 64, "config": "b" * 64}
PF_PROBES = {"haiku": {"input_tokens": 10, "output_tokens": 5, "thinking_tokens": 0,
                       "cost_usd": 0.0001, "served_model": None}}  # fmt: skip


def _with_preflight(tmp_path):
    g = SpendGuard(50, tmp_path / "state.json")
    g.record_preflight({"key": PF_KEY, "date": "2026-12-31", "probes": PF_PROBES})
    assert g.preflight_passed(PF_KEY)


def _preflight_invalidated(tmp_path):
    return SpendGuard(50, tmp_path / "state.json").preflight()["invalidated"]


def _scores(path):
    return [r for r in records(path) if "grader" in r]


def _anth_error(status, etype="invalid_request_error"):
    return httpx.Response(status, json={"type": "error",
                                        "error": {"type": etype, "message": MARKER_PROMPT}})


def _or_error(status, etype=None):
    err = {"code": status, "message": MARKER_PROMPT}
    if etype:
        err["metadata"] = {"error_type": etype}
    return httpx.Response(status, json={"error": err})


def _no_failed_request_scored(path):
    """Every ScoreRecord is a real grade of an ok answer; no `ungraded` (q = 0) record."""
    ok = {(r["item_id"], r["model"]) for r in calls_of(path, role="answer", status="ok")}
    for s in _scores(path):
        assert s["grader"] in ("judge", "tests")
        assert (s["item_id"], s["model"]) in ok


@pytest.mark.parametrize("status", [400, 401, 403, 404, 402, 413, 422])
def test_d10d_an_anthropic_4xx_is_a_hard_stop_exit_5_no_score(tmp_path, cfg, status):
    _with_preflight(tmp_path)
    fake = Fake(anth=lambda b, n: _anth_error(status) if b["model"] == SONNET else None)
    lines = []
    h = make(tmp_path, cfg, [chat_item(1, "tuning"), chat_item(2, "tuning")], fake,
             stage="tune", workers=1, lines=lines)  # fmt: skip
    assert h.run() == hs.EXIT_HARD_STOP
    assert any(x.startswith(f"hard stop: hard_http_{status}") for x in lines)
    assert fake.count("anthropic", SONNET) == 1  # never retried
    assert fake.count("anthropic", OPUS) == 0 and fake.count("judge") == 0  # nothing after it
    path = tmp_path / "run" / "records.jsonl"
    (rec,) = calls_of(path, model=SONNET)
    assert (rec["status"], rec["http_status"], rec["error_kind"]) == (
        "error", status, f"hard_http_{status}")
    assert _scores(path) == []  # no score, and no ungraded (q = 0) record
    assert _preflight_invalidated(tmp_path) == f"hard_http_{status}"
    text = path.read_text(encoding="utf-8") + "\n".join(lines)
    assert MARKER_PROMPT not in text  # the error message is never kept
    before = (tmp_path / "state.json").read_text(encoding="utf-8")
    again, lines2 = Fake(), []
    h2 = make(tmp_path, cfg, [chat_item(1, "tuning"), chat_item(2, "tuning")], again,
              stage="tune", lines=lines2)  # fmt: skip
    assert h2.run() == hs.EXIT_HARD_STOP and again.bodies == []  # stops before any call
    assert (tmp_path / "state.json").read_text(encoding="utf-8") == before


@pytest.mark.parametrize("status", [401, 403, 404])
def test_d10d_a_judge_4xx_is_a_hard_stop(tmp_path, cfg, status):
    _with_preflight(tmp_path)
    fake = Fake(judge=lambda b, n: _or_error(status, "authentication" if status == 401 else None))
    h = make(tmp_path, cfg, [chat_item(1, "tuning")], fake, stage="tune", workers=1)
    assert h.run() == hs.EXIT_HARD_STOP
    assert fake.count("judge") == 1
    assert _scores(tmp_path / "run" / "records.jsonl") == []
    assert _preflight_invalidated(tmp_path) == f"hard_http_{status}"
    # OpenRouter does not charge an attempt that errors (F8): settled at $0, not held.
    (j,) = list(_judge_entries(tmp_path / "state.json").values())
    assert j["status"] == "settled" and float(j["billed"]) == 0


def _or_200(error, *, where="top", usage=None, gid="gen-err"):
    if where == "top":
        body = {"id": gid, "error": error}
    else:
        body = {"id": gid, "model": SLUGS[0], "choices": [{
            "finish_reason": "error", "error": error,
            "message": {"content": f"partial {MARKER_ANSWER}"}}]}
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


@pytest.mark.parametrize("where", ["top", "choice"])
def test_d10d_a_403_inside_an_auto_200_body_is_a_hard_stop(tmp_path, cfg, where):
    _with_preflight(tmp_path)
    err = {"code": 403, "message": MARKER_PROMPT, "metadata": {"error_type": "permission_denied"}}
    fake = Fake(auto=lambda b, n: _or_200(err, where=where))
    lines = []
    h = make(tmp_path, cfg, [chat_item(1)], fake, workers=1, lines=lines)
    assert h.run() == hs.EXIT_HARD_STOP
    assert fake.count("auto") == 1 and fake.count("judge") == 0
    path = tmp_path / "run" / "records.jsonl"
    (rec,) = calls_of(path, model="openrouter/auto")
    assert (rec["status"], rec["http_status"], rec["error_kind"]) == (
        "error", 403, "hard_http_403")
    assert _scores(path) == [] and _preflight_invalidated(tmp_path) == "hard_http_403"
    assert MARKER_ANSWER not in "".join(
        p.read_text(encoding="utf-8") for p in (tmp_path / "run" / "texts").glob("*.txt"))


@pytest.mark.parametrize("code", [None, 200, 600, "403"])
def test_d9d_a_200_with_error_and_a_bad_code_is_a_hard_stop(tmp_path, cfg, code):
    # Advisory (a): a ClientError with http_status 200 used to go to settle_error(res, 200).
    err = {"message": "x"} if code is None else {"code": code, "message": "x"}
    fake = Fake(auto=lambda b, n: _or_200(err, where="choice",
                                          usage={"prompt_tokens": 30, "completion_tokens": 2,
                                                 "cost": 0.0004}))  # fmt: skip
    lines = []
    h = make(tmp_path, cfg, [chat_item(1)], fake, workers=1, lines=lines)
    assert h.run() == hs.EXIT_HARD_STOP
    assert any("hard_error_in_200_bad_code" in x for x in lines)
    (rec,) = calls_of(tmp_path / "run" / "records.jsonl", model="openrouter/auto")
    assert rec["http_status"] == 200 and rec["error_kind"] == "hard_error_in_200_bad_code"
    assert rec["cost_usd"] == 0.0004  # billed from the usage in its body, never $0
    entry = _state_entries(tmp_path / "state.json")[rec["call_id"]]
    assert entry["status"] == "settled" and float(entry["billed"]) == 0.0004
    assert fake.count("auto") == 1 and _scores(tmp_path / "run" / "records.jsonl") == []


def test_d9c_an_unexpected_stop_is_a_failed_attempt_billed_from_its_usage(tmp_path, cfg):
    def anth(body, n):
        if body["model"] == HAIKU and n == 1:
            return httpx.Response(200, json={
                "model": HAIKU, "stop_reason": "tool_use", "content": [],
                "usage": {"input_tokens": 1000, "output_tokens": 100,
                          "service_tier": "standard", "inference_geo": "global"}})
        return None

    item = chat_item(1, "tuning")
    h = make(tmp_path, cfg, [item], Fake(anth=anth), stage="tune", workers=1)
    assert h.run() == hs.EXIT_PENDING  # failed attempt, not retried within its round
    path = tmp_path / "run" / "records.jsonl"
    (rec,) = calls_of(path, model=HAIKU)
    assert (rec["status"], rec["http_status"], rec["error_kind"]) == (
        "error", 200, "unexpected_stop")
    e = cfg["_catalog_entries"][HAIKU]
    billed = (1000 * e["price_in_per_mtok"] + 100 * e["price_out_per_mtok"]) / 1e6
    assert rec["cost_usd"] == pytest.approx(billed)
    entry = _state_entries(tmp_path / "state.json")[rec["call_id"]]
    assert entry["status"] == "settled" and float(entry["billed"]) == pytest.approx(billed)
    assert {s["model"] for s in _scores(path)} == {SONNET, OPUS}
    fake = Fake()
    assert make(tmp_path, cfg, [item], fake, stage="tune").run() == hs.EXIT_OK
    assert [r["attempt"] for r in calls_of(path, model=HAIKU, status="ok")] == [2]


@pytest.mark.parametrize("status", [408, 409])
def test_d10a_408_and_409_are_retried_within_the_round_and_on_resume(tmp_path, cfg, status):
    item = chat_item(1, "tuning")
    fake = Fake(anth=lambda b, n: _anth_error(status, "conflict_error")
                if b["model"] == HAIKU and n < 3 else None)  # fmt: skip
    assert make(tmp_path, cfg, [item], fake, stage="tune", workers=1).run() == hs.EXIT_OK
    assert fake.count("anthropic", HAIKU) == 3

    second = tmp_path / "second"
    second.mkdir()
    first = Fake(anth=lambda b, n: _anth_error(status) if b["model"] == HAIKU else None)
    h = make(second, cfg, [item], first, stage="tune", workers=1)
    assert h.run() == hs.EXIT_PENDING and first.count("anthropic", HAIKU) == 3
    recs = calls_of(second / "run" / "records.jsonl", model=HAIKU)
    assert all(hs._retryable(m2_schema.CallRecord.from_dict(r)) for r in recs)
    again = Fake()
    assert make(second, cfg, [item], again, stage="tune").run() == hs.EXIT_OK
    assert again.count("anthropic", HAIKU) == 1
    ok = calls_of(second / "run" / "records.jsonl", model=HAIKU, status="ok")
    assert [r["attempt"] for r in ok] == [4]


def test_retryable_on_resume_covers_the_d10a_statuses_only(tmp_path, cfg):
    item = chat_item(1, "tuning")
    h = make(tmp_path, cfg, [item], Fake(), stage="tune")
    spec = h.answer_spec(item, HAIKU)

    def rec(n, **kw):
        return h._record(spec, n, "2026-12-31T00:00:00+00:00", **kw)

    for n, st in enumerate((408, 409, 429, 500, 503, 529), start=1):
        assert hs._retryable(rec(n, status="error", http_status=st, error_kind=f"http_{st}"))
    for n, st in enumerate((400, 401, 403, 404, 422), start=10):
        assert not hs._retryable(rec(n, status="error", http_status=st,
                                     error_kind=f"hard_http_{st}"))  # fmt: skip
    assert not hs._retryable(rec(20, status="error", http_status=403, error_kind="policy_refusal"))
    assert hs._retryable(rec(21, status="error", error_kind="connect_error"))
    assert hs._retryable(rec(22, status="timeout_unconfirmed", error_kind="timeout"))
    h.close()


def test_d10a_retry_after_is_honoured_without_sleeping(tmp_path, cfg):
    def anth(body, n):
        if body["model"] == HAIKU and n == 1:
            return httpx.Response(429, headers={"retry-after": "7"}, json={})
        if body["model"] == SONNET and n == 1:
            return httpx.Response(529, headers={"retry-after": "120"}, json={})  # > 60: ignored
        return None

    def judge(body, n):
        if n == 1 and "Short answer." in json.dumps(body):
            return httpx.Response(503, headers={"retry-after": "12.5"}, json={})
        return None

    slept = []
    h = make(tmp_path, cfg, [chat_item(1, "tuning")], Fake(anth=anth, judge=judge),
             stage="tune", workers=1, sleep=slept.append)  # fmt: skip
    t0 = time.monotonic()
    assert h.run() == hs.EXIT_OK
    assert time.monotonic() - t0 < 5  # nothing really slept
    assert sorted(slept) == [0, 7.0, 12.5]  # backoff_s 0, or the retry-after when given
    assert max(slept) <= m2_clients.RETRY_AFTER_MAX_S


def test_backoff_takes_the_longer_of_backoff_and_retry_after(tmp_path, cfg):
    slept = []
    h = make(tmp_path, cfg, [chat_item(1, "tuning")], Fake(), stage="tune", sleep=slept.append)
    h.backoff_s = 2.0
    h._backoff(1, None)
    h._backoff(2, 1.0)
    h._backoff(1, 30.0)
    h._backoff(1, 500.0)  # capped at 60 s
    assert slept == [2.0, 4.0, 30.0, 60.0]
    h.close()


@pytest.mark.parametrize("case", ["usage_cost", "generation", "held", "tokens_but_zero",
                                  "zero_no_tokens"])  # fmt: skip
def test_d9d_200_with_error_billing(tmp_path, cfg, case):
    gid = "gen-err"
    usage, where, gen = None, "top", None
    if case == "usage_cost":
        usage, where = {"prompt_tokens": 30, "completion_tokens": 5, "cost": 0.002}, "choice"
    elif case == "generation":
        gen = 0.003
    elif case == "tokens_but_zero":
        usage, where, gen = {"prompt_tokens": 30, "completion_tokens": 0, "cost": 0}, "choice", 0
    elif case == "zero_no_tokens":
        usage, where = {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0}, "choice"
    err = {"code": 503, "message": "x", "metadata": {"error_type": "provider_overloaded"}}
    fake = Fake(auto=lambda b, n: _or_200(err, where=where, usage=usage, gid=gid) if n == 1
                else None)  # fmt: skip
    h = make(tmp_path, cfg, [chat_item(1)], fake, workers=1)
    h.openrouter.generation_cost = lambda g: gen if g == gid else None
    assert h.run() == hs.EXIT_OK  # 503 in the body: retried, then ok
    path = tmp_path / "run" / "records.jsonl"
    auto = sorted(calls_of(path, model="openrouter/auto"), key=lambda r: r["attempt"])
    assert [(r["attempt"], r["status"], r["http_status"]) for r in auto] == [
        (1, "error", 503), (2, "ok", 200)]
    entry = _state_entries(tmp_path / "state.json")[auto[0]["call_id"]]
    if case == "usage_cost":
        assert entry["status"] == "settled" and float(entry["billed"]) == 0.002
        assert auto[0]["cost_usd"] == 0.002 and auto[0]["provider_cost_usd"] == 0.002
    elif case == "generation":
        assert entry["status"] == "settled" and float(entry["billed"]) == 0.003
    elif case == "zero_no_tokens":
        assert entry["status"] == "settled" and float(entry["billed"]) == 0
    else:  # no cost known, or $0 while the usage shows billed tokens: held at worst case
        assert entry["status"] == "held"
        assert float(entry["worst"]) == pytest.approx(auto[0]["worst_case_usd"], rel=1e-6)
        assert auto[0]["cost_usd"] is None
        assert h.guard.summary()["held_usd"] >= auto[0]["worst_case_usd"] * 0.999


def test_d10b_judge_5xx_round_is_pending_and_the_resume_grades_it(tmp_path, cfg):
    item = chat_item(1, "tuning")
    fake = Fake(judge=lambda b, n: httpx.Response(503, json={}))
    lines = []
    h = make(tmp_path, cfg, [item], fake, stage="tune", workers=1, lines=lines)
    assert h.run() == hs.EXIT_PENDING
    assert fake.count("judge") == 9  # 3 answers x 3 HTTP attempts
    path = tmp_path / "run" / "records.jsonl"
    assert _scores(path) == []  # D10(b): pending, never ungraded or q = 0
    assert any("3 grades" in x for x in lines)
    again = Fake()
    assert make(tmp_path, cfg, [item], again, stage="tune").run() == hs.EXIT_OK
    assert again.count("judge") == 3 and again.count("anthropic") == 0
    scores = _scores(path)
    assert len(scores) == 3 and all(s["judge_call_id"].endswith(":j4") for s in scores)


def test_d15_unparsed_judge_reply_is_pending_and_regraded_on_resume(tmp_path, cfg):
    item = chat_item(1, "tuning")
    fake = Fake(judge=lambda b, n: or_ok(b, "not json", b["model"], dict(JUDGE_USAGE)))
    h = make(tmp_path, cfg, [item], fake, stage="tune", workers=1)
    assert h.run() == hs.EXIT_PENDING
    assert fake.count("judge") == 6  # each grade: 1 attempt + 1 parse retry
    assert _scores(tmp_path / "run" / "records.jsonl") == []
    again = Fake()
    assert make(tmp_path, cfg, [item], again, stage="tune").run() == hs.EXIT_OK
    assert again.count("judge") == 3  # a new round, attempt numbers go on (j3)
    scores = _scores(tmp_path / "run" / "records.jsonl")
    assert len(scores) == 3 and all(s["judge_call_id"].endswith(":j3") for s in scores)


def test_d15c_an_old_ungraded_record_is_pending_and_regraded(tmp_path, cfg):
    item = chat_item(1, "tuning")
    path = tmp_path / "run" / "records.jsonl"
    path.parent.mkdir(parents=True)
    old = m2_schema.ScoreRecord("m2-tune", item.item_id, "tuning", "chat", OPUS, "ungraded", None)
    path.write_text(json.dumps(old.to_dict(), sort_keys=True) + "\n", encoding="utf-8")
    fake = Fake()
    assert make(tmp_path, cfg, [item], fake, stage="tune").run() == hs.EXIT_OK
    assert fake.count("anthropic", OPUS) == 1 and fake.count("judge") == 3
    graded = hs.Records(path)
    assert graded.score(item.item_id, OPUS).grader == "judge"
    graded.close()


def test_d9a_a_refusal_is_an_ok_answer_judged_with_empty_text_and_counted(tmp_path, cfg):
    def anth(body, n):
        if body["model"] == HAIKU:
            return httpx.Response(200, json={
                "model": HAIKU, "stop_reason": "refusal", "content": [],
                "stop_details": {"type": "refusal", "category": "cyber"},
                "usage": {"input_tokens": 30, "output_tokens": 0, "service_tier": "standard",
                          "inference_geo": "global"}})
        return None

    def auto(body, n):
        return httpx.Response(200, json={
            "id": "gen-r", "model": SLUGS[1],
            "usage": {"prompt_tokens": 30, "completion_tokens": 3, "cost": 0.0001},
            "choices": [{"finish_reason": "content_filter",
                         "message": {"content": "", "refusal": "declined"}}]})

    judged = []

    def judge(body, n):
        judged.append(1)  # the default (graded) reply follows

    fake = Fake(anth=anth, auto=auto, judge=judge)
    h = make(tmp_path, cfg, [chat_item(1)], fake, workers=1)
    assert h.run() == hs.EXIT_OK
    path = tmp_path / "run" / "records.jsonl"
    (hk,) = calls_of(path, model=HAIKU)
    assert (hk["status"], hk["error_kind"], hk["cost_usd"]) == ("ok", "refusal_cyber", 0.0)
    (au,) = calls_of(path, model="openrouter/auto", role="answer")
    assert (au["status"], au["error_kind"]) == ("ok", "refusal")
    store = hs.TextStore(tmp_path / "run" / "texts")
    assert store.get(hk["answer_sha256"]) == "" and store.get(au["answer_sha256"]) == ""
    assert len(judged) == 4  # the refusals are judged like any answer
    assert {s["model"] for s in _scores(path) if s["grader"] == "judge"} == {
        HAIKU, SONNET, OPUS, "openrouter/auto"}
    s = h.summary()
    assert s["refusals"] == 2 and s["counts"]["refusals:cyber"] == 1


def test_d16_a_content_policy_403_drops_the_item_for_every_system(tmp_path, cfg):
    items = [chat_item(1), chat_item(2)]
    flagged = items[0].text

    def auto(body, n):
        if flagged in json.dumps(body):
            return _or_error(403, "content_policy_violation")
        return None

    fake = Fake(auto=auto)
    lines = []
    h = make(tmp_path, cfg, items, fake, workers=1, lines=lines)
    assert h.run() == hs.EXIT_OK  # a dropped item is not pending
    path = tmp_path / "run" / "records.jsonl"
    (rec,) = calls_of(path, model="openrouter/auto", item_id="chat-1")
    assert (rec["status"], rec["http_status"], rec["error_kind"]) == (
        "error", 403, "policy_refusal")
    assert fake.count("auto") == 2  # never retried
    assert {s["item_id"] for s in _scores(path)} == {"chat-2"}  # chat-1 left every system
    assert len(_scores(path)) == 4
    s = h.summary()
    assert s["dropped"] == {"chat-1": {"system": "openrouter/auto", "role": "answer",
                                       "category": "content_policy_violation"}}
    assert s["pending"] == 0 and any("1 items dropped" in x for x in lines)
    again = Fake()
    assert make(tmp_path, cfg, items, again).run() == hs.EXIT_OK
    assert again.bodies == []  # no further call for the dropped item, on resume either


def test_no_item_is_ever_scored_from_a_failed_request(tmp_path, cfg):
    def anth(body, n):
        if body["model"] == HAIKU:
            return httpx.Response(503, json={})
        if body["model"] == OPUS and "system" in body:
            return httpx.ConnectError("refused")
        return None

    fake = Fake(anth=anth, auto=lambda b, n: httpx.ReadTimeout("timed out"),
                judge=lambda b, n: or_ok(b, "no score here", b["model"], dict(JUDGE_USAGE)))
    h = make(tmp_path, cfg, [chat_item(1), code_item(1)], fake)
    assert h.run() == hs.EXIT_PENDING
    path = tmp_path / "run" / "records.jsonl"
    _no_failed_request_scored(path)
    scores = _scores(path)
    assert [(s["item_id"], s["model"], s["grader"]) for s in scores] == [
        ("code-1", SONNET, "tests")]  # the only request that did not fail or stay ungraded
    p = h.pending()
    assert len(p["answers"]) == 5
    assert sorted(p["grades"]) == [("chat-1", OPUS), ("chat-1", SONNET)]


def test_code_grading_uses_4_sandbox_workers_whatever_the_api_workers(tmp_path, cfg, monkeypatch):
    sizes = []
    real = hs.ThreadPoolExecutor

    def pool(max_workers):
        sizes.append(max_workers)
        return real(max_workers=max_workers)

    monkeypatch.setattr(hs, "ThreadPoolExecutor", pool)
    h = make(tmp_path, cfg, [chat_item(1, "tuning"), code_item(1, "tuning")], Fake(),
             stage="tune", workers=1)  # fmt: skip
    assert h.run() == hs.EXIT_OK
    assert sizes == [1, hs.CODE_GRADE_WORKERS, 1] and hs.CODE_GRADE_WORKERS == 4


def test_a_sandbox_error_stops_the_stage_exit_4_without_a_score(tmp_path, cfg):
    from ecoroute.m2.sandbox import SandboxError

    class Broken(FakeSandbox):
        def grade(self, answer, tests):
            raise SandboxError("container failed")

    lines = []
    h = make(tmp_path, cfg, [code_item(1, "tuning")], Fake(), stage="tune", sandbox=Broken(),
             lines=lines)  # fmt: skip
    assert h.run() == hs.EXIT_REFUSED
    assert any("sandbox error" in x for x in lines)
    assert _scores(tmp_path / "run" / "records.jsonl") == []


def test_framing_tokens_1000_in_every_worst_case_input(tmp_path, cfg):
    from ecoroute.m2.billing import estimate_tokens

    assert hs.FRAMING_TOKENS == 1000 and "1000 framing tokens" in hs.WORST_BASIS
    item = chat_item(1, "tuning")
    h = make(tmp_path, cfg, [item], Fake(), stage="tune")
    assert h._in_tokens("chat", item.text) == estimate_tokens(item.text) + 1000
    e = cfg["_catalog_entries"][HAIKU]
    assert h.answer_spec(item, HAIKU).worst.usd == pytest.approx(
        anthropic_worst_case(e, estimate_tokens(item.text) + 1000, 16000).usd)
    h.close()


def test_the_dry_run_uses_the_strict_fakes():
    from ecoroute.m2 import fakes

    t_anth, t_or = hs.dry_run_transports()
    assert isinstance(t_anth.handler, fakes.FakeAnthropic) and t_anth.handler.zero_usage
    assert isinstance(t_or.handler, fakes.FakeOpenRouter) and t_or.handler.zero_usage
    with httpx.Client(transport=t_anth) as c:
        bad = c.post("https://api.anthropic.com/v1/messages",
                     headers={"x-api-key": hs.DRY_RUN_KEY, "anthropic-version": "2026-10-21"},
                     json={"model": HAIKU, "max_tokens": 10, "temperature": 0,
                           "messages": [{"role": "user", "content": "q"}]})  # fmt: skip
    assert bad.status_code == 400  # strict: a sampling field is refused as the real API does
    assert tuple(hs.DRY_RUN_SLUGS) == fakes.CLAUDE_SLUGS
