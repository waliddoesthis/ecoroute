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
from pathlib import Path

import httpx
import pytest

from ecoroute.m2 import harness as hs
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
from ecoroute.m2.grading import JudgeSettings, judge_worst_case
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
        "usage": {"input_tokens": 30, "output_tokens": out},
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
         state=None, out=None, key="test-key", fee=True, lines=None):  # fmt: skip
    kw = {} if fee else {"openrouter_fee_rate": 0, "openrouter_fee_min_usd": 0}
    guard = SpendGuard(cap, state or tmp_path / "state.json", **kw)
    a = AnthropicClient(key, timeout_s=5, transport=httpx.MockTransport(fake.anthropic))
    o = OpenRouterClient(key, timeout_s=5, transport=httpx.MockTransport(fake.openrouter))
    hkw = {} if fee else {"fee_rate": 0, "fee_min_usd": 0}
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
        assert "datasets.code.name is not set" in out
        assert env.read == [] and no_clients == []
    assert not (tmp_path / "s.json").exists()


def test_stage_blockers_cover_prices_auto_shape_and_size(cfg, monkeypatch):
    import datetime as dt

    today = dt.date(2026, 12, 31)
    assert any("request shape" in b for b in hs.stage_blockers(cfg, "pilot", today=today))
    assert not any("request shape" in b for b in hs.stage_blockers(cfg, "tune", today=today))
    monkeypatch.setattr(hs, "AUTO_SHAPE_CHECKED", "2026-12-31")
    assert hs.stage_blockers(cfg, "pilot", today=today) == []
    late = dt.date(2027, 1, 10)
    got = hs.stage_blockers(cfg, "pilot", today=late)
    assert any("judge prices" in b for b in got) and any("prices checked" in b for b in got)
    assert any("split.size is not set" in b for b in hs.stage_blockers(cfg, "main", "100", today))
    cfg["split"]["size"] = "200"
    assert any("differs" in b for b in hs.stage_blockers(cfg, "main", "100", today))
    assert hs.stage_blockers(cfg, "main", "200", today) == []
    assert hs.stage_blockers(cfg, "dry-run") == []


def test_dry_run_cli_end_to_end_bills_nothing(tmp_path, capsys, no_network):
    code = m2_run.main(["--dry-run", "--max-usd", "1", "--data-dir", str(tmp_path / "d")],
                       environ=SpyEnv())  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0, out
    assert "billed $0.000000" in out and "pre-run estimate" in out and "worst case" in out
    recs = records(tmp_path / "d" / "records.jsonl")
    assert sum(1 for r in recs if r.get("role") == "answer") == 8  # 2 items x (3 + Auto)
    assert sum(1 for r in recs if r.get("role") == "judge") == 4  # one chat item x 4 systems
    assert sum(1 for r in recs if "grader" in r) == 8
    state = tmp_path / "d" / "guard_state.json"
    g = SpendGuard(1, state, openrouter_fee_rate=0, openrouter_fee_min_usd=0).summary()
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
    # Claude: temperature 0, no extended thinking, max_tokens per endpoint, one user turn.
    for kind, b in fake.bodies:
        if kind == "anthropic":
            assert b["temperature"] == 0 and "thinking" not in b and "tools" not in b
            assert b["max_tokens"] == (4096 if "system" in b else 2048)
            assert len(b["messages"]) == 1
        elif kind == "auto":
            assert b["plugins"] == [{"id": "auto-router", "allowed_models": SLUGS}]
            assert b["temperature"] == 0
        else:  # judge (F2)
            assert b["model"] == "google/gemini-4-carbon" and b["max_tokens"] == 2000
            assert b["reasoning"] == {"effort": "low"} and b["temperature"] == 0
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
        if body["model"] == SONNET:
            return httpx.Response(400, json={"error": "bad"})
        return None

    fake = Fake(anth=anth)
    lines = []
    h = make(tmp_path, cfg, [chat_item(1, "tuning")], fake, stage="tune", lines=lines)
    assert h.run() == 0
    path = tmp_path / "run" / "records.jsonl"
    haiku = sorted(calls_of(path, model=HAIKU, role="answer"), key=lambda r: r["attempt"])
    assert [(r["attempt"], r["status"], r["error_kind"]) for r in haiku] == [
        (1, "error", "http_429"), (2, "timeout_unconfirmed", "timeout"), (3, "ok", None)]
    opus = calls_of(path, model=OPUS, role="answer")
    assert len(opus) == 3 and {r["http_status"] for r in opus} == {503}  # max 2 retries
    assert len(calls_of(path, model=SONNET, role="answer")) == 1  # 400 is not retried
    assert fake.count("anthropic", HAIKU) == 3 and fake.count("anthropic", OPUS) == 3
    s = h.summary()
    assert s["retries"] == 4 and s["timeouts_unconfirmed"] == 1 and s["http_errors"] == 5
    g = SpendGuard(50, tmp_path / "state.json").summary()
    assert g["attempts"] == 7 + 1  # 7 answer attempts + 1 judge (only Haiku answered)
    assert g["held_usd"] > 0  # the timeout (and Anthropic errors) stay at worst case
    ungraded = [r for r in records(path) if r.get("grader") == "ungraded"]
    assert {r["model"] for r in ungraded} == {SONNET, OPUS}
    assert any("1 unconfirmed timeouts" in x for x in lines)


def test_resume_skips_completed_calls_and_never_rebills(tmp_path, cfg):
    over = {"prompt_tokens": 500, "completion_tokens": 4500, "cost": 0.09,
            "completion_tokens_details": {"reasoning_tokens": 2500}}  # fmt: skip
    items = [chat_item(1, "tuning"), chat_item(2, "tuning")]
    first = Fake(judge=lambda b, n: or_ok(b, '{"score": 5}', b["model"], dict(over)))
    h1 = make(tmp_path, cfg, items, first, stage="tune", workers=1)
    assert h1.run() == hs.EXIT_HARD_STOP  # stops at the first judge reply (F2)
    assert first.count("anthropic") == 6 and first.count("judge") == 1
    before = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))["entries"]

    second = Fake()
    h2 = make(tmp_path, cfg, items, second, stage="tune", workers=2)
    assert h2.run() == 0
    assert second.count("anthropic") == 0  # every answer was already recorded
    assert second.count("judge") == 6 - 1 + 1  # 5 not judged yet + 1 new attempt for the stopped one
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
    assert len(judge) == 1 and judge[0]["status"] == "ok"  # billed, recorded as is
    assert not [r for r in records(tmp_path / "run" / "records.jsonl") if "grader" in r
                and r["grader"] == "judge"]  # fmt: skip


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
        AnthropicClient.check({"temperature": 0, "max_tokens": 2048, "messages": [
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
    fake = Fake(judge=lambda b, n: or_ok(b, "not json", b["model"], dict(usage)))
    lines = []
    h = make(tmp_path, cfg, [chat_item(1, "tuning")], fake, stage="tune", workers=1, cap=0.15,
             fee=False, lines=lines)  # fmt: skip
    assert h.plan()["estimate_usd"] < 0.15
    assert h.run() == hs.EXIT_STOPPED
    assert fake.count("judge") == 1  # the parse retry was refused before sending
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
    auto = OpenRouterClient.auto_body(SLUGS, "q", 2048)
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


def test_auto_served_outside_allowed_models_is_a_hard_stop(tmp_path, cfg):
    fake = Fake(auto=lambda b, n: or_ok(b, "hi", "openai/some-model"))
    lines = []
    h = make(tmp_path, cfg, [chat_item(1)], fake, lines=lines)
    assert h.run() == hs.EXIT_HARD_STOP
    assert any("auto_served_outside_allowed_models" in x for x in lines)
