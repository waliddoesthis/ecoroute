"""Milestone 2 preflight stage (D11, plan task 23): five probes through the production builders,
any error stops it, the cap is shared with the stage it opens, and pilot / tune / main refuse
without a passing preflight for the current key.

Strict fakes only (ecoroute.m2.fakes over httpx MockTransport); sockets are blocked. No paid API,
no key, no environment variable.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import socket
from pathlib import Path

import httpx
import pytest

from ecoroute.m2 import clients as m2_clients
from ecoroute.m2 import fakes
from ecoroute.m2 import harness as hs
from ecoroute.m2 import preflight as pf
from ecoroute.m2 import schema as m2_schema
from ecoroute.m2.billing import SpendGuard
from ecoroute.m2.clients import ANTHROPIC_VERSION, AnthropicClient, OpenRouterClient
from ecoroute.m2.datasets import load_manifests
from ecoroute.m2.grading import BlindItem, JudgeSettings, judge_request_body
from ecoroute.m2.schema import PREFLIGHT_BLOCKER, load_config

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "m2.yaml"
HAIKU, SONNET, OPUS = "claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6"
AUTO, JUDGE = m2_clients.AUTO_MODEL, fakes.JUDGE_MODEL
SLUGS = list(fakes.CLAUDE_SLUGS)
FAKE_KEYS = (fakes.FAKE_ANTHROPIC_KEY, fakes.FAKE_OPENROUTER_KEY)


def _load_script():
    spec = importlib.util.spec_from_file_location("m2_run_pf", ROOT / "scripts" / "m2_run.py")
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
    # The fakes stand for the run-day check here; the refusal tests set it back to None.
    monkeypatch.setattr(m2_schema, "AUTO_SHAPE_CHECKED", "2026-12-31")


@pytest.fixture(scope="module")
def base_cfg():
    return load_config(CONFIG)


@pytest.fixture
def cfg(base_cfg):
    c = copy.deepcopy(base_cfg)
    c["systems"]["openrouter_auto"]["allowed_models"] = list(SLUGS)
    c["datasets"]["code"]["name"] = "mbppplus"
    return c


class SpyEnv(dict):
    """An environment that records every name read (none of the real one is used)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.read = []

    def get(self, k, default=None):
        self.read.append(k)
        return super().get(k, default)

    def __getitem__(self, k):
        self.read.append(k)
        return super().__getitem__(k)


class Seen:
    """Wraps a strict fake: keeps each request's body, headers and read timeout, and can
    rewrite a 200 reply (`mutate(model, data)`) for outcomes the fakes do not script."""

    def __init__(self, fake, mutate=None):
        self.fake, self.mutate = fake, mutate
        self.requests: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.method == "POST" else None
        if body is not None:
            self.requests.append({"body": body, "headers": dict(request.headers),
                                  "read_timeout": request.extensions["timeout"]["read"]})  # fmt: skip
        r = self.fake(request)
        if self.mutate is None or body is None or r.status_code != 200:
            return r
        data = r.json()
        self.mutate(body.get("model"), data)
        return httpx.Response(200, json=data)


def make(cfg, state, *, anth=None, orr=None, anth_mutate=None, or_mutate=None, cap=5.0,
         fee=0.0, lines=None, key=None):  # fmt: skip
    anth = anth or fakes.FakeAnthropic()
    orr = orr or fakes.FakeOpenRouter()
    sa, so = Seen(anth, anth_mutate), Seen(orr, or_mutate)
    guard = SpendGuard(cap, state, openrouter_fee_rate=fee, openrouter_fee_min_usd=0)
    key = key or pf.preflight_key(cfg, ROOT, CONFIG)
    run = pf.Preflight(
        cfg, guard, key=key,
        anthropic=AnthropicClient(FAKE_KEYS[0], timeout_s=600, transport=httpx.MockTransport(sa)),
        openrouter=OpenRouterClient(FAKE_KEYS[1], timeout_s=600, transport=httpx.MockTransport(so)),
        records_path=state.parent / "preflight" / "records.jsonl",
        printer=(lines.append if lines is not None else (lambda s: None)),
    )  # fmt: skip
    return run, guard, sa, so, anth, orr


# ---------------------------------------------------------------- the five probes


def test_five_probes_use_the_production_builders(cfg, tmp_path):
    probes = pf.build_probes(cfg)
    assert [p.name for p in probes] == [HAIKU, SONNET, OPUS, AUTO, "judge"]
    prompt, system = cfg["preflight"]["prompt"], cfg["calls"]["code_system_prompt"]
    for p in probes[:3]:  # the code builder: system prompt and max_tokens 21,333
        api = cfg["_catalog_entries"][p.name]["api_id"]
        assert p.body == AnthropicClient.body(api, prompt, 21333, system)
    assert probes[3].body == OpenRouterClient.auto_body(SLUGS, prompt, 21333, system)
    bi = BlindItem(pf.BLIND_ID, prompt, cfg["preflight"]["judge_answer"])
    assert probes[4].body == judge_request_body(JudgeSettings.from_config(cfg), bi)
    # worst cases on the harness's basis (the same reservation a real answer or judge call makes)
    h = hs.Harness(cfg, "pilot", [], SpendGuard(5), tmp_path / "h",
                   anthropic=AnthropicClient("k", timeout_s=600, transport=httpx.MockTransport(
                       fakes.FakeAnthropic())),
                   openrouter=OpenRouterClient("k", timeout_s=600, transport=httpx.MockTransport(
                       fakes.FakeOpenRouter())))  # fmt: skip
    item = hs.WorkItem("x", "pilot", "code", prompt, hs.sha256_text(prompt))
    for p in probes[:4]:
        spec = h.answer_spec(item, p.name)
        assert spec.body == p.body and spec.worst == p.worst
    h.close()

    run, _guard, sa, so, *_ = make(cfg, tmp_path / "s.json")
    assert run.run() == pf.EXIT_OK
    sent_a = [r["body"] for r in sa.requests]
    sent_o = [r["body"] for r in so.requests]
    assert sent_a == [p.body for p in probes[:3]] and sent_o == [probes[3].body, probes[4].body]
    for r in sa.requests:  # production headers and timeouts
        assert r["headers"]["anthropic-version"] == ANTHROPIC_VERSION
        assert r["read_timeout"] == 600
    assert [r["read_timeout"] for r in so.requests] == [600, cfg["judge"]["timeout_s"]]


def test_a_pass_records_key_and_probe_numbers_without_text(cfg, tmp_path):
    state = tmp_path / "pilot.json"
    lines = []
    run, guard, *_ = make(cfg, state, lines=lines)
    assert run.run() == pf.EXIT_OK, lines
    rec = guard.preflight()
    key = pf.preflight_key(cfg, ROOT, CONFIG)
    assert rec["key"] == key and rec["invalidated"] is None
    assert set(key) == {"protocol", "config", f"catalog.{HAIKU}", f"catalog.{SONNET}",
                        f"catalog.{OPUS}", "probes"}  # fmt: skip
    assert set(rec["probes"]) == {HAIKU, SONNET, OPUS, AUTO, "judge"}
    for name, p in rec["probes"].items():
        assert p["input_tokens"] > 0 and p["output_tokens"] > 0 and p["cost_usd"] > 0, name
    assert rec["probes"][AUTO]["served_model"] in SLUGS
    assert rec["probes"][OPUS]["thinking_tokens"] > 0
    assert pf.passed_in_state(state, key)
    recs = [json.loads(x) for x in (tmp_path / "preflight" / "records.jsonl").read_text(
        encoding="utf-8").splitlines()]  # fmt: skip
    assert len(recs) == 5 and {r["split"] for r in recs} == {"preflight"}
    assert all(r["status"] == "ok" for r in recs)
    # rule 3: no prompt, answer or key text anywhere
    for blob in (state.read_text(encoding="utf-8"),
                 (tmp_path / "preflight" / "records.jsonl").read_text(encoding="utf-8"),
                 "\n".join(lines)):  # fmt: skip
        assert cfg["preflight"]["prompt"] not in blob and "def add" not in blob
        assert "sk-ant" not in blob and "sk-or" not in blob


def test_the_spend_lands_in_the_stage_state_and_counts_toward_its_cap(cfg, tmp_path):
    state = tmp_path / "pilot.json"
    run, guard, *_ = make(cfg, state, cap=5)
    assert run.run() == pf.EXIT_OK
    spent = guard.summary()["spent_usd"]
    assert spent > 0 and spent == pytest.approx(sum(p["cost_usd"]
                                                    for p in guard.preflight()["probes"].values()))
    again = SpendGuard(5, state, openrouter_fee_rate=0, openrouter_fee_min_usd=0)
    s = again.summary()
    assert s["spent_usd"] == pytest.approx(spent) and s["attempts"] == 5
    assert all(cid.startswith("preflight:") for cid in json.loads(
        state.read_text(encoding="utf-8"))["entries"])  # fmt: skip
    assert again.preflight_passed(pf.preflight_key(cfg, ROOT, CONFIG))


def test_the_cap_stops_the_preflight_before_a_probe_it_cannot_reserve(cfg, tmp_path):
    state = tmp_path / "pilot.json"
    lines = []
    run, guard, sa, so, *_ = make(cfg, state, cap=0.2, lines=lines)  # below Sonnet's worst case
    assert run.run() == pf.EXIT_STOPPED, lines
    assert guard.preflight() is None and len(sa.requests) == 1 and so.requests == []
    assert any("stopped at cap" in x for x in lines)


def test_an_earlier_spend_in_the_state_is_counted(cfg, tmp_path):
    state = tmp_path / "pilot.json"
    g = SpendGuard(1.2, state, openrouter_fee_rate=0, openrouter_fee_min_usd=0)
    g.settle(g.reserve("pilot:earlier:a1", 0.9, provider="anthropic"), 0.9)
    run, guard, _sa, *_ = make(cfg, state, cap=1.2)
    assert run.run() == pf.EXIT_STOPPED and guard.preflight() is None


# ---------------------------------------------------------------- every error stops it


def _anth_unexpected_stop(model, data):
    data["stop_reason"] = "pause_turn"


def _anth_no_usage(model, data):
    del data["usage"]


def _anth_big_input(model, data):
    data["usage"]["input_tokens"] = 5000


def _or_no_cost(model, data):
    if model == AUTO:
        del data["usage"]["cost"]


def _or_judge_over_bound(model, data):
    if model == JUDGE:
        data["usage"]["completion_tokens"] = 4500
        data["usage"]["completion_tokens_details"]["reasoning_tokens"] = 4000


def _or_judge_big_input(model, data):
    if model == JUDGE:
        data["usage"]["prompt_tokens"] = 50000


STOPS = [
    # (probe model, scripted outcome or None, anthropic mutate, openrouter mutate, code)
    (HAIKU, fakes.http_error(400), None, None, "http_400"),
    (SONNET, fakes.http_error(401), None, None, "http_401"),
    (OPUS, fakes.http_error(403), None, None, "http_403"),
    (HAIKU, fakes.http_error(404), None, None, "http_404"),
    (HAIKU, fakes.http_error(429, retry_after=1), None, None, "http_429"),
    (SONNET, fakes.http_error(500), None, None, "http_500"),
    (OPUS, fakes.http_error(529), None, None, "http_529"),
    (AUTO, fakes.http_error(502), None, None, "http_502"),
    (JUDGE, fakes.http_error(503), None, None, "http_503"),
    (HAIKU, fakes.timeout(), None, None, "timeout"),
    (AUTO, fakes.connect_error(), None, None, "connect_error"),
    (JUDGE, fakes.timeout(), None, None, "timeout"),
    (AUTO, fakes.error_in_200(403), None, None, "http_403"),
    (AUTO, fakes.error_in_200(502, where="choice"), None, None, "http_502"),
    (JUDGE, fakes.error_in_200(429), None, None, "http_429"),
    (SONNET, fakes.refusal(), None, None, "refusal"),
    (OPUS, fakes.refusal(after_output=True, category="bio"), None, None, "refusal"),
    (AUTO, fakes.refusal(), None, None, "refusal"),
    (JUDGE, fakes.refusal(), None, None, "refusal"),
    (OPUS, fakes.stop_at_limit(), None, None, "stop_at_limit"),
    (AUTO, fakes.stop_at_limit(), None, None, "stop_at_limit"),
    (HAIKU, None, _anth_unexpected_stop, None, "unexpected_stop"),
    (HAIKU, None, _anth_no_usage, None, "missing_usage"),
    (AUTO, None, None, _or_no_cost, "missing_usage"),
    (SONNET, fakes.ok(service_tier="priority"), None, None, "unconfirmed_tier_geo"),
    (OPUS, fakes.ok(inference_geo="us"), None, None, "unconfirmed_tier_geo"),
    (HAIKU, fakes.ok(text=""), None, None, "no_python_block"),
    (SONNET, fakes.ok(text="def add(a, b): return a + b"), None, None, "no_python_block"),
    (AUTO, fakes.ok(text="Hello."), None, None, "no_python_block"),
    (AUTO, fakes.ok(served_model="openai/gpt-6.3-astra"), None, None,
     "auto_served_outside_allowed_models"),
    (JUDGE, fakes.ok(text="not json"), None, None, "judge_unparseable"),
    (JUDGE, None, None, _or_judge_over_bound, "judge_reasoning_over_bound"),
    (HAIKU, None, _anth_big_input, None, "billed_input_above_worst_case"),
    (JUDGE, None, None, _or_judge_big_input, "billed_input_above_worst_case"),
]


@pytest.mark.parametrize("model,outcome,am,om,code", STOPS,
                         ids=[f"{m}-{c}" for m, _, _, _, c in STOPS])  # fmt: skip
def test_any_error_stops_with_exit_5_and_no_pass(cfg, tmp_path, model, outcome, am, om, code):
    anth, orr = fakes.FakeAnthropic(), fakes.FakeOpenRouter()
    if outcome is not None:
        (anth if model.startswith("claude") else orr).push(outcome, model=model)
    state = tmp_path / "pilot.json"
    lines = []
    run, guard, sa, so, *_ = make(cfg, state, anth=anth, orr=orr, anth_mutate=am,
                                  or_mutate=om, lines=lines)  # fmt: skip
    assert run.run() == pf.EXIT_STOP, lines
    assert guard.preflight() is None
    assert not pf.passed_in_state(state, pf.preflight_key(cfg, ROOT, CONFIG))
    assert any(x.startswith(f"preflight stopped: {code};") for x in lines), lines
    # one attempt, no retry, and nothing after the failing probe
    order = [HAIKU, SONNET, OPUS, AUTO, JUDGE]
    sent = [r["body"]["model"] for r in sa.requests + so.requests]
    assert sent == order[:order.index(model) + 1]
    rec = [json.loads(x) for x in (tmp_path / "preflight" / "records.jsonl").read_text(
        encoding="utf-8").splitlines()][-1]  # fmt: skip
    assert rec["status"] != "ok" and rec["error_kind"] == code and rec["split"] == "preflight"


def test_a_failed_preflight_invalidates_an_earlier_pass(cfg, tmp_path):
    state = tmp_path / "pilot.json"
    run, guard, *_ = make(cfg, state)
    assert run.run() == pf.EXIT_OK
    key = pf.preflight_key(cfg, ROOT, CONFIG)
    assert pf.passed_in_state(state, key)
    anth = fakes.FakeAnthropic()
    anth.push(fakes.http_error(400), model=HAIKU)
    run, guard, _sa, *_ = make(cfg, state, anth=anth)
    assert run.run() == pf.EXIT_STOP
    assert guard.preflight()["invalidated"] == "http_400"
    assert not pf.passed_in_state(state, key)
    # a later pass replaces it; the probes get fresh call ids (attempt numbers go on)
    run, guard, *_ = make(cfg, state)
    assert run.run() == pf.EXIT_OK and pf.passed_in_state(state, key)
    assert guard.status_of(f"preflight:{HAIKU}:a3") == "settled"


def test_blocked_while_slugs_are_null_or_the_auto_shape_is_unchecked(cfg, base_cfg, tmp_path,
                                                                     monkeypatch):  # fmt: skip
    with pytest.raises(m2_clients.RequestRefused):
        pf.build_probes(base_cfg)  # slugs null in configs/m2.yaml
    assert pf.current_key(base_cfg, ROOT, CONFIG) is None
    run, guard, sa, so, *_ = make(cfg, tmp_path / "s.json")
    run.slugs = [None, None, None]
    assert run.run() == pf.EXIT_REFUSED and sa.requests == [] and so.requests == []
    monkeypatch.setattr(m2_schema, "AUTO_SHAPE_CHECKED", None)
    run, guard, sa, so, *_ = make(cfg, tmp_path / "t.json")
    assert run.run() == pf.EXIT_REFUSED and sa.requests == [] and so.requests == []
    assert guard.preflight() is None


def test_the_key_must_describe_the_bodies_sent(cfg, tmp_path):
    key = dict(pf.preflight_key(cfg, ROOT, CONFIG), probes="0" * 64)
    run, _guard, sa, *_ = make(cfg, tmp_path / "s.json", key=key)
    assert run.run() == pf.EXIT_REFUSED and sa.requests == []


# ---------------------------------------------------------------- the key and the gate


def test_any_hash_change_invalidates_the_pass(cfg, tmp_path):
    state = tmp_path / "pilot.json"
    run, _guard, *_ = make(cfg, state)
    assert run.run() == pf.EXIT_OK
    key = pf.preflight_key(cfg, ROOT, CONFIG)
    assert pf.passed_in_state(state, key)
    c = copy.deepcopy(cfg)
    c["_catalog_entries"][OPUS]["price_out_per_mtok"] = 999.0
    assert pf.preflight_key(c, ROOT, CONFIG) != key
    assert not pf.passed_in_state(state, pf.preflight_key(c, ROOT, CONFIG))
    c = copy.deepcopy(cfg)
    c["systems"]["openrouter_auto"]["allowed_models"] = [SLUGS[0], SLUGS[1], "test/other"]
    assert pf.preflight_key(c, ROOT, CONFIG)["probes"] != key["probes"]
    other = tmp_path / "m2.yaml"
    other.write_bytes(CONFIG.read_bytes() + b"\n# changed\n")
    assert pf.preflight_key(cfg, ROOT, other)["config"] != key["config"]
    doc = tmp_path / "docs" / "m2-protocol.md"
    doc.parent.mkdir()
    doc.write_bytes((ROOT / cfg["protocol_doc"]).read_bytes() + b"\nchanged\n")
    assert pf.preflight_key(cfg, tmp_path, CONFIG)["protocol"] != key["protocol"]
    # a hard stop in the harness invalidates the pass (D10(d))
    g = SpendGuard(5, state, openrouter_fee_rate=0, openrouter_fee_min_usd=0)
    assert g.invalidate_preflight("hard_http_400")
    assert not pf.passed_in_state(state, key)


def test_probe_texts_are_in_neither_manifest(cfg):
    m = load_manifests(cfg, ROOT)
    shas = {str(r["sha256"]) for sec in m["endpoints"].values() for r in sec["items"]}
    assert len(shas) > 100
    for text in (cfg["preflight"]["prompt"], cfg["preflight"]["judge_answer"]):
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() not in shas
    probes = pf.probes_sha256(pf.build_probes(cfg))
    assert probes not in shas
    for p in ("manifest", "manifest_code"):
        assert probes not in (ROOT / cfg["paths"][p]).read_text(encoding="utf-8")


# ---------------------------------------------------------------- CLI


@pytest.fixture
def cli(cfg, tmp_path, monkeypatch):
    """m2_run with the test config (fake slugs), clients on the strict fakes, a test answer
    root, and the item loader stubbed (no dataset cache in tests)."""
    monkeypatch.setattr(m2_schema, "load_config", lambda *a, **k: copy.deepcopy(cfg))
    monkeypatch.setattr(m2_run, "ANSWER_ROOT", tmp_path)
    built = {"anthropic": 0, "openrouter": 0}
    anth, orr = fakes.FakeAnthropic(), fakes.FakeOpenRouter()

    class A(AnthropicClient):
        def __init__(self, key, **kw):
            built["anthropic"] += 1
            super().__init__(key, **kw, transport=anth.transport())

    class O(OpenRouterClient):
        def __init__(self, key, **kw):
            built["openrouter"] += 1
            super().__init__(key, **kw, transport=orr.transport())

    monkeypatch.setattr(m2_clients, "AnthropicClient", A)
    monkeypatch.setattr(m2_clients, "OpenRouterClient", O)
    monkeypatch.setattr(hs, "load_items", lambda *a, **k: [])
    env = SpyEnv(ANTHROPIC_API_KEY=FAKE_KEYS[0], OPENROUTER_API_KEY=FAKE_KEYS[1])
    return {"built": built, "env": env, "anth": anth, "orr": orr, "out": tmp_path / "pf"}


def _preflight_argv(state, *extra):
    return ["--preflight", "--max-usd", "3", "--state", str(state), *extra]


def test_cli_refuses_without_the_approval_flag_after_printing_the_cost(cli, tmp_path, capsys):
    state = tmp_path / "pilot.json"
    code = m2_run.main(_preflight_argv(state, "--data-dir", str(cli["out"])), environ=cli["env"])
    out = capsys.readouterr().out
    assert code == hs.EXIT_REFUSED and "--approve-preflight" in out
    for label in ("preflight estimate: $", "estimate, not measured", "preflight worst case: $",
                  "largest single reservation: $", "smallest workable cap: $",
                  "cap (--max-usd): $3.0000"):  # fmt: skip
        assert label in out
    assert cli["env"].read == [] and cli["built"] == {"anthropic": 0, "openrouter": 0}
    assert not state.exists()


def test_approval_flag_is_only_for_the_preflight(cli, tmp_path):
    with pytest.raises(SystemExit) as e:
        m2_run.main(["--pilot", "--approve-preflight", "--max-usd", "3", "--state",
                     str(tmp_path / "s.json")], environ=cli["env"])  # fmt: skip
    assert e.value.code == 2


def test_cli_preflight_with_approval_then_the_gate(cli, cfg, tmp_path, capsys):
    state = tmp_path / "pilot.json"
    pilot = ["--pilot", "--max-usd", "3", "--state", str(state), "--data-dir",
             str(tmp_path / "pilot")]  # fmt: skip
    empty = SpyEnv()
    # no state file: refused (exit 4), nothing read, the state is not created
    assert m2_run.main(pilot, environ=empty) == hs.EXIT_REFUSED
    assert PREFLIGHT_BLOCKER in capsys.readouterr().out and not state.exists()

    code = m2_run.main(_preflight_argv(state, "--approve-preflight", "--data-dir",
                                       str(cli["out"])), environ=cli["env"])  # fmt: skip
    out = capsys.readouterr().out
    assert code == hs.EXIT_OK, out
    assert "preflight passed: 5 probes" in out and cli["built"] == {"anthropic": 1, "openrouter": 1}
    assert out.index("preflight worst case") < out.index("probe claude-haiku-5-5: ok")
    assert pf.passed_in_state(state, pf.preflight_key(cfg, ROOT, CONFIG))

    # with a current pass the gate opens: the pilot goes on to its own checks (here: the keys)
    for argv in (pilot, ["--tune", *pilot[1:]]):
        assert m2_run.main(argv, environ=empty) == hs.EXIT_REFUSED
        out = capsys.readouterr().out
        assert PREFLIGHT_BLOCKER not in out and "refused: set ANTHROPIC_API_KEY" in out
    # main has other blockers (split.size), but not the preflight one
    m2_run.main(["--main", "--size", "100", *pilot[1:]], environ=empty)
    out = capsys.readouterr().out
    assert PREFLIGHT_BLOCKER not in out and "split.size is not set" in out

    # another stage's state does not count: each stage needs a pass in its own --state
    other = ["--tune", "--max-usd", "3", "--state", str(tmp_path / "tune.json"), "--data-dir",
             str(tmp_path / "tune")]  # fmt: skip
    assert m2_run.main(other, environ=empty) == hs.EXIT_REFUSED
    assert PREFLIGHT_BLOCKER in capsys.readouterr().out

    # an invalidated pass (a hard stop) closes the gate
    data = json.loads(state.read_text(encoding="utf-8"))
    data["preflight"]["invalidated"] = "hard_http_400"
    state.write_text(json.dumps(data), encoding="utf-8")
    assert m2_run.main(pilot, environ=empty) == hs.EXIT_REFUSED
    assert PREFLIGHT_BLOCKER in capsys.readouterr().out

    # a stale pass (another key) closes it too
    data["preflight"]["invalidated"] = None
    data["preflight"]["key"]["config"] = "0" * 64
    state.write_text(json.dumps(data), encoding="utf-8")
    assert m2_run.main(pilot, environ=empty) == hs.EXIT_REFUSED
    assert PREFLIGHT_BLOCKER in capsys.readouterr().out


def test_cli_preflight_error_exits_5_without_a_pass(cli, cfg, tmp_path, capsys):
    cli["anth"].push(fakes.http_error(403), model=OPUS)
    state = tmp_path / "pilot.json"
    code = m2_run.main(_preflight_argv(state, "--approve-preflight", "--data-dir",
                                       str(cli["out"])), environ=cli["env"])  # fmt: skip
    assert code == hs.EXIT_HARD_STOP
    assert "preflight stopped: http_403" in capsys.readouterr().out
    assert not pf.passed_in_state(state, pf.preflight_key(cfg, ROOT, CONFIG))


def test_cli_preflight_blocked_with_null_slugs_or_unchecked_shape(cli, base_cfg, tmp_path,
                                                                 monkeypatch, capsys):  # fmt: skip
    state = tmp_path / "pilot.json"
    argv = _preflight_argv(state, "--approve-preflight", "--data-dir", str(cli["out"]))
    monkeypatch.setattr(m2_schema, "AUTO_SHAPE_CHECKED", None)
    assert m2_run.main(argv, environ=cli["env"]) == hs.EXIT_REFUSED
    assert "request shape" in capsys.readouterr().out
    monkeypatch.setattr(m2_schema, "AUTO_SHAPE_CHECKED", "2026-12-31")
    monkeypatch.setattr(m2_schema, "load_config", lambda *a, **k: copy.deepcopy(base_cfg))
    assert m2_run.main(argv, environ=cli["env"]) == hs.EXIT_REFUSED
    assert "slugs not confirmed" in capsys.readouterr().out
    assert cli["env"].read == [] and not state.exists()


def test_cli_refuses_a_cap_below_the_largest_reservation(cli, tmp_path, capsys):
    state = tmp_path / "pilot.json"
    argv = ["--preflight", "--approve-preflight", "--max-usd", "0.1", "--state", str(state),
            "--data-dir", str(cli["out"])]  # fmt: skip
    assert m2_run.main(argv, environ=cli["env"]) == hs.EXIT_REFUSED
    assert "largest single reservation" in capsys.readouterr().out
    assert cli["env"].read == [] and not state.exists()


def test_dry_run_runs_the_preflight_on_the_fakes_at_zero(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(m2_schema, "AUTO_SHAPE_CHECKED", None)  # not needed for the fakes
    monkeypatch.setattr(m2_run, "ANSWER_ROOT", tmp_path)
    env = SpyEnv()
    out_dir = tmp_path / "d"
    code = m2_run.main(["--dry-run", "--max-usd", "1", "--data-dir", str(out_dir)], environ=env)
    out = capsys.readouterr().out
    assert code == 0, out
    assert "preflight passed: 5 probes, $0.000000 billed" in out
    assert "dry run total billed $0.000000" in out and env.read == []
    data = json.loads((out_dir / "guard_state.json").read_text(encoding="utf-8"))
    assert data["preflight"]["invalidated"] is None and len(data["preflight"]["probes"]) == 5
    assert all(p["cost_usd"] == 0 for p in data["preflight"]["probes"].values())


# ---------------------------------------------------------------- a dry run never opens a stage


@pytest.mark.parametrize("state", ["data/m2/guard/pilot.json", "elsewhere.json"])
def test_cli_refuses_state_with_dry_run(tmp_path, monkeypatch, capsys, state):
    monkeypatch.setattr(m2_run, "ANSWER_ROOT", tmp_path)
    target = tmp_path / state
    env = SpyEnv()
    code = m2_run.main(["--dry-run", "--max-usd", "50", "--state", str(target), "--data-dir",
                        str(tmp_path / "d")], environ=env)  # fmt: skip
    assert code == 2 and env.read == []
    assert "--state is not allowed with --dry-run" in capsys.readouterr().out
    assert not target.exists() and not (tmp_path / "d").exists()


def test_dry_run_refuses_a_state_that_is_not_fresh(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(m2_run, "ANSWER_ROOT", tmp_path)
    out_dir = tmp_path / "d"
    out_dir.mkdir()
    (out_dir / "guard_state.json").write_text("{}", encoding="utf-8")
    code = m2_run.main(["--dry-run", "--max-usd", "1", "--data-dir", str(out_dir)],
                       environ=SpyEnv())  # fmt: skip
    assert code == 2 and "fresh state" in capsys.readouterr().out
    assert (out_dir / "guard_state.json").read_text(encoding="utf-8") == "{}"


def _real_stage_argvs(state, tmp_path):
    common = ["--max-usd", "50", "--state", str(state), "--data-dir", str(tmp_path / "stage")]
    return [["--pilot", *common], ["--tune", *common], ["--main", "--size", "100", *common],
            ["--preflight", "--approve-preflight", *common]]  # fmt: skip


def test_a_dry_run_pass_planted_in_a_real_state_never_opens_a_stage(cfg, tmp_path, monkeypatch,
                                                                    capsys):  # fmt: skip
    # The config has the real slugs (fakes.CLAUDE_SLUGS), so a dry-run key without its marker
    # would equal the real key: the marker and the refusal are what keep the gate shut.
    monkeypatch.setattr(m2_schema, "load_config", lambda *a, **k: copy.deepcopy(cfg))
    monkeypatch.setattr(m2_run, "ANSWER_ROOT", tmp_path)
    out_dir = tmp_path / "d"
    code = m2_run.main(["--dry-run", "--max-usd", "50", "--data-dir", str(out_dir)],
                       environ=SpyEnv())  # fmt: skip
    assert code == 0, capsys.readouterr().out
    capsys.readouterr()
    dry = out_dir / "guard_state.json"
    data = json.loads(dry.read_text(encoding="utf-8"))
    rec = data["preflight"]
    real_key = pf.preflight_key(cfg, ROOT, CONFIG)
    assert rec["key"][pf.DRY_RUN_KEY_NAME] == pf.DRY_RUN_KEY_MARK and rec["invalidated"] is None
    assert pf.DRY_RUN_KEY_NAME not in real_key
    assert {k: v for k, v in rec["key"].items() if k != pf.DRY_RUN_KEY_NAME} == real_key
    assert pf.dry_run_in_state(dry) and not pf.passed_in_state(dry, real_key)
    # the dry-run key itself never counts for passed_in_state (only real stages call it)
    assert not pf.passed_in_state(dry, rec["key"])

    # planted in a stage's own state file: every real stage refuses (exit 2) before anything
    state = tmp_path / "pilot.json"
    state.write_text(dry.read_text(encoding="utf-8"), encoding="utf-8")
    before = state.read_bytes()
    for argv in _real_stage_argvs(state, tmp_path):
        env = SpyEnv(ANTHROPIC_API_KEY=FAKE_KEYS[0], OPENROUTER_API_KEY=FAKE_KEYS[1])
        assert m2_run.main(argv, environ=env) == hs.EXIT_USAGE, argv
        out = capsys.readouterr().out
        assert "dry-run preflight record" in out and env.read == []
    assert state.read_bytes() == before

    # an invalidated dry-run record is refused the same way
    data["preflight"]["invalidated"] = "hard_http_400"
    state.write_text(json.dumps(data), encoding="utf-8")
    assert pf.dry_run_in_state(state)
    assert m2_run.main(_real_stage_argvs(state, tmp_path)[0], environ=SpyEnv()) == hs.EXIT_USAGE


def test_passed_in_state_rejects_a_dry_run_record_even_with_a_matching_key(cfg, tmp_path):
    state = tmp_path / "pilot.json"
    run, guard, *_ = make(cfg, state)
    assert run.run() == pf.EXIT_OK
    key = pf.preflight_key(cfg, ROOT, CONFIG)
    assert pf.passed_in_state(state, key) and not pf.dry_run_in_state(state)
    rec = guard.preflight()
    rec["key"] = {**rec["key"], pf.DRY_RUN_KEY_NAME: pf.DRY_RUN_KEY_MARK}
    guard.record_preflight(rec)
    assert pf.dry_run_in_state(state)
    assert not pf.passed_in_state(state, key)
    assert not pf.passed_in_state(state, rec["key"])


def test_the_dry_run_marker_must_match_the_run(cfg, tmp_path):
    lines: list[str] = []
    marked = pf.preflight_key(cfg, ROOT, CONFIG, dry_run=True)
    run, guard, sa, so, *_ = make(cfg, tmp_path / "a.json", key=marked, lines=lines)
    assert run.run() == pf.EXIT_REFUSED and guard.preflight() is None
    assert sa.requests == [] and so.requests == [] and "dry-run marker" in lines[-1]

    plain = pf.preflight_key(cfg, ROOT, CONFIG)
    run, guard, sa, so, *_ = make(cfg, tmp_path / "b.json", key=plain, lines=lines)
    run.dry_run = True
    assert run.run() == pf.EXIT_REFUSED and guard.preflight() is None
    assert sa.requests == [] and so.requests == []
