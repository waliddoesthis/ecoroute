"""Milestone 2 round 2 task 25: Harness.plan's thinking assumption (D8(g)) and the cost estimate
script (scripts/m2_estimate.py). No key, no network (sockets blocked and counted), $0."""

from __future__ import annotations

import copy
import datetime as dt
import importlib.util
import re
import socket
from pathlib import Path

import httpx
import pytest

from ecoroute.m2 import harness as hs
from ecoroute.m2 import schema as m2_schema
from ecoroute.m2.billing import openrouter_purchase_fee
from ecoroute.m2.schema import load_config

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "m2" / "cache"


def _load_script():
    spec = importlib.util.spec_from_file_location("m2_estimate_t25",
                                                  ROOT / "scripts" / "m2_estimate.py")  # fmt: skip
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


est = _load_script()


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
    return est.estimate_config(copy.deepcopy(base_cfg))


def chat(i, split):
    text = f"Question {i}: explain item {i} briefly."
    return hs.WorkItem(f"chat-{i}", split, "chat", text, hs.sha256_text(text), i)


def code(i, split):
    text = f"Write f{i}(x) returning x.\nYour code should pass this test:\nassert f{i}(1) == 1"
    return hs.WorkItem(f"code-{i}", split, "code", text, hs.sha256_text(text), i,
                       {"test": f"assert f{i}(1) == 1", "test_imports": []})  # fmt: skip


def test_plan_low_central_high_by_hand(tmp_path, cfg):
    # One chat item on the tuning stage (3 Claude models, no Auto, 3 judge calls).
    p = est.stage_plan(cfg, "tune", [chat(1, "tuning")], tmp_path)
    tin, tout = hs.ESTIMATE_TOKENS["chat"]
    jin, jout = hs.ESTIMATE_JUDGE_TOKENS
    judge = (jin * hs.JUDGE_PRICES["price_in_per_mtok"]
             + jout * hs.JUDGE_PRICES["price_out_per_mtok"]) / 1e6  # fmt: skip
    rate = float(cfg["systems"]["openrouter_auto"]["card_fee"])
    want = {}
    for lv, think in zip(hs.ESTIMATE_THINKING_LEVELS, hs.ESTIMATE_THINKING_TOKENS["chat"]):
        a = 0.0
        for m in cfg["models"]:
            e = cfg["_catalog_entries"][m]
            r = float(e["tokens_per_estimate"])
            a += ((tin * r + hs.ESTIMATE_API_INPUT_TOKENS) * float(e["price_in_per_mtok"])
                  + (tout * r + think) * float(e["price_out_per_mtok"])) / 1e6
        o = 3 * judge
        want[lv] = a + o + openrouter_purchase_fee(o, rate)
        assert p["estimate_openrouter_usd"][lv] == pytest.approx(o)
    assert p["estimate_low_usd"] == pytest.approx(want["low"])
    assert p["estimate_usd"] == pytest.approx(want["central"])
    assert p["estimate_high_usd"] == pytest.approx(want["high"])
    assert p["estimate_low_usd"] < p["estimate_usd"] < p["estimate_high_usd"] < p["worst_usd"]
    assert p["answer_calls"] == 3 and p["judge_calls"] == 3
    for k in ("estimate_basis", "thinking_basis", "worst_basis"):
        assert "estimate" in p[k]
    assert "not measured" in p["thinking_basis"] and "2,000" in p["thinking_basis"]
    # The largest single reservation: Opus chat answer (no fee) or a judge call + the $0.80 fee.
    assert p["largest_call_usd"] <= p["largest_reservation_usd"] <= p["worst_usd"]


def test_code_items_use_the_code_thinking_assumption(tmp_path, cfg):
    p_chat = est.stage_plan(cfg, "tune", [chat(1, "tuning")], tmp_path / "a")
    p_code = est.stage_plan(cfg, "tune", [code(1, "tuning")], tmp_path / "b")
    opus = cfg["_catalog_entries"]["claude-opus-5-6"]
    lo, _, hi = hs.ESTIMATE_THINKING_TOKENS["code"]
    spread = sum(float(cfg["_catalog_entries"][m]["price_out_per_mtok"]) for m in cfg["models"])
    assert p_code["estimate_high_usd"] - p_code["estimate_low_usd"] == pytest.approx(
        (hi - lo) * spread / 1e6)  # no judge on code: the fee does not move
    assert p_code["judge_calls"] == 0 and p_chat["judge_calls"] == 3
    assert float(opus["price_out_per_mtok"]) > 0


def test_stage_plan_never_sends_and_restores_the_auto_flag(tmp_path, cfg):
    assert m2_schema.AUTO_SHAPE_CHECKED is None
    p = est.stage_plan(cfg, "pilot", [chat(1, "pilot"), code(2, "pilot")], tmp_path)
    assert m2_schema.AUTO_SHAPE_CHECKED is None  # restored after the build
    assert p["answer_calls"] == 8 and p["judge_calls"] == 4  # 3 Claude + Auto, chat judged
    with pytest.raises(est.NoRequest):
        est._refuse(httpx.Request("POST", "https://example.invalid"))
    with pytest.raises(ValueError, match="re-read on run day"):  # the gate itself is unchanged
        hs.Harness(cfg, "pilot", [chat(1, "pilot")], est.SpendGuard(1, tmp_path / "s.json"),
                   tmp_path / "x", anthropic=None, openrouter=None)  # fmt: skip


def test_preflight_shares_one_card_fee_with_its_stage(tmp_path, cfg):
    p = est.stage_plan(cfg, "pilot", [chat(1, "pilot")], tmp_path)
    pre = est.preflight_plan(cfg)
    c = est.with_preflight(p, pre, cfg)
    rate = float(cfg["systems"]["openrouter_auto"]["card_fee"])
    o = p["estimate_openrouter_usd"]["central"]
    stage_no_fee = p["estimate_usd"] - openrouter_purchase_fee(o, rate)
    assert c["central"] == pytest.approx(
        stage_no_fee + pre["no_fee_usd"] + openrouter_purchase_fee(o + pre["openrouter_usd"], rate))
    assert c["central"] < p["estimate_usd"] + pre["estimate_usd"]  # one $0.80 minimum, not two
    assert pre["openrouter_usd"] < pre["no_fee_usd"] < pre["estimate_usd"]


def _synthetic_items(cfg, manifest, cache, stage, size=None):
    split = hs.STAGE_SPLIT[stage]
    return [chat(1, split), code(2, split)]


def _figure_lines(out):
    return [x for x in out if "$" in x]


def test_main_on_synthetic_items_labels_every_figure(monkeypatch):
    monkeypatch.setattr(est, "load_manifests", lambda cfg, root: {})
    monkeypatch.setattr(est.hs, "load_items", _synthetic_items)
    out: list[str] = []
    assert est.main([], say=out.append, today=dt.date(2026, 12, 31)) == 0
    figs = _figure_lines(out)
    assert len(figs) >= 20 and all("estimate" in x for x in figs)
    assert not any("OLDER THAN" in x for x in out)
    for size in ("100+30", "200+60", "400+100"):
        assert any(x.startswith(f"  test {size}") for x in out)
        assert any(x.startswith(f"  tuning 60+20 + test {size}") for x in out)
    assert any(x.startswith("  preflight: estimate $") for x in out)
    assert m2_schema.AUTO_SHAPE_CHECKED is None


def test_old_prices_are_flagged(monkeypatch):
    monkeypatch.setattr(est, "load_manifests", lambda cfg, root: {})
    monkeypatch.setattr(est.hs, "load_items", _synthetic_items)
    out: list[str] = []
    assert est.main([], say=out.append, today=dt.date(2027, 2, 1)) == 0
    assert sum("OLDER THAN 7 DAYS" in x for x in out) == 4  # three Claude models and the judge


@pytest.mark.skipif(not (CACHE / "chat_items.jsonl").is_file(),
                    reason="data/m2/cache (gitignored local text cache) is absent")  # fmt: skip
def test_main_on_the_real_items():
    out: list[str] = []
    assert est.main([], say=out.append, today=dt.date(2026, 12, 31)) == 0
    assert all("estimate" in x for x in _figure_lines(out))
    row = next(x for x in out if x.startswith("  test 400+100"))
    assert re.search(r"\(2000 answer calls, 1600 judge calls\)", row)
