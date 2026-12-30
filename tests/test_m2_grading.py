"""Milestone 2 blind grading and the human check. No network: the judge is a fake `send`."""

from __future__ import annotations

import ast
import builtins
import csv
import hashlib
import importlib.util
import io
import json
import socket
from pathlib import Path

import pytest

from ecoroute.m2 import blinding, grading, human_check
from ecoroute.m2.billing import SpendGuard, SpendStop, openrouter_worst_case
from ecoroute.m2.blinding import AnswerRef, make_blind_set, read_mapping, unblind, write_mapping
from ecoroute.m2.grading import (
    JUDGE_MAX_TOKENS,
    JUDGE_REASONING_MAX_TOKENS,
    MASK_PATTERNS,
    BlindItem,
    JudgeOutcome,
    JudgeSettings,
    count_outcomes,
    grade,
    grade_all,
    judge_payload,
    judge_request_body,
    judge_worst_case,
    mask_names,
    parse_score,
    read_blind_items,
    read_outcomes,
    reasoning_within_bound,
    write_blind_items,
    write_outcomes,
)
from ecoroute.m2.human_check import (
    CSV_FILE,
    HTML_FILE,
    KEY_FILE,
    agreement,
    export_human_check,
    import_human_grades,
    read_grades,
    select_human_items,
)
from ecoroute.m2.schema import PREREGISTERED_SHA256, ConfigError, load_config

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261230
SYSTEMS = ["claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6", "fixed_router",
           "unchanged_router", "openrouter/auto"]  # fmt: skip
# Words that would identify a system or a vendor; none may reach the judge or the export.
NAMES = ["claude", "haiku-5", "sonnet-5", "opus-5", "fixed_router", "unchanged_router",
         "openrouter", "anthropic", "openai", "chatgpt", "gpt", "gemini", "google"]  # fmt: skip


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network call in a grading test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "configs" / "m2.yaml")


@pytest.fixture(scope="module")
def settings(cfg):
    return JudgeSettings.from_config(cfg)


def _reserve_ok(blind_id: str, attempt: int) -> None:
    """A reserve callback for tests that do not exercise the spending guard."""


def _answers(n_items: int = 12) -> list[AnswerRef]:
    out = []
    for i in range(n_items):
        for s in SYSTEMS[:4]:
            model = s if s.startswith("claude") else "claude-sonnet-5-6"
            out.append(AnswerRef(
                item_id=f"wc-{i:03d}", system=s, model=model,
                prompt=f"Question {i}: explain {{answer}} placeholders please.",
                answer=f"As Claude, made by Anthropic, I ({model}) think item {i} is fine.",
                answer_call_id=f"call-{s}-{i}",
            ))  # fmt: skip
    return out


# ---------------------------------------------------------------- masking


@pytest.mark.parametrize("text", [
    "As Claude, I can help.", "I am Claude.", "I'm Claude 3.5 Sonnet.", "I am GPT-4o.",
    "I am ChatGPT, a model by OpenAI.", "I'm Gemini, made by Google.", "As an Anthropic model",
    "I am claude-haiku-5-5", "This is Claude Opus 4.1 speaking", "I am GPT-5 Turbo",
    "Google DeepMind trained me", "Trained by Open AI.", "Anthropic's policy", "I am GPT",
    "I'm Bard", "I am Gemini 2.5 Pro", "I am Llama 3", "As CLAUDE SONNET 5.6, I",
])  # fmt: skip
def test_self_and_vendor_names_are_masked(text):
    masked = mask_names(text).lower()
    for name in ("claude", "gpt", "gemini", "anthropic", "openai", "open ai", "google", "bard",
                 "llama", "sonnet", "opus", "haiku"):  # fmt: skip
        assert name not in masked, (text, masked)
    assert "[assistant]" in masked or "[company]" in masked


def test_every_mask_pattern_is_used_and_ordinary_words_survive():
    assert len(MASK_PATTERNS) >= 10
    plain = "Write a haiku, then a sonnet, about an opus. Gemma? No: Emma."
    assert mask_names("Write a haiku, then a sonnet, about an opus.") == (
        "Write a haiku, then a sonnet, about an opus."
    )
    assert "haiku" in mask_names(plain) and "sonnet" in mask_names(plain)
    assert mask_names(mask_names("As Claude, I")) == mask_names("As Claude, I")  # idempotent


# Names joined to other letters, digits or `_` (reviewer round 1: `\b` let these through).
@pytest.mark.parametrize("text", [
    "I am ClaudeAI", "claude_code", "anthropic_client", "OPENAI_API_KEY", "ChatGPTBot",
    "GeminiAI", "useClaudeApi", "claude-sonnet-5-6", "gpt-4o", "gemini-4-carbon",
    "import openai_client as c", "OpenAIClient()", "my_gpt4_wrapper", "x=ANTHROPIC_KEY",
    "GoogleBot", "claudeai", "chatgptbot", "2claude", "GPT4oMini", "callGeminiApi()",
    "I am Haiku 5.5", "Sonnet 4.5 here", "Claude Opus", "I am Opus", "I'm Sonnet.",
    "Haiku-5-5 speaking", "this is Opus 5.6", "opus_5_6", "Sonnet here, ready to help.",
])  # fmt: skip
def test_names_inside_identifiers_and_family_self_names_are_masked(text):
    masked = mask_names(text).lower()
    for name in ("claude", "gpt", "gemini", "anthropic", "openai", "google", "sonnet", "opus",
                 "haiku"):  # fmt: skip
        assert name not in masked, (text, masked)
    assert "[assistant]" in masked or "[company]" in masked


@pytest.mark.parametrize("text", [
    "Write a haiku about spring.", "It was his magnum opus.", "A sonnet has 14 lines.",
    "Write a haiku 5-7-5 about rain.", "Opus Dei", "Shakespeare's sonnets", "Egypt", "googled",
    "Emma", "taxation", "metadata", "a haiku, then a sonnet, about an opus",
])  # fmt: skip
def test_ordinary_words_are_not_masked(text):
    assert mask_names(text) == text, text


# ---------------------------------------------------------------- judge payload and body


def test_judge_prompt_comes_from_config_and_is_preregistered(cfg, settings):
    assert settings.prompt == cfg["judge"]["prompt"]
    digest = hashlib.sha256(settings.prompt.encode("utf-8")).hexdigest()
    assert digest == PREREGISTERED_SHA256["judge.prompt"]
    bad = {**cfg, "judge": {**cfg["judge"], "prompt": cfg["judge"]["prompt"] + " Be kind."}}
    with pytest.raises(ConfigError):
        JudgeSettings.from_config(bad)
    with pytest.raises(ConfigError):
        JudgeSettings.from_config({**cfg, "judge": {**cfg["judge"], "parse_retries": 3}})


def test_payload_is_one_prompt_and_one_masked_answer(settings):
    item = BlindItem("j00001", "Say {answer} please", "As Claude by Anthropic: {prompt} done")
    p = judge_payload(settings.prompt, item.prompt, item.answer)
    assert p.count("[USER MESSAGE]") == 1 and p.count("[ANSWER]") == 1
    assert "Say {answer} please" in p  # replaced literally, in one pass
    assert "{prompt} done" in p
    assert "claude" not in p.lower() and "anthropic" not in p.lower()


def test_request_body_has_hard_limits_and_no_names(settings):
    item = BlindItem("j00007", "Hello?", "I am ChatGPT from OpenAI. Hi!")
    body = judge_request_body(settings, item)
    assert body["model"] == "google/gemini-4-carbon"
    assert body["temperature"] == 0
    assert body["max_tokens"] == JUDGE_MAX_TOKENS == 2000
    assert body["reasoning"] == {"effort": "low"}
    assert body["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in body["messages"]] == ["user"]  # no system prompt
    text = json.dumps(body["messages"]).lower()
    for name in NAMES:
        assert name not in text
    assert "j00007" not in text  # the blind id is not sent either


def test_reasoning_bound_matches_the_billing_worst_case():
    prices = {
        "price_in_per_mtok": 4.0,
        "price_out_per_mtok": 20.0,
        "price_reasoning_per_mtok": 20.0,
        "name": "judge",
        "prices_checked": "2026-12-30",
    }
    assert JUDGE_REASONING_MAX_TOKENS == 2000
    w = judge_worst_case(prices, 1400)
    ref = openrouter_worst_case(prices, 1400, 2000, reasoning_max_tokens=2000)
    assert w == ref
    assert w.output_tokens == JUDGE_MAX_TOKENS + JUDGE_REASONING_MAX_TOKENS
    ok = {"completion_tokens": 2600, "completion_tokens_details": {"reasoning_tokens": 1900}}
    assert reasoning_within_bound(ok)
    assert not reasoning_within_bound(
        {"completion_tokens": 2100, "completion_tokens_details": {"reasoning_tokens": 2001}}
    )
    assert not reasoning_within_bound({"completion_tokens": 4001})
    src = grading.REASONING_SOURCE
    assert "openrouter.ai/docs" in src and "2026-12-30" in src


# ---------------------------------------------------------------- parsing and retries


@pytest.mark.parametrize("reply,want", [
    ('{"reason": "ok", "score": 7}', 7), ('```json\n{"score": 10, "reason": "x"}\n```', 10),
    ('{"score": 1}', 1), ('{"score": 8.0}', 8), ('{"score": 0}', None), ('{"score": 11}', None),
    ('{"score": "7"}', None), ('{"score": true}', None), ('{"score": 6.5}', None),
    ("score: 7", None), ("[7]", None), ("", None), (None, None), ('{"reason": "no score"}', None),
])  # fmt: skip
def test_parse_score(reply, want):
    assert parse_score(reply) == want


def test_parse_failure_gets_one_retry_then_ungraded(settings):
    item = BlindItem("j00002", "Q", "A")
    replies = iter(["not json", '{"score": 9, "reason": "good"}'])
    o = grade(settings, item, lambda body: next(replies), _reserve_ok)
    assert (o.status, o.raw_score, o.q, o.attempts, o.parse_failures) == ("graded", 9, 8 / 9, 2, 1)

    calls = []
    o = grade(settings, item, lambda body: calls.append(1) or "still not json", _reserve_ok)
    assert len(calls) == 2  # 1 try + 1 retry, no more
    assert (o.status, o.raw_score, o.q, o.attempts) == ("ungraded", None, None, 2)

    outcomes = grade_all(settings, [item, BlindItem("j00003", "Q", "A")],
                         lambda body: "{}", _reserve_ok)  # fmt: skip
    assert count_outcomes(outcomes) == {"graded": 0, "ungraded": 2, "attempts": 4,
                                        "parse_failures": 4}  # fmt: skip


def test_every_parse_retry_reserves_its_own_worst_case(settings):
    """Each attempt, retries included, reserves before it is sent, under its own call id."""
    guard = SpendGuard(5.0)
    worst = judge_worst_case({"price_in_per_mtok": 4.0, "price_out_per_mtok": 20.0}, 500)
    events = []

    def reserve(blind_id, attempt):
        events.append(("reserve", attempt))
        guard.reserve(f"judge:{blind_id}:{attempt}", worst, provider="openrouter", role="judge")

    def send(body):
        events.append(("send", None))
        return "not json"

    o = grade(settings, BlindItem("j00004", "Q", "A"), send, reserve)
    assert o.attempts == 2
    assert events == [("reserve", 1), ("send", None), ("reserve", 2), ("send", None)]
    for attempt in (1, 2):  # both attempts hold their own reservation in the guard
        with pytest.raises(ValueError, match="already reserved"):
            guard.reserve(f"judge:j00004:{attempt}", worst, provider="openrouter", role="judge")

    # A reserve that refuses (cap reached) stops the attempt before anything is sent.
    sent = []

    def refuse(blind_id, attempt):
        if attempt == 2:
            raise SpendStop("cap reached", {})

    with pytest.raises(SpendStop):
        grade(settings, BlindItem("j00005", "Q", "A"),
              lambda body: sent.append(1) or "nope", refuse)  # fmt: skip
    assert sent == [1]  # the retry was never sent

    with pytest.raises(TypeError):
        grade(settings, BlindItem("j00006", "Q", "A"), send, None)


# ---------------------------------------------------------------- blinding and the mapping


def test_shuffle_is_seeded_and_differs_from_input_order():
    answers = _answers()
    a, ma = make_blind_set(answers, SEED)
    b, mb = make_blind_set(answers, SEED)
    c, _ = make_blind_set(answers, SEED + 1)
    assert a == b and ma == mb
    order = [(ma["entries"][x.blind_id]["item_id"], ma["entries"][x.blind_id]["system"]) for x in a]
    assert order != [(x.item_id, x.system) for x in answers]
    assert sorted(order) == sorted((x.item_id, x.system) for x in answers)
    assert [x.answer for x in a] != [x.answer for x in c]
    for n in (2, 3):  # even tiny sets never keep the input order
        assert blinding.seeded_order(n, SEED) != list(range(n))


def test_blind_items_hold_no_system_or_model_name(tmp_path):
    items, mapping = make_blind_set(_answers(), SEED)
    for it in items:
        text = (it.blind_id + " " + it.answer).lower()
        for name in NAMES:
            assert name not in text, (name, text)
    path = write_blind_items(tmp_path / "blind_items.jsonl", items)
    assert read_blind_items(path) == items
    raw = path.read_text(encoding="utf-8").lower()
    for name in NAMES:
        assert name not in raw
    assert {e["system"] for e in mapping["entries"].values()} == set(SYSTEMS[:4])


def test_gemini_answers_are_refused():
    a = AnswerRef("wc-1", "x", "google/gemini-4-carbon", "Q", "A")
    with pytest.raises(ValueError, match="self-preference"):
        make_blind_set([a], SEED)


def test_unblind_after_grading(tmp_path, settings):
    items, mapping = make_blind_set(_answers(3), SEED)
    path = write_mapping(tmp_path / blinding.MAPPING_FILE, mapping)
    outcomes = grade_all(settings, items, lambda body: '{"score": 6, "reason": "r"}',
                         _reserve_ok)
    rows = unblind(outcomes, read_mapping(path))
    assert len(rows) == 12 and all(r["raw_score"] == 6 for r in rows)
    want = {(a.item_id, a.system) for a in _answers(3)}
    assert {(r["item_id"], r["system"]) for r in rows} == want


def test_judge_module_never_imports_blinding_or_the_mapping():
    """Structural: grading.py imports neither blinding nor human_check, and never names the
    mapping file; blinding depends on grading, not the other way round."""
    src = Path(grading.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported |= {f"{node.module}.{a.name}" for a in node.names}
    assert not any("blinding" in m or "human_check" in m for m in imported), imported
    for node in ast.walk(tree):  # drop docstrings; unparse drops comments
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(
            body[0].value, ast.Constant
        ):  # fmt: skip
            body[0] = ast.Pass()
    code_only = ast.unparse(tree)
    assert blinding.MAPPING_FILE not in code_only
    assert "mapping" not in code_only.replace("Mapping", "")  # only the abc type name
    assert "ecoroute.m2.grading" in Path(blinding.__file__).read_text(encoding="utf-8")


def test_judge_code_never_opens_the_mapping_file(tmp_path, settings, monkeypatch):
    items, mapping = make_blind_set(_answers(2), SEED)
    write_mapping(tmp_path / blinding.MAPPING_FILE, mapping)
    items_path = write_blind_items(tmp_path / "blind_items.jsonl", items)
    opened = []
    real_open = builtins.open
    real_io_open = io.open

    def spy(file, *a, **k):
        opened.append(str(file))
        return real_open(file, *a, **k)

    def spy_io(file, *a, **k):
        opened.append(str(file))
        return real_io_open(file, *a, **k)

    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(io, "open", spy_io)
    loaded = read_blind_items(items_path)
    outcomes = grade_all(settings, loaded, lambda body: '{"score": 5}', _reserve_ok)
    write_outcomes(tmp_path / "outcomes.jsonl", outcomes)
    monkeypatch.undo()
    assert opened and not any(blinding.MAPPING_FILE in f for f in opened)
    assert read_outcomes(tmp_path / "outcomes.jsonl") == outcomes


# ---------------------------------------------------------------- human check


def _blind(n=60):
    items, _ = make_blind_set(_answers(n // 4), SEED)
    return items


def test_human_selection_is_seeded_shuffled_and_40(cfg):
    items = _blind()
    n = cfg["judge"]["human_check_items"]
    assert n == 40
    a, b = select_human_items(items, n, SEED), select_human_items(items, n, SEED)
    assert a == b and len(a) == 40 and len({x.blind_id for x in a}) == 40
    assert [x.blind_id for x in a] != [x.blind_id for x in items[:40]]


def test_export_has_no_system_or_model_name(tmp_path, cfg):
    res = export_human_check(_blind(), tmp_path, 40, SEED, cfg["judge"]["prompt"])
    assert res["exported"] == 40
    page = (tmp_path / HTML_FILE).read_text(encoding="utf-8")
    sheet = (tmp_path / CSV_FILE).read_text(encoding="utf-8")
    key = (tmp_path / KEY_FILE).read_text(encoding="utf-8")
    for text in (page, sheet, key):
        low = text.lower()
        for name in NAMES:
            assert name not in low, name
    assert "http://" not in page and "https://" not in page  # local page, nothing fetched
    assert "Rubric" in page and page.count('type="number"') == 40
    rows = list(csv.DictReader(io.StringIO(sheet)))
    assert len(rows) == 40 and all(r["grade"] == "" for r in rows)
    assert [r["human_id"] for r in rows] == [f"h{i:02d}" for i in range(1, 41)]


def test_export_escapes_html(tmp_path):
    items = [BlindItem(f"j{i:05d}", "<script>alert(1)</script>", "<b>x</b>") for i in range(1, 4)]
    export_human_check(items, tmp_path, 40, SEED)
    page = (tmp_path / HTML_FILE).read_text(encoding="utf-8")
    assert "<script>alert" not in page and "&lt;script&gt;" in page


def test_read_grades_validates(tmp_path):
    p = tmp_path / "g.csv"
    p.write_text("human_id,grade\nh01,7\nh02,\nh03,10\n", encoding="utf-8")
    assert read_grades(p, ["h01", "h02", "h03", "h04"]) == {"h01": 7, "h02": None, "h03": 10,
                                                             "h04": None}  # fmt: skip
    for bad in ("h01,11\n", "h01,0\n", "h01,6.5\n", "h01,good\n", "h99,5\n", "h01,5\nh01,6\n"):
        p.write_text("human_id,grade\n" + bad, encoding="utf-8")
        with pytest.raises(ValueError):
            read_grades(p, ["h01"])


def test_agreement_on_a_fixture():
    human = {"h1": 2, "h2": 4, "h3": 6, "h4": 8, "h5": 10, "h6": None, "h7": 5}
    judge = {"h1": 1, "h2": 5, "h3": 6, "h4": 9, "h5": 10, "h6": 3, "h7": None}
    a = agreement(human, judge)
    assert a["pairs"] == 5 and a["human_blank"] == 1 and a["judge_ungraded"] == 1
    assert a["spearman"] == pytest.approx(1.0)
    assert a["mean_abs_diff"] == pytest.approx(3 / 5)
    assert a["mean_abs_diff_q"] == pytest.approx(3 / 5 / 9)
    rev = agreement({"a": 1, "b": 2, "c": 3, "d": 4}, {"a": 4, "b": 3, "c": 2, "d": 1})
    assert rev["spearman"] == pytest.approx(-1.0) and rev["mean_abs_diff"] == pytest.approx(2.0)
    ties = agreement({"a": 5, "b": 5, "c": 7}, {"a": 3, "b": 4, "c": 9})
    assert ties["spearman"] == pytest.approx(0.8660254, abs=1e-6)
    assert agreement({"a": 5, "b": 5, "c": 5}, {"a": 1, "b": 2, "c": 3})["spearman"] is None


def test_export_then_import_end_to_end(tmp_path, settings):
    items = _blind()
    scores = {it.blind_id: 1 + (k % 10) for k, it in enumerate(items)}
    outcomes = grade_all(settings, items, lambda body: None, _reserve_ok)  # replaced below
    outcomes = [JudgeOutcome(o.blind_id, "graded", scores[o.blind_id],
                             (scores[o.blind_id] - 1) / 9, 1, 0) for o in outcomes]  # fmt: skip
    outcomes[0] = JudgeOutcome(outcomes[0].blind_id, "ungraded", None, None, 2, 2)
    export_human_check(items, tmp_path, 40, SEED)
    key = json.loads((tmp_path / KEY_FILE).read_text(encoding="utf-8"))["key"]
    by = {o.blind_id: o for o in outcomes}
    lines = ["human_id,grade"]
    for hid, bid in key.items():
        s = by[bid].raw_score
        lines.append(f"{hid},{min(10, s + 1) if s else 5}")
    (tmp_path / CSV_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    res = import_human_grades(tmp_path, outcomes)
    in_export = outcomes[0].blind_id in key.values()
    assert res["exported"] == 40 and res["human_graded"] == 40
    assert res["judge_ungraded"] == (1 if in_export else 0)
    assert res["pairs"] == 40 - res["judge_ungraded"]
    assert res["spearman"] > 0.9 and 0 < res["mean_abs_diff"] <= 1
    stored = json.loads((tmp_path / human_check.GRADES_FILE).read_text(encoding="utf-8"))
    assert len(stored) == 40 and all(1 <= v["human"] <= 10 for v in stored.values())


def test_script_export_and_import(tmp_path, settings, capsys):
    spec = importlib.util.spec_from_file_location(
        "m2_human_check", ROOT / "scripts" / "m2_human_check.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    items = _blind()
    write_blind_items(tmp_path / "items.jsonl", items)
    out = tmp_path / "human"
    assert mod.main(["export", "--items", str(tmp_path / "items.jsonl"), "--out", str(out)]) == 0
    assert (out / HTML_FILE).exists() and (out / CSV_FILE).exists()
    outcomes = grade_all(settings, items, lambda body: '{"score": 7}', _reserve_ok)
    write_outcomes(tmp_path / "outcomes.jsonl", outcomes)
    key = json.loads((out / KEY_FILE).read_text(encoding="utf-8"))["key"]
    rows = ["human_id,grade"] + [f"{h},{6 + i % 3}" for i, h in enumerate(key)]
    (out / CSV_FILE).write_text("\n".join(rows) + "\n", encoding="utf-8")
    capsys.readouterr()
    assert mod.main(["import", "--outcomes", str(tmp_path / "outcomes.jsonl"),
                     "--out", str(out)]) == 0  # fmt: skip
    printed = capsys.readouterr().out
    res = json.loads(printed)
    assert res["pairs"] == 40 and res["spearman"] is None  # the judge gave 7 every time
    assert res["mean_abs_diff"] == pytest.approx(sum(abs(6 + i % 3 - 7) for i in range(40)) / 40)
    for it in items:  # the console never shows prompt or answer text
        assert it.answer not in printed
    with pytest.raises(SystemExit, match="refused"):
        mod.main(["export", "--items", str(tmp_path / "items.jsonl"), "--out",
                  str(ROOT / "reports" / "m2" / "human")])  # fmt: skip
