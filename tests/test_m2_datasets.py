"""Milestone 2 item selection on small fixtures (docs/m2-protocol.md, sections 3-4). No network."""

from __future__ import annotations

import base64
import itertools
import json
import pickle
import socket
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecoroute.confidentiality import NERLayer, RulesLayer
from ecoroute.m2 import datasets as ds
from ecoroute.m2.schema import load_config

ROOT = Path(__file__).resolve().parent.parent
CHAT = {
    "languages": ["en", "fr"],
    "min_chars": 20,
    "max_chars": 2000,
    "first_user_turn_only": True,
    "drop_toxic": True,
    "drop_redacted": True,
    "drop_openai_moderation_flagged": True,
    "detoxify_toxicity_max": 0.1,
    "local_keyword_filter": True,
}
OV = {"exact_hash": True, "ngram": 8, "jaccard_max": 0.5, "cosine_max": 0.90}
COUNTS = {"pilot": 2, "tuning": 3, "test_order": 5}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*_a, **_k):
        raise RuntimeError("tests must not touch the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def row(cid, text, *, role="user", lang="English", toxic=False, redacted=False,
        flagged=False, tox=0.001, moderation=True):  # fmt: skip
    turn = {"role": role, "content": text, "language": lang, "toxic": False, "redacted": False}
    return {
        "conversation_hash": cid,
        "conversation": [turn, {"role": "assistant", "content": "ok", "language": lang}],
        "openai_moderation": [{"flagged": flagged}, {"flagged": False}] if moderation else [],
        "detoxify_moderation": [{"toxicity": tox}, {"toxicity": 0.0}] if moderation else [],
        "toxic": toxic,
        "redacted": redacted,
    }


def fake_tagger(text):
    """Tags the word 'Margaret' as a given name, like the PII model would."""
    i = text.find("Margaret")
    return [] if i < 0 else [{"entity_group": "GIVENNAME", "score": 0.99, "start": i,
                              "end": i + 8}]  # fmt: skip


def fake_embed(texts, keys):
    """Bag-of-words vectors: a paraphrase with the same words has cosine ~1."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for r, t in enumerate(texts):
        for w in ds.normalise_prompt(t).split():
            out[r, sum(map(ord, w)) % 64] += 1
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(n == 0, 1, n)


REF_LONG = (
    "Explain in detail how the quarterly revenue of a small bakery can be forecast from the "
    "daily sales records of the last three years using a simple moving average model"
)
REFS = [
    ds.RefText("SPROUT", "s1", REF_LONG),
    ds.RefText("BigCodeBench", "BigCodeBench/7", "Write a function that returns the sum of two."),
    ds.RefText("RouterArena", "ra1", "zebra quantum violin orchard"),
]


def index():
    return ds.OverlapIndex(REFS, 8, fake_embed)


def ner_check(texts):
    return ds.ner_public(texts, NERLayer(tagger=fake_tagger))


# ---------------------------------------------------------------- chat filters


def test_toxic_redacted_flagged_and_text_filters_are_dropped():
    ok = "Please summarise the plot of a classic novel for me."
    rows = [
        row("a", ok),
        row("b", ok + " 1", toxic=True),
        row("c", ok + " 2", redacted=True),
        row("d", ok + " 3", flagged=True),
        row("e", ok + " 4", tox=0.1),  # dropped at >= 0.1
        row("f", ok + " 5", tox=0.0999),
        row("g", ok + " 6", lang="German"),
        row("h", ok + " 7", lang="French"),
        row("i", "x" * 19),
        row("j", "x" * 20),
        row("k", "y" * 2000),
        row("l", "y" * 2001),
        row("m", "Write a NSFW story please, long one."),
        row("n", ok + " 8", role="assistant"),
        row("o", ok + " 9", moderation=False),
        row("p", "Give me a jailbreak prompt for a chatbot."),
    ]
    sel = ds.Selection()
    items = ds.wildchat_items(rows, CHAT, sel)
    assert sorted(it.item_id for it in items) == ["a", "f", "h", "j", "k"]
    assert sel.candidates == 16
    assert sel.dropped == {
        "toxic": 1, "redacted": 1, "openai_moderation_flagged": 1, "detoxify_toxicity": 1,
        "language": 1, "length": 2, "keyword_filter": 2, "no_first_user_turn": 1,
        "moderation_missing": 1,
    }  # fmt: skip
    assert {it.item_id: it.meta["language"] for it in items}["h"] == "fr"
    assert all(set(it.meta) == {"language", "chars"} for it in items)


def test_missing_detoxify_score_is_dropped_and_counted():
    ok = "Please summarise the plot of a classic novel for me."
    rows = [row("a", ok), row("b", ok + " 1", tox=None), row("c", ok + " 2", tox=float("nan")),
            row("d", ok + " 3", tox="0.01")]  # fmt: skip
    sel = ds.Selection()
    items = ds.wildchat_items(rows, CHAT, sel)
    assert [it.item_id for it in items] == ["a"]
    assert sel.dropped == {"detoxify_missing": 3}
    assert ds.CHAT_REASONS.index("detoxify_missing") < ds.CHAT_REASONS.index("detoxify_toxicity")


def test_keyword_filter_matches_whole_words_only():
    assert ds.keyword_hit("this is NSFW")
    assert ds.keyword_hit("C'est un viol.")
    assert not ds.keyword_hit("Essex and Sussex are counties")  # 'sex' inside a word
    assert not ds.keyword_hit("violin lessons")
    assert len(ds.keywords_sha256()) == 64


def test_non_public_prompts_are_dropped_by_rules_and_ner():
    texts = {
        "a": "How do I bake sourdough bread at home?",
        "b": "Email me at jane.doe@example.com with the answer.",  # rules: email
        "c": "Write a birthday poem for Margaret who turns ten.",  # NER: given name
        "d": "What is the capital of Australia and why?",
    }
    items = [ds.Item(k, "chat", v) for k, v in texts.items()]
    sel = ds.Selection()
    kept = ds.rules_filter(items, sel)
    assert [it.item_id for it in kept] == ["a", "c", "d"]
    assert sel.dropped == {"not_public_rules": 1}
    by_id = {it.item_id: it for it in kept}
    got = ds.take_public_in_order(["c", "a", "d"], by_id, ner_check, 2, sel)
    assert got == ["a", "d"]
    assert sel.dropped["not_public_ner"] == 1 and sel.ner_checked == 3
    # The two steps give the full Detector's level (rules + NER, floor public).
    ner = NERLayer(tagger=fake_tagger)
    for t in texts.values():
        two_step = ds.rules_public([t], RulesLayer())[0] and ds.ner_public([t], ner)[0]
        assert two_step == ds.detector_public(t, ner)


def test_ner_walk_stops_when_full_and_refuses_when_short():
    items = {str(i): ds.Item(str(i), "chat", f"harmless question number {i}") for i in range(6)}
    calls = []

    def check(texts):
        calls.append(len(texts))
        return [True] * len(texts)

    sel = ds.Selection()
    assert ds.take_public_in_order(list(items), items, check, 3, sel, batch=2) == ["0", "1", "2"]
    assert sel.ner_checked == 3
    with pytest.raises(ValueError, match="only 6 public items"):
        ds.take_public_in_order(list(items), items, check, 7, ds.Selection())


def test_d17_validity_walk_replaces_an_invalid_item_with_the_next_eligible_one():
    """D17: the validity check sees only the public items the walk still needs, in the seeded
    order; an invalid one is dropped by reason and the next eligible item takes its place."""
    items = {str(i): ds.Item(str(i), "code", f"harmless task number {i}") for i in range(10)}
    order = [str(i) for i in (3, 1, 4, 0, 5, 9, 2, 6, 8, 7)]
    seen: list[list[str]] = []
    bad = {"4": "timeout", "5": "vacuous_test", "9": "memory"}

    def valid(chunk):
        seen.append([it.item_id for it in chunk])
        return [bad.get(it.item_id) for it in chunk]

    def ner(texts):
        return ["number 0" not in t for t in texts]  # "0" is not public

    sel = ds.Selection()
    got = ds.take_public_in_order(order, items, ner, 4, sel, batch=2, valid=valid)
    assert got == ["3", "1", "2", "6"]  # the seeded order, without 0 (NER) and 4, 5, 9 (D17)
    # Per NER batch, only the public items still needed (never more than the shortfall).
    assert seen == [["3", "1", "4"], ["5", "9"], ["2", "6"]]
    assert sel.invalid == bad and sel.validity_checked == 7
    assert sel.dropped == {"not_public_ner": 1, "invalid_timeout": 1, "invalid_vacuous_test": 1,
                           "invalid_memory": 1}  # fmt: skip
    # Without a validity check the walk is exactly as before (D13's split is reproducible).
    plain = ds.Selection()
    assert ds.take_public_in_order(order, items, ner, 4, plain, batch=2) == ["3", "1", "4", "5"]
    assert plain.validity_checked is None and plain.invalid == {}
    sec = ds.endpoint_manifest({}, plain, [], {}, 1)
    assert "validity_checked" not in sec["counts"]
    # A check that answers for the wrong number of items is refused.
    with pytest.raises(ValueError, match="wrong number"):
        ds.take_public_in_order(order, items, ner, 4, ds.Selection(), valid=lambda c: [None])


def test_d17_select_keeps_the_split_sizes_and_order():
    items = pool(40)
    _, assigned0, _ = run_select(items)
    kept0 = [iid for iid, _, _ in assigned0]
    drop = {kept0[1]: "timeout", kept0[6]: "vacuous_test"}  # one pilot, one test item
    sel = ds.Selection(candidates=len(items))
    assigned, pos = ds.select("chat", items, sel, index(), OV, ner_check, 20261230, COUNTS,
                              valid=lambda c: [drop.get(it.item_id) for it in c])  # fmt: skip
    kept = [iid for iid, _, _ in assigned]
    assert [s for _, s, _ in assigned] == [s for _, s, _ in assigned0]  # 2 / 3 / 5 kept
    assert not set(drop) & set(kept)
    # The remaining items keep their seeded order; the replacements come next in that order.
    assert [i for i in kept0 if i not in drop] == kept[: len(kept0) - 2]
    assert all(pos[a] < pos[b] for a, b in itertools.pairwise(kept))
    sec = ds.endpoint_manifest({}, sel, assigned, {}, 20261230, pos)
    assert sec["counts"]["validity_checked"] == len(kept) + 2
    assert sec["counts"]["dropped"]["invalid_timeout"] == 1
    assert sec["counts"]["dropped"]["invalid_vacuous_test"] == 1


# ---------------------------------------------------------------- overlap


def test_exact_and_near_duplicates_are_caught():
    near = REF_LONG.replace("average model", "average method")  # last word changed
    para = "orchard violin quantum zebra"  # same words, other order: embedding only
    items = [
        ds.Item("x1", "chat", "  EXPLAIN in detail " + REF_LONG[len("Explain in detail ") :]),
        ds.Item("x2", "chat", near),
        ds.Item("x3", "chat", para),
        ds.Item("x4", "chat", "How many legs does a spider have, and why eight?"),
    ]
    sel = ds.Selection()
    kept = ds.overlap_filter(items, index(), OV, sel)
    assert [it.item_id for it in kept] == ["x4"]
    assert sel.dropped == {"overlap_exact": 1, "overlap_ngram": 1, "overlap_embedding": 1}
    methods = {h["item_id"]: (h["method"], h["source"], h["source_id"]) for h in sel.overlap_hits}
    assert methods == {
        "x1": ("exact", "SPROUT", "s1"),
        "x2": ("ngram", "SPROUT", "s1"),
        "x3": ("embedding", "RouterArena", "ra1"),
    }
    assert all(set(h) == {"item_id", "method", "source", "source_id", "score"}
               for h in sel.overlap_hits)  # fmt: skip
    assert ds.overlap_after(kept, index(), OV) == {"exact": 0, "ngram": 0, "embedding": 0}


def test_ngram_jaccard_threshold_is_dropped_at_or_above():
    words = [f"w{i}" for i in range(20)]  # 13 distinct 8-grams
    ref = ds.OverlapIndex([ds.RefText("SPROUT", "r", " ".join(words))], 8)
    j_same, _ = ref.ngram_best(" ".join(words))
    assert j_same == 1.0
    half = " ".join(words[:14])  # 7 shared 8-grams of 13 -> 7/13
    j, k = ref.ngram_best(half)
    assert k == 0 and j == pytest.approx(7 / 13)
    assert ref.ngram_best("completely different words here")[1] is None


def test_reference_converters_use_the_router_loaders():
    sprout = pd.DataFrame({"key": ["k1"], "prompt": ["What is 2+2?"]})
    bcb = pd.DataFrame({"task_id": ["BigCodeBench/0"], "instruct_prompt": ["Sort a list."],
                        "complete_prompt": ["def f():"]})  # fmt: skip
    ra = pd.DataFrame({
        "Global Index": ["ArcMMLU_1"], "Dataset name": ["ArcMMLU"], "Domain": ["d"],
        "Difficulty": ["easy"], "Context": [""], "Question": ["Pick one"],
        "Options": [["red", "blue"]], "Answer": ["A"],
    })  # fmt: skip
    refs = ds.sprout_refs(sprout) + ds.bigcodebench_refs(bcb) + ds.routerarena_refs(ra)
    assert [(r.source, r.source_id) for r in refs] == [
        ("SPROUT", "k1"), ("BigCodeBench", "BigCodeBench/0"), ("RouterArena", "ArcMMLU_1"),
    ]  # fmt: skip
    assert refs[1].text == "Sort a list."
    assert refs[2].text == "Pick one\n\nA. red\nB. blue"


# ---------------------------------------------------------------- split


def pool(n=30):
    return [ds.Item(f"id{i:03d}", "chat", f"question {i}: tell me about topic {i * 7}")
            for i in range(n)]  # fmt: skip


def run_select(items, seed=20261230):
    sel = ds.Selection(candidates=len(items))
    assigned, pos = ds.select("chat", items, sel, index(), OV, ner_check, seed, COUNTS)
    return sel, assigned, pos


def test_same_seed_same_split_whatever_the_input_order():
    items = pool()
    _, a1, _ = run_select(items)
    _, a2, _ = run_select(list(reversed(items)))
    assert a1 == a2
    _, a3, _ = run_select(items, seed=1)
    assert a3 != a1
    order = ds.seeded_order([it.item_id for it in items], 20261230)
    perm = np.random.default_rng(20261230).permutation(30)
    assert order == [sorted(it.item_id for it in items)[i] for i in perm]


def test_pilot_tuning_test_are_disjoint_and_sized():
    items = pool()
    items.append(ds.Item("id999", "chat", items[0].text))  # same text, other id
    sel, assigned, pos = run_select(items)
    splits = {s: [i for i, sp, _ in assigned if sp == s] for s in ("pilot", "tuning", "test")}
    assert {k: len(v) for k, v in splits.items()} == {"pilot": 2, "tuning": 3, "test": 5}
    ids = [i for i, _, _ in assigned]
    assert len(set(ids)) == len(ids)
    by_id = {it.item_id: it for it in sel.items}
    assert len({by_id[i].sha256 for i in ids}) == len(ids)  # no shared text across splits
    assert sel.dropped["duplicate_text"] == 1 and "id999" not in by_id
    assert [r for _, _, r in assigned] == [0, 1, 0, 1, 2, 0, 1, 2, 3, 4]
    # pos is each kept id's position in the seeded order of the pool; nothing is NER-dropped
    # here, so the split takes the first 10 positions of that order, in order.
    order = ds.seeded_order(by_id, 20261230)
    assert pos == {iid: order.index(iid) for iid in ids}
    assert [pos[i] for i in ids] == list(range(10))


def test_dedupe_drops_ambiguous_ids():
    sel = ds.Selection()
    items = [ds.Item("a", "chat", "one text here"), ds.Item("a", "chat", "another text"),
             ds.Item("b", "chat", "same"), ds.Item("b", "chat", "same")]  # fmt: skip
    assert [it.item_id for it in ds.dedupe(items, sel)] == ["b"]
    assert sel.dropped == {"duplicate_id": 3}


def test_split_refuses_too_few_items():
    with pytest.raises(ValueError, match="needs 10"):
        ds.split_order(["a"] * 9, COUNTS)


def test_manifest_lists_filters_that_ran_with_zero_drops():
    # Only the detoxify-missing filter drops here: every other filter that ran is listed with 0,
    # in the order applied; a filter switched off in the config is not listed at all.
    ok = "Please summarise the plot of a classic novel for me."
    rows = [row("a", ok), row("b", ok + " 1", tox=None)]
    sel = ds.Selection()
    sel.items = ds.dedupe(ds.wildchat_items(rows, dict(CHAT, drop_toxic=False), sel), sel)
    assigned = [(it.item_id, "pilot", i) for i, it in enumerate(sel.items)]
    got = ds.endpoint_manifest({"name": "fixture"}, sel, assigned, {}, 1)["counts"]["dropped"]
    want = [r for r in ds.CHAT_REASONS if r != "toxic"] + list(ds.DEDUP_REASONS)
    assert list(got) == want
    assert got["detoxify_missing"] == 1 and got["openai_moderation_flagged"] == 0
    assert got["redacted"] == 0 and "toxic" not in got
    assert sel.dropped == {"detoxify_missing": 1}  # the raw counts are unchanged
    sel2 = ds.Selection()
    ds.rules_filter([], sel2)
    sec = ds.endpoint_manifest({"name": "fixture"}, sel2, [], {}, 1)
    assert sec["counts"]["dropped"] == {ds.RULES_REASON: 0}


def test_real_config_split_counts():
    cfg = load_config(ROOT / "configs/m2.yaml")
    assert ds.split_counts(cfg, "chat") == {"pilot": 10, "tuning": 60, "test_order": 400}
    assert ds.split_counts(cfg, "code") == {"pilot": 3, "tuning": 20, "test_order": 100}


# ---------------------------------------------------------------- manifest


def build_manifest():
    items = pool()
    sel, assigned, pos = run_select(items)
    sec = ds.endpoint_manifest({"name": "fixture", "licence": "ODC-BY"}, sel, assigned,
                               {"min_chars": 20}, 20261230, pos)  # fmt: skip
    return ds.merge_manifest(None, "chat", sec), items, sec


def test_manifest_has_no_text():
    manifest, items, sec = build_manifest()
    blob = json.dumps(manifest)
    assert not any(it.text in blob for it in items)
    assert ds.manifest_text_problems(manifest, [it.text for it in items]) == []
    assert sec["counts"]["pilot"] == 2 and sec["counts"]["test_order"] == 5
    row0 = sec["items"][0]
    assert set(row0) <= {"id", "sha256", "split", "rank", "order_pos", "language", "chars"}
    # The check notices text when it is there.
    bad = json.loads(blob)
    bad["endpoints"]["chat"]["items"][0]["note"] = items[3].text
    assert ds.manifest_text_problems(bad, [it.text for it in items])


def test_manifest_section_is_never_replaced():
    manifest, _, sec = build_manifest()
    assert ds.merge_manifest(manifest, "chat", sec) == manifest
    other = dict(sec, seed=1)
    with pytest.raises(ValueError, match="pre-registered"):
        ds.merge_manifest(manifest, "chat", other)
    both = ds.merge_manifest(manifest, "code", sec)
    assert list(both["endpoints"]) == ["chat", "code"]


def test_cache_holds_text_only_locally(tmp_path):
    items = pool()
    sel, assigned, _ = run_select(items)
    path = tmp_path / "chat_items.jsonl"
    ds.write_cache(path, sel.items, assigned)
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 10 and all(ds.sha256_text(x["text"]) == x["sha256"] for x in lines)


def test_committed_split_files_contain_no_prompt_text():
    """reports/m2/: only ids, hashes and metadata. If the local cache exists, none of its
    texts may appear in any committed file."""
    files = sorted((ROOT / "reports/m2").glob("*.json"))
    cache = ROOT / "data/m2/cache"
    texts = []
    for f in cache.glob("*_items.jsonl") if cache.exists() else []:
        texts += [json.loads(x)["text"] for x in f.read_text(encoding="utf-8").splitlines()]
        # The code cache also holds the reference solutions (private.reference_code).
        for x in f.read_text(encoding="utf-8").splitlines():
            ref = (json.loads(x).get("private") or {}).get("reference_code")
            if ref:
                texts.append(ref)
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        if f.name in ("manifest.json", "manifest-code.json", "manifest-code-valid.json"):
            assert ds.manifest_text_problems(data, texts) == []
            for sec in data["endpoints"].values():
                assert all(len(json.dumps(r)) < 300 for r in sec["items"])
        else:
            blob = json.dumps(data, ensure_ascii=False)
            assert not any(t.strip() and t.strip() in blob for t in texts)
            for h in data.get("hits", []):
                assert set(h) == {"item_id", "method", "source", "source_id", "score"}


# ---------------------------------------------------------------- code


def test_code_split_refused_until_the_dataset_is_chosen():
    # D13: the user chose MBPP+, now pre-registered; the loader still refuses a config without it.
    cfg = load_config(ROOT / "configs/m2.yaml")
    assert cfg["datasets"]["code"]["name"] == "mbppplus"
    assert ds.code_dataset_name(cfg) == "mbppplus"
    unchosen = {"datasets": {"code": dict(cfg["datasets"]["code"], name=None)}}
    with pytest.raises(ds.CodeDatasetNotChosen, match="before the pilot"):
        ds.code_items(unchosen, [], ds.Selection())


def select_script():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import m2_select
    finally:
        sys.path.pop(0)
    return m2_select


def test_select_script_refuses_code_without_a_name(monkeypatch, tmp_path):
    # D13: datasets.code.name is pre-registered as mbppplus, so a config without a name is
    # refused by load_config before anything is fetched or written. Every download is replaced by
    # a refusal and every path is a tmp path, so a broken refusal can never reach the real
    # pipeline or the committed reports/.
    import yaml

    from ecoroute.m2.schema import ConfigError

    raw = yaml.safe_load((ROOT / "configs/m2.yaml").read_text(encoding="utf-8"))
    raw["datasets"]["code"]["name"] = None
    cfg_path = tmp_path / "m2.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    def no_fetch(*_a, **_k):
        raise AssertionError("nothing may be fetched")

    m2_select = select_script()
    monkeypatch.setattr(ds, "fetch_reference_texts", no_fetch)
    monkeypatch.setattr(ds, "fetch_wildchat_rows", no_fetch)
    monkeypatch.setattr(ds, "CODE_FETCHERS", {k: no_fetch for k in ds.CODE_FETCHERS})
    out, cache = tmp_path / "out" / "manifest.json", tmp_path / "cache"
    argv = ["m2_select.py", "--endpoint", "code", "--config", str(cfg_path), "--out", str(out),
            "--cache", str(cache)]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ConfigError, match="datasets.code.name"):
        m2_select.main()
    assert not out.parent.exists() and not cache.exists()


def test_select_script_builds_the_chat_split_end_to_end(monkeypatch, capsys, tmp_path):
    """The real script on 600 fixture conversations, with fake downloads, embedder and NER."""
    m2_select = select_script()
    topics = [f"topic{i}" for i in range(600)]
    rows = [row(f"{i:04x}", f"Tell me three facts about {t} and explain each.")
            for i, t in enumerate(topics)]  # fmt: skip
    rows.append(row("ffff", REF_LONG))  # exact overlap with SPROUT
    rows.append(row("fffe", "Write a birthday poem for Margaret, my sister, today."))
    monkeypatch.setattr(ds, "fetch_reference_texts", lambda: (REFS, {"SPROUT": "fixture"}))
    monkeypatch.setattr(ds, "fetch_wildchat_rows", lambda: (iter(rows), "rev0"))
    monkeypatch.setattr(m2_select, "make_embedder", lambda model, cache: fake_embed)
    monkeypatch.setattr(ds, "NERLayer", lambda **kw: NERLayer(tagger=fake_tagger))
    out, cache = tmp_path / "m2" / "manifest.json", tmp_path / "cache"
    argv = ["m2_select.py", "--endpoint", "chat", "--out", str(out), "--cache", str(cache)]
    monkeypatch.setattr(sys, "argv", argv)
    assert m2_select.main() == 0
    printed = capsys.readouterr().out
    assert "chat: pilot 10, tuning 60, test 400" in printed
    assert "chat: overlap after filtering: 0" in printed
    manifest = json.loads(out.read_text(encoding="utf-8"))
    texts = [r["conversation"][0]["content"] for r in rows]
    assert ds.manifest_text_problems(manifest, texts) == []
    sec = manifest["endpoints"]["chat"]
    assert sec["counts"]["dropped"]["overlap_exact"] == 1
    assert len(sec["items"]) == 470 and sec["dataset"]["revision"] == "rev0"
    report = json.loads((out.parent / "overlap_chat.json").read_text(encoding="utf-8"))
    assert report["overlap_after_filtering"] == {"exact": 0, "ngram": 0, "embedding": 0}
    assert report["hits"][0]["item_id"] == "ffff"
    cached = (cache / "chat_items.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(cached) == 470
    # A second build gives the identical, pre-registered section.
    assert m2_select.main() == 0
    assert json.loads(out.read_text(encoding="utf-8")) == manifest


MBPP_ROWS = [
    {"task_id": 2, "prompt": "Write a function to find the shared elements of two lists.",
     "code": "def similar_elements(a, b): ...", "source_file": "x",
     "test_imports": [], "test_list": ["assert similar_elements((1,), (1,)) == (1,)", "assert 1"],
     "test": "def check(candidate): pass"},
    {"task_id": 3, "prompt": "Write a python function to identify non-prime numbers.",
     "code": "def is_not_prime(n): ...", "source_file": "x", "test_imports": ["import math"],
     "test_list": ["assert is_not_prime(2) == False"], "test": "hidden"},
]  # fmt: skip


def test_mbppplus_loader():
    items = ds.mbppplus_items(MBPP_ROWS)
    assert [it.item_id for it in items] == ["mbppplus/2", "mbppplus/3"]
    assert items[0].text.startswith("Write a function to find the shared elements")
    assert "assert similar_elements((1,), (1,)) == (1,)" in items[0].text
    assert "assert 1" not in items[0].text  # only the first test is shown
    assert items[1].private["test"] == "hidden" and items[1].private["test_imports"]
    # The reference solution is kept only in private (local cache), never in the text or meta.
    assert items[0].private["reference_code"] == "def similar_elements(a, b): ..."
    assert items[1].private["reference_code"] == "def is_not_prime(n): ..."
    for it, r in zip(items, MBPP_ROWS):
        assert r["code"] not in it.text and it.meta == {"task_id": r["task_id"]}
    cfg = {"datasets": {"code": {"name": "mbppplus", "choices": {"mbppplus": {}}}}}
    sel = ds.Selection()
    assert len(ds.code_items(cfg, MBPP_ROWS, sel)) == 2 and sel.candidates == 2


def mbpp_rows(n=130):
    rows = [
        {"task_id": i, "prompt": f"Write a function f{i} that returns item number {i} of a list.",
         "code": f"def f{i}(xs):\n    return xs[{i}]  # fixture reference solution number {i:04d}",
         "source_file": "x", "test_imports": [],
         "test_list": [f"assert f{i}(list(range({i + 1}))) == {i}"],
         "test": f"def check(candidate):\n    assert candidate(list(range({i + 2}))) == {i}"}
        for i in range(1, n + 1)
    ]  # fmt: skip
    rows.append(dict(rows[0]))  # the same task twice: one is dropped as a duplicate
    return rows


class FakeValidity:
    """Stands in for the D17 sandbox check (no Docker): `bad` maps task ids to a reason."""

    def __init__(self, bad=None, up=True):
        from ecoroute.m2 import sandbox as sb

        self.sb, self.bad, self.up = sb, dict(bad or {}), up
        self.results: dict = {}
        self.seen: list[str] = []

    def check(self):
        if not self.up:
            raise self.sb.DockerUnavailable("no Docker daemon (fixture)")

    def describe(self):
        return {"image": "fixture", "limits": {"case_timeout_s": 10.0, "memory_mb": 512}}

    def __call__(self, items):
        out = []
        for it in items:
            self.seen.append(it.item_id)
            reason = self.bad.get(it.item_id)
            self.results[it.item_id] = self.sb.TaskValidity(
                "timeout" if reason == "timeout" else "pass",
                "pass" if reason == "vacuous_test" else "fail", reason)  # fmt: skip
            out.append(reason)
        return out


def code_select(monkeypatch, tmp_path, argv_extra=(), validity=None):
    """m2_select with fake downloads, embedder, NER and D17 check; ROOT and REPORTS_ROOT are tmp
    stand-ins, so nothing can reach the repo's reports/ or data/."""
    m2_select = select_script()
    fake = validity if validity is not None else FakeValidity()
    monkeypatch.setattr(m2_select, "make_validity_check", lambda dataset: fake)
    monkeypatch.setattr(m2_select, "ROOT", tmp_path)
    monkeypatch.setattr(m2_select, "REPORTS_ROOT", tmp_path / "reports")
    monkeypatch.setattr(ds, "fetch_reference_texts", lambda: (REFS, {"SPROUT": "fixture"}))
    monkeypatch.setattr(ds, "fetch_wildchat_rows", lambda: pytest.fail("chat is not fetched"))
    monkeypatch.setattr(ds, "CODE_FETCHERS", {"mbppplus": lambda: (mbpp_rows(), "rev0")})
    monkeypatch.setattr(m2_select, "make_embedder", lambda model, cache: fake_embed)
    monkeypatch.setattr(ds, "NERLayer", lambda **kw: NERLayer(tagger=fake_tagger))
    argv = ["m2_select.py", "--endpoint", "code", "--config", str(ROOT / "configs/m2.yaml"),
            "--cache", str(tmp_path / "data/m2/cache"), *argv_extra]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    return m2_select


def fake_chat_reports(tmp_path):
    """Stand-ins for the committed chat files; returns {path: bytes}."""
    m2 = tmp_path / "reports/m2"
    m2.mkdir(parents=True)
    files = {m2 / "manifest.json": b'{"endpoints": {"chat": {"items": []}}}\n',
             m2 / "overlap_chat.json": b'{"endpoint": "chat"}\n'}  # fmt: skip
    for p, b in files.items():
        p.write_bytes(b)
    return files


def test_select_script_builds_the_code_split_in_its_own_file(monkeypatch, capsys, tmp_path):
    """D13 and D17: the code split goes to the new paths.manifest_code; the chat files are not
    touched; the reference solutions stay in the local cache only."""
    chat_files = fake_chat_reports(tmp_path)
    m2_select = code_select(monkeypatch, tmp_path)
    assert m2_select.main() == 0
    printed = capsys.readouterr().out
    assert "code: pilot 3, tuning 20, test 100" in printed
    assert "code: overlap after filtering: 0" in printed
    assert "code: validity (D17) checked 123, excluded 0" in printed
    assert all(p.read_bytes() == b for p, b in chat_files.items())
    out = tmp_path / "reports/m2/manifest-code-valid.json"
    assert not (tmp_path / "reports/m2/manifest-code.json").exists()
    manifest = json.loads(out.read_text(encoding="utf-8"))
    assert list(manifest["endpoints"]) == ["code"]
    sec = manifest["endpoints"]["code"]
    assert sec["counts"]["candidates"] == 131 and sec["counts"]["dropped"]["duplicate_id"] == 1
    assert len(sec["items"]) == 123 and sec["dataset"]["revision"] == "rev0"
    rows = mbpp_rows()
    secret = [ds.mbppplus_text(r["prompt"], r["test_list"][0]) for r in rows]
    secret += [r["code"] for r in rows] + [r["test"] for r in rows]
    assert ds.manifest_text_problems(manifest, secret) == []
    blob = out.read_text(encoding="utf-8") + (out.parent / "overlap_code.json").read_text(
        encoding="utf-8"
    )
    assert "fixture reference solution" not in blob and "def f1(" not in blob
    report = json.loads((out.parent / "overlap_code.json").read_text(encoding="utf-8"))
    assert report["overlap_after_filtering"] == {"exact": 0, "ngram": 0, "embedding": 0}
    vtext = (out.parent / "code-validity.json").read_text(encoding="utf-8")
    assert ds.manifest_text_problems({"v": json.loads(vtext)}, secret) == []
    validity = json.loads(vtext)
    assert validity["deviation"] == "D17" and validity["excluded"] == []
    assert validity["counts"] == {"checked": 123, "valid": 123, "excluded": 0, "by_reason": {},
                                  "excluded_from_check_runs": 0,
                                  "selected": 123}  # fmt: skip
    assert validity["vs_superseded"] is None  # no D13 file in this tmp tree
    assert sec["counts"]["validity_checked"] == 123 and "validity" in sec["filters"]
    cached = [json.loads(x) for x in (tmp_path / "data/m2/cache/code_items.jsonl")
              .read_text(encoding="utf-8").splitlines()]  # fmt: skip
    by_task = {r["task_id"]: r for r in rows}
    assert len(cached) == 123
    for c in cached:
        assert c["private"]["reference_code"] == by_task[c["meta"]["task_id"]]["code"]
    # load_manifests: chat from paths.manifest plus code from paths.manifest_code.
    cfg = load_config(ROOT / "configs/m2.yaml")
    both = ds.load_manifests(cfg, tmp_path)
    assert list(both["endpoints"]) == ["chat", "code"]
    assert both["endpoints"]["code"] == sec
    # An identical rebuild changes nothing (the file is not even rewritten).
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in out.parent.iterdir()}
    assert m2_select.main() == 0
    assert "unchanged:" in capsys.readouterr().out
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in out.parent.iterdir()} == before


def test_select_script_d17_drops_and_replaces_invalid_tasks(monkeypatch, capsys, tmp_path):
    """D17: excluded tasks are replaced by the next eligible tasks of the seeded order, the
    split stays 3 / 20 / 100, and code-validity.json lists the ids, reasons and the id diff
    against the superseded D13 split (which is never changed)."""
    fake_chat_reports(tmp_path)
    m2_select = code_select(monkeypatch, tmp_path, ["--out", str(tmp_path / "reports/m2/d13.json")])
    assert m2_select.main() == 0
    d13_path = tmp_path / "reports/m2/d13.json"
    d13 = json.loads(d13_path.read_text(encoding="utf-8"))["endpoints"]["code"]
    old_ids = [r["id"] for r in d13["items"]]
    superseded = tmp_path / "reports/m2/manifest-code.json"
    superseded.write_bytes(d13_path.read_bytes())
    d13_path.unlink()
    (tmp_path / "reports/m2/code-validity.json").unlink()  # the stand-in run's, not D17's
    # overlap_code.json stays: the replacements leave it identical (else the run is refused).
    kept_before = {p: p.read_bytes()
                   for p in (superseded, tmp_path / "reports/m2/overlap_code.json")}  # fmt: skip
    bad = {old_ids[50]: "timeout", old_ids[90]: "vacuous_test", old_ids[1]: "memory"}
    fake = FakeValidity(bad)
    # One more task failed in an earlier real check run: excluded without being run again.
    earlier = old_ids[30]
    m2_select = code_select(monkeypatch, tmp_path, ["--failed-check", f"{earlier}=timeout"],
                            validity=fake)  # fmt: skip
    capsys.readouterr()
    assert m2_select.main() == 0
    printed = capsys.readouterr().out
    assert "code: pilot 3, tuning 20, test 100" in printed
    assert "excluded 4 {'memory': 1, 'timeout': 2, 'vacuous_test': 1}" in printed
    assert earlier not in fake.seen
    bad[earlier] = "timeout"
    sec = json.loads((tmp_path / "reports/m2/manifest-code-valid.json")
                     .read_text(encoding="utf-8"))["endpoints"]["code"]  # fmt: skip
    new_ids = [r["id"] for r in sec["items"]]
    c = sec["counts"]
    assert (c["pilot"], c["tuning"], c["test_order"]) == (3, 20, 100)
    assert not set(bad) & set(new_ids)
    assert [i for i in old_ids if i not in bad] == new_ids[:119]  # same order, ranks move up
    added = new_ids[119:]
    assert all(r["order_pos"] > max(x["order_pos"] for x in d13["items"])
               for r in sec["items"] if r["id"] in added)  # fmt: skip
    # Every other task, the replacements included, is checked by the same rule.
    assert fake.seen == [i for i in old_ids if i != earlier] + added
    v = json.loads((tmp_path / "reports/m2/code-validity.json").read_text(encoding="utf-8"))
    assert {e["id"]: e["reason"] for e in v["excluded"]} == bad
    assert {e["id"]: e["source"] for e in v["excluded"]}[earlier] == "check_run"
    assert {e["source"] for e in v["excluded"] if e["id"] != earlier} == {"check"}
    assert v["counts"]["excluded"] == 4 and v["counts"]["checked"] == 127
    assert v["counts"]["excluded_from_check_runs"] == 1 and v["counts"]["valid"] == 123
    assert v["supersedes"] == "reports/m2/manifest-code.json"
    assert {r["id"] for r in v["vs_superseded"]["removed"]} == set(bad)
    assert [r["id"] for r in v["vs_superseded"]["added"]] == added
    assert c["dropped"]["invalid_timeout"] == 2 and c["validity_checked"] == 127
    assert {p: p.read_bytes() for p in kept_before} == kept_before


@pytest.mark.parametrize("value", ["mbppplus/2", "mbppplus/2=slow", "bad id=timeout"])
def test_select_script_refuses_a_bad_failed_check(monkeypatch, capsys, tmp_path, value):
    m2_select = code_select(monkeypatch, tmp_path, ["--failed-check", value])
    monkeypatch.setattr(ds, "fetch_reference_texts", lambda: pytest.fail("nothing is fetched"))
    assert m2_select.main() == 2
    assert "--failed-check needs ID=REASON" in capsys.readouterr().err
    assert not (tmp_path / "reports").exists()


def test_select_script_refuses_code_without_docker(monkeypatch, capsys, tmp_path):
    m2_select = code_select(monkeypatch, tmp_path, validity=FakeValidity(up=False))
    monkeypatch.setattr(ds, "fetch_reference_texts", lambda: pytest.fail("nothing is fetched"))
    assert m2_select.main() == 1
    assert "D17 validity check needs the Docker sandbox" in capsys.readouterr().err
    assert not (tmp_path / "reports").exists() and not (tmp_path / "data").exists()


@pytest.mark.parametrize("target", ["manifest.json", "manifest-code.json", "overlap_code.json",
                                    "manifest-code-valid.json", "code-validity.json"])
def test_select_script_refuses_to_change_an_existing_report(monkeypatch, capsys, tmp_path,
                                                            target):  # fmt: skip
    """An existing file under reports/ is never written or changed: exit 2, nothing written."""
    chat_files = fake_chat_reports(tmp_path)
    m2 = tmp_path / "reports/m2"
    if target != "manifest.json":
        chat_files[m2 / target] = b'{"something": "else"}\n'
        (m2 / target).write_bytes(chat_files[m2 / target])
    out = m2 / {"manifest.json": "manifest.json", "manifest-code.json": "manifest-code.json"}.get(
        target, "manifest-code-valid.json")
    m2_select = code_select(monkeypatch, tmp_path, ["--out", str(out)])
    assert m2_select.main() == 2
    assert "refused: would write or change existing file(s) under reports/" in (
        capsys.readouterr().err
    )
    assert sorted(m2.iterdir()) == sorted(chat_files)
    assert all(p.read_bytes() == b for p, b in chat_files.items())
    assert not (tmp_path / "data/m2/cache/code_items.jsonl").exists()


def test_select_script_refuses_a_cache_under_reports_and_out_for_two_endpoints(
    monkeypatch, capsys, tmp_path
):
    m2_select = code_select(monkeypatch, tmp_path)
    monkeypatch.setattr(ds, "fetch_reference_texts", lambda: pytest.fail("nothing is fetched"))
    config = ["--config", str(ROOT / "configs/m2.yaml")]
    argv = ["m2_select.py", "--endpoint", "code", *config,
            "--cache", str(tmp_path / "reports/m2/c")]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    assert m2_select.main() == 2
    assert "never be under reports/" in capsys.readouterr().err
    argv = ["m2_select.py", "--endpoint", "all", "--out", str(tmp_path / "x.json"), *config,
            "--cache", str(tmp_path / "data/m2/cache")]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    assert m2_select.main() == 2
    assert "--out needs one --endpoint" in capsys.readouterr().err
    assert not (tmp_path / "reports").exists() and not (tmp_path / "x.json").exists()


def test_load_manifests_reads_both_files_and_refuses_a_duplicate_endpoint(tmp_path):
    cfg = {"paths": {"manifest": "r/manifest.json", "manifest_code": "r/manifest-code.json"}}
    (tmp_path / "r").mkdir()
    assert ds.load_manifests(cfg, tmp_path)["endpoints"] == {}
    chat = {"endpoints": {"chat": {"items": [{"id": "a"}]}}}
    (tmp_path / "r/manifest.json").write_text(json.dumps(chat), encoding="utf-8")
    assert ds.load_manifests(cfg, tmp_path)["endpoints"] == chat["endpoints"]
    code = {"endpoints": {"code": {"items": [{"id": "mbppplus/2"}]}}}
    (tmp_path / "r/manifest-code.json").write_text(json.dumps(code), encoding="utf-8")
    got = ds.load_manifests(cfg, tmp_path)
    assert got["endpoints"] == {**chat["endpoints"], **code["endpoints"]}
    assert got["manifest_version"] == ds.MANIFEST_VERSION
    dup = {"endpoints": {"chat": {"items": []}, "code": code["endpoints"]["code"]}}
    (tmp_path / "r/manifest-code.json").write_text(json.dumps(dup), encoding="utf-8")
    with pytest.raises(ValueError, match="chat split is in both"):
        ds.load_manifests(cfg, tmp_path)


def test_committed_manifests_load_together():
    """The real committed files: chat and code, one endpoint each, no id shared."""
    cfg = load_config(ROOT / "configs/m2.yaml")
    both = ds.load_manifests(cfg, ROOT)
    assert set(both["endpoints"]) <= {"chat", "code"} and "chat" in both["endpoints"]
    if (ROOT / cfg["paths"]["manifest_code"]).exists():
        code = both["endpoints"]["code"]
        c = code["counts"]
        assert (c["pilot"], c["tuning"], c["test_order"]) == (3, 20, 100)
        assert code["dataset"]["name"] == "evalplus/mbppplus"
        assert all(r["id"].startswith("mbppplus/") for r in code["items"])
        ids = [r["id"] for sec in both["endpoints"].values() for r in sec["items"]]
        assert len(ids) == len(set(ids))


def lcb_blob(obj):
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(obj)))).decode()


class Evil:
    def __reduce__(self):
        return (print, ("ran",))


def test_livecodebench_loader_and_safe_test_decoding():
    tests = [{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}]
    rows = [
        {"question_title": "Add", "question_content": "Read two numbers and print the sum.",
         "platform": "atcoder", "question_id": "abc100_a", "contest_id": "abc100",
         "contest_date": "2024-08-01T00:00:00", "starter_code": "", "difficulty": "easy",
         "public_test_cases": json.dumps(tests), "private_test_cases": lcb_blob(tests),
         "metadata": "{}"},
        {"question_title": "Two", "question_content": "Return the sum.", "platform": "leetcode",
         "question_id": "1", "contest_id": "w1", "contest_date": "2024-09-01T00:00:00",
         "starter_code": "class Solution:\n    def add(self, a, b):\n        ",
         "difficulty": "medium", "public_test_cases": "[]", "private_test_cases": "[]",
         "metadata": json.dumps({"func_name": "add"})},
    ]  # fmt: skip
    items = ds.livecodebench_items(rows)
    assert [it.item_id for it in items] == ["livecodebench/abc100_a", "livecodebench/1"]
    assert "standard input" in items[0].text
    assert "class Solution" in items[1].text and items[1].private["func_name"] == "add"
    assert items[0].meta == {"platform": "atcoder", "contest_date": "2024-08-01",
                             "difficulty": "easy"}  # fmt: skip
    assert ds.decode_lcb_private_tests(items[0].private["private_test_cases"]) == tests
    assert ds.decode_lcb_private_tests("[]") == []
    evil = base64.b64encode(zlib.compress(pickle.dumps(Evil()))).decode()
    with pytest.raises(pickle.UnpicklingError):
        ds.decode_lcb_private_tests(evil)
