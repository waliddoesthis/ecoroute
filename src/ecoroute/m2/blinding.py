"""Milestone 2 blinding: the seeded shuffle and the mapping file (docs/m2-protocol.md, section 6).

make_blind_set() turns answers that carry their system (fixed model, router, OpenRouter Auto)
into BlindItem objects with opaque ids, in a seeded order that differs from the input order, and
returns the mapping blind id -> system separately. The mapping is written to its own file
(MAPPING_FILE, under data/m2/, gitignored) and only this module reads it, to unblind the judge's
outcomes after grading. The judge module (ecoroute.m2.grading) never imports this module, so the
judge code cannot read the mapping (tests/test_m2_grading.py checks this structurally).

Prompt and answer text are never logged (rule 3).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ecoroute.m2.grading import BlindItem, JudgeOutcome, mask_names

MAPPING_FILE = "blind_mapping.json"
MAPPING_VERSION = 1


@dataclass(frozen=True)
class AnswerRef:
    """One system's saved answer to one chat item, before blinding."""

    item_id: str
    system: str  # e.g. claude-haiku-5-5, fixed_router, openrouter/auto
    model: str  # the model that wrote the answer (for a router: the model it picked)
    prompt: str
    answer: str
    answer_call_id: str | None = None


def seeded_order(n: int, seed: int) -> list[int]:
    """A permutation of range(n) from numpy's default_rng(seed). For n >= 2 it always differs
    from the input order: an identity draw is replaced by the next draw of the same generator."""
    rng = np.random.default_rng(seed)
    perm = [int(i) for i in rng.permutation(n)]
    while n >= 2 and perm == list(range(n)):
        perm = [int(i) for i in rng.permutation(n)]
    return perm


def make_blind_set(answers: Sequence[AnswerRef], seed: int) -> tuple[list[BlindItem], dict]:
    """(blind items in judge order, mapping). Answers are masked; ids are j00001, j00002, ...
    in the shuffled order, so an id tells nothing about the system or the input position."""
    for a in answers:
        if "gemini" in a.model.lower() or "gemini" in a.system.lower():
            raise ValueError("a Gemini answer would be graded by a Gemini judge (self-preference)")
    keys = [(a.item_id, a.system) for a in answers]
    if len(set(keys)) != len(keys):
        raise ValueError("each (item, system) pair may appear only once")
    items, entries = [], {}
    for pos, idx in enumerate(seeded_order(len(answers), seed), start=1):
        a = answers[idx]
        bid = f"j{pos:05d}"
        items.append(BlindItem(bid, a.prompt, mask_names(a.answer)))
        entries[bid] = {"item_id": a.item_id, "system": a.system, "model": a.model,
                        "answer_call_id": a.answer_call_id}  # fmt: skip
    return items, {"version": MAPPING_VERSION, "seed": seed, "entries": entries}


def write_mapping(path: str | Path, mapping: Mapping) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mapping, indent=1, sort_keys=True), encoding="utf-8")
    return path


def read_mapping(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != MAPPING_VERSION or not isinstance(data.get("entries"), dict):
        raise ValueError(f"{path}: not a blind mapping file")
    return data


def unblind(outcomes: Iterable[JudgeOutcome], mapping: Mapping) -> list[dict]:
    """Judge outcomes joined with their item and system (after grading only)."""
    entries = mapping["entries"]
    out = []
    for o in outcomes:
        if o.blind_id not in entries:
            raise KeyError(f"blind id {o.blind_id} is not in the mapping")
        out.append({**entries[o.blind_id], **o.to_dict()})
    return out
