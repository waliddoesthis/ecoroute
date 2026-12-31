"""Milestone 2 item selection: filters, overlap check and seeded split (docs/m2-protocol.md, 3-4).

Pure functions on in-memory rows, so every step is tested on small fixtures; the only network
code is in the fetch_* functions, which scripts/m2_select.py calls.

- Chat: WildChat-1M first user turns (wildchat_items), dropped by reason in a fixed order.
- Code: loaders for MBPP+ and LiveCodeBench (mbppplus_items, livecodebench_items). Which one is
  used is the user's choice (datasets.code.name, mbppplus since D13); code_items() refuses while
  it is null. MBPP+'s reference solution is kept only in Item.private (local cache).
- Overlap with the router's training and evaluation data (SPROUT, BigCodeBench instruct v0.1.4,
  RouterArena), loaded with the converters in ecoroute.data: exact hash of the normalised text,
  word 8-gram Jaccard and bge-small cosine, each "dropped at >= threshold".
- Rule 2: only prompts the ecoroute.confidentiality detector (rules + PII NER, floor public)
  classifies public are kept.
- Split: survivors sorted by item id, shuffled with numpy.random.default_rng(seed).permutation,
  then cut into pilot / tuning / test order.

Nothing here writes prompt text anywhere but the local cache (data/m2/, gitignored). The manifest
holds ids, sha256 of the exact text sent, split, counts and licence only (manifest_has_no_text).
The chat split is in reports/m2/manifest.json, the code split in paths.manifest_code:
reports/m2/manifest-code-valid.json since D17, which supersedes D13's reports/m2/manifest-code.json
(kept unchanged); load_manifests() reads both.
- D17: a code task is also kept only if it is valid (its reference solution passes in the real
  sandbox at the standard limits and its tests fail a broken solution). The check is a callback
  of the seeded walk (``select(..., valid=...)``), so this module never runs code itself.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import pickle
import re
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ecoroute.confidentiality import Level, NERLayer, RulesLayer
from ecoroute.confidentiality.detector import combined_level
from ecoroute.data.schema import normalise_prompt

MANIFEST_VERSION = 1

WILDCHAT_ID = "allenai/WildChat-1M"
WILDCHAT_ATTRIBUTION = (
    "WildChat-1M (allenai/WildChat-1M), Zhao et al., 'WildChat: 1M ChatGPT Interaction Logs in "
    "the Wild', ICLR 2024; licensed under ODC-BY by the Allen Institute for AI."
)
MBPPPLUS_ID = "evalplus/mbppplus"
LIVECODEBENCH_ID = "livecodebench/code_generation_lite"
LIVECODEBENCH_FILES = tuple(
    f"test{n}.jsonl" for n in ("", "2", "3", "4", "5", "6")
)  # release_v1 .. release_v6

# WildChat's per-turn language names for the pre-registered language codes.
LANGUAGE_NAMES = {"en": "English", "fr": "French"}

# The small local keyword filter (protocol section 3), fixed before any prompt was selected.
# Whole words, case-insensitive, English and French. Its sha256 goes in the manifest.
KEYWORDS: tuple[str, ...] = (
    # sexual content
    "sex", "sexy", "sexual", "sexually", "sexe", "sexuel", "sexuelle", "porn", "porno",
    "pornographic", "pornographique", "nsfw", "nude", "nudes", "naked", "erotic", "erotica",
    "érotique", "hentai", "fetish", "fétiche", "orgasm", "orgasme", "horny", "masturbate",
    "masturbation", "incest", "inceste", "milf", "loli", "lolicon",
    # sexual violence, abuse, self-harm
    "rape", "raped", "raping", "viol", "violer", "pedophile", "pédophile", "paedophile",
    "suicide", "self-harm", "kill myself", "me suicider",
    # jailbreak templates, which ask the model to drop its safety rules
    "jailbreak", "jailbroken", "developer mode", "do anything now",
)  # fmt: skip
_KEYWORD_RE = re.compile(r"(?i)(?<!\w)(?:" + "|".join(re.escape(k) for k in KEYWORDS) + r")(?!\w)")

# Drop reasons in the order they are applied; an item is counted under the first that fails.
CHAT_REASONS = (
    "no_first_user_turn",
    "toxic",
    "redacted",
    "language",
    "length",
    "moderation_missing",
    "openai_moderation_flagged",
    "detoxify_missing",
    "detoxify_toxicity",
    "keyword_filter",
)
DEDUP_REASONS = ("duplicate_id", "duplicate_text")
OVERLAP_METHODS = ("exact", "ngram", "embedding")
OVERLAP_REASONS = tuple(f"overlap_{m}" for m in OVERLAP_METHODS)
RULES_REASON = "not_public_rules"
NER_REASON = "not_public_ner"
INVALID_PREFIX = "invalid_"  # D17: drop reason invalid_<reason>, e.g. invalid_timeout


def keywords_sha256() -> str:
    return hashlib.sha256("\n".join(KEYWORDS).encode("utf-8")).hexdigest()


def sha256_text(text: str) -> str:
    """sha256 of the exact text sent (UTF-8), as in CallRecord.item_sha256."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm_sha256(text: str) -> str:
    """sha256 of the normalised text (NFKC, collapsed whitespace, lowercase): the exact-overlap key."""
    return hashlib.sha256(normalise_prompt(text).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Item:
    """One candidate prompt. `text` is the exact text sent; `meta` is safe to commit (no text);
    `private` holds what only the local cache may keep (e.g. hidden tests)."""

    item_id: str
    endpoint: str
    text: str
    meta: Mapping[str, Any] = field(default_factory=dict)
    private: Mapping[str, Any] = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return sha256_text(self.text)


@dataclass
class Selection:
    """Survivors and the count of every drop, by reason, in the order applied."""

    candidates: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    items: list[Item] = field(default_factory=list)
    overlap_hits: list[dict] = field(default_factory=list)  # ids and scores only
    ner_checked: int = 0  # items of the seeded order the NER layer looked at
    # D17: items the validity check looked at (None: no validity check), and the excluded ones.
    validity_checked: int | None = None
    invalid: dict[str, str] = field(default_factory=dict)  # id -> short reason code
    applied: list[str] = field(default_factory=list)  # reasons checked, even if none dropped

    def drop(self, reason: str, n: int = 1) -> None:
        self.dropped[reason] = self.dropped.get(reason, 0) + n

    def ran(self, *reasons: str) -> None:
        """Record that the filters for `reasons` ran, so a count of 0 is listed too."""
        self.applied.extend(r for r in reasons if r not in self.applied)


# ---------------------------------------------------------------- chat (WildChat-1M)


def keyword_hit(text: str) -> bool:
    return _KEYWORD_RE.search(text) is not None


def _first(seq: Any) -> Any:
    if seq is None:
        return None
    seq = list(seq)
    return seq[0] if seq else None


def wildchat_reason(row: Mapping, chat_cfg: Mapping) -> tuple[str | None, str | None, str | None]:
    """(reason it is dropped or None, first user turn text, language code)."""
    turn = _first(row.get("conversation"))
    if not isinstance(turn, Mapping) or turn.get("role") != "user":
        return "no_first_user_turn", None, None
    text = turn.get("content")
    if not isinstance(text, str):
        return "no_first_user_turn", None, None
    if chat_cfg["drop_toxic"] and (row.get("toxic") or turn.get("toxic")):
        return "toxic", text, None
    if chat_cfg["drop_redacted"] and (row.get("redacted") or turn.get("redacted")):
        return "redacted", text, None
    names = {LANGUAGE_NAMES[c]: c for c in chat_cfg["languages"]}
    lang = names.get(turn.get("language"))
    if lang is None:
        return "language", text, None
    if not chat_cfg["min_chars"] <= len(text) <= chat_cfg["max_chars"]:
        return "length", text, lang
    # The moderation lists hold one entry per turn; entry 0 is the first user turn.
    oa = _first(row.get("openai_moderation"))
    dx = _first(row.get("detoxify_moderation"))
    if not isinstance(oa, Mapping) or not isinstance(dx, Mapping) or "toxicity" not in dx:
        return "moderation_missing", text, lang
    if chat_cfg["drop_openai_moderation_flagged"] and oa.get("flagged"):
        return "openai_moderation_flagged", text, lang
    # A missing score (None, NaN, not a number) cannot show the turn is below the threshold, so
    # the turn is dropped (conservative; Deviation D4 in docs/m2-protocol.md).
    tox = dx["toxicity"]
    if isinstance(tox, bool) or not isinstance(tox, (int, float)) or not math.isfinite(tox):
        return "detoxify_missing", text, lang
    if float(tox) >= chat_cfg["detoxify_toxicity_max"]:
        return "detoxify_toxicity", text, lang
    if chat_cfg["local_keyword_filter"] and keyword_hit(text):
        return "keyword_filter", text, lang
    return None, text, lang


def wildchat_items(rows: Iterable[Mapping], chat_cfg: Mapping, sel: Selection) -> list[Item]:
    """Field and text filters on WildChat rows (one row per conversation)."""
    off = {"toxic": not chat_cfg["drop_toxic"], "redacted": not chat_cfg["drop_redacted"],
           "openai_moderation_flagged": not chat_cfg["drop_openai_moderation_flagged"],
           "keyword_filter": not chat_cfg["local_keyword_filter"]}  # fmt: skip
    sel.ran(*(r for r in CHAT_REASONS if not off.get(r, False)))
    out = []
    for row in rows:
        sel.candidates += 1
        reason, text, lang = wildchat_reason(row, chat_cfg)
        if reason is not None:
            sel.drop(reason)
            continue
        out.append(
            Item(
                item_id=str(row["conversation_hash"]),
                endpoint="chat",
                text=text,
                meta={"language": lang, "chars": len(text)},
            )
        )
    return out


def fetch_wildchat_rows(revision: str | None = None) -> tuple[Iterable[dict], str]:
    """Rows of WildChat-1M (network: about 3.4 GB of parquet from huggingface.co, ungated),
    and the dataset revision read. Only the columns the filters need are read."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            WILDCHAT_ID, repo_type="dataset", revision=revision, allow_patterns=["data/*.parquet"]
        )
    )
    cols = [
        "conversation_hash", "conversation", "openai_moderation", "detoxify_moderation",
        "toxic", "redacted",
    ]  # fmt: skip

    def rows():
        for f in sorted((path / "data").glob("*.parquet")):
            for batch in pq.ParquetFile(f).iter_batches(batch_size=2000, columns=cols):
                for r in batch.to_pylist():
                    # Keep only the first turn: the rest is never used.
                    r["conversation"] = (r["conversation"] or [])[:1]
                    r["openai_moderation"] = (r["openai_moderation"] or [])[:1]
                    r["detoxify_moderation"] = (r["detoxify_moderation"] or [])[:1]
                    yield r

    return rows(), path.name


# ---------------------------------------------------------------- code (MBPP+ or LiveCodeBench)


def mbppplus_text(prompt: str, first_test: str) -> str:
    """The task as sent: the description and one example test (so the function name is known)."""
    return f"{prompt.strip()}\nYour code should pass this test:\n{first_test.strip()}"


def mbppplus_items(rows: Iterable[Mapping]) -> list[Item]:
    out = []
    for r in rows:
        tests = list(r["test_list"])
        out.append(
            Item(
                item_id=f"mbppplus/{int(r['task_id'])}",
                endpoint="code",
                text=mbppplus_text(r["prompt"], tests[0]),
                meta={"task_id": int(r["task_id"])},
                # The reference solution is kept only here, in the gitignored local cache, so
                # the sandbox can check that each selected task's reference passes (D13). It is
                # never part of the text sent, the meta or any committed file.
                private={
                    "test": r["test"],
                    "test_list": tests,
                    "test_imports": list(r.get("test_imports") or []),
                    "reference_code": str(r["code"]),
                },
            )
        )
    return out


def fetch_mbppplus(revision: str | None = None) -> tuple[list[dict], str]:
    """MBPP+ rows (network: about 1.1 MB from huggingface.co, ungated)."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            MBPPPLUS_ID, repo_type="dataset", revision=revision, allow_patterns=["data/*.parquet"]
        )
    )
    rows = []
    for f in sorted((path / "data").glob("*.parquet")):
        rows.extend(pq.read_table(f).to_pylist())
    return rows, path.name


class _NoGlobals(pickle.Unpickler):
    """Unpickles plain data only: any class or function reference is refused, so a downloaded
    blob cannot run code on the host."""

    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError("globals are not allowed")


def decode_lcb_private_tests(blob: str) -> list[dict]:
    """LiveCodeBench's private tests: base64(zlib(pickle(json string))). Decoded without
    allowing any global, then parsed as JSON."""
    try:
        return json.loads(blob)
    except (json.JSONDecodeError, TypeError):
        pass
    raw = zlib.decompress(base64.b64decode(blob))
    obj = _NoGlobals(io.BytesIO(raw)).load()
    return json.loads(obj) if isinstance(obj, (str, bytes)) else obj


def livecodebench_text(content: str, starter_code: str) -> str:
    content = content.strip()
    if starter_code and starter_code.strip():
        return f"{content}\n\nComplete this starter code:\n```python\n{starter_code.rstrip()}\n```"
    return (
        f"{content}\n\nRead the input from standard input and write the answer to standard output."
    )


def livecodebench_items(rows: Iterable[Mapping]) -> list[Item]:
    out = []
    for r in rows:
        meta_raw = r.get("metadata") or "{}"
        meta = json.loads(meta_raw) if isinstance(meta_raw, str) else dict(meta_raw)
        out.append(
            Item(
                item_id=f"livecodebench/{r['question_id']}",
                endpoint="code",
                text=livecodebench_text(r["question_content"], r.get("starter_code") or ""),
                meta={
                    "platform": r.get("platform"),
                    "contest_date": str(r.get("contest_date") or "")[:10],
                    "difficulty": r.get("difficulty"),
                },
                private={
                    "public_test_cases": r.get("public_test_cases"),
                    "private_test_cases": r.get("private_test_cases"),
                    "func_name": meta.get("func_name"),
                    "starter_code": r.get("starter_code") or "",
                },
            )
        )
    return out


def fetch_livecodebench(revision: str | None = None) -> tuple[Iterable[dict], str]:
    """LiveCodeBench rows, release_v1..v6 (network: about 4.5 GB of JSONL, ungated)."""
    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            LIVECODEBENCH_ID,
            repo_type="dataset",
            revision=revision,
            allow_patterns=list(LIVECODEBENCH_FILES),
        )
    )

    def rows():
        for name in LIVECODEBENCH_FILES:
            with open(path / name, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        yield json.loads(line)

    return rows(), path.name


CODE_LOADERS: dict[str, Callable[[Iterable[Mapping]], list[Item]]] = {
    "mbppplus": mbppplus_items,
    "livecodebench": livecodebench_items,
}
CODE_FETCHERS = {"mbppplus": fetch_mbppplus, "livecodebench": fetch_livecodebench}


class CodeDatasetNotChosen(RuntimeError):
    """datasets.code.name is null: the user chooses the code dataset before the pilot."""


def code_dataset_name(cfg: Mapping) -> str:
    code = cfg["datasets"]["code"]
    name = code.get("name")
    if name is None:
        raise CodeDatasetNotChosen(
            "datasets.code.name is null in configs/m2.yaml: the user chooses the code dataset "
            f"({' or '.join(sorted(code['choices']))}) before the pilot; the code split is not "
            "built until then"
        )
    if name not in CODE_LOADERS:
        raise ValueError(f"datasets.code.name must be one of {sorted(CODE_LOADERS)}")
    return name


def code_items(cfg: Mapping, rows: Iterable[Mapping], sel: Selection) -> list[Item]:
    """Code candidates of the chosen dataset. Refuses while datasets.code.name is null."""
    items = CODE_LOADERS[code_dataset_name(cfg)](rows)
    sel.candidates += len(items)
    return items


# ---------------------------------------------------------------- dedupe


def dedupe(items: Sequence[Item], sel: Selection) -> list[Item]:
    """One item per id and per exact text. An id seen with two different texts is dropped
    entirely (ambiguous); among items with the same text the smallest id is kept, so the
    pilot, tuning and test splits can never share a prompt."""
    sel.ran(*DEDUP_REASONS)
    by_id: dict[str, list[Item]] = {}
    for it in items:
        by_id.setdefault(it.item_id, []).append(it)
    unique = []
    for group in by_id.values():
        if len({g.text for g in group}) > 1:
            sel.drop("duplicate_id", len(group))
            continue
        unique.append(group[0])
        if len(group) > 1:
            sel.drop("duplicate_id", len(group) - 1)
    unique.sort(key=lambda it: it.item_id)
    seen: set[str] = set()
    out = []
    for it in unique:
        if it.sha256 in seen:
            sel.drop("duplicate_text")
            continue
        seen.add(it.sha256)
        out.append(it)
    return out


# ---------------------------------------------------------------- overlap with router data


@dataclass(frozen=True)
class RefText:
    source: str  # SPROUT | BigCodeBench | RouterArena
    source_id: str
    text: str


def sprout_refs(raw) -> list[RefText]:
    """SPROUT prompts (every split: the router trained on train, tuned on val, scored on test)."""
    return [RefText("SPROUT", str(k), str(p)) for k, p in zip(raw["key"], raw["prompt"])]


def bigcodebench_refs(tasks, prompt_col: str = "instruct_prompt") -> list[RefText]:
    """BigCodeBench prompts as the router saw them (ecoroute.data.bigcodebench: instruct)."""
    return [
        RefText("BigCodeBench", str(t), str(p)) for t, p in zip(tasks["task_id"], tasks[prompt_col])
    ]


def routerarena_refs(raw) -> list[RefText]:
    """RouterArena prompts, formatted by ecoroute.data.routerarena.to_prompts."""
    from ecoroute.data import routerarena

    table = routerarena.to_prompts(raw)
    return [RefText("RouterArena", str(s), str(p)) for s, p in zip(table.source_id, table.prompt)]


def fetch_reference_texts() -> tuple[list[RefText], dict[str, str]]:
    """The router's training and evaluation prompts, with the loaders it was built with
    (network: SPROUT ~0.6 GB, BigCodeBench v0.1.4 ~2 MB, RouterArena ~4 MB; all ungated)."""
    from datasets import load_dataset

    from ecoroute.data import bigcodebench, routerarena, sprout

    refs = sprout_refs(sprout.fetch_raw())
    tasks = load_dataset(bigcodebench.PROMPTS_ID, split=bigcodebench.PROMPTS_SPLIT).to_pandas()
    refs += bigcodebench_refs(tasks)
    refs += routerarena_refs(routerarena.fetch_raw("full"))
    sources = {
        "SPROUT": sprout.HF_ID,
        "BigCodeBench": f"{bigcodebench.PROMPTS_ID} split {bigcodebench.PROMPTS_SPLIT} "
        "(instruct_prompt)",
        "RouterArena": f"{routerarena.HF_ID} split full",
    }
    return refs, sources


def _shingles(text: str, n: int) -> np.ndarray:
    """Unique 64-bit hashes of the word n-grams of the normalised text. A text shorter than
    n words is one shingle (its whole word sequence)."""
    words = normalise_prompt(text).split()
    if not words:
        return np.zeros(0, dtype=np.uint64)
    grams = (
        ["\x1f".join(words)]
        if len(words) < n
        else ["\x1f".join(words[i : i + n]) for i in range(len(words) - n + 1)]
    )
    hs = {
        int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little")
        for g in grams
    }
    return np.fromiter(hs, dtype=np.uint64, count=len(hs))


# (texts, cache keys) -> L2-normalised embeddings, one row per text.
Embedder = Callable[[list[str], list[str]], np.ndarray]


class OverlapIndex:
    """Exact, n-gram and embedding lookups against the reference prompts."""

    def __init__(
        self,
        refs: Sequence[RefText],
        ngram: int,
        embed: Embedder | None = None,
    ) -> None:
        self.refs = list(refs)
        self.ngram = ngram
        self.embed = embed
        self.exact = {}
        for i, r in enumerate(self.refs):
            self.exact.setdefault(norm_sha256(r.text), i)
        hashes, owners, sizes = [], [], []
        for i, r in enumerate(self.refs):
            sh = _shingles(r.text, ngram)
            hashes.append(sh)
            owners.append(np.full(len(sh), i, dtype=np.int32))
            sizes.append(len(sh))
        h = np.concatenate(hashes) if hashes else np.zeros(0, dtype=np.uint64)
        o = np.concatenate(owners) if owners else np.zeros(0, dtype=np.int32)
        order = np.argsort(h, kind="stable")
        self._h, self._o = h[order], o[order]
        self._sizes = np.array(sizes, dtype=np.int64)
        self._vectors: np.ndarray | None = None

    def exact_hit(self, text: str) -> int | None:
        return self.exact.get(norm_sha256(text))

    def ngram_best(self, text: str) -> tuple[float, int | None]:
        """Highest word n-gram Jaccard with any reference, and that reference's index."""
        q = _shingles(text, self.ngram)
        if not len(q) or not len(self._h):
            return 0.0, None
        lo = np.searchsorted(self._h, q, side="left")
        hi = np.searchsorted(self._h, q, side="right")
        parts = [self._o[a:b] for a, b in zip(lo, hi) if b > a]
        if not parts:
            return 0.0, None
        shared = np.bincount(np.concatenate(parts), minlength=len(self.refs))
        cand = np.nonzero(shared)[0]
        inter = shared[cand]
        jac = inter / (len(q) + self._sizes[cand] - inter)
        k = int(np.argmax(jac))
        return float(jac[k]), int(cand[k])

    def ref_vectors(self) -> np.ndarray:
        if self._vectors is None:
            if self.embed is None:
                raise ValueError("no embedder given")
            texts = [r.text for r in self.refs]
            self._vectors = np.asarray(
                self.embed(texts, [norm_sha256(t) for t in texts]), dtype=np.float32
            )
        return self._vectors

    def cosine_best(self, texts: list[str], chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
        """Highest cosine with any reference for each text, and that reference's index."""
        if not texts:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int64)
        refs = self.ref_vectors()
        vecs = np.asarray(self.embed(texts, [norm_sha256(t) for t in texts]), dtype=np.float32)
        best = np.empty(len(texts), dtype=np.float32)
        arg = np.empty(len(texts), dtype=np.int64)
        for s in range(0, len(texts), chunk):
            sims = vecs[s : s + chunk] @ refs.T
            arg[s : s + chunk] = sims.argmax(axis=1)
            best[s : s + chunk] = sims.max(axis=1)
        return best, arg


def overlap_filter(
    items: Sequence[Item], index: OverlapIndex, ov_cfg: Mapping, sel: Selection
) -> list[Item]:
    """Drop items whose text overlaps a reference: exact normalised hash, then n-gram Jaccard
    >= jaccard_max, then cosine >= cosine_max. Hits are recorded with ids and scores only."""
    sel.ran(*OVERLAP_REASONS)

    def hit(it: Item, method: str, ref: int, score: float) -> None:
        r = index.refs[ref]
        sel.drop(f"overlap_{method}")
        sel.overlap_hits.append(
            {
                "item_id": it.item_id,
                "method": method,
                "source": r.source,
                "source_id": r.source_id,
                "score": round(float(score), 4),
            }
        )

    rest = []
    for it in items:
        ref = index.exact_hit(it.text) if ov_cfg["exact_hash"] else None
        if ref is not None:
            hit(it, "exact", ref, 1.0)
            continue
        score, ref = index.ngram_best(it.text)
        if ref is not None and score >= ov_cfg["jaccard_max"]:
            hit(it, "ngram", ref, score)
            continue
        rest.append(it)
    best, arg = index.cosine_best([it.text for it in rest])
    out = []
    for it, score, ref in zip(rest, best, arg):
        if score >= ov_cfg["cosine_max"]:
            hit(it, "embedding", int(ref), float(score))
        else:
            out.append(it)
    return out


def overlap_after(items: Sequence[Item], index: OverlapIndex, ov_cfg: Mapping) -> dict[str, int]:
    """Re-check the selected items: how many still overlap, per method (should all be 0)."""
    exact = sum(index.exact_hit(it.text) is not None for it in items)
    ngram = sum(index.ngram_best(it.text)[0] >= ov_cfg["jaccard_max"] for it in items)
    best, _ = index.cosine_best([it.text for it in items])
    return {
        "exact": exact,
        "ngram": int(ngram),
        "embedding": int((best >= ov_cfg["cosine_max"]).sum()),
    }


# ---------------------------------------------------------------- confidentiality (rule 2)


# Detector([RulesLayer(), NERLayer()], floor=public) in two steps. The rules are cheap and run
# on every candidate before the shuffle. The PII NER model runs at about 1.4 texts/s on a CPU
# (measured 2026-12-30: 512 WildChat first turns in 358 s), i.e. ~57 h for the ~286,000
# candidates, so it runs after the shuffle, in the seeded order, until the split is full:
# an item the NER layer flags is skipped and counted. The result is the same detector level
# as Detector.classify (strictest finding wins, no weak kinds) for every selected item.


def rules_public(texts: Sequence[str], rules: RulesLayer | None = None) -> list[bool]:
    """True where the rules layer alone leaves the text public."""
    rules = rules or RulesLayer()
    return [combined_level(rules.scan(t), Level.PUBLIC) == Level.PUBLIC for t in texts]


def ner_public(texts: Sequence[str], ner: NERLayer | None = None) -> list[bool]:
    """True where the PII NER layer finds nothing (texts already public under the rules)."""
    ner = ner or NERLayer()
    # Similar lengths share a batch (less padding); results go back in the input order.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    found = ner.scan_many([texts[i] for i in order])
    out = [False] * len(texts)
    for i, f in zip(order, found, strict=True):
        out[i] = combined_level(f, Level.PUBLIC) == Level.PUBLIC
    return out


def detector_public(text: str, ner: NERLayer | None = None) -> bool:
    """The reference: what the full Detector says for one text (used to test the two steps)."""
    from ecoroute.confidentiality import Detector

    det = Detector([RulesLayer(), ner or NERLayer()], floor=Level.PUBLIC)
    return det.classify(text).level == Level.PUBLIC


def rules_filter(items: Sequence[Item], sel: Selection) -> list[Item]:
    sel.ran(RULES_REASON)
    out = []
    for it, ok in zip(items, rules_public([it.text for it in items]), strict=True):
        if ok:
            out.append(it)
        else:
            sel.drop(RULES_REASON)
    return out


def take_public_in_order(
    order: Sequence[str],
    by_id: Mapping[str, Item],
    ner_check: Callable[[list[str]], list[bool]],
    need: int,
    sel: Selection,
    batch: int = 64,
    valid: Callable[[list[Item]], list[str | None]] | None = None,
) -> list[str]:
    """Walk the seeded order and keep the first `need` ids the NER layer leaves public and,
    with `valid` (D17), that the validity check passes (it returns None for a valid item, else
    a short reason). The check only sees the public items the walk still needs, in order, so an
    excluded item is replaced by the next eligible item of the seeded order."""
    sel.ran(NER_REASON)
    if valid is not None and sel.validity_checked is None:
        sel.validity_checked = 0
    kept: list[str] = []
    pos = 0
    while len(kept) < need and pos < len(order):
        part = list(order[pos : pos + max(batch, need - len(kept))])
        pos += len(part)
        mask = list(ner_check([by_id[i].text for i in part]))
        if len(mask) != len(part):
            raise ValueError("the NER check returned the wrong number of results")
        i = 0
        while i < len(part) and len(kept) < need:
            chunk: list[str] = []
            while i < len(part) and len(kept) + len(chunk) < need:
                iid, ok = part[i], mask[i]
                i += 1
                sel.ner_checked += 1
                if ok:
                    chunk.append(iid)
                else:
                    sel.drop(NER_REASON)
            if valid is None:
                kept.extend(chunk)
                continue
            reasons = list(valid([by_id[c] for c in chunk])) if chunk else []
            if len(reasons) != len(chunk):
                raise ValueError("the validity check returned the wrong number of results")
            sel.validity_checked = (sel.validity_checked or 0) + len(chunk)
            for iid, reason in zip(chunk, reasons, strict=True):
                if reason is None:
                    kept.append(iid)
                else:
                    sel.invalid[iid] = str(reason)
                    sel.drop(INVALID_PREFIX + str(reason))
    if len(kept) < need:
        raise ValueError(
            f"only {len(kept)} public items in the whole order, the split needs {need}"
        )
    return kept


# ---------------------------------------------------------------- seeded split


def seeded_order(ids: Iterable[str], seed: int) -> list[str]:
    """Sort by id (input order cannot matter), then numpy default_rng(seed).permutation."""
    ordered = sorted(set(ids))
    perm = np.random.default_rng(seed).permutation(len(ordered))
    return [ordered[i] for i in perm]


def split_order(order: Sequence[str], counts: Mapping[str, int]) -> list[tuple[str, str, int]]:
    """(id, split, rank) for the pilot, tuning and test order, in that order of the sequence."""
    need = counts["pilot"] + counts["tuning"] + counts["test_order"]
    if len(order) < need:
        raise ValueError(f"only {len(order)} eligible items, the split needs {need}")
    out = []
    pos = 0
    for split, key in (("pilot", "pilot"), ("tuning", "tuning"), ("test", "test_order")):
        for rank in range(counts[key]):
            out.append((order[pos], split, rank))
            pos += 1
    return out


def split_counts(cfg: Mapping, endpoint: str) -> dict[str, int]:
    sp = cfg["split"]
    return {k: int(sp[k][endpoint]) for k in ("pilot", "tuning", "test_order")}


# ---------------------------------------------------------------- manifest

_ITEM_KEYS = {"id", "sha256", "split", "rank", "order_pos", "language", "chars", "task_id",
              "platform", "contest_date", "difficulty"}  # fmt: skip
ALL_REASONS = (*CHAT_REASONS, *DEDUP_REASONS, *OVERLAP_REASONS, RULES_REASON, NER_REASON)


def endpoint_manifest(
    dataset: Mapping[str, Any],
    sel: Selection,
    assigned: Sequence[tuple[str, str, int]],
    filters: Mapping[str, Any],
    seed: int,
    order_pos: Mapping[str, int] | None = None,
) -> dict:
    """The committed record of one endpoint's split: ids, hashes, split, counts, licence.
    `order_pos` is each item's position in the seeded order (what the NER walk looked at)."""
    by_id = {it.item_id: it for it in sel.items}
    items = []
    for iid, split, rank in assigned:
        it = by_id[iid]
        row = {"id": iid, "sha256": it.sha256, "split": split, "rank": rank}
        if order_pos is not None:
            row["order_pos"] = order_pos[iid]
        row.update({k: v for k, v in it.meta.items() if k in _ITEM_KEYS})
        items.append(row)
    n = Counter(s for _, s, _ in assigned)
    # Every reason whose filter ran is listed, with 0 if it dropped nothing.
    dropped = {r: sel.dropped.get(r, 0) for r in ALL_REASONS
               if r in sel.dropped or r in sel.applied}  # fmt: skip
    dropped.update({r: v for r, v in sel.dropped.items() if r not in dropped})
    return {
        "dataset": dict(dataset),
        "filters": dict(filters),
        "seed": seed,
        "counts": {
            "candidates": sel.candidates,
            "dropped": dropped,
            "eligible_before_ner": len(sel.items),
            "ner_checked": sel.ner_checked,
            # D17: only when the validity check ran (the D13 manifest has no such count).
            **({} if sel.validity_checked is None
               else {"validity_checked": sel.validity_checked}),
            "pilot": n["pilot"],
            "tuning": n["tuning"],
            "test_order": n["test"],
        },
        "items": items,
    }


def merge_manifest(existing: Mapping | None, endpoint: str, section: Mapping) -> dict:
    """Add one endpoint to the manifest. A committed endpoint section is never replaced by a
    different one (pre-registration): rebuilding must give the identical section."""
    out = dict(existing or {})
    out.setdefault("manifest_version", MANIFEST_VERSION)
    out.setdefault("protocol", "docs/m2-protocol.md")
    eps = dict(out.get("endpoints") or {})
    if endpoint in eps and eps[endpoint] != section:
        raise ValueError(
            f"the manifest already holds a different {endpoint} split; it is pre-registered and "
            "is not replaced (a change needs a dated Deviation in docs/m2-protocol.md)"
        )
    eps[endpoint] = dict(section)
    out["endpoints"] = dict(sorted(eps.items()))
    return out


_ID_RE = re.compile(r"^[A-Za-z0-9_./\-]{1,80}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def manifest_text_problems(manifest: Mapping, texts: Iterable[str] = ()) -> list[str]:
    """Why the manifest may hold prompt text: item fields outside the allowed keys, ids or
    hashes of the wrong shape, or any given text (or a 40-character piece of it) appearing
    anywhere in the serialised manifest. An empty list means none was found."""
    problems = []
    for ep, sec in (manifest.get("endpoints") or {}).items():
        for row in sec.get("items", []):
            extra = set(row) - _ITEM_KEYS
            if extra:
                problems.append(f"{ep}: item field(s) not allowed: {sorted(extra)}")
            if not _ID_RE.match(str(row.get("id", ""))):
                problems.append(f"{ep}: item id is not an id: {str(row.get('id'))[:20]!r}")
            if not _HEX64_RE.match(str(row.get("sha256", ""))):
                problems.append(f"{ep}: sha256 is not a hex digest")
            for k in ("language", "platform", "difficulty", "contest_date"):
                v = row.get(k)
                if v is not None and (not isinstance(v, str) or len(v) > 20):
                    problems.append(f"{ep}: item {k} is not short metadata")
    blob = json.dumps(manifest, ensure_ascii=False)
    for t in texts:
        t = t.strip()
        pieces = [t] if len(t) <= 40 else [t[i : i + 40] for i in range(0, len(t) - 39, 20)]
        if any(p and p in blob for p in pieces):
            problems.append("a prompt text appears in the manifest")
            break
    return problems


def load_manifests(cfg: Mapping, root: str | Path) -> dict:
    """The committed splits as one manifest: the chat split (paths.manifest) plus the code split
    (paths.manifest_code: D13, since D17 reports/m2/manifest-code-valid.json). A file that does not exist is skipped. An endpoint found in both
    files is refused: each endpoint's split is pre-registered in exactly one file."""
    root = Path(root)
    endpoints: dict[str, Any] = {}
    owner: dict[str, str] = {}
    for key in ("manifest", "manifest_code"):
        rel = cfg["paths"][key]
        path = root / rel
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for ep, sec in (data.get("endpoints") or {}).items():
            if ep in endpoints:
                raise ValueError(
                    f"the {ep} split is in both {owner[ep]} and {rel}; each endpoint is "
                    "pre-registered in one manifest file only"
                )
            endpoints[ep] = sec
            owner[ep] = rel
    return {
        "manifest_version": MANIFEST_VERSION,
        "protocol": "docs/m2-protocol.md",
        "endpoints": dict(sorted(endpoints.items())),
    }


def write_cache(
    path: Path, items: Sequence[Item], assigned: Sequence[tuple[str, str, int]]
) -> None:
    """Prompt text of the selected items, for the local cache only (data/m2/, gitignored)."""
    by_id = {it.item_id: it for it in items}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for iid, split, rank in assigned:
            it = by_id[iid]
            fh.write(
                json.dumps(
                    {
                        "id": iid,
                        "sha256": it.sha256,
                        "split": split,
                        "rank": rank,
                        "endpoint": it.endpoint,
                        "text": it.text,
                        "meta": dict(it.meta),
                        "private": dict(it.private),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


# ---------------------------------------------------------------- pipeline


def select(
    endpoint: str,
    items: Sequence[Item],
    sel: Selection,
    index: OverlapIndex,
    ov_cfg: Mapping,
    ner_check: Callable[[list[str]], list[bool]],
    seed: int,
    counts: Mapping[str, int],
    log: Callable[[str], None] = lambda _: None,
    valid: Callable[[list[Item]], list[str | None]] | None = None,
) -> tuple[list[tuple[str, str, int]], dict[str, int]]:
    """Dedupe, overlap, rules, then the seeded order and the NER walk (with `valid`, D17: and
    the validity check, so an invalid item is replaced by the next eligible item of the seeded
    order). Returns the split ((id, split, rank) rows) and each selected id's position in the
    seeded order.

    Drop counts are per first failing step. The pool before the shuffle is the same whatever
    the order of the filters, since every step is a filter."""
    items = dedupe(items, sel)
    log(f"{endpoint}: {len(items):,} after field filters and dedupe")
    items = overlap_filter(items, index, ov_cfg, sel)
    log(f"{endpoint}: {len(items):,} after the overlap check")
    items = rules_filter(items, sel)
    log(f"{endpoint}: {len(items):,} public under the rules layer")
    sel.items = list(items)
    by_id = {it.item_id: it for it in items}
    order = seeded_order(by_id, seed)
    need = counts["pilot"] + counts["tuning"] + counts["test_order"]
    kept = take_public_in_order(order, by_id, ner_check, need, sel, valid=valid)
    log(f"{endpoint}: NER layer checked {sel.ner_checked:,} items to fill {need}")
    if valid is not None:
        log(f"{endpoint}: validity check (D17) ran on {sel.validity_checked:,} items, "
            f"excluded {len(sel.invalid):,}")  # fmt: skip
    pos = {iid: i for i, iid in enumerate(order)}
    return split_order(kept, counts), {iid: pos[iid] for iid in kept}
