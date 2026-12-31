"""Milestone 2: select the items, check overlap, and write the seeded split (no paid call).

    python scripts/m2_select.py --endpoint chat --out reports/m2/manifest.json
    HF_HUB_OFFLINE=1 python scripts/m2_select.py --endpoint code --out reports/m2/manifest-code.json

Downloads (free, ungated, from huggingface.co; none with HF_HUB_OFFLINE=1 and a filled cache):
WildChat-1M ~3.4 GB; reference sets SPROUT ~0.6 GB, BigCodeBench ~2 MB, RouterArena ~4 MB;
MBPP+ ~1 MB or LiveCodeBench ~4.5 GB. The models BAAI/bge-small-en-v1.5 and the PII NER model
are downloaded on first use.

Writes, per endpoint:
- the manifest (default: paths.manifest for chat, paths.manifest_code for code, D13): ids,
  sha256 of the exact text sent, split, counts, licence (no text, no reference code);
- overlap_<endpoint>.json next to it: overlap drops by method and source (ids and scores only);
- <cache>/<endpoint>_items.jsonl: the selected texts and, for code, the hidden tests and the
  reference solution (private.reference_code), gitignored, never committed.
NER and embedding results are cached under data/m2/cache/, so an interrupted run resumes.

An existing file under reports/ is never written or changed: if the rebuilt content differs
from it, the run is refused (exit 2) before anything is written; an identical rebuild leaves it
untouched. A cache directory under reports/ is refused (exit 2) before anything is fetched.
The code endpoint is refused while datasets.code.name is null in configs/m2.yaml.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from ecoroute.m2 import datasets as ds
from ecoroute.m2.schema import load_config

ROOT = Path(__file__).resolve().parent.parent
# The committed reports: an existing file here is never written or changed (patchable in tests).
REPORTS_ROOT = ROOT / "reports"


def under_reports(path: Path) -> bool:
    try:
        return Path(path).resolve().is_relative_to(Path(REPORTS_ROOT).resolve())
    except OSError:
        return True  # cannot tell: treat as protected


def protected_change(path: Path, content: str) -> bool:
    """True if writing `content` to `path` would write or change an existing file under
    reports/ (an identical rebuild is not a change and is not written)."""
    if not path.exists() or not under_reports(path):
        return False
    return path.read_text(encoding="utf-8") != content


def write_unless_same(path: Path, content: str) -> bool:
    """Write `content` unless the file already holds exactly it. True if written."""
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    return True


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_embedder(model: str, cache_dir: Path, chunk: int = 5000) -> ds.Embedder:
    """bge-small embeddings, cached by normalised-text hash (resumable)."""
    from sentence_transformers import SentenceTransformer

    cache_dir.mkdir(parents=True, exist_ok=True)
    store = cache_dir / f"emb_{model.replace('/', '_')}.npz"
    known: dict[str, np.ndarray] = {}
    if store.exists():
        data = np.load(store, allow_pickle=False)
        known = dict(zip(data["ids"].tolist(), data["vectors"]))
    st: list = []

    def save() -> None:
        ids = list(known)
        np.savez(store, ids=np.array(ids), vectors=np.stack([known[i] for i in ids]))

    def embed(texts: list[str], keys: list[str]) -> np.ndarray:
        pending = {k: t for k, t in zip(keys, texts) if k not in known}
        todo = sorted(pending.items(), key=lambda kt: (len(kt[1]), kt[0]))  # less padding
        if todo:
            if not st:
                st.append(SentenceTransformer(model, device="cpu"))
            log(f"embedding {len(todo):,} texts with {model}")
            for s in range(0, len(todo), chunk):
                part = todo[s : s + chunk]
                vecs = (
                    st[0]
                    .encode(
                        [t for _, t in part],
                        batch_size=64,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )
                    .astype(np.float32)
                )
                known.update({k: v for (k, _), v in zip(part, vecs)})
                save()
                log(f"  embedded {min(s + chunk, len(todo)):,}/{len(todo):,}")
        return np.stack([known[k] for k in keys])

    return embed


def make_ner_check(cache_dir: Path, batch: int):
    """The detector's PII NER layer on texts the rules leave public; cached by text sha256."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    store = cache_dir / "ner_public.jsonl"
    known: dict[str, bool] = {}
    if store.exists():
        for line in store.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                known[rec["sha256"]] = rec["public"]
    layer: list = []

    def check(texts: list[str]) -> list[bool]:
        keys = [ds.sha256_text(t) for t in texts]
        todo = sorted({k: t for k, t in zip(keys, texts) if k not in known}.items())
        if todo:
            if not layer:
                layer.append(ds.NERLayer(batch_size=batch))
            mask = ds.ner_public([t for _, t in todo], layer[0])
            with open(store, "a", encoding="utf-8") as fh:
                for (k, _), ok in zip(todo, mask):
                    known[k] = ok
                    fh.write(json.dumps({"sha256": k, "public": ok}) + "\n")
            log(f"  NER layer: {len(known):,} texts checked so far")
        return [known[k] for k in keys]

    return check


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--endpoint", choices=["chat", "code", "all"], default="all")
    p.add_argument("--config", type=Path, default=ROOT / "configs/m2.yaml")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="manifest of the one --endpoint (default: paths.manifest "
        "for chat, paths.manifest_code for code)",
    )
    p.add_argument("--cache", type=Path, default=None, help="local cache (default: paths.cache)")
    p.add_argument("--ner-batch", type=int, default=32)
    args = p.parse_args()

    cfg = load_config(args.config)
    cache = args.cache or ROOT / cfg["paths"]["cache"]
    endpoints = ["chat", "code"] if args.endpoint == "all" else [args.endpoint]
    if args.out is not None and len(endpoints) > 1:
        print("refused: --out needs one --endpoint (chat and code have their own manifest files)",
              file=sys.stderr)  # fmt: skip
        return 2
    default_out = {"chat": cfg["paths"]["manifest"], "code": cfg["paths"]["manifest_code"]}
    outs = {ep: args.out or ROOT / default_out[ep] for ep in endpoints}
    if under_reports(cache):
        print("refused: the cache holds prompt text and must never be under reports/",
              file=sys.stderr)  # fmt: skip
        return 2
    if "code" in endpoints:
        try:
            ds.code_dataset_name(cfg)
        except ds.CodeDatasetNotChosen as e:
            print(
                f"refused: {e}. Run with --endpoint chat to build the chat split only.",
                file=sys.stderr,
            )
            return 2

    ov_cfg = cfg["datasets"]["overlap_check"]
    log("loading the reference prompts (SPROUT, BigCodeBench, RouterArena)")
    refs, ref_sources = ds.fetch_reference_texts()
    log(f"{len(refs):,} reference prompts")
    index = ds.OverlapIndex(refs, ov_cfg["ngram"], make_embedder(ov_cfg["embed_model"], cache))
    ner_check = make_ner_check(cache, args.ner_batch)

    for endpoint in endpoints:
        out = outs[endpoint]
        manifest = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
        sel = ds.Selection()
        if endpoint == "chat":
            chat = cfg["datasets"]["chat"]
            rows, revision = ds.fetch_wildchat_rows()
            log(f"reading {chat['name']} (revision {revision})")
            items = ds.wildchat_items(rows, chat, sel)
            dataset = {
                "name": chat["name"], "revision": revision, "licence": chat["licence"],
                "attribution": ds.WILDCHAT_ATTRIBUTION,
            }  # fmt: skip
            filters = {k: chat[k] for k in (
                "languages", "min_chars", "max_chars", "first_user_turn_only", "drop_toxic",
                "drop_redacted", "drop_openai_moderation_flagged", "detoxify_toxicity_max",
                "local_keyword_filter",
            )}  # fmt: skip
            filters["keywords_sha256"] = ds.keywords_sha256()
        else:
            name = ds.code_dataset_name(cfg)
            choice = cfg["datasets"]["code"]["choices"][name]
            rows, revision = ds.CODE_FETCHERS[name]()
            log(f"reading {choice['hf_id']} (revision {revision})")
            items = ds.code_items(cfg, rows, sel)
            dataset = {"name": choice["hf_id"], "revision": revision, "licence": choice["licence"]}
            filters = {}
        log(f"{endpoint}: {sel.candidates:,} candidates, {len(items):,} after field filters")
        filters.update({
            "overlap_against": ov_cfg["against"], "exact_hash": ov_cfg["exact_hash"],
            "ngram": ov_cfg["ngram"], "jaccard_max": ov_cfg["jaccard_max"],
            "embed_model": ov_cfg["embed_model"], "cosine_max": ov_cfg["cosine_max"],
            "prompt_level": cfg["prompt_level"],
            "detector": "ecoroute.confidentiality RulesLayer + NERLayer (defaults), floor "
                        "public; rules on every candidate, NER in the seeded order until full",
        })  # fmt: skip
        seed = cfg["split"]["seed"]
        assigned, order_pos = ds.select(
            endpoint,
            items,
            sel,
            index,
            ov_cfg,
            ner_check,
            seed,
            ds.split_counts(cfg, endpoint),
            log,
        )
        section = ds.endpoint_manifest(dataset, sel, assigned, filters, seed, order_pos)
        chosen = [it for it in sel.items if it.item_id in {a[0] for a in assigned}]
        secret = [it.text for it in chosen]
        secret += [
            it.private["reference_code"] for it in chosen if it.private.get("reference_code")
        ]
        problems = ds.manifest_text_problems({"endpoints": {endpoint: section}}, secret)
        if problems:
            print("refused: " + "; ".join(problems), file=sys.stderr)
            return 1
        after = ds.overlap_after(chosen, index, ov_cfg)
        if sum(after.values()):
            print(f"refused: selected items still overlap the references: {after}", file=sys.stderr)
            return 1
        try:
            manifest = ds.merge_manifest(manifest, endpoint, section)
        except ValueError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 1
        manifest_text = json.dumps(manifest, indent=1, ensure_ascii=False) + "\n"
        report = {
            "endpoint": endpoint,
            "dataset": dataset,
            "references": {
                "sources": ref_sources,
                "prompts": {s: sum(r.source == s for r in refs) for s in ov_cfg["against"]},
            },
            "thresholds": {k: ov_cfg[k] for k in ("exact_hash", "ngram", "jaccard_max",
                                                  "embed_model", "cosine_max")},
            "dropped": {r: sel.dropped.get(r, 0) for r in ds.OVERLAP_REASONS},
            "dropped_by_source": {
                m: {s: sum(h["method"] == m and h["source"] == s for h in sel.overlap_hits)
                    for s in ov_cfg["against"]}
                for m in ds.OVERLAP_METHODS
            },
            "selected_items_checked": len(chosen),
            "overlap_after_filtering": after,
            "hits": sel.overlap_hits,
        }  # fmt: skip
        rpath = out.parent / f"overlap_{endpoint}.json"
        report_text = json.dumps(report, indent=1) + "\n"
        changed = [str(p) for p, t in ((out, manifest_text), (rpath, report_text))
                   if protected_change(p, t)]  # fmt: skip
        if changed:
            print(
                f"refused: would write or change existing file(s) under reports/: "
                f"{', '.join(changed)} (committed files are never changed; write the {endpoint} "
                "split to a new file)",
                file=sys.stderr,
            )
            return 2
        written = []
        for p, t in ((out, manifest_text), (rpath, report_text)):
            if write_unless_same(p, t):
                written.append(str(p))
            else:
                print(f"unchanged: {p} (identical rebuild, not written)")
        ds.write_cache(cache / f"{endpoint}_items.jsonl", chosen, assigned)

        c = section["counts"]
        print(
            f"{endpoint}: candidates {c['candidates']:,}, eligible before the NER walk "
            f"{c['eligible_before_ner']:,}, NER-checked {c['ner_checked']:,}"
        )
        for reason, n in c["dropped"].items():
            print(f"  dropped {reason}: {n:,}")
        print(f"{endpoint}: pilot {c['pilot']}, tuning {c['tuning']}, test {c['test_order']}")
        print(f"{endpoint}: overlap after filtering: {sum(after.values())}")
        print(f"wrote {', '.join([*written, str(cache / f'{endpoint}_items.jsonl')])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
