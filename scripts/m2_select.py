"""Milestone 2: select the items, check overlap, and write the seeded split (no paid call).

    python scripts/m2_select.py --endpoint chat --out reports/m2/manifest.json
    python scripts/m2_select.py --endpoint code --out reports/m2/manifest.json   # once chosen

Downloads (free, ungated, from huggingface.co): WildChat-1M ~3.4 GB; reference sets SPROUT
~0.6 GB, BigCodeBench ~2 MB, RouterArena ~4 MB; MBPP+ ~1 MB or LiveCodeBench ~4.5 GB. The
models BAAI/bge-small-en-v1.5 and the PII NER model are downloaded on first use.

Writes, per endpoint:
- reports/m2/manifest.json: ids, sha256 of the exact text sent, split, counts, licence (no text);
- reports/m2/overlap_<endpoint>.json: overlap drops by method and source (ids and scores only);
- data/m2/cache/<endpoint>_items.jsonl: the selected texts (gitignored, never committed).
NER and embedding results are cached under data/m2/cache/, so an interrupted run resumes.

The code endpoint is refused while datasets.code.name is null in configs/m2.yaml (the user
chooses mbppplus or livecodebench before the pilot). A committed endpoint section is never
replaced by a different one.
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
    p.add_argument("--out", type=Path, default=None, help="manifest (default: paths.manifest)")
    p.add_argument("--cache", type=Path, default=None, help="local cache (default: paths.cache)")
    p.add_argument("--ner-batch", type=int, default=32)
    args = p.parse_args()

    cfg = load_config(args.config)
    out = args.out or ROOT / cfg["paths"]["manifest"]
    cache = args.cache or ROOT / cfg["paths"]["cache"]
    endpoints = ["chat", "code"] if args.endpoint == "all" else [args.endpoint]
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

    manifest = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    for endpoint in endpoints:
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
        problems = ds.manifest_text_problems(
            {"endpoints": {endpoint: section}}, [it.text for it in chosen]
        )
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
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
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
        rpath.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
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
        print(f"wrote {out}, {rpath} and {cache / f'{endpoint}_items.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
