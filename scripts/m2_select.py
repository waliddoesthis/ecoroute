"""Milestone 2: select the items, check overlap, and write the seeded split (no paid call).

    python scripts/m2_select.py --endpoint chat --out reports/m2/manifest.json
    HF_HUB_OFFLINE=1 python scripts/m2_select.py --endpoint code   # D17: needs the Docker sandbox

Downloads (free, ungated, from huggingface.co; none with HF_HUB_OFFLINE=1 and a filled cache):
WildChat-1M ~3.4 GB; reference sets SPROUT ~0.6 GB, BigCodeBench ~2 MB, RouterArena ~4 MB;
MBPP+ ~1 MB or LiveCodeBench ~4.5 GB. The models BAAI/bge-small-en-v1.5 and the PII NER model
are downloaded on first use.

Writes, per endpoint:
- the manifest (default: paths.manifest for chat, paths.manifest_code for code, D13): ids,
  sha256 of the exact text sent, split, counts, licence (no text, no reference code);
- overlap_<endpoint>.json next to it: overlap drops by method and source (ids and scores only);
- <cache>/<endpoint>_items.jsonl: the selected texts and, for code, the hidden tests and the
  reference solution (private.reference_code), gitignored, never committed;
- for code (D17), code-validity.json next to the manifest: the validity check's counts and the
  excluded ids with a short reason (ids and status codes only).

Code tasks (D17, docs/m2-protocol.md): the seeded walk also keeps a task only if it is valid in the
real Docker sandbox at the standard limits (ecoroute.m2.sandbox.task_validity: the reference
solution passes, the reference plus a redefinition of the tested function returning object()
fails). An excluded task is replaced by the next eligible task of the same seeded order, which is
checked the same way. So the code endpoint needs Docker and the sandbox image (free, no network
at run time). A task that failed the rule in an earlier real run of scripts/m2_sandbox_check.py
(for example a reference near the time limit) is excluded with --failed-check ID=REASON, so the
process repeats until every selected task passes; code-validity.json records the source. The D13 split, reports/m2/manifest-code.json, is superseded by D17 and kept as it is.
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
from collections import Counter
from pathlib import Path

import numpy as np

from ecoroute.m2 import datasets as ds
from ecoroute.m2.schema import load_config

ROOT = Path(__file__).resolve().parent.parent
# The committed reports: an existing file here is never written or changed (patchable in tests).
REPORTS_ROOT = ROOT / "reports"
# D17: the code split it supersedes (relative to ROOT; kept unchanged, read for the id diff only).
SUPERSEDED_CODE_MANIFEST = "reports/m2/manifest-code.json"
VALIDITY_FILE = "code-validity.json"
VALIDITY_RULE = (
    "D17: a code task is excluded if its reference solution does not pass in the real Docker "
    "sandbox at the standard limits, or its tests accept the broken solution (the reference "
    "plus a redefinition of the tested function returning object()); an excluded task is "
    "replaced by the next eligible task of the same seeded order, checked the same way"
)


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


class Validity:
    """D17: the seeded walk's validity check, in the real Docker sandbox at the standard limits.
    Calling it with items returns None (valid) or a short reason per item; `results` keeps each
    checked id's status codes for code-validity.json (no code, no test text)."""

    def __init__(self, dataset: str, workers: int = 4):
        from ecoroute.m2 import sandbox as sb

        self.sb = sb
        self.dataset = dataset
        self.workers = workers
        self.box = sb.make_sandbox("docker")
        self.results: dict[str, object] = {}

    def check(self) -> None:
        """Refuse (SandboxError) unless the daemon is up and the image exists."""
        self.box.check()

    def describe(self) -> dict:
        lim = self.box.limits
        return {
            "image": self.box.image,
            "limits": {"case_timeout_s": lim.case_timeout_s, "startup_s": lim.startup_s,
                       "memory_mb": lim.memory_mb, "cpus": lim.cpus, "pids": lim.pids},
            # Only to name a failing reference's reason (never to decide validity).
            "diagnosis": {"memory_mb": self.sb.DIAGNOSE_MEMORY_MB,
                          "case_timeout_s": self.sb.DIAGNOSE_CASE_TIMEOUT_S},
        }  # fmt: skip

    def __call__(self, items: list[ds.Item]) -> list[str | None]:
        from concurrent.futures import ThreadPoolExecutor

        def one(it: ds.Item):
            return self.sb.task_validity(self.box, self.dataset, it.private)

        log(f"  validity check (D17): {len(items)} task(s) in the sandbox")
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            got = list(ex.map(one, items))
        for it, v in zip(items, got, strict=True):
            self.results[it.item_id] = v
        return [v.reason for v in got]


def make_validity_check(dataset: str) -> Validity:
    return Validity(dataset)


def parse_failed_check(values: list[str]) -> dict[str, str]:
    """--failed-check ID=REASON values (D17: failures seen in an earlier real check run)."""
    from ecoroute.m2.sandbox import VALIDITY_REASONS

    out: dict[str, str] = {}
    for v in values:
        iid, sep, reason = v.partition("=")
        if not sep or not ds._ID_RE.match(iid) or reason not in VALIDITY_REASONS:
            raise ValueError(f"--failed-check needs ID=REASON with REASON in {VALIDITY_REASONS}")
        out[iid] = reason
    return out


def with_failed_check(check: Validity, failed: dict[str, str]):
    """The walk's validity callback: a task in `failed` is excluded with its recorded reason
    without being run again (the process repeats until every task passes, D17); any other task
    is checked in the sandbox."""

    def valid(items: list[ds.Item]) -> list[str | None]:
        todo = [it for it in items if it.item_id not in failed]
        got = iter(check(todo) if todo else [])
        return [failed[it.item_id] if it.item_id in failed else next(got) for it in items]

    return valid


def validity_report(
    dataset: dict, sel: ds.Selection, check: Validity, assigned: list, order_pos: dict
) -> dict:
    """code-validity.json: counts, the excluded ids with their short reason, and the id diff
    against the superseded D13 split. Ids, positions and status codes only."""
    superseded = ROOT / SUPERSEDED_CODE_MANIFEST
    old: dict[str, dict] = {}
    if superseded.exists():
        data = json.loads(superseded.read_text(encoding="utf-8"))
        sec = ((data.get("endpoints") or {}).get("code") or {}) if isinstance(data, dict) else {}
        old = {r["id"]: r for r in sec.get("items") or []}
    new = {iid: (split, rank) for iid, split, rank in assigned}
    excluded = []
    for iid, reason in sel.invalid.items():
        v = check.results.get(iid)
        excluded.append({
            "id": iid, "reason": reason,
            # "check": this selection's own sandbox run; "check_run": an earlier real run of
            # scripts/m2_sandbox_check.py at the same limits (--failed-check).
            "source": "check" if v is not None else "check_run",
            "reference": getattr(v, "reference", None), "broken": getattr(v, "broken", None),
            **({"superseded_split": old[iid]["split"], "superseded_rank": old[iid]["rank"]}
               if iid in old else {}),
        })  # fmt: skip
    return {
        "endpoint": "code",
        "deviation": "D17",
        "protocol": "docs/m2-protocol.md",
        "rule": VALIDITY_RULE,
        "dataset": dataset,
        "sandbox": check.describe(),
        "supersedes": SUPERSEDED_CODE_MANIFEST,
        "counts": {
            "checked": sel.validity_checked or 0,
            "valid": sum(v.valid for v in check.results.values()),
            "excluded": len(sel.invalid),
            "excluded_from_check_runs": sum(e["source"] == "check_run" for e in excluded),
            "by_reason": dict(sorted(Counter(sel.invalid.values()).items())),
            "selected": len(assigned),
        },
        "excluded": excluded,
        "vs_superseded": {
            "removed": [{"id": i, "split": r["split"], "rank": r["rank"]}
                        for i, r in old.items() if i not in new],
            "added": [{"id": i, "split": s, "rank": k, "order_pos": order_pos[i]}
                      for i, (s, k) in new.items() if i not in old],
            "moved": [{"id": i, "from": [r["split"], r["rank"]], "to": list(new[i])}
                      for i, r in old.items() if i in new and [r["split"], r["rank"]]
                      != list(new[i])],
        } if old else None,
    }  # fmt: skip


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
    p.add_argument(
        "--failed-check",
        action="append",
        default=[],
        metavar="ID=REASON",
        help="code (D17): a task that failed the validity rule in an earlier real run of "
        "scripts/m2_sandbox_check.py at the standard limits; excluded with REASON (repeatable)",
    )
    args = p.parse_args()

    cfg = load_config(args.config)
    cache = args.cache or ROOT / cfg["paths"]["cache"]
    endpoints = ["chat", "code"] if args.endpoint == "all" else [args.endpoint]
    validity: Validity | None = None
    try:
        failed = parse_failed_check(args.failed_check)
    except ValueError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    if failed and "code" not in endpoints:
        print("refused: --failed-check is for the code endpoint only", file=sys.stderr)
        return 2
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
        # D17: the code walk needs the real sandbox; refuse before anything is fetched.
        validity = make_validity_check(ds.code_dataset_name(cfg))
        try:
            validity.check()
        except validity.sb.SandboxError as e:  # DockerUnavailable included
            print(f"refused: the D17 validity check needs the Docker sandbox: {e}",
                  file=sys.stderr)  # fmt: skip
            return 1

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
            filters = {"validity": VALIDITY_RULE}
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
            valid=with_failed_check(validity, failed) if endpoint == "code" else None,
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
        outputs = [(out, manifest_text), (rpath, report_text)]
        if endpoint == "code":
            vreport = validity_report(dataset, sel, validity, assigned, order_pos)
            vtext = json.dumps(vreport, indent=1) + "\n"
            # No task text, test text or reference code in it (the manifest's own text check).
            if ds.manifest_text_problems({"validity": vreport}, secret):
                print("refused: a task or reference text appears in the validity report",
                      file=sys.stderr)  # fmt: skip
                return 1
            outputs.append((out.parent / VALIDITY_FILE, vtext))
        changed = [str(p) for p, t in outputs if protected_change(p, t)]
        if changed:
            print(
                f"refused: would write or change existing file(s) under reports/: "
                f"{', '.join(changed)} (committed files are never changed; write the {endpoint} "
                "split to a new file)",
                file=sys.stderr,
            )
            return 2
        written = []
        for p, t in outputs:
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
        if endpoint == "code":
            vc = vreport["counts"]
            print(f"code: validity (D17) checked {vc['checked']}, excluded {vc['excluded']} "
                  f"{vc['by_reason']}")  # fmt: skip
            for e in vreport["excluded"]:
                print(f"  excluded {e['id']} ({e['reason']})")
        print(f"wrote {', '.join([*written, str(cache / f'{endpoint}_items.jsonl')])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
