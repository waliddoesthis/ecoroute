"""Milestone 2: check every selected code task in the real Docker sandbox before any answer (D13, D17).

    python scripts/m2_sandbox_check.py

For each selected MBPP+ task (paths.manifest_code, since D17 reports/m2/manifest-code-valid.json;
texts and hidden tests from the gitignored cache, paths.cache/code_items.jsonl) it runs, in the
sandbox the harness uses (ecoroute.m2.sandbox, default limits), the D17 validity check
(ecoroute.m2.sandbox.task_validity):
- the reference solution, which must pass;
- a broken solution, the reference plus a redefinition of the tested function (the first function
  of the reference called by the task's first test) that returns object(), which must fail.
A reference that does not pass (other than by a timeout) is run once more with the memory raised
(sandbox.DIAGNOSE_MEMORY_MB, 4,096 MB) and the per-case timeout also raised to 60 s
(sandbox.DIAGNOSE_CASE_TIMEOUT_S), so that a slower run with more memory is not cut short, to
name the reason (timeout / memory / ...); that run never decides validity.

Free: no provider call, no key, no network (runs use --network none and --pull never). Needs
Docker and the sandbox image (Sandbox().build_image(), see ecoroute.m2.sandbox).

Prints counts only (rule 3: no code, test or output text); a failing task is named by its id,
status and D17 reason code. Exit codes: 0 every reference passed and every broken solution
failed, 1 otherwise, 2 the items could not be loaded (missing cache, text that does not match
the manifest).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ecoroute.m2.sandbox import broken_solution, tested_function

__all__ = ["broken_solution", "load_selected", "main", "tested_function"]


def load_selected(cfg: dict, cache: Path, manifest_path: Path | None = None) -> list[dict]:
    """The selected code items in manifest order; each cached text must match its sha256."""
    path = manifest_path or ROOT / cfg["paths"]["manifest_code"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    want = {str(r["id"]): r for r in manifest["endpoints"]["code"]["items"]}
    found: dict[str, dict] = {}
    with open(cache, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            m = want.get(str(row["id"]))
            if m is None:
                continue
            if hashlib.sha256(row["text"].encode("utf-8")).hexdigest() != m["sha256"]:
                raise ValueError(f"cache text of {row['id']} does not match the manifest")
            found[str(row["id"])] = row
    missing = set(want) - set(found)
    if missing:
        raise ValueError(f"{len(missing)} selected code item(s) missing from {cache.name}")
    return [found[i] for i in want]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs/m2.yaml")
    p.add_argument("--manifest", type=Path, default=None,
                   help="code manifest (default: paths.manifest_code)")
    p.add_argument("--cache", type=Path, default=None,
                   help="code items file (default: <paths.cache>/code_items.jsonl)")
    p.add_argument("--workers", type=int, default=4, choices=range(1, 17), metavar="1-16")
    args = p.parse_args(argv)

    from ecoroute.m2.sandbox import SandboxError, make_sandbox, task_validity
    from ecoroute.m2.schema import load_config

    cfg = load_config(args.config)
    dataset = cfg["datasets"]["code"]["name"]
    cache = args.cache or ROOT / cfg["paths"]["cache"] / "code_items.jsonl"
    manifest = args.manifest or ROOT / cfg["paths"]["manifest_code"]
    try:
        rows = load_selected(cfg, cache, manifest)
    except (OSError, ValueError, KeyError) as err:
        print(f"refused: the selected code items could not be loaded ({type(err).__name__}: "
              f"{err})")  # fmt: skip
        return 2

    box = make_sandbox("docker")
    try:
        box.check()
    except SandboxError as err:
        print(f"refused: {err}")
        return 1
    lim = box.limits
    print(f"sandbox {box.image} (limits: case {lim.case_timeout_s:g} s, startup "
          f"{lim.startup_s:g} s, memory {lim.memory_mb} MB, cpus {lim.cpus:g}, pids {lim.pids})")
    shown = manifest.relative_to(ROOT) if manifest.is_relative_to(ROOT) else manifest
    print(f"tasks {len(rows)} (dataset {dataset}, manifest {shown.as_posix()})")

    def check(row: dict) -> tuple[str, str, str, str | None]:
        v = task_validity(box, dataset, row["private"])
        return str(row["id"]), v.reference, v.broken, v.reason

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(check, rows))
    elapsed = time.monotonic() - start

    n = len(results)
    ref_ok = sum(r == "pass" for _, r, _, _ in results)
    broken_ok = sum(b not in ("pass", "no_tested_function") for _, _, b, _ in results)
    print(f"reference statuses: {dict(sorted(Counter(r for _, r, _, _ in results).items()))}")
    print(f"broken statuses: {dict(sorted(Counter(b for _, _, b, _ in results).items()))}")
    for item_id, ref, broken, reason in results:
        if ref != "pass":
            print(f"  reference not passed: {item_id} ({ref}; D17 reason {reason})")
        if broken in ("pass", "no_tested_function"):
            print(f"  broken not failed: {item_id} ({broken}; D17 reason {reason})")
    print(f"references passed {ref_ok}/{n}, broken failed {broken_ok}/{n}")
    print(f"time {elapsed:.0f} s")
    return 0 if n and ref_ok == n and broken_ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
