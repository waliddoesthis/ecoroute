"""Milestone 2: tune the fixed router (b) on the tuning split, from saved records ($0, no call).

    python scripts/m2_tune.py                      # records under paths.answers (data/m2/answers)
    python scripts/m2_tune.py --records a.jsonl b.jsonl --out configs/m2-fixed-router.yaml

Reads the manifest (reports/m2/manifest.json), the tuning texts from the local cache
(data/m2/cache/<endpoint>_items.jsonl) and the saved answer and score records of the three models
(written by task 9's runs). Only tuning items are read: lines of pilot or test items are skipped by
their manifest split, and the tuner itself raises on any non-tuning id. The predictions come from
the frozen artifacts/router.pt (sha256 checked), offline (HF_HUB_OFFLINE=1). Searches the
pre-registered grid (docs/m2-protocol.md, section 8) and writes configs/m2-fixed-router.yaml.

Without saved records it refuses (exit 1) and writes nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs/m2.yaml")
    p.add_argument("--manifest", type=Path, default=None, help="default: paths.manifest")
    p.add_argument(
        "--records",
        type=Path,
        nargs="*",
        default=None,
        help="JSONL record files (default: every *.jsonl under paths.answers)",
    )
    p.add_argument("--cache", type=Path, default=None, help="default: paths.cache")
    p.add_argument(
        "--out", type=Path, default=None, help="default: systems.fixed_router.tuned_params"
    )
    p.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    args = p.parse_args(argv)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # no download: the encoder must be cached
    from ecoroute.m2 import replay as rp
    from ecoroute.m2.schema import ConfigError, load_config

    try:
        cfg = load_config(args.config)
        manifest_path = args.manifest or ROOT / cfg["paths"]["manifest"]
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        out = args.out or ROOT / cfg["systems"]["fixed_router"]["tuned_params"]
        if out.exists() and not args.overwrite:
            raise rp.ReplayError(f"{out} exists (pre-registered once tuned); use --overwrite")
        if args.records is None:
            answers = ROOT / cfg["paths"]["answers"]
            files = sorted(answers.rglob("*.jsonl")) if answers.is_dir() else []
        else:
            files = list(args.records)
        missing = [str(f) for f in files if not Path(f).is_file()]
        if missing:
            raise rp.ReplayError(f"record file(s) not found: {missing}")
        if not files:
            raise rp.ReplayError(
                "no saved records (task 9's runs write them under paths.answers); nothing tuned"
            )
        calls, scores, skipped = rp.load_records(files, manifest, "tuning")
        if not calls or not scores:
            raise rp.ReplayError("no saved answer and score records of tuning items; nothing tuned")
        models = cfg["models"]
        outcomes = rp.saved_outcomes(calls, scores, models, manifest)
        cache = args.cache or ROOT / cfg["paths"]["cache"]
        rows = []
        for ep in sorted(manifest.get("endpoints") or {}):
            f = cache / f"{ep}_items.jsonl"
            if not f.is_file():
                raise rp.ReplayError(
                    f"{f} is missing (the local text cache of scripts/m2_select.py)"
                )
            with open(f, encoding="utf-8") as fh:
                rows += [json.loads(line) for line in fh if line.strip()]
        items = rp.items_from_cache(rows, manifest, "tuning")
        del rows
        eco = rp.load_unchanged(cfg, ROOT)
        preds = rp.predict(eco, items, models)
        params = rp.tune(cfg, manifest, eco.router, items, preds, outcomes)
    except (rp.ReplayError, ConfigError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    rp.write_params(params, out)
    ch, sm = params["chosen"], params["tuning_split_in_sample"]
    print(f"skipped {skipped} record lines of pilot/test items (not read as records)")
    print(
        f"chosen: tau {ch['tau']}, calibration {ch['calibration']}, "
        f"low-spread s {ch['low_spread_s']} (constraint met: {params['constraint_met']})"
    )
    print(
        f"tuning split, in-sample (not a result): pooled mean q {sm['pooled_mean_q']:.3f}, "
        f"billed ${sm['total_cost_usd']:.4f}"
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
