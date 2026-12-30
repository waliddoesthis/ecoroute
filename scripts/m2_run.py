"""Milestone 2 run: answers, code tests and blind judge under a hard spending cap.

    python scripts/m2_run.py --dry-run --max-usd 1
    python scripts/m2_run.py --pilot --max-usd 5 --state data/m2/guard/pilot.json
    python scripts/m2_run.py --tune --max-usd 20 --state data/m2/guard/tune.json
    python scripts/m2_run.py --main --size 100 --max-usd 30 --state data/m2/guard/main.json

--max-usd is required (a finite number > 0): without it, or with 0, a negative number, NaN or
text, the script exits 2 before any client is built. --state (the spending guard's state file; a
resumed run can only lower its cap) is required for every paid stage. Paid stages refuse (exit 4)
while ecoroute.m2.harness.stage_blockers lists anything: code dataset not chosen, OpenRouter Auto
slugs or request shape not confirmed, size not chosen, prices older than 7 days. Keys are read
from ANTHROPIC_API_KEY and OPENROUTER_API_KEY only after every check passed, never printed.
--dry-run uses fake providers end to end ($0) and reads no key. A paid stage refuses (exit 2) a
--data-dir outside data/m2/ (gitignored), since answer text is written there.

Exit codes: 0 done, 2 usage, 3 stopped by the spending guard ("stopped at cap, $X billed"),
4 refused before any call, 5 hard stop (e.g. a judge reply over the reasoning bound).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
# Answer text of a paid stage is written only under this gitignored directory (rule 3).
ANSWER_ROOT = ROOT / "data" / "m2"


def inside_answer_root(path: Path) -> bool:
    """True if `path` (resolved, symlinks followed) is inside ANSWER_ROOT."""
    try:
        return Path(path).resolve().is_relative_to(ANSWER_ROOT.resolve())
    except OSError:
        return False


def _max_usd(text: str) -> float:
    from ecoroute.m2.billing import SpendCapError, validate_max_usd

    try:
        return float(validate_max_usd(text))
    except SpendCapError:
        raise argparse.ArgumentTypeError("must be a finite number > 0 (USD)") from None


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    stage = p.add_mutually_exclusive_group(required=True)
    stage.add_argument("--pilot", action="store_true", help="pilot ids only (paid)")
    stage.add_argument("--tune", action="store_true", help="tuning ids only, no Auto (paid)")
    stage.add_argument("--main", action="store_true", help="test prefix of --size (paid)")
    stage.add_argument("--dry-run", action="store_true", help="fake providers end to end, $0")
    p.add_argument("--size", choices=("100", "200", "400"), help="test size (with --main)")
    p.add_argument("--max-usd", type=_max_usd, required=True, help="hard spending cap in USD")
    p.add_argument("--state", type=Path, help="spending guard state file (required when paid)")
    p.add_argument("--workers", type=int, default=4, choices=range(1, 17), metavar="1-16")
    p.add_argument("--config", type=Path, default=ROOT / "configs/m2.yaml")
    p.add_argument("--data-dir", type=Path,
                   help="records directory (default under data/m2/; paid stages: inside data/m2/)")
    args = p.parse_args(argv)
    if args.main and args.size is None:
        p.error("--main needs --size {100,200,400}")
    if args.size is not None and not args.main:
        p.error("--size is only for --main")
    if not args.dry_run and args.state is None:
        p.error("--state is required for a paid stage (the spending guard's state file)")
    args.stage = ("pilot" if args.pilot else "tune" if args.tune else "main" if args.main
                  else "dry-run")  # fmt: skip
    return args


def _dry_run(args: argparse.Namespace, cfg: dict) -> int:
    from ecoroute.m2 import harness as hs
    from ecoroute.m2.billing import SpendCapError, SpendGuard
    from ecoroute.m2.clients import AnthropicClient, OpenRouterClient

    cfg = hs.dry_run_config(cfg)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
    out = args.data_dir or ROOT / "data/m2/dryrun" / stamp
    state = args.state or out / "guard_state.json"
    try:  # no credit purchase in a dry run: no card fee
        guard = SpendGuard(args.max_usd, state, openrouter_fee_rate=0, openrouter_fee_min_usd=0)
    except SpendCapError as err:
        print(f"refused: {err}")
        return hs.EXIT_USAGE
    t_anth, t_or = hs.dry_run_transports()
    timeout = float(cfg["calls"]["timeout_s"])
    h = hs.Harness(
        cfg, "dry-run", hs.dry_run_items(), guard, out,
        anthropic=AnthropicClient("dry-run-key", timeout_s=timeout, transport=t_anth),
        openrouter=OpenRouterClient("dry-run-key", timeout_s=timeout, transport=t_or),
        sandbox=hs.DryRunSandbox(), workers=args.workers, fee_rate=0, fee_min_usd=0,
    )  # fmt: skip
    print("dry run: fake providers, no network, nothing billed")
    return h.run()


def main(argv: list[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    args = parse_args(argv)
    environ = os.environ if environ is None else environ
    from ecoroute.m2 import harness as hs
    from ecoroute.m2.billing import SpendCapError, SpendGuard
    from ecoroute.m2.clients import AnthropicClient, OpenRouterClient
    from ecoroute.m2.schema import load_config

    cfg = load_config(args.config)
    stage = args.stage
    if stage == "dry-run":
        return _dry_run(args, cfg)

    run = stage if stage != "main" else f"main-{args.size}"
    out = args.data_dir or ROOT / cfg["paths"]["answers"] / run
    if not inside_answer_root(out):  # answer text never leaves the gitignored data/m2/
        print("refused: the records directory of a paid stage must be inside data/m2/")
        return hs.EXIT_USAGE
    blockers = hs.stage_blockers(cfg, stage, args.size)
    if blockers:
        print(f"refused: {stage} is blocked ({len(blockers)}):")
        for b in blockers:
            print(f"  - {b}")
        return hs.EXIT_REFUSED
    manifest = json.loads((ROOT / cfg["paths"]["manifest"]).read_text(encoding="utf-8"))
    items = hs.load_items(cfg, manifest, ROOT / cfg["paths"]["cache"], stage, args.size)
    names = ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY")
    missing = [k for k in names if not environ.get(k)]
    if missing:
        print(f"refused: set {' and '.join(missing)} (values are never printed)")
        return hs.EXIT_REFUSED
    try:
        guard = SpendGuard(args.max_usd, args.state,
                           openrouter_fee_rate=cfg["systems"]["openrouter_auto"]["card_fee"])
    except SpendCapError as err:
        print(f"refused: {err}")
        return hs.EXIT_USAGE
    timeout = float(cfg["calls"]["timeout_s"])
    sandbox = None
    if any(it.endpoint == "code" for it in items):
        from ecoroute.m2.sandbox import make_sandbox

        sandbox = make_sandbox("docker")
    h = hs.Harness(
        cfg, stage, items, guard, out,
        anthropic=AnthropicClient(environ[names[0]], timeout_s=timeout),
        openrouter=OpenRouterClient(environ[names[1]], timeout_s=timeout),
        sandbox=sandbox, workers=args.workers, run_id=f"m2-{run}",
    )  # fmt: skip
    return h.run()


if __name__ == "__main__":
    sys.exit(main())
