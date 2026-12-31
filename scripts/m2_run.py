"""Milestone 2 run: answers, code tests and blind judge under a hard spending cap.

    python scripts/m2_run.py --dry-run --max-usd 1
    python scripts/m2_run.py --preflight --approve-preflight --max-usd 5 --state data/m2/guard/pilot.json
    python scripts/m2_run.py --pilot --max-usd 5 --state data/m2/guard/pilot.json
    python scripts/m2_run.py --tune --max-usd 20 --state data/m2/guard/tune.json
    python scripts/m2_run.py --main --size 100 --max-usd 30 --state data/m2/guard/main.json

--max-usd is required (a finite number > 0): without it, or with 0, a negative number, NaN or
text, the script exits 2 before any client is built. --state (the spending guard's state file; a
resumed run can only lower its cap) is required for every paid stage. Paid stages refuse (exit 4)
while ecoroute.m2.harness.stage_blockers lists anything: code dataset not chosen, OpenRouter Auto
slugs or request shape not confirmed, size not chosen, prices older than 7 days. Keys are read
from ANTHROPIC_API_KEY and OPENROUTER_API_KEY only after every check passed, never printed.
--preflight (D11, ecoroute.m2.preflight; paid, the user's separate approval) sends one tiny probe
to each of the three Claude models, OpenRouter Auto and the judge through the production request
builders, one attempt each, each reserved in the spending guard of --state (the state file and
cap of the stage it opens, so it counts toward that cap; give it that stage's --max-usd, since a
resumed state can only lower its cap). It prints its labelled estimate, worst
case, largest single reservation, smallest workable cap and the cap before any call, and sends
nothing (exit 4) without --approve-preflight. Any error stops it (exit 5, no pass recorded); a
pass is recorded in the --state file, bound to the current protocol, config, catalog and probe
hashes. --pilot, --tune and --main refuse (exit 4) unless their --state holds that pass.
--dry-run uses fake providers end to end ($0) and reads no key: the preflight on the fakes
(recorded, marked as a dry run, in the dry run's own fresh guard state in its records directory,
which then gates the fake stages; --state is refused with --dry-run, exit 2, and a real stage
refuses, exit 2, a state file holding a dry-run preflight record), a fake tuning stage, the real
tuner on its records (with a stand-in router: the real decision code, synthetic predictions), a
fake pilot-split stage standing in for the test split, the offline replay of both routers and the
report (ecoroute.m2.report), all under the records directory (default data/m2/dryrun/<stamp>/,
gitignored), marked DRY RUN / NOT A RESULT. Every stage, the dry run too, refuses (exit 2,
before any stage runs or any file is written) a --data-dir outside data/m2/ (gitignored), since
answer text is written there, and a --data-dir or --state under reports/.

--main also needs the tuned fixed router (systems.fixed_router.tuned_params) and the frozen
artifact with its pre-registered sha256 before any call (exit 4 otherwise). When the stage is done
it replays both routers offline and writes the report to reports/m2/main-<size>-<date>.md/.json
(billed costs, CIs, verdict; ids and hashes only, no text).

Exit codes: 0 done, 1 calls done but the report could not be built (records kept; run again to
resume and retry the report), 2 usage, 3 stopped by the spending guard ("stopped at cap, $X
billed"), 4 refused before any call (or code grading stopped by a sandbox error), 5 hard stop
(a 400, 401, 403, 404 or other non-retryable 4xx, also inside an OpenRouter 200 body; a judge
reply over the reasoning bound; ...), 6 requests still pending after their round (no score was
written for them: run the same command again).
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
# Answer text (paid stages and the dry run) is written only under this gitignored directory
# (rule 3); nothing of a run is ever written under the committed reports/ except the main report.
ANSWER_ROOT = ROOT / "data" / "m2"
REPORTS_ROOT = ROOT / "reports"


def _inside(path: Path, root: Path) -> bool:
    try:
        return Path(path).resolve().is_relative_to(Path(root).resolve())
    except OSError:
        return False


def inside_answer_root(path: Path) -> bool:
    """True if `path` (resolved, symlinks followed) is inside ANSWER_ROOT."""
    return _inside(path, ANSWER_ROOT)


def output_refusal(out: Path, state: Path | None) -> str | None:
    """Why the records directory `out` or the guard state file cannot be used (None if they can):
    the records directory must be inside ANSWER_ROOT, and neither may be under REPORTS_ROOT.
    Checked before any stage runs and before any file is written."""
    for what, path in (("records directory", out), ("state file", state)):
        if path is not None and _inside(path, REPORTS_ROOT):
            return f"the {what} must never be under reports/ (records are not a report)"
    if not inside_answer_root(out):
        return "the records directory must be inside data/m2/ (gitignored; answer text)"
    return None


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
    stage.add_argument("--preflight", action="store_true",
                       help="one probe per model, Auto and the judge (paid, D11)")
    p.add_argument("--approve-preflight", action="store_true",
                   help="the user's own approval to send the paid preflight probes")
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
    if args.approve_preflight and not args.preflight:
        p.error("--approve-preflight is only for --preflight")
    if not args.dry_run and args.state is None:
        p.error("--state is required for a paid stage (the spending guard's state file)")
    args.stage = ("pilot" if args.pilot else "tune" if args.tune else "main" if args.main
                  else "preflight" if args.preflight else "dry-run")  # fmt: skip
    return args


def _dry_run(args: argparse.Namespace, cfg: dict) -> int:
    from ecoroute.m2 import harness as hs
    from ecoroute.m2 import replay as rp
    from ecoroute.m2 import report as rpt
    from ecoroute.m2.billing import SpendCapError, SpendGuard
    from ecoroute.m2.clients import AnthropicClient, OpenRouterClient

    cfg = hs.dry_run_config(cfg)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
    out = args.data_dir or ROOT / "data/m2/dryrun" / stamp
    why = output_refusal(out, args.state)
    if why:
        print(f"refused: {why}")
        return hs.EXIT_USAGE
    if args.state is not None:  # a dry-run pass must never land in a real stage's state file
        print("refused: --state is not allowed with --dry-run: the dry run only ever uses its "
              "own fresh state in its records directory")  # fmt: skip
        return hs.EXIT_USAGE
    state = out / "guard_state.json"
    if state.exists():
        print(f"refused: {state} already exists: a dry run starts from a fresh state")
        return hs.EXIT_USAGE
    try:  # no credit purchase in a dry run: no card fee
        guard = SpendGuard(args.max_usd, state, openrouter_fee_rate=0, openrouter_fee_min_usd=0)
    except SpendCapError as err:
        print(f"refused: {err}")
        return hs.EXIT_USAGE
    t_anth, t_or = hs.dry_run_transports()
    timeout = float(cfg["calls"]["timeout_s"])

    def harness(stage: str, items: list, where: Path, run_id: str) -> hs.Harness:
        return hs.Harness(
            cfg, stage, items, guard, where,
            anthropic=AnthropicClient(hs.DRY_RUN_KEY, timeout_s=timeout, transport=t_anth),
            openrouter=OpenRouterClient(hs.DRY_RUN_KEY, timeout_s=timeout, transport=t_or),
            sandbox=hs.DryRunSandbox(), workers=args.workers, fee_rate=0, fee_min_usd=0,
            run_id=run_id,
        )  # fmt: skip

    print("dry run: fake providers, no network, nothing billed")
    print("dry run, preflight (D11) on the fakes:")
    code = _run_preflight(args, cfg, guard, out / "preflight", AnthropicClient(
        hs.DRY_RUN_KEY, timeout_s=timeout, transport=t_anth), OpenRouterClient(
        hs.DRY_RUN_KEY, timeout_s=timeout, transport=t_or), dry_run=True)  # fmt: skip
    if code != hs.EXIT_OK:
        return code
    from ecoroute.m2 import preflight as pf

    if not guard.preflight_passed(pf.preflight_key(cfg, ROOT, args.config, dry_run=True)):
        print("refused: no passing preflight in the dry run's guard state")
        return hs.EXIT_REFUSED
    tune_items, items = rpt.dry_run_tuning_items(), hs.dry_run_items()
    print("dry run, tuning stage (synthetic tuning items, no Auto):")
    code = harness("tune", tune_items, out / "tune", "m2-dry-run-tune").run()
    if code != hs.EXIT_OK:
        return code
    print("dry run, answer stage (synthetic pilot-split items standing in for the test split):")
    code = harness("dry-run", items, out, "m2-dry-run").run()
    if code != hs.EXIT_OK:
        return code

    manifest = rpt.dry_run_manifest(tune_items + items)
    eco = rpt.DryRunEco(cfg)
    params = rpt.dry_run_tune(cfg, manifest, eco, out / "tune" / "records.jsonl", tune_items)
    params_path = out / "m2-fixed-router-DRY-RUN.yaml"  # never configs/: not tuned on real data
    rp.write_params(params, params_path)
    notes = [
        ("Stand-in router: the real decision code (Router.decide, clearance first) with synthetic "
        "predictions, not artifacts/router.pt."),
        (f"Fixed-router parameters: the real tuner on {len(tune_items)} synthetic tuning items "
        f"(chosen {params['chosen']}), written to {params_path.name} in the records directory, "
        "never to configs/."),
        ("Synthetic pilot-split items stand in for the test split: a test-split stage refuses "
        "until the run-day checks are done."),
    ]
    rep = rpt.report_from_run(
        cfg, out / "records.jsonl", items, manifest, eco, params, split="pilot",
        run_id="m2-dry-run", protocol_path=ROOT / cfg["protocol_doc"], dry_run=True,
        guard_summary=guard.summary(), judge_prices=hs.JUDGE_PRICES, notes=notes,
        guard_state=rpt.read_guard_state(state),
    )  # fmt: skip
    md, _ = rpt.write_report(rep, out, "report-DRY-RUN", REPORTS_ROOT)
    ep = rep["endpoints"]
    print(f"report (DRY RUN, not a result): {md}")
    print(f"dry-run verdict: chat {ep['chat']['outcome']}, code {ep['code']['outcome']}, overall "
          f"{rep['overall']} (fake providers bill $0, so the cost ratio is undefined)")  # fmt: skip
    print(f"dry run total billed ${guard.summary()['spent_usd']:.6f}")
    return hs.EXIT_OK


def _run_preflight(args: argparse.Namespace, cfg: dict, guard, out: Path, anthropic, openrouter,
                   *, dry_run: bool = False) -> int:  # fmt: skip
    """The five probes (ecoroute.m2.preflight) in `guard`, records under `out` (no text)."""
    from ecoroute.m2 import preflight as pf

    probes = pf.build_probes(cfg)
    key = pf.preflight_key(cfg, ROOT, args.config, probes, dry_run=dry_run)
    p = pf.plan(probes, *_fee_settings(cfg, dry_run))
    pf.print_plan(p, args.max_usd, guard.summary()["remaining_usd"])
    return pf.Preflight(cfg, guard, anthropic=anthropic, openrouter=openrouter, key=key,
                        records_path=out / "records.jsonl", dry_run=dry_run).run()  # fmt: skip


def _fee_settings(cfg: dict, dry_run: bool = False) -> tuple[float, float]:
    from ecoroute.m2.billing import OPENROUTER_CARD_FEE_MIN_USD

    if dry_run:  # no credit purchase in a dry run: no card fee
        return 0.0, 0.0
    return float(cfg["systems"]["openrouter_auto"]["card_fee"]), OPENROUTER_CARD_FEE_MIN_USD


def _preflight_stage(args: argparse.Namespace, cfg: dict, out: Path,
                     environ: Mapping[str, str]) -> int:  # fmt: skip
    """--preflight: print the plan, then send only with --approve-preflight (D11)."""
    from ecoroute.m2 import harness as hs
    from ecoroute.m2 import preflight as pf
    from ecoroute.m2.billing import SpendCapError, SpendGuard
    from ecoroute.m2.clients import AnthropicClient, OpenRouterClient

    probes = pf.build_probes(cfg)
    p = pf.plan(probes, *_fee_settings(cfg))
    pf.print_plan(p, args.max_usd, None)
    if p["largest_reservation_usd"] > args.max_usd:
        print("refused: the cap is below the largest single reservation (estimate, worst case)")
        return hs.EXIT_REFUSED
    if p["smallest_workable_cap_usd"] > args.max_usd:
        print("note: the cap is below the smallest workable cap; the guard stops the preflight "
              "at the cap if it is reached")  # fmt: skip
    if not args.approve_preflight:
        print("refused: the preflight is paid and needs the user's own approval: run it again "
              "with --approve-preflight (nothing was sent)")  # fmt: skip
        return hs.EXIT_REFUSED
    names = ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY")
    missing = [k for k in names if not environ.get(k)]
    if missing:
        print(f"refused: set {' and '.join(missing)} (values are never printed)")
        return hs.EXIT_REFUSED
    try:
        guard = SpendGuard(args.max_usd, args.state, openrouter_fee_rate=_fee_settings(cfg)[0])
    except SpendCapError as err:
        print(f"refused: {err}")
        return hs.EXIT_USAGE
    remaining = guard.summary()["remaining_usd"]
    print(f"remaining in this state: ${remaining:.4f}")
    if p["largest_reservation_usd"] > remaining:
        print("refused: the remaining cap is below the largest single reservation")
        return hs.EXIT_REFUSED
    timeout = float(cfg["calls"]["timeout_s"])
    return pf.Preflight(
        cfg, guard, key=pf.preflight_key(cfg, ROOT, args.config, probes),
        anthropic=AnthropicClient(environ[names[0]], timeout_s=timeout),
        openrouter=OpenRouterClient(environ[names[1]], timeout_s=timeout),
        records_path=out / "records.jsonl",
    ).run()  # fmt: skip


def _main_prerequisites(cfg: dict) -> list[str]:
    """What the main stage's report needs, checked before any call: the tuned fixed router and
    the frozen artifact with its pre-registered sha256."""
    from ecoroute.m2 import replay as rp

    out = []
    params = ROOT / cfg["systems"]["fixed_router"]["tuned_params"]
    if not params.is_file():
        out.append(f"{cfg['systems']['fixed_router']['tuned_params']} is missing (run the tuner "
                   "on the tuning split first)")  # fmt: skip
    u = cfg["systems"]["unchanged_router"]
    art = ROOT / u["artifact"]
    if not art.is_file():
        out.append(f"{u['artifact']} is missing")
    elif rp.sha256_file(art) != u["artifact_sha256"]:
        out.append(f"{u['artifact']}: sha256 differs from the pre-registered one")
    return out


def _main_report(cfg: dict, run: str, out: Path, items: list, manifest: dict, guard,
                 state: Path) -> int:
    """The main stage's report. `state` is the stage's spending-guard state file: its settled
    entries give the billed cost of an attempt the records leave without one (e.g. a
    200-with-error settled from the OpenRouter generation lookup), so it is not unconfirmed."""
    from ecoroute.m2 import harness as hs
    from ecoroute.m2 import replay as rp
    from ecoroute.m2 import report as rpt

    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # no download: the encoder must be cached
    try:
        eco = rp.load_unchanged(cfg, ROOT)
        params = rp.load_params(ROOT / cfg["systems"]["fixed_router"]["tuned_params"])
        rep = rpt.report_from_run(
            cfg, out / "records.jsonl", items, manifest, eco, params, split="test",
            run_id=f"m2-{run}", protocol_path=ROOT / cfg["protocol_doc"],
            guard_summary=guard.summary(), judge_prices=hs.JUDGE_PRICES,
            guard_state=rpt.read_guard_state(state),
        )  # fmt: skip
        date = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        md, js = rpt.write_report(rep, ROOT / cfg["paths"]["reports"], f"{run}-{date}",
                                  ROOT / "reports")  # fmt: skip
    except (rpt.ReportError, rp.ReplayError, OSError) as err:
        print(f"calls done; report not written: {type(err).__name__}: {err}")
        return 1
    print(f"report: {md.relative_to(ROOT)} and {js.name}")
    print(f"verdict: chat {rep['endpoints']['chat']['outcome']}, code "
          f"{rep['endpoints']['code']['outcome']}, overall {rep['overall']}")  # fmt: skip
    return hs.EXIT_OK


def main(argv: list[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    args = parse_args(argv)
    environ = os.environ if environ is None else environ
    from ecoroute.m2 import harness as hs
    from ecoroute.m2 import preflight as pf
    from ecoroute.m2.billing import SpendCapError, SpendGuard
    from ecoroute.m2.clients import AnthropicClient, OpenRouterClient
    from ecoroute.m2.schema import PREFLIGHT_BLOCKER, load_config

    cfg = load_config(args.config)
    stage = args.stage
    if stage == "dry-run":
        return _dry_run(args, cfg)

    run = stage if stage != "main" else f"main-{args.size}"
    out = args.data_dir or ROOT / cfg["paths"]["answers"] / run
    why = output_refusal(out, args.state)  # answer text never leaves the gitignored data/m2/
    if why:
        print(f"refused: {why}")
        return hs.EXIT_USAGE
    if pf.dry_run_in_state(args.state):
        print(f"refused: {args.state} holds a dry-run preflight record: a real stage never uses "
              "a dry run's state")  # fmt: skip
        return hs.EXIT_USAGE
    blockers = hs.stage_blockers(cfg, stage, args.size)
    if stage in cfg["preflight"]["required_for"] and pf.passed_in_state(
            args.state, pf.current_key(cfg, ROOT, args.config)):  # fmt: skip
        # D11: this stage's own --state holds a passing preflight for the current key
        blockers = [b for b in blockers if b != PREFLIGHT_BLOCKER]
    if blockers:
        print(f"refused: {stage} is blocked ({len(blockers)}):")
        for b in blockers:
            print(f"  - {b}")
        return hs.EXIT_REFUSED
    if stage == "preflight":
        return _preflight_stage(args, cfg, out, environ)
    if stage == "main":
        missing = _main_prerequisites(cfg)
        if missing:
            print(f"refused: the main stage's report needs ({len(missing)}):")
            for m in missing:
                print(f"  - {m}")
            return hs.EXIT_REFUSED
    from ecoroute.m2.datasets import load_manifests

    manifest = load_manifests(cfg, ROOT)  # the chat split and the code split (D13, D17)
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
    code = h.run()
    if stage == "main" and code == hs.EXIT_OK:
        return _main_report(cfg, run, out, items, manifest, guard, args.state)
    return code


if __name__ == "__main__":
    sys.exit(main())
