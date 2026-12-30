"""Milestone 2 human check of the judge: blind export, then import of the user's grades.

    python scripts/m2_human_check.py export --items data/m2/judge/blind_items.jsonl
    (open data/m2/human/human_check.html, grade the 40 answers, save grades.csv)
    python scripts/m2_human_check.py import --outcomes data/m2/judge/outcomes.jsonl

`--items` is the judge's blind item file (ecoroute.m2.grading.write_blind_items): blind ids,
user messages and masked answers, no system or model name. `--outcomes` is the judge's outcome
file (write_outcomes). The output folder defaults to paths.human in configs/m2.yaml
(data/m2/human/, gitignored); a folder inside the repository but outside data/m2/ is refused,
since the export holds prompt and answer text. Only counts and agreement numbers are printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ecoroute.m2.grading import read_blind_items, read_outcomes
from ecoroute.m2.human_check import export_human_check, import_human_grades
from ecoroute.m2.schema import load_config

ROOT = Path(__file__).resolve().parent.parent


def _out_dir(arg: str | None, cfg: dict) -> Path:
    out = Path(arg) if arg else ROOT / cfg["paths"]["human"]
    out = out.resolve()
    private = (ROOT / "data" / "m2").resolve()
    if out.is_relative_to(ROOT) and not out.is_relative_to(private):
        raise SystemExit(f"refused: {out} is inside the repository but not under data/m2/")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(ROOT / "configs" / "m2.yaml"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="write the blind page and grades.csv")
    ex.add_argument("--items", required=True, help="judge blind items (JSONL)")
    ex.add_argument("--out", default=None, help="output folder (default: paths.human)")
    im = sub.add_parser("import", help="read grades.csv and compare with the judge")
    im.add_argument("--outcomes", required=True, help="judge outcomes (JSONL)")
    im.add_argument("--out", default=None, help="folder of the export (default: paths.human)")
    im.add_argument("--grades", default=None, help="grades CSV (default: <out>/grades.csv)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    out = _out_dir(args.out, cfg)
    if args.cmd == "export":
        j = cfg["judge"]
        res = export_human_check(
            read_blind_items(args.items), out, j["human_check_items"], cfg["seed"], j["prompt"]
        )
        print(f"exported {res['exported']} blind answers to {res['html']}")
        print(f"grade them, then save {res['csv']} and run the import subcommand")
        return 0
    res = import_human_grades(out, read_outcomes(args.outcomes), args.grades)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
