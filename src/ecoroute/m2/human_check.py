"""Milestone 2 human check of the judge (docs/m2-protocol.md, section 6).

export_human_check() picks `n` (40) blind chat answers in a seeded order and writes, under
data/m2/human/ (gitignored, it holds prompt and answer text):
- human_check.html: a local page (no network, no external resource) showing each user message
  and answer, with a 1-10 box per answer and a button that downloads grades.csv;
- grades.csv: the same ids with an empty grade column, for grading in a spreadsheet instead;
- human_key.json: human id -> blind id. A blind id says nothing about the system, so the export
  contains no system or model name at all (the system mapping is never read here).

import_human_grades() reads the filled-in grades.csv, stores them (human_grades.json) and
compares them with the judge's scores of the same answers: Spearman correlation and mean
absolute difference, on the 1-10 scale and on q = (s - 1) / 9.

Nothing here logs prompt or answer text (rule 3).
"""

from __future__ import annotations

import csv
import html
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from ecoroute.m2.grading import BlindItem, JudgeOutcome, mask_names

HTML_FILE = "human_check.html"
CSV_FILE = "grades.csv"
KEY_FILE = "human_key.json"
GRADES_FILE = "human_grades.json"
AGREEMENT_FILE = "agreement.json"
# The human sample gets its own stream of the pre-registered seed, so it does not repeat the
# judge order: numpy default_rng([seed, HUMAN_STREAM]).
HUMAN_STREAM = 40
SCALE = (1, 10)


def select_human_items(items: Sequence[BlindItem], n: int, seed: int) -> list[BlindItem]:
    """`n` items in a seeded shuffled order (all of them if fewer than n)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    perm = np.random.default_rng([seed, HUMAN_STREAM]).permutation(len(items))
    return [items[int(i)] for i in perm[:n]]


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy"
 content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Blind grading check</title>
<style>
body{{font-family:sans-serif;max-width:60em;margin:2em auto;padding:0 1em}}
section{{border-top:1px solid #999;padding:1em 0}}
pre{{white-space:pre-wrap;background:#f4f4f4;padding:.6em}}
</style></head><body>
<h1>Blind grading check ({n} answers)</h1>
<p>Grade each answer from 1 to 10 with the rubric below, for the user who sent the message.
You do not know who or what wrote the answers. Then press "Download grades.csv" and save it
as {csv} in this folder (or fill in {csv} directly).</p>
<pre>{rubric}</pre>
{sections}
<p><button type="button" onclick="dl()">Download grades.csv</button></p>
<script>
function dl(){{
  var rows=["human_id,grade"];
  document.querySelectorAll("input[data-id]").forEach(function(e){{
    rows.push(e.dataset.id+","+e.value.trim());
  }});
  var a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([rows.join("\\n")+"\\n"],{{type:"text/csv"}}));
  a.download="{csv}";a.click();
}}
</script></body></html>
"""

_SECTION = """<section id="{hid}"><h2>{hid}</h2>
<h3>User message</h3><pre>{prompt}</pre>
<h3>Answer</h3><pre>{answer}</pre>
<label>Grade (1-10): <input type="number" min="1" max="10" step="1" data-id="{hid}"></label>
</section>"""


def _rubric(template: str) -> str:
    """The rubric part of the judge prompt (the same scale the judge uses)."""
    start = template.find("Rubric")
    end = template.find("Reply with JSON")
    return template[start:end].strip() if start >= 0 and end > start else ""


def export_human_check(
    items: Sequence[BlindItem], out_dir: str | Path, n: int, seed: int, judge_prompt: str = ""
) -> dict:
    """Write the page, the CSV template and the key. Returns counts and paths (no text)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chosen = select_human_items(items, n, seed)
    width = max(2, len(str(len(chosen))))
    key = {}
    sections = []
    for i, it in enumerate(chosen, start=1):
        hid = f"h{i:0{width}d}"
        key[hid] = it.blind_id
        sections.append(_SECTION.format(hid=hid, prompt=html.escape(it.prompt),
                                        answer=html.escape(mask_names(it.answer))))  # fmt: skip
    page = _PAGE.format(n=len(chosen), csv=CSV_FILE, rubric=html.escape(_rubric(judge_prompt)),
                        sections="\n".join(sections))  # fmt: skip
    (out / HTML_FILE).write_text(page, encoding="utf-8")
    with (out / CSV_FILE).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["human_id", "grade"])
        for hid in key:
            w.writerow([hid, ""])
    (out / KEY_FILE).write_text(json.dumps({"seed": seed, "stream": HUMAN_STREAM, "key": key},
                                           indent=1), encoding="utf-8")  # fmt: skip
    return {"exported": len(chosen), "html": str(out / HTML_FILE), "csv": str(out / CSV_FILE),
            "key": str(out / KEY_FILE)}  # fmt: skip


def read_grades(path: str | Path, ids: Iterable[str]) -> dict[str, int | None]:
    """human id -> grade (None if left blank). Unknown ids, repeats and grades outside 1-10 are
    errors, so a typo cannot silently become a grade."""
    known = set(ids)
    grades: dict[str, int | None] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            hid = (row.get("human_id") or "").strip()
            raw = (row.get("grade") or "").strip()
            if hid not in known:
                raise ValueError(f"grades: unknown human id {hid!r}")
            if hid in grades:
                raise ValueError(f"grades: {hid} appears twice")
            if raw == "":
                grades[hid] = None
                continue
            try:
                g = float(raw)
            except ValueError:
                raise ValueError(f"grades: {hid} has a grade that is not a number") from None
            if not g.is_integer() or not SCALE[0] <= g <= SCALE[1]:
                raise ValueError(f"grades: {hid} must be an integer from 1 to 10")
            grades[hid] = int(g)
    for hid in known - set(grades):
        grades[hid] = None
    return grades


def agreement(human: Mapping[str, int | None], judge: Mapping[str, int | None]) -> dict:
    """Agreement on the answers both graded. `human` and `judge` map the same ids to a 1-10 score
    (None = not graded). Counts of what was left out are reported, not hidden."""
    ids = sorted(human)
    both = [i for i in ids if human[i] is not None and judge.get(i) is not None]
    pairs = [(human[i], judge[i]) for i in both]
    h = np.array([p[0] for p in pairs], dtype=float)
    j = np.array([p[1] for p in pairs], dtype=float)
    rho = None
    if len(pairs) >= 3 and np.ptp(h) > 0 and np.ptp(j) > 0:
        r = float(spearmanr(h, j)[0])
        rho = r if math.isfinite(r) else None
    mad = float(np.mean(np.abs(h - j))) if pairs else None
    return {
        "exported": len(ids),
        "human_graded": sum(1 for i in ids if human[i] is not None),
        "human_blank": sum(1 for i in ids if human[i] is None),
        "judge_ungraded": sum(1 for i in ids if human[i] is not None and judge.get(i) is None),
        "pairs": len(pairs),
        "spearman": rho,
        "mean_abs_diff": mad,
        "mean_abs_diff_q": None if mad is None else mad / (SCALE[1] - SCALE[0]),
        "scale": list(SCALE),
    }


def import_human_grades(
    out_dir: str | Path, outcomes: Iterable[JudgeOutcome], grades_csv: str | Path | None = None
) -> dict:
    """Read grades.csv, store the grades and the agreement in `out_dir`, return the agreement."""
    out = Path(out_dir)
    key = json.loads((out / KEY_FILE).read_text(encoding="utf-8"))["key"]
    grades = read_grades(grades_csv or out / CSV_FILE, key)
    by_blind = {o.blind_id: o.raw_score if o.status == "graded" else None for o in outcomes}
    missing = [b for b in key.values() if b not in by_blind]
    if missing:
        raise ValueError(f"{len(missing)} exported answers have no judge outcome")
    judge = {hid: by_blind[b] for hid, b in key.items()}
    result = agreement(grades, judge)
    stored = {hid: {"blind_id": key[hid], "human": grades[hid], "judge": judge[hid]}
              for hid in key}  # fmt: skip
    (out / GRADES_FILE).write_text(json.dumps(stored, indent=1), encoding="utf-8")
    (out / AGREEMENT_FILE).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result
