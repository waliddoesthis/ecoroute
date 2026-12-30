import importlib.util
import re
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "draw_decision", Path(__file__).parent.parent / "scripts" / "draw_decision.py"
)
draw_decision = importlib.util.module_from_spec(spec)
spec.loader.exec_module(draw_decision)


def _rec():
    cand = {"allowed": True, "qualifies": True, "p_success": 0.9}
    return {
        "prompt": "2+2?",
        "profile": "balanced",
        "level": "internal",
        "tau": 0.85,
        "model": "cheap",
        "difficulty": 0.1,
        "difficulty_label": "easy",
        "anchors": {},
        "graph": {"skills": [["math", 1.0]], "levels": {"easy": 1.0}, "edges": {}},
        "candidates": [
            {**cand, "name": "cheap", "cost_usd": 0.001},
            {**cand, "name": "pricey", "cost_usd": 0.01},
        ],
        "steps": [
            "Chose cheap: cheapest qualifying model. "
            + "90% cheaper than the priciest allowed model, pricey."
        ],
    }


def test_figure_has_no_saving_percentage():
    svg = draw_decision.draw(_rec(), [])
    assert "Estimated to cost less than pricey for this request, at list prices." in svg
    assert (
        "Estimated to cost less than the priciest allowed model, pricey, "
        "for this request, at list prices.</desc>"
    ) in svg
    assert not re.search(r"\d+% (cheaper|less)", svg)


def _fallback_rec():
    """The chosen model does not reach tau: why() shows the router's long last step."""
    rec = _rec()
    rec["candidates"] = [{**c, "qualifies": False} for c in rec["candidates"]]
    rec["model"] = "pricey"
    rec["steps"] = [
        (
            "No allowed model reaches tau, so pricey was chosen as the most likely to succeed "
            "(P=0.80, $0.0100). Cost basis: 1,200 input tokens counted, 700 output tokens "
            "estimated from the model's average answer length, cache cold, no cached prefix "
            "within the provider's cache time to live. Baseline: the same request sent to "
            "cheap, an estimate at list prices, not a measured saving."
        )
    ]
    return rec


def test_why_keeps_the_whole_baseline():
    rec = _fallback_rec()
    lines = draw_decision.why(rec)
    assert " ".join(lines) == rec["steps"][-1]
    assert all(len(line) <= draw_decision.WHY_WIDTH for line in lines)
    assert len(lines) > 2


def test_long_why_fits_the_figure():
    rec = _fallback_rec()
    svg = draw_decision.draw(rec, [])
    assert "not a measured saving.</text>" in svg
    height = int(re.search(r'<svg [^>]*height="(\d+)"', svg).group(1))
    ys = [float(y) for y in re.findall(r'<text class="t2" x="92.0" y="([\d.]+)"', svg)]
    assert len(ys) == len(draw_decision.why(rec))
    assert max(ys) < height - 8


def test_short_why_keeps_the_figure_size():
    svg = draw_decision.draw(_rec(), [])
    w, h = draw_decision.W, draw_decision.H
    assert f'height="{h}" viewBox="0 0 {w} {h}"' in svg
