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
