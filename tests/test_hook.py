"""The Claude Code hook's one-line summary labels its saving as an estimate (no network)."""

import importlib.util
from pathlib import Path

HOOK = Path(__file__).resolve().parent.parent / "integrations" / "claude-code" / "ecoroute_hook.py"


def _hook():
    spec = importlib.util.spec_from_file_location("ecoroute_hook", HOOK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_summary_labels_the_saving_as_an_estimate():
    d = {
        "model": "cheap",
        "difficulty": 0.1,
        "candidates": [
            {"name": "cheap", "allowed": True, "cost_usd": 0.25},
            {"name": "pricey", "allowed": True, "cost_usd": 1.0},
            {"name": "blocked", "allowed": False, "cost_usd": 9.0},
        ],
    }
    assert _hook().summary(d) == (
        "EcoRoute: cheap (easy, est. 75% cheaper than pricey, typed prompt only, list prices)"
    )


def test_summary_without_a_pricier_model_claims_nothing():
    d = {"model": "only", "candidates": [{"name": "only", "allowed": True, "cost_usd": 1.0}]}
    assert _hook().summary(d) == "EcoRoute: only"
