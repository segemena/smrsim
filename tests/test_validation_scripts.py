"""Audit C8 (2026-09-03): the ten validation scripts are library-free report generators that
nothing exercised end to end except the seven the MATLAB regressions call. Two guards:
(i) every script imports and exposes `compute()` / `main()` (fast; catches API drift at
import time: a renamed preset, a removed helper); (ii) the three scripts the regressions do
not call (`validate_plant_full`, `validate_plant_dca`, `validate_plant_us460`) run their
`compute()` sections with plotting off under the `slow` marker (minutes each: ladders,
eigenstructure, the H-R3 design-flow rows) -- the CI `slow` job's guard that the report
scripts still run against the current package."""

import importlib

import pytest

SCRIPTS = [
    "validate_core",
    "validate_pressurizer",
    "validate_sg_matlab",
    "validate_sg_steady",
    "validate_sg_full",
    "validate_plant_matlab",
    "validate_plant_steady",
    "validate_plant_full",
    "validate_plant_dca",
    "validate_plant_us460",
    "validate_plant_natural",
    "validate_plant_secondary",
    "validate_plant_stored_runs",
]
NEEDS_XSTEAM = {"validate_plant_matlab", "validate_pressurizer"}  # the 2016 code's steam table
NOT_IN_REGRESSIONS = ["validate_plant_full", "validate_plant_dca", "validate_plant_us460"]


def _load(name):
    if name in NEEDS_XSTEAM:
        pytest.importorskip("pyXSteam", reason="pyXSteam (dev extra): the 2016 code's steam table")
    return importlib.import_module(f"validation.{name}")


@pytest.mark.parametrize("name", SCRIPTS)
def test_script_imports_and_exposes_compute_and_main(name):
    mod = _load(name)
    assert callable(mod.compute) and callable(mod.main)


@pytest.mark.slow
@pytest.mark.parametrize("name", NOT_IN_REGRESSIONS)
def test_script_compute_runs_to_completion(name):
    """The whole `compute()` of a report script the regressions do not cover, plotting off.
    A non-empty result dict is the pass criterion; its numbers are pinned elsewhere
    (tests/test_plant_dca.py, test_plant_us460.py, test_plant_transients.py) or are report
    only (the H-R3 rows, D35 pending)."""
    res = _load(name).compute()
    assert isinstance(res, dict) and len(res) > 0
