"""Regenerate every paper figure: runs each make_<name>.py in this folder (paper1/figures/).

Usage (from the repo root): python paper1/figures/make_all.py
Each make_<name>.py imports its scenario from validation/validate_*.py and writes <name>.pdf
beside itself; the .pdf files are tracked (the manuscript builds without running this).
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = (  # FIGURE_PLAN.md order (figures 4-13); anything else runs after, sorted. The three
    # control figures (15, 17, 18) left paper 1 on 2026-11-20: paper2/figures/
    "sg_profile",
    "flow_ladder",
    "core_rod_step",
    "pzr_disturbances",
    "sg_primary_steps",
    "sg_secondary_steps",
    "natural_rho",
    "natural_valve",
    "natural_tfw",
    "natural_heater",
    "dysn_ramps",
)


def main() -> int:
    sys.path.insert(0, str(HERE))  # the scripts import style.py and the shared _<x>.py
    found = {p.stem[5:]: p for p in HERE.glob("make_*.py") if p.name != "make_all.py"}
    scripts = [found.pop(n) for n in ORDER if n in found] + sorted(found.values())
    if not scripts:
        print("no make_<name>.py scripts yet")
        return 0
    for script in scripts:
        print(f"-- {script.name}")
        runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
