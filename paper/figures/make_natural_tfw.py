"""Figure S1, `natural_tfw`: the uncontrolled plant, T_Si +15 deg F (8.33 K) at 20 s, 300 s
(_natural.py; validation/validate_plant_natural.py `run_case("tsi")`; the black line = the
stored run of the 2016 study, reference/arda2016_simulink_runs.csv). The step is the step of
that stored run since 2026-11-28 (the user's Q37 (b)); until then it was the 7.425 K that the
2016 paper prints. The six panels of the reactivity and valve steps; until 2026-11-28 the case
had the left column of `natural_tfw_heater` with three panels (the user's Q35 (a), DECISIONS
2026-11-28, later (5))."""

import _natural


def main():
    # the legend in panel (d), in the band between the stored run and the three variants;
    # the channel legend of panel (b) in one row, above the lines
    _natural.six_panels(
        "tsi",
        "natural_tfw",
        legend_panel=3,
        legend=dict(loc="center right", bbox_to_anchor=(1.0, 0.28)),
        pair_b=dict(loc="upper right", ncol=2),
    )


if __name__ == "__main__":
    main()
