"""Figure 10, `natural_rho`: the uncontrolled plant, rho_ext +5 cents at 20 s, 300 s
(_natural.py; validation/validate_plant_natural.py `run_case("rho5c")`; the 2016 line = the
step-4c record; the black line = the stored run of the 2016 study,
reference/arda2016_simulink_runs.csv, in place of the markers since 2026-11-28)."""

import _natural


def main():
    # the channel legends in one row: below the lines in panel (b), in the band between the
    # two superheated lengths in panel (f)
    _natural.six_panels(
        "rho5c",
        "natural_rho",
        pair_b=dict(loc="lower right", ncol=2),
        pair_f=dict(loc="center right", bbox_to_anchor=(1.0, 0.845), ncol=2),
    )


if __name__ == "__main__":
    main()
