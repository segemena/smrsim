"""Figure 11, `natural_valve`: the uncontrolled plant, C_L +5 % at 20 s, 300 s (_natural.py;
validation/validate_plant_natural.py `run_case("cl5")`). PNE 2016 Table 5 prints no end state
for this case; the black line = the stored run of the 2016 study
(reference/arda2016_simulink_runs.csv), in place of the open markers since 2026-11-28."""

import _natural


def main():
    # panel (a) has a line through every free place; panel (d) is free above its lines
    _natural.six_panels("cl5", "natural_valve", legend_panel=3, legend=dict(loc="upper right"))


if __name__ == "__main__":
    main()
