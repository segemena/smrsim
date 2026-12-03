"""Figure 9, `sg_secondary_steps`: the isolated SG, T_Si +1.5 K and C_L +10 / -10 % at 20 s,
300 s, with the superheat (_sg_steps.py; validation/validate_components_dca_us460.py
`run_sg`)."""

import _sg_steps


def main():
    _sg_steps.draw(
        ("T_Si +1.5 K, follow", "C_L +10 %, follow", "C_L -10 %, follow"),
        "sg_secondary_steps",
        superheat=True,
    )


if __name__ == "__main__":
    main()
