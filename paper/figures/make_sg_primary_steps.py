"""Figure 8, `sg_primary_steps`: the isolated SG, T_Pi +3 K and m_P +1 % at 20 s, 300 s
(_sg_steps.py; validation/validate_components_dca_us460.py `run_sg`)."""

import _sg_steps


def main():
    _sg_steps.draw(("T_Pi +3 K, follow", "m_P +1 %, follow"), "sg_primary_steps")


if __name__ == "__main__":
    main()
