"""Unit conversions used to translate the 2016 MATLAB scripts (US customary) to SI."""

LB_TO_KG = 0.45359237
FT_TO_M = 0.3048
FT3_TO_M3 = FT_TO_M**3
BTU_TO_J = 1055.05585
PSI_TO_PA = 6894.757
LB_FT3_TO_KG_M3 = LB_TO_KG / FT3_TO_M3  # 16.0185
BTU_LB_F_TO_J_KG_K = BTU_TO_J / LB_TO_KG * 1.8  # 4186.8
FT_LBF_TO_J = 1.3558179
BTU_LB_TO_J_KG = BTU_TO_J / LB_TO_KG  # 2326.0
FT3_LB_TO_M3_KG = FT3_TO_M3 / LB_TO_KG  # 0.062428
FT_LBF_LB_R_TO_J_KG_K = FT_LBF_TO_J / LB_TO_KG * 1.8  # gas constant ft*lbf/(lb*R) -> J/(kg*K)


def F_to_C(tf):
    return (tf - 32.0) / 1.8


def C_to_F(tc):
    return tc * 1.8 + 32.0
