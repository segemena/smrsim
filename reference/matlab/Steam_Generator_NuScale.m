clc
clear
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% NuScale Steam Generator Analysis %%
% Steam Cycle             - Slightly Superheated
% Turbine Inlet Cond.     - 3.1 MPa / 264 C (450 psia / 507 F)
% Turbine Type            - 3600 rpm, single pressure
% Steam Flow              - 71.3 kg/s (565,723 lbm/hr)
% Feedwater Temperature   - 149 C (300 F)
% tube outside diameter   - 16 mm (0.625 in)
% tube wall thickness     - 0.9 mm (0.035 in)
% # of tubes in HCSG      - 1012
% tube transverse pitch r - 1.8
% tube vertical pitch  r  - 1.5

% Primary coolant conditions
% at steam generator inlet      - 556 F
% at steam generator outlet     - 474 F
% coolant flow                  - 1561.5 lbm/s
% pressure                      - 1850 psia
%% Checking heat balance between primary and secondary
% Heat given by primary coolant
G_p = 1561.5; % lbm/s
P_p = 1850; % psia
T_p7 = 556; % F
T_p1 = 473.9; % F
h_p7 = XSteamUS('h_pT',P_p-50,T_p7); % Btu/lbm
h_p1 = XSteamUS('h_pT',P_p-50,T_p1);
Q_p = G_p*(h_p7 - h_p1)*3600/3412

% Heat picked up by secondary coolant
G_7 = 565723/3600; % lbm/s
P_s = 450; % psia
T_7 = 507; % F
T_1 = 300; % F
h_7 = XSteamUS('h_pT',P_s,T_7); % Btu/lbm
h_1 = XSteamUS('h_pT',P_s,T_1);
Q_s = G_7*(h_7 - h_1)*3600/3412
%%
% At steady-state full power condition
G_6 = G_7;
G_5 = G_6;
G_4 = G_5;
G_3 = G_4;
G_2 = G_3;
G_1 = G_2;

T_3 = XSteamUS('Tsat_p',P_s); % saturation temp. at
h_3 = XSteamUS('hL_p',P_s); % saturated liquid enthalpy at 

T_4 = T_3;
T_5 = T_3; % saturation temp. at 458 psia
h_5 = XSteamUS('hV_p',P_s); % steam enthalpy at 458 psia and T_5

%% Tp3 - Primary Coolant Temperature at section 3
Q_2 = -(h_1 - h_3)*G_1; % from Equation 1
Q_p2 = Q_2; % from Equation 6
% if average temperature of primary coolant in subcooled section 480 F
c_p2= XSteamUS('Cp_pt',P_p-50,480);

T_p3 = Q_p2/(c_p2*G_p) + T_p1

%% Tp5 - Primary Coolant Temperature at section 5
Q_4 = -(h_3 -h_5)*G_3; % from Equation 4
Q_p4 = Q_4; % from Equation 7
% if average temperature of primary coolant in boiling section 520 F
c_p4= XSteamUS('Cp_pt',P_p-50,533);

T_p5 = Q_p4/(c_p4*G_p) + T_p3

%% Tp7 - Primary Coolant Temperature at section 7
Q_6 = -(h_5 -h_7)*G_5; % from Equation 5
Q_p6 = Q_6; % from Equation 7
% if average temperature of primary coolant in superheated section 555 F
c_p6= XSteamUS('Cp_pt',P_p-50,555);

T_p7_cal = Q_p6/(c_p6*G_p) + T_p5

%%
T_p2 = (T_p1 + T_p3)/ 2
%T_p4 = (T_p3 + T_p5)/ 2
%T_p6 = (T_p5 + T_p7_cal)/ 2

% calculation of lenghts
%b = [73; 0; 0];
%A = [1 1 1; T_p3-T_p4 T_p3-T_p2 0; 0 T_p5-T_p6 T_p5-T_p4];
%x = inv(A)*b;
L_13 = 9.5 % subcooled section length (ft)
L_35 = 58 % boiling section lenght (ft)
L_57 = 5.5 % superheated secttion length (ft)

T_p4 = (T_p3*(L_13+L_35) - T_p2*L_35)/L_13
T_p6 = (T_p5*(L_35+L_57) - T_p4*L_57)/L_35

%% SUBCOOLED REGION
%% Heat Transfer from Primary Coolant to Tube Outer Surface, Subcooled
do = 0.625; % tube outside diameter (in)
St = do*1.8; % transverse pitch (in)
Sl = do*1.5; % longitudinal pitch (in)
N = 1012;
G_pc = G_p/N; % primary flow rate per channel (lbm/s)
de = 4*((St*Sl - pi*(do/2)^2) / (pi*do));%equivalent hydraulic diameter (in)
rho_p2 = XSteamUS('rho_pT',P_p-50,T_p2); % density of water (lbm/ft^3)
A_pc = St*Sl - pi*(do/2)^2; % primary coolant flow area per channel (in^2)
V_pc2 = L_13*A_pc*(1/12)^2; % primary coolant volume per channel (ft^3)
m_p2 = V_pc2*rho_p2; % primary coolant mass per channel (lbm)
v_p2 = (G_pc*L_13)/m_p2; % primary coolant velocity (ft/s)
v_mp2 = (St/(St-do))*v_p2; % primary coolant max velocity (ft/s)
mu_p2 = XSteamUS('my_pT',P_p-50,T_p2); % viscosity of water (lbm.hr-ft)
k_p2 = 0.364051; % thermal conductivity of water(Btu/hr-ft-F) 
Re_p2 = (do*v_mp2*rho_p2/mu_p2)*(1/12)*3600; % Reynolds number
Pr_p2 = c_p2*mu_p2/k_p2; % Prandtl number
Nu_p2 = 0.021*Re_p2^0.84*Pr_p2^0.36; % Nusselt number
H1 = (Nu_p2*k_p2/do)*12; % heat transfer coefficient (Btu/hr-ft^2-F)
A_ph2 = (pi*do*L_13)/12; % heat transfer area per tube (ft^2)
A_pht2 = N*A_ph2; % total heat transfer area (ft^2)

T_p2
T_m2o = T_p2 - (Q_p2/(H1*A_pht2))*3600 % tube metal outside temp (F)

%% Heat Transfer from Tube Outer Surface to Tube Inner Surface, Subcooled
% evaluate thermal conductivity of inconel at 450 F
k_t2 = 110.75/12; % thermal conductivity of Inconel 690 at 450 F
di = 0.555; % tube inner diameter (in)
t = 0.035; % tube thickness (in)
R2 = (1/(2*pi*k_t2*L_13))*log((di/2 + t)/(di/2)); % thermal resistance (Btu/lbm-F)^-1
H2 = 1/(R2*A_ph2); % heat transfer coefficient (Btu/hr-ft^2-F)

T_m2i = T_m2o - (Q_p2/(H2*A_pht2))*3600 % tube metal inside temp (F)

%% Heat Transfer from Tube Inner Surface to Secondary Coolant, Subcooled
dc = 8; % coil diameter (in)
G_s = 565723 /3600; % secondary coolant flow (lbm/s)
G_st = G_s/N; % secondary coolant flow per tube (lbm/s)
rho_s13 = XSteamUS('rho_pT',P_s,380); % density of water(lbm/ft^3) 
A_st = pi*(di/2)^2*(1/12)^2; % secondary coolant flow are per tube (ft^2)
V_st13 = L_13*(A_st); % secondary coolant volume per tube (ft^3)
m_s13 = V_st13*rho_s13; % secondary coolant mass per tube (lbm)
v_s13 = (G_st*L_13)/m_s13; % secondary coolant velocity (ft/s)
mu_s13 = XSteamUS('my_pT',P_s,380); % viscosity of water (lbm.hr-ft)
k_s13 = 0.38; % thermal conductivity of water(Btu/hr-ft-F)
c_s13 = XSteamUS('Cp_pt',P_s, 380); % specific heat of water (Btu/lbm-F)
Re_s13 = (di*v_s13*rho_s13/mu_s13)*(1/12)*3600; % Reynolds number
Pr_s13 = c_s13*mu_s13/k_s13; % Prandtl number
Nu_s13 = 0.023*Re_s13^0.8*Pr_s13^0.4
H3 = (Nu_s13*k_s13/di)*12; %heat transfer coefficient (Btu/hr-ft^2-F)
A_sh13 = (pi*di*L_13)/12; % heat transfer area per tube (ft^2)
A_sht13 = N*A_sh13; % total heat transfer area (ft^2)

T_3
T_2 = T_m2i - (Q_p2/(H3*A_sht13))*3600
T_1

%% BOILING REGION
%% Heat Transfer from Primary Coolant to Tube Outer Surface, Boiling
rho_p4 = XSteamUS('rho_pT',P_p-50,T_p4); % density of water (lbm/ft^3)
V_pc4 = L_35*A_pc*(1/12)^2; % primary coolant volume per channel (ft^3)
m_p4 = V_pc4*rho_p4; % primary coolant mass per channel (lbm)
v_p4 = (G_pc*L_35)/m_p4; % primary coolant velocity (ft/s)
v_mp4 = (St/(St-do))*v_p4; % primary coolant max velocity (ft/s)
mu_p4 = XSteamUS('my_pT',P_p-50,T_p4); % viscosity of water (lbm.hr-ft)
k_p4 = 0.3475; % thermal conductivity of water(Btu/hr-ft-F)
Re_p4 = (do*v_mp4*rho_p4/mu_p4)*(1/12)*3600; % Reynolds number
Pr_p4 = c_p4*mu_p4/k_p4; % Prandtl number
Nu_p4 = 0.021*Re_p4^0.84*Pr_p4^.36
H7 = (Nu_p4*k_p4/do)*12; % heat transfer coefficient (Btu/hr-ft^2-F)
A_ph4 = (pi*do*L_35)/12; % heat transfer area per tube (ft^2)
A_pht4 = N*A_ph4; % total heat transfer area (ft^2

T_p4
T_m4o = T_p4 - (Q_p4/(H7*A_pht4))*3600 % tube metal outside temp (F)

%% Heat Transfer from Tube Outer Surface to Tube Inner Surface, Boiling
% evaluate thermal conductivity of inconel at 500 F
k_t4 = 114/12; % thermal conductivity of Inconel 690 at 500 F
R4 = (1/(2*pi*k_t4*L_35))*log((di/2 + t)/(di/2)); % thermal resistance (Btu/lbm-F)^-1
H8 =  1/(R4*A_ph4); % heat transfer coefficient (Btu/hr-ft^2-F)

T_m4i = T_m4o - (Q_p4/(H8*A_pht4))*3600 % tube metal inside temp (F)

%% SUPERHEATER REGION
%% Heat Transfer from Primary Coolant to Tube Outer Surface, Superheated
rho_p6 = XSteamUS('rho_pT',P_p-50,T_p6); % density of water (lbm/ft^3)
V_pc6 = L_57*A_pc*(1/12)^2; % primary coolant volume per channel (ft^3)
m_p6 = V_pc6*rho_p6; % primary coolant mass per channel (lbm)
v_p6 = (G_pc*L_57)/m_p6; % primary coolant velocity (ft/s)
v_mp6 = (St/(St-do))*v_p6; % primary coolant max velocity (ft/s)
mu_p6 = XSteamUS('my_pT',P_p-50,T_p6); % viscosity of water (lbm.hr-ft)
k_p6 = 0.33135; % thermal conductivity of water(Btu/hr-ft-F)
Re_p6 = (do*v_mp6*rho_p6/mu_p6)*(1/12)*3600; % Reynolds number
Pr_p6 = c_p6*mu_p6/k_p6; % Prandtl number
Nu_p6 = 0.021*Re_p6^0.84*Pr_p6^.36;
H4 = (Nu_p6*k_p6/do)*12; % heat transfer coefficient (Btu/hr-ft^2-F)
A_ph6 = (pi*do*L_57)/12; % heat transfer area per tube (ft^2)
A_pht6 = N*A_ph6; % total heat transfer area (ft^2)

T_p6
T_m6o = T_p6 - (Q_p6/(H4*A_pht6))*3600 % tube metal outside temp (F)

%% Heat Transfer from Tube Outer Surface to Tube Inner Surface, Superheated
% evaluate thermal conductivity of inconel at 540 F
k_t6 = 118/12; % thermal conductivity of Inconel 690 at 540 F
R6 = (1/(2*pi*k_t6*L_57))*log((di/2 + t)/(di/2)); % thermal resistance (Btu/lbm-F)^-1
H5 = 1/(R6*A_ph6); % heat transfer coefficient (Btu/hr-ft^2-F)

T_m6i = T_m6o - (Q_p6/(H5*A_pht6))*3600 % tube metal inside temp (F)

%% Heat Transfer from Tube Inner Surface to Secondary Coolant, Superheated
rho_s57 = XSteamUS('rho_pT',P_s,481.5); % density of steam (lbm/ft^3)
V_st57 = L_57*(A_st); % secondary coolant volume per tube (ft^3)
m_s57 = V_st57*rho_s57; % secondary coolant mass per tube (lbm)
v_s57 = (G_st*L_57)/m_s57; % secondary coolant velocity (ft/s)
mu_s57 = 0.0419; % viscosity of steam (lbm/hr-ft)
k_s57 = 0.0273; % thermal conductivity of steam (Btu/hr-ft-F)
c_s57 = XSteamUS('Cp_pt',P_s,481.5); % specific heat of water (Btu/lbm-F)
Re_s57 = (di*v_s57*rho_s57/mu_s57)*(1/12)*3600; % Reynolds number
Pr_s57 = c_s57*mu_s57/k_s57; % Prandtl number
Nu_s57 = 0.023*Re_s57^0.8*Pr_s57^0.4;
H6 = (Nu_s57*k_s57/di)*12; %heat transfer coefficient (Btu/hr-ft^2-F)
A_sh57 = (pi*di*L_57)/12; % heat transfer area per tube (ft^2)
A_sht57 = N*A_sh57; % total heat transfer area (ft^2)

T_7
T_6 = T_m6i - (Q_p6/(H6*A_sht57))*3600
T_5

%%
Z = 2.591 / 0.3048; % height of one tube inside SG (ft)
L = 73; % overall tube length (ft)
g = 32.174; % gravitational acceleration (ft/s^2)
rho_s35 = 25.117; % average density in boiling section (lbm/ft^3)


