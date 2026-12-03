clc
clear

%% Checking heat balance between primary and secondary
% Heat given by primary coolant
G_p = 708; % kg/s
P_p = 124.1; % bar
T_pi = 291.1; % C
T_po = 245.5; % C
h_pi = XSteam('h_pT',P_p,T_pi); % kJ/kg
h_po = XSteam('h_pT',P_p,T_po); % kJ/kg
Q_p = G_p*(h_pi - h_po)/1000; % MWt

% Heat picked up by secondary coolant
G_s = 71.25; % kg/s
P_s = 31; % bar
T_so = 263.8; % C
T_si = 148.9; % C
h_so = XSteam('h_pT',P_s,T_so); % kJ/kg
h_si = XSteam('h_pT',P_s,T_si); % kJ/kg
Q_s = G_s*(h_so - h_si)/1000; % MWt

%% Tp12 - Primary Coolant Temperature at Boundary of Region 1

h_s12 = XSteam('hL_p',P_s); % 
Q_s1 = -(h_si - h_s12)*G_s; % 
Q_p1 = Q_s1; % 

c_p1= XSteam('Cp_pt',P_p,249);

T_p12 = Q_p1/(c_p1*G_p) + T_po;

%% Tp23 - Primary Coolant Temperature at Boundary of Region 2

h_s23 = XSteam('hV_p',P_s);
Q_s2 = -(h_s12 -h_s23)*G_s; % 
Q_p2 = Q_s2; % 

c_p2= XSteam('Cp_pt',P_p,278);

T_p23 = Q_p2/(c_p2*G_p) + T_p12;

%% Tpi - Primary Coolant Temperature at Boundary of Region 3

Q_s3 = -(h_s23 -h_so)*G_s; % 
Q_p3 = Q_s3; %

c_p3= XSteam('Cp_pt',P_p,290);

T_pi_cal = Q_p3/(c_p3*G_p) + T_p23;
%% Average Primary Coolant Temperature for Each Region
L_1 = 2.89; % subcooled section length (m)
L_2 = 17.6; % boiling section length (m)
L_3 = 1.76; % superheated section length (m)


T_p1 = (T_po + T_p12)/2;
T_p2 = (T_p12*(L_1+L_2) - T_p1*L_2)/L_1;
T_p3 = (T_p23*(L_2+L_3) - T_p2*L_3)/L_2;

%% SUBCOOLED REGION
%% Heat Transfer from Primary Coolant to Tube Outer Surface, Subcooled
do = 1.5875; % tube outside diameter (cm)
St = do*1.8; % transverse pitch (cm)
Sl = do*1.5; % longitudinal pitch (cm)
N = 1012; % total number of steam generator tubes
G_pc = G_p/N; % primary flow rate per channel (kg/s)
de = 4*((St*Sl - pi*(do/2)^2) / (pi*do)); % equivalent  diameter (cm)
rho_p1 = XSteam('rho_pT',P_p,T_p1); % density of water (kg/m^3)
A_pc = St*Sl - pi*(do/2)^2; % primary coolant flow area per channel (cm^2)
V_pc1 = L_1*A_pc/10000; % primary coolant volume per channel (m^3)                
m_p1 = V_pc1*rho_p1; % primary coolant mass per channel (kg)
v_p1 = (G_pc*L_1)/m_p1; % primary coolant velocity (m/s)
v_mp1 = (St/(St-do))*v_p1; % primary coolant max velocity (m/s)
mu_p1 = XSteam('my_pT',P_p,T_p1); % viscosity of water (kg/m-s)
k_p1 = 0.630075; % thermal conductivity of water (W/m-C) 
Re_p1 = (0.01*do*v_mp1*rho_p1/mu_p1); % Reynolds number                             
Pr_p1 = 1000*c_p1*mu_p1/k_p1; % Prandtl number                                     
Nu_p1 = 0.021*Re_p1^0.84*Pr_p1^0.36; % Nusselt number
H1 = (Nu_p1*k_p1/(do*0.01)); % heat transfer coefficient (W/m^2-C)
A_ph1 = (pi*do*L_1)/100; % heat transfer area per tube (m^2)
A_pht1 = N*A_ph1; % total heat transfer area (m^2)

T_m1o = T_p1 - (Q_p1/(H1*A_pht1))*1000; % tube metal outside temperature (C)

%% Heat Transfer from Tube Outer Surface to Tube Inner Surface, Subcooled

k_t1 = 16.16; % thermal conductivity of Inconel 690 at 240 C (W/m-C)
di = 1.42; % tube inner diameter (cm)
t = 0.09; % tube thickness (cm)
R_t1 = (1/(2*pi*k_t1*L_1))*log((di/2 + t)/(di/2)); % thermal resistance (W/C)^-1
H_t1 = 1/(R_t1*A_ph1); % heat transfer coefficient (W/m^2-C)

T_m1i = T_m1o - (Q_p1/(H_t1*A_pht1))*1000; % tube metal inside temperature (C)

%% Heat Transfer from Tube Inner Surface to Secondary Coolant, Subcooled
G_st = G_s/N; % secondary coolant flow per tube (kg/s)
rho_s1 = XSteam('rho_pT',P_s,194); % density of water(kg/m^3) 
A_sc = pi*(di/2)^2/10000; % secondary coolant flow are per tube (m^2)
V_sc1 = L_1*(A_sc); % secondary coolant volume per tube (m^3)
m_s1 = V_sc1*rho_s1; % secondary coolant mass per tube (kg)
v_s1 = (G_st*L_1)/m_s1; % secondary coolant velocity (m/s)
mu_s1 = XSteam('my_pT',P_s,194); % viscosity of water (kg/m-s)
k_s1 = 0.657239; % thermal conductivity of water (W/m-C)
c_s1 = XSteam('Cp_pt',P_s,194); % specific heat of water (kJ/kg-C)
Re_s1 = (0.01*di*v_s1*rho_s1/mu_s1); % Reynolds number                                      
Pr_s1 = 1000*c_s1*mu_s1/k_s1; % Prandtl number                                  
Nu_s1 = 0.023*Re_s1^0.8*Pr_s1^0.4; % Nusselt number                             
H_s1 = (Nu_s1*k_s1/(di*0.01)); %heat transfer coefficient (W/m^2-C)
A_sh1 = (pi*di*L_1)/100; % heat transfer area per tube (m^2)
A_sht1 = N*A_sh1; % total heat transfer area (m^2)

T_s12 = XSteam('Tsat_p',P_s); % saturation temperature at 31 bar
T_s1 = T_m1i - (Q_p1/(H_s1*A_sht1))*1000;


%% BOILING REGION
%% Heat Transfer from Primary Coolant to Tube Outer Surface, Boiling
rho_p2 = XSteam('rho_pT',P_p,T_p2); % density of water (kg/m^3)
V_pc2 = L_2*A_pc/10000; % primary coolant volume per channel (m^3)
m_p2 = V_pc2*rho_p2; % primary coolant mass per channel (kg)
v_p2 = (G_pc*L_2)/m_p2; % primary coolant velocity (m/s)
v_mp2 = (St/(St-do))*v_p2; % primary coolant max velocity (m/s)
mu_p2 = XSteam('my_pT',P_p,T_p2); % viscosity of water (kg/m-s)
k_p2 = 0.601028; % thermal conductivity of water (W/m-C)
Re_p2 = (0.01*do*v_mp2*rho_p2/mu_p2); % Reynolds number                        
Pr_p2 = 1000*c_p2*mu_p2/k_p2; % Prandtl number
Nu_p2 = 0.021*Re_p2^0.84*Pr_p2^.36; % Nusselt number
H2 = (Nu_p2*k_p2/(do*0.01)); % heat transfer coefficient (W/m^2-C)
A_ph2 = (pi*do*L_2)/100; % heat transfer area per tube (m^2)
A_pht2 = N*A_ph2; % total heat transfer area (m^2)

T_m2o = T_p2 - (Q_p2/(H2*A_pht2))*1000; % tube metal outside temperature (C)  

%% Heat Transfer from Tube Outer Surface to Tube Inner Surface, Boiling

k_t2 = 16.73; % thermal conductivity of Inconel 690 at 270 C (W/m-C)
R_t2 = (1/(2*pi*k_t2*L_2))*log((di/2 + t)/(di/2)); % thermal resistance (W/C)^-1
H_t2 =  1/(R_t2*A_ph2); % heat transfer coefficient (W/m^2-C)

T_m2i = T_m2o - (Q_p2/(H_t2*A_pht2))*1000; % tube metal inside temperature (C)

%% SUPERHEATER REGION
%% Heat Transfer from Primary Coolant to Tube Outer Surface, Superheated
rho_p3 = XSteam('rho_pT',P_p,T_p3); % density of water (kg/m^3)
V_pc3 = L_3*A_pc/10000; % primary coolant volume per channel (m^3)
m_p3 = V_pc3*rho_p3; % primary coolant mass per channel (kg)
v_p3 = (G_pc*L_3)/m_p3; % primary coolant velocity (m/s)
v_mp3 = (St/(St-do))*v_p3; % primary coolant max velocity (m/s)
mu_p3 = XSteam('my_pT',P_p,T_p3); % viscosity of water (kg/m-s)
k_p3 = 0.573095; % thermal conductivity of water (W/m-C)
Re_p3 = (0.01*do*v_mp3*rho_p3/mu_p3); % Reynolds number                     
Pr_p3 = 1000*c_p3*mu_p3/k_p3; % Prandtl number
Nu_p3 = 0.021*Re_p3^0.84*Pr_p3^.36; % Nusselt number
H3 = (Nu_p3*k_p3/(0.01*do)); % heat transfer coefficient (W/m^2-C)
A_ph3 = (pi*do*L_3)/100; % heat transfer area per tube (m^2)
A_pht3 = N*A_ph3; % total heat transfer area (m^2)

T_m3o = T_p3 - (Q_p3/(H3*A_pht3))*1000; % tube metal outside temperature (C)

%% Heat Transfer from Tube Outer Surface to Tube Inner Surface, Superheated

k_t3 = 16.92; % thermal conductivity of Inconel 690 at 280 C (W/m-C)
R_t3 = (1/(2*pi*k_t3*L_3))*log((di/2 + t)/(di/2)); % thermal resistance (W/C)^-1
H_t3 = 1/(R_t3*A_ph3); % heat transfer coefficient (W/m^2-C)

T_m3i = T_m3o - (Q_p3/(H_t3*A_pht3))*1000; % tube metal inside temp (C)

%% Heat Transfer from Tube Inner Surface to Secondary Coolant, Superheated
rho_s3 = XSteam('rho_pT',P_s,250); % density of steam (kg/m^3)
V_sc3 = L_3*(A_sc); % secondary coolant volume per tube (m^3)
m_s3 = V_sc3*rho_s3; % secondary coolant mass per tube (kg)
v_s3 = (G_st*L_3)/m_s3; % secondary coolant velocity (m/s)
mu_s3 = 0.000017321; % viscosity of steam (kg/m-s)
k_s3 = 0.047217458; % thermal conductivity of steam (W/m-C)
c_s3 = XSteam('Cp_pt',P_s,250); % specific heat of water (kJ/kg-C)
Re_s3 = (0.01*di*v_s3*rho_s3/mu_s3); % Reynolds number
Pr_s3 = 1000*c_s3*mu_s3/k_s3; % Prandtl number
Nu_s3 = 0.023*Re_s3^0.8*Pr_s3^0.4; % Nusselt number
H_s3 = (Nu_s3*k_s3/(0.01*di)); %heat transfer coefficient (W/m^2-C)
A_sh3 = (pi*di*L_3)/100; % heat transfer area per tube (m^2)
A_sht3 = N*A_sh3; % total heat transfer area (m^2)

T_s3 = T_m3i - (Q_p3/(H_s3*A_sht3))*1000;
T_s23 = T_s12;

%% Ploting the Steady-State Temperature Profile
L = 22.25; % length of single tube (m)
T_m1 =(T_m1i+T_m1o)/2;
T_m2 =(T_m2i+T_m2o)/2;
T_m3 =(T_m3i+T_m3o)/2;
T_m12 = (L_2*T_m1+L_1*T_m2)/(L_1+L_2);
T_m23 = (L_3*T_m2+L_2*T_m3)/(L_2+L_3);
T_mi = 2*T_m1 - T_m12;
T_mo = 2*T_m3 - T_m23;

T_p = [T_po T_p1 T_p12 T_p23 T_p3 T_pi]
T_m = [T_mi T_m1 T_m12 T_m23 T_m3 T_mo]
T_s = [T_si T_s1 T_s12 T_s23 T_s3 T_so]
Length = [0 L_1/2 L_1 L_1+L_2 (L+L_1+L_2)/2 L];

figure(2)
set(gca,'Fontsize',12);   
hold on  
plot(Length,T_p,'r','LineWidth',2);  
plot(Length,T_s,'--b','LineWidth',2);  
plot(Length,T_m,':k','Linewidth', 2)
grid on   
xlabel('Tube Length (m)')   
ylabel('Temperature (^oC)');  
title('');
xlim([0 22.25])
legend('primary','secondary','tube metal','Location','South');

x = [0.23 0.16];
y = [0.2 0.3];
a = annotation('textarrow',x,y,'String','Subcooled');
a.FontSize = 14;

x1 = [0.5 0.5];
y1 = [0.5 0.6];
b = annotation('textarrow',x1,y1,'String','Two-phase');
b.FontSize = 14;

x2 = [0.8 0.88];
y2 = [0.7 0.7];
c = annotation('textarrow',x2,y2,'String','Superheated');
c.FontSize = 14;

