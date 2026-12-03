
function [dsdt,Q_6] = Steam_Generator_2(t,s) 

Z = 2.591/0.3048; % height of one tube inside SG (ft)
L = 73; % overall tube length (ft)
g = 32.174; % gravitaonal acceleration (ft/s^2)
conv_1 = 12; % conversion factor ( 12in/ft)
conv_2 = 778.1693; % conversion factor ( Btu/ 778.1693 lbf-ft )
F_2 = 0; % friction factor of pressure
F_4 = 0;
F_6 = 0;
G_s = 565723 /3600; % secondary coolant flow (lbm/s)
N = 1012; % total number of tubes in HCSG              
di = 0.555; % tube inner diameter (in)
A_st = pi*(di/2)^2*(1/12)^2; % secondary coolant flow are per tube (ft^2)
A_sT = N*A_st;
rho_m = 511.488; % density of the tube metal (lbm/ft^3)
C_sh = 2*pi*(di/(2*12));
G_1 = (G_s/N)*1.0; % secondary coolant flow per tube (lbm/s)                INPUT 

slope_3 = 0.194; % partial derivative dh3/dP3
slope_5 = 0.204; % partial derivative dh5/dP5

alpha_p2 = 80.0882;
alpha_p4 = 81.6256;
alpha_p6 = 83.2886;

alpha_2 = 79.9007; 
alpha_4 = 52.1538;
alpha_6 = 38.5033;

c_m2 = 0.12075; % specific heat of tube metal (Btu/lb-F)
c_m4 = 0.122; % specific heat of tube metal (Btu/lb-F)
c_m6 = 0.12425; % specific heat of tube metal (Btu/lb-F)

%%
%s=[13.2821, XSteamUS('h_pT',450,300), 0.15528189503733, 71.3279, XSteamUS('h_pT',450,470), 457.2495, 496.1757, 528.2723];
s1=s(1); 
s2=s(2); 
s3=s(3);
s4=s(4);
s5=s(5);
s6=s(6);
s7=s(7);
s8=s(8);

G_2 = (G_1+s3)/2;
G_4 = s3;
G_5 = G_4;
G_6 = G_5;

%% Primary Coolant Conditions
G_p = 1561.5*1.05;%                                                          INPUT
P_p = 1850;%                                                                 
T_p7 =  555.8491*1.0;%                                              INPUT
T_p5_0 =  553.9857;
c_p6 =  XSteamUS('Cp_pt',P_p-50,555);
Q_p6_0 = c_p6*G_p*(T_p7 - T_p5_0);

T_p6 = Q_p6_0/(alpha_p6*(L-s4))+s8;

c_p4= XSteamUS('Cp_pt',P_p-50,520);
T_p3_0 =  489.3011;
Q_p4_0 = c_p4*G_p*(T_p5_0 - T_p3_0);

T_p4 = Q_p4_0/(alpha_p4*(s4-s1))+s7;

c_p2= XSteamUS('Cp_pt',P_p-50,480);
T_p1_0 = 474.5;
Q_p2_0 = c_p2*G_p*(T_p3_0 - T_p1_0);

T_p2 = Q_p2_0/(alpha_p2*(s1))+s6;

T_p5 = (T_p4*(L-s4) + T_p6*(s4-s1))/(L-s1);

T_p3 = (T_p2*(s4-s1) + T_p4*(s1))/s4;

T_p1 = (2*T_p2 - T_p3);
%% Secondary Coolant Properties
P_s = 450; % psia
T_1 = 300*1.0; % F                                                          INPUT                                                      
hfw = XSteamUS('h_pT',P_s,T_1); % enthalpy of feedwater                     

T_2 =  432.5406; % F
rho_s13 = XSteamUS('rho_pT',P_s,T_2); % density of water(lbm/ft^3)

T_3 = XSteamUS('Tsat_p',P_s); % saturation temp. at
h_3 =  XSteamUS('hL_p',P_s); % saturated liquid enthalpy at 
rho_s3 = XSteamUS('rhoL_p',P_s);



h_5 =  XSteamUS('hV_p',P_s); % saturated vapor enthalpy at 
rho_s5 = XSteamUS('rhoV_p',P_s);

T_4 = T_3; % F
h_4 = (h_3 + h_5)/2;
rho_s35 = 25.117; 

T_6 = 470.6349;
rho_s57 =XSteamUS('rho_pT',P_s,T_6);% density of steam (lbm/ft^3)

T_7 = 486; % F
h_7 = XSteamUS('h_pT',P_s,T_7); % Btu/lbm

%% Algebraic Equations
Q_p2 = c_p2*G_p*(T_p3 - T_p1);
Q_p4 = c_p4*G_p*(T_p5 - T_p3);
Q_p6 = c_p6*G_p*(T_p7 - T_p5);

Q_2 = alpha_2*s1*(s6 - T_2);
Q_4 = alpha_4*(s4-s1)*(s7 - T_4);
Q_6 = alpha_6*(L-s4)*(s8 - T_6);

A_1 = (rho_s13*g*(Z/L) + F_2*(G_2/A_st)^2)/(2*g*conv_2);
A_2 = (1 - rho_s13*slope_3*conv_2/conv_1^2);

B_1 = (rho_s35*g*(Z/L) + F_4*(G_4/A_st)^2)/(2*g*conv_2);
B_2 = (1 - rho_s35*slope_5*conv_2/conv_1^2);

C_1 = (rho_s57*g*(Z/L) + F_6*(G_6/A_st)^2)/(2*g*conv_2);

tau = A_st*s1*rho_s13/(2*G_1); % time constant

% state equation #1
s1_coeff1 = (rho_s3*(s2 - h_3)/2) + ((P_s - P_s)*conv_1^2/conv_2) + (A_1)*A_2*s1;

s1_coeff2 = rho_s13*s1/2;

s1_coeff3 = ((F_2*G_2/(2*A_st^2))/(g*conv_2))*A_2*s1^2;

RHS_1 = (G_1/A_st + s3/A_st)*(s2 - h_3)/2;

RHS_2 = Q_2 / A_sT;

% state equation #4
s4_coeff1 = rho_s3*(h_3 - h_4) + ( (P_s - P_s)*conv_1^2/conv_2 ) - B_1*B_2*(s4-s1) - A_1*((rho_s35*conv_2/conv_1^2)*(slope_3 + slope_5) - 2)*(s4-s1);

s4_coeff2 = rho_s5*(h_4 - h_5) + ( (P_s - P_s)*conv_1^2/conv_2 ) + B_1*B_2*(s4-s1);

s4_coeff3 = ((F_4*G_4/A_st^2)/(g*conv_2))*B_2*(s4-s1)^2 - ((F_2*G_2/A_st^2)/(2*g*conv_2))*((rho_s35*conv_2/conv_1^2)*(slope_3 + slope_5) - 2)*s1*(s4-s1);

RHS_3 = (G_5*(h_4 - h_5)/A_st + s3*(h_3 - h_4)/A_st);

RHS_4 = Q_4 / A_sT;

% state equation #5
s5_coeff1 = (2*A_1 - 2*B_1)*(L-s4);

s5_coeff2 = (rho_s5*(h_5 - s5) + ((P_s - P_s)*conv_1^2/conv_2) + (2*B_1 - C_1)*(L-s4));

s5_coeff3 = rho_s57*(L-s4);

s5_coeff4 = ((F_2*G_2*s1/A_st^2 + 2*F_4*G_4*(s4-s1)/A_st^2 + F_6*G_6*(L-s4)/A_st^2)/(g*conv_2))*(L-s4);

RHS_5 = G_5*(h_5-h_7)/A_st ;

RHS_6 = (Q_6 / A_sT);


fprintf('%.2f    %.2f    %.2f    %.2f    %.2f    %.2f\n',s5_coeff1,s5_coeff2,s5_coeff3,s5_coeff4,RHS_5,RHS_6);


%% rate of change of states
dsdt2 = (hfw - s2)/ tau;
dsdt3 = (G_1 - s3) / tau;
dsdt1 = -(s1_coeff2/s1_coeff1)*dsdt2 -(s1_coeff3/s1_coeff1)*dsdt3 + RHS_1/s1_coeff1 + RHS_2/s1_coeff1;
dsdt4 = -(s4_coeff1/s4_coeff2)*dsdt1 -(s4_coeff3/s4_coeff2)*dsdt3 + RHS_3/s4_coeff2 + RHS_4/s4_coeff2;
dsdt5 = -(s5_coeff1/s5_coeff3)*dsdt1 -(s5_coeff2/s5_coeff3)*dsdt4 -(s5_coeff4/s5_coeff3)*dsdt3 + RHS_5/s5_coeff3 + RHS_6/s5_coeff3;
dsdt6 = (Q_p2 - Q_2)/(c_m2*rho_m*C_sh*s1^2) + ((s7 - s6)/s4)*dsdt1;
dsdt7 = (Q_p4 - Q_4)/(c_m4*rho_m*C_sh*(s4-s1)^2) + ((s8 - s7)/(L-s1))*dsdt4 +  ((s7 - s6)/s4)*dsdt1;
dsdt8 = (Q_p6 - Q_6)/(c_m6*rho_m*C_sh*(L-s4)^2) + ((s8 - s7)/(L-s1))*dsdt4;

dsdt = [dsdt1; dsdt2; dsdt3; dsdt4; dsdt5; dsdt6; dsdt7; dsdt8];
end