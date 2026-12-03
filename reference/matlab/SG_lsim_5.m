clc

%calculation of SG coeff
z = zeros(10,10);
fx = zeros(10,10);
fu=zeros(10,5);

L = 73;
w_p =1561.5; % lbm/s
do = 0.625/12; % ft
di = 0.555/12; % ft
St = do*1.8; % transverse pitch (ft)
Sl = do*1.5; % longitudinal pitch (ft)
A_p = St*Sl - pi*(do/2)^2; % ft^2
N = 1012; % number of tubes
A_pt = A_p*N; % ft^2

A_m = pi*(do/2)^2 - pi*(di/2)^2; % ft^2
A_mt = A_m*N; % ft^2

w_s =157.143; %lbm/s

T_p3 = 553.8336; % F
T_m3 = 547.2620; % F
T_p2 = 533.9836; % F
T_m2 = 521.3037; % F
T_p1 = 481.4006; % F
T_m1 = 463.8838; % F
T_s3 = 481.5; % F
T_s2 = 456.3165; % F
T_s1 = 378.15; % F


%% Primary lump 3
Q_p3 = 6.0707e+03; % Btu/s
L_3 = 5.5; % ft
alphao3 = Q_p3 / (pi*do*L_3*(T_p3 - T_m3))
cp_p3 = XSteamUS('Cp_pt',1800,555);
rho_p3 = XSteamUS('rho_pT',1800,555);
T_pi = 555.1627;
T_p23 = 552.1143;
check3 = w_p*cp_p3*(T_pi - T_p23)
tau_r3 = (A_pt*rho_p3*L_3)/w_p
tau_c3 = (A_pt*rho_p3*cp_p3)/(pi*do*alphao3)


%Fu(1,1)/Z(1,1)
%Fx(1,1)/Z(1,1)
%Fx(1,4)/Z(1,1)
%Fx(1,7)/Z(1,1)
%Z(1,7)/Z(1,1)

%% Primary lump 2
Q_p2 = 1.2067e+05; %Btu/s
L_2 = 58; % ft
alphao2 = Q_p2 / (pi*do*L_2*(T_p2 - T_m2))
cp_p2 = XSteamUS('Cp_pt',1800,533);
rho_p2 = XSteamUS('rho_pT',1800,533);
T_p12 = 488.8011;
check2 = w_p*cp_p2*(T_p23 - T_p12)
tau_r2 = (A_pt*rho_p2*L_2)/w_p
tau_c2 = (A_pt*rho_p2*cp_p2)/(pi*do*alphao2)


%Fx(2,1)/Z(2,2)
%Fx(2,2)/Z(2,2)
%Fx(2,8)/Z(2,2)
%Fx(2,5)/Z(2,2)

%% Primary lump 1
Q_p1 = 2.6222e+04; % Btu/s
L_1 = 9.5; % ft
alphao1 = Q_p1 / (pi*do*L_1*(T_p1 - T_m1))
cp_p1 = XSteamUS('Cp_pt',1800,480);
rho_p1 = XSteamUS('rho_pT',1800,480);
T_pin = 474;
check1 = w_p*cp_p1*(T_p12 - T_pin)
tau_r1 = (A_pt*rho_p1*L_1)/w_p
tau_c1 = (A_pt*rho_p1*cp_p1)/(pi*do*alphao1)


%Z(3,7)/Z(3,3)
%Fx(3,2)/Z(3,3)
%Fx(3,3)/Z(3,3)
%Fx(3,6)/Z(3,3)
%Fx(3,7)/Z(3,3)
%% Tube Metal lump 3
Q_s3 = Q_p3;
alphai3 = Q_s3 / (pi*di*L_3*(T_m3 - T_s3))
cp_m3 = 0.12425;
rho_m = 511.488;
tau_mp3 = (A_mt*rho_m*cp_m3)/(pi*do*alphao3)
tau_ms3 = (A_mt*rho_m*cp_m3)/(pi*di*alphai3)
dT3dHout = 0.7154;
dT3dP = 0.2061;

%Fx(4,1)/Z(4,4)
%Fx(4,4)/Z(4,4)
%Fx(4,9)/Z(4,4)
%Fx(4,10)/Z(4,4)
%Z(4,7)/Z(4,4)
%% Tube metal lump 2
Q_s2 = Q_p2;
alphai2 = Q_s2 / (pi*di*L_2*(T_m2 - T_s2))
cp_m2 = 0.1232;
tau_mp2 = (A_mt*rho_m*cp_m2)/(pi*do*alphao2)
tau_ms2 = (A_mt*rho_m*cp_m2)/(pi*di*alphai2)
dTsatdP = 0.2241;


%Fx(5,2)/Z(5,5)
%Fx(5,5)/Z(5,5)
%Fx(5,9)/Z(5,5)
%% Tube metal lump 1
Q_s1 = Q_p1;
alphai1 = Q_s1 / (pi*di*L_1*(T_m1 - T_s1))
cp_m1 = 0.1211;
tau_mp1 = (A_mt*rho_m*cp_m1)/(pi*do*alphao1)
tau_ms1 = (A_mt*rho_m*cp_m1)/(pi*di*alphai1)
dT1dHin = 0.487;
dT1dP = 0.11115;


%Fx(6,3)/Z(6,6)
%Fx(6,6)/Z(6,6)
%Fx(6,9)/Z(6,6)
%Fu(6,4)/Z(6,6)
%Z(6,7)/Z(6,6)


hL = XSteamUS('hL_p',450);
hin = XSteamUS('h_pT',450,300);
h1 = 0.5*(hin + hL);
rho1 = XSteamUS('rho_ph',450,h1);
A_s = pi*(di/2)^2;
A_st = N*A_s;
drho1dP = 0.0004 + 0.5*(-0.037)*(.2535);

z(1,1) = A_st*rho1*(h1 - hL)
z(1,3) = A_st*L_1*((rho1/2)*.2535 - 0.0043*(h1 - hL) - (144/778.17))
fx(1,1) = pi*di*alphai1*(T_m1 - T_s1 )
fx(1,3) = -w_s*.2535 - pi*di*L_1*alphai1*0.11115
fx(1,5) = pi*di*L_1*alphai1
fu(1,1) = hin - hL
fu(1,3) = w_s -pi*di*L_1*alphai1*(.487)

hG = XSteamUS('hV_p',450);
hout = XSteamUS('h_pT',450,507);
h3 = 0.5*(hout + hG);
rho3 = XSteamUS('rho_ph',450,h3);
gamma = .8586;
rhoL = XSteamUS('rhoL_p',450);
rhoG = XSteamUS('rhoV_p',450);
drho3dP = 0.0021 + 0.5*(-0.0023)*(-0.004)
a_1 = hL*(-0.0107) + rhoL*(.2535)
a_2 = hG*(0.0022) + rhoG*(-0.004)
cL = 0.3492;
P = 450;


z(2,1) = A_st*(hL*rho1 - hG*rho3)
z(2,2) = A_st*(1- gamma)*(rhoL*hL - rhoG*hG) + A_st*hG*(rhoG - rho3)
z(2,3) = A_st*(drho1dP*hL*L_1 + (gamma*a_2 + (1-gamma)*a_1 -(144/778.17))*L_2 +drho3dP*hG*L_3) 
z(2,4) = A_st*hG*L_3*0.5*(-0.0023)
fx(2,2) = pi*di*alphai2*(T_m2 - T_s2)
fx(2,3) = w_s*(0.2535+0.004) - pi*di*L_2*alphai2*(0.2241)
fx(2,6) = pi*di*L_2*alphai2
fu(2,1) = hL
fu(2,2) = -hG

z(3,1) = A_st*rho3*(hG - h3)
z(3,2) = A_st*rho3*(hG - h3)
z(3,3) = A_st*L_3*(drho3dP*(h3 - hG)+ 0.5*rho3*(-0.004)-(144/778.17)) 
z(3,4) = A_st*L_3*(0.5*(-0.0023)*(h3-hG) +0.5*rho3)
fx(3,1) = -pi*di*alphai3*(T_m3 - T_s3)
fx(3,2) = -pi*di*alphai3*(T_m3 - T_s3)
fx(3,3) = w_s*(-0.004) - pi*di*L_3*alphai3*(0.2061)
fx(3,4) = -w_s - pi*di*L_3*alphai3*(0.7154)
fu(3,2) = hG-hout

z(4,1) = A_st*(rho1 - rho3)
z(4,2) = A_st*((1-gamma)*(rhoL-rhoG)+(rhoG-rho3))
z(4,3) = A_st*(drho1dP*L_1 + (gamma*0.0022+ (1-gamma)*(-0.0107))*L_2 + drho3dP*L_3)
z(4,4) = A_st*L_3*0.5*(-0.0023)
fu(4,1) = 1
fu(4,2) = -1

z(5,1) = (T_m2 - T_m1)/(L_2+L_1)
z(5,5) = 1
fx(5,3) = (pi*di*alphai1/(A_mt*rho_m*cp_m1))*dT1dP
fx(5,5) = -(pi*do*alphao1 + pi*di*alphai1)/(A_mt*rho_m*cp_m1)
fx(5,8) = pi*do*alphao1/(A_mt*rho_m*cp_m1)
fu(5,3) = (pi*di*alphai1/(A_mt*rho_m*cp_m1))*dT1dHin

z(6,1) = (T_m2 - T_m1)/(L_2+L_1) + (T_m3 - T_m2)/(L_2+L_3);
z(6,2) = (T_m3 - T_m2)/(L_2+L_3);
z(6,6) = 1
fx(6,3) = (pi*di*alphai2/(A_mt*rho_m*cp_m2))*dTsatdP
fx(6,6) = -(pi*do*alphao2 + pi*di*alphai2)/(A_mt*rho_m*cp_m2)
fx(6,9) = pi*do*alphao2/(A_mt*rho_m*cp_m2)

z(7,1) = (T_m3 - T_m2)/(L_2+L_3)
z(7,2) = (T_m3 - T_m2)/(L_2+L_3)
z(7,7) = 1
fx(7,3) = (pi*di*alphai3/(A_mt*rho_m*cp_m3))*dT3dP
fx(7,4) = (pi*di*alphai3/(A_mt*rho_m*cp_m3))*dT3dHout
fx(7,7) = -(pi*do*alphao3 + pi*di*alphai3)/(A_mt*rho_m*cp_m3)
fx(7,10) = pi*do*alphao3/(A_mt*rho_m*cp_m3)

z(8,1) = (T_p2 - T_p1)/(L_2+L_1)
z(8,8) = 1
fx(8,1) = 2*w_p*L_2*(T_p2-T_p1)/(A_pt*rho_p1*L_1*(L_1+L_2)^2) - pi*do*alphao1*(T_p1 - T_m1)/(A_pt*rho_p1*cp_p1*L_1)
fx(8,2) = 2*w_p*(T_p1-T_p2)/(A_pt*rho_p1*(L_1+L_2)^2)
fx(8,5) = pi*do*alphao1/(A_pt*rho_p1*cp_p1)
fx(8,8) = 2*w_p*(L_2/(L_1+L_2)-1)/(A_pt*rho_p1*L_1) - pi*do*alphao1/(A_pt*rho_p1*cp_p1)
fx(8,9) = 2*w_p/(A_pt*rho_p1*(L_1+L_2))
fu(8,5) = (2*(T_p1*L_2+T_p2*L_1)/(L_1+L_2)-2*T_p1)/(A_pt*rho_p1*L_1)

z(9,1) = (T_p2 - T_p1)/(L_2+L_1) + (T_p3 - T_p2)/(L_2+L_3);
z(9,2) = (T_p3 - T_p2)/(L_2+L_3);
z(9,9) = 1
fx(9,1) = (w_p/(A_pt*rho_p2))*(T_p1/(L_1+L_2)^2 + T_p2*(-1/(L-L_1)^2 - 1/(L_1+L_2)^2) + T_p3/(L-L_1)^2)
fx(9,2) = (w_p/(A_pt*rho_p2*L_2))*(-T_p1*L_1/(L_1+L_2)^2  + T_p2*(-1/(L-L_1) + L_1/(L_1+L_2)^2) + T_p3/(L-L_1)) - pi*do*alphao2*(T_p2 - T_m2)/(A_pt*rho_p2*cp_p2*L_2)
fx(9,6) = pi*do*alphao2/(A_pt*rho_p2*cp_p2)
fx(9,8) = -w_p/(A_pt*rho_p2*(L_1+L_2))
fx(9,9) = (w_p/(A_pt*rho_p2*L_2))*((L-L_1-L_2)/(L-L_1) - L_1/(L_1+L_2)) - pi*do*alphao2/(A_pt*rho_p2*cp_p2)
fx(9,10) = w_p/(A_pt*rho_p2*(L-L_1))
fu(9,5) = (-T_p1*L_2/(L_1+L_2) + T_p2*((L-L_1-L_2)/(L-L_1) - L_1/(L_1+L_2)) + T_p3*L_2/(L-L_1))/(A_pt*rho_p2*L_2)

z(10,1) =  (T_p3 - T_p2)/(L_2+L_3);
z(10,2) =  (T_p3 - T_p2)/(L_2+L_3);
z(10,10) = 1
fx(10,1) = w_p*L_2*(T_p2-T_p3)/(A_pt*rho_p3*L_3*(L-L_1)^2) + pi*do*alphao3*(T_p3 - T_m3)/(A_pt*rho_p3*cp_p3*L_3)
fx(10,2) = w_p*(T_p2-T_p3)/(A_pt*rho_p3*L_3*(L-L_1)) + pi*do*alphao3*(T_p3 - T_m3)/(A_pt*rho_p3*cp_p3*L_3)
fx(10,7) = pi*do*alphao3/(A_pt*rho_p3*cp_p3)
fx(10,9) = -w_p/(A_pt*rho_p3*(L-L_1))
fx(10,10) = (-w_p*(L_2/(L-L_1)))/(A_pt*rho_p3*L_3) - pi*do*alphao3/(A_pt*rho_p3*cp_p3)
fu(10,4) = w_p/(A_pt*rho_p3*L_3)
fu(10,5) = (T_pi - (T_p2*(L-L_1-L_2)+T_p3*L_2)/(L-L_1))/(A_pt*rho_p3*L_3)

z
inz = inv(z)
fx
a = inz*fx
eig(a)
%a(:,4) = 0
a(4,:) = 0
eig(a)

fu
b = inz*fu
b(4,:) = 0

c = eye(10,10)

%A_st*(rho1-rho3)
%A_st*(rhoL*(1-gamma) + rhoG*gamma - rho3)
%A_st*(L_1*drho1dP + L_2*(-0.0107*(1-gamma)+0.0022*gamma) + L_3*drho3dP)

hin = 5;
SYS = ss(a,b,c,0);
t = 0:0.01:100;
u =[0; 0; hin; 0; 0]*ones(size(t));
[y,t]=lsim(SYS,u,t);

figure(1);
subplot(311)
plot(t,y(:,1),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Subcooled (ft)')
xlabel('time (sec)')
title('')
subplot(312)
plot(t,y(:,2),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Boiling (ft)')
xlabel('time (sec)')
subplot(313)
plot(t,-y(:,1)-y(:,2),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Superheat (ft)')
xlabel('time (sec)')

figure(2)
plot(t,y(:,3),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Steam generator pressure (psia)')
xlabel('time (sec)')
title('')

figure(3)
plot(t,y(:,4),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Steam outlet enthalpy (Btu/lbm)')
xlabel('time (sec)')
title('')

figure(4)
plot(t,y(:,5),'r',t,y(:,6),'b',t,y(:,7),'m','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Tube metal temperatures (F)')
xlabel('time (sec)')
title('')
legend('Tm1','Tm2','Tm3','Location','South')

figure(5)
plot(t,y(:,8),'r',t,y(:,9),'b',t,y(:,10),'m','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Primary fluid temperature (F)')
xlabel('time (sec)')
title('')
legend('Tp1','Tp2','Tp3','Location','South')

%figure(5)
%plot(t,A_st*(-1)*y(:,1)+ A_st*(-1)*y(:,2)+ A_st*(L_3*drho3dP/rho3)*y(:,3),'LineWidth',2);
%grid on
%set(gca,'Fontsize', 12)
%ylabel('steam mass inside steam generator (lbm)')
%xlabel('time (sec)')
%title('')

%figure(6)
%plot(t,A_st*(1)*y(:,1)+ A_st*(1*(1-gamma) + 1*gamma)*y(:,2)+ A_st*(L_1*drho1dP/rho1 + L_2*(-0.0107/rhoL*(1-gamma)+0.0022/rhoG*gamma))*y(:,3)+ A_st*L_1*(-0.037/2)/rho1*hin,'LineWidth',2);
%grid on
%set(gca,'Fontsize', 12)
%ylabel('water mass inside steam generator (lbm)')
%xlabel('time (sec)')
%title('')

