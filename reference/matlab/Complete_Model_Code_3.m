clc
clear

%% non-constant specific heat for fuel and coolant %%
% initial condtion problem solved
delt =0.005;
t=0;
i=1;

beta=0.007;
lambda=0.1;
clambda=20*10^-6;
Rext=0;
alphac=-1*10^-4; 
alphaf=-1.2*10^-5;
alphap=0.6*10^-6;
f=0.975;
mf = 22677;
Ufc= 199.7632;
Afc= 6275.7;
mc = 3231.6;
thex = 1.0326*10^-3;
acc= 32.174;
H= 25.9547; % distance between centers of Core and SG (ft)
alpha=1.412*10^-3;

pres = 1850;
power = 159.9365;
Pre = 559777.746917036;
Tf = 939.4165;
T1 = 515.0085;
T2 = 555.9913;
Tin = 474.0257;

cc = XSteamUS('Cp_pt',pres,T1);
cf = 1*10^-8*(Tf)^2 - 6*10^-5*(Tf) + 0.155;
q = XSteamUS('rho_pT',pres,T1);

L = 73;
Tpi = 555.1706;
msi = 157.143;
mso = 157.143;
hi = 270.4635;
L1 = 9.4989;
L2 = 58.0033;
pS = 450.1275;
ho = 1243.8; 
Tm1 = 463.9013;
Tm2 = 521.3345;
Tm3 = 547.2716;
Tp1 = 481.4203;
Tp2 = 534.0132;
Tp3 = 553.8418;

pP = 1799.88; % Pressurizer pressure (psia)
Q = 0; % Heater Input (kw)
Wsp = 0; % Sparaying rate (lb/sec)
Ws = 0; % Surging rate (lb/sec)
Tsat = XSteamUS('Tsat_p',pP); % saturation temperature (F)
vf = XSteamUS('vL_p',pP); % specific volume of saturated liquid (ft^3/lbm)
vg = XSteamUS('vV_p',pP); % specific volume of saturated vapor (ft^3/lbm)
hf = XSteamUS('hL_p',pP); % enthalpy of saturated liquid (Btu/lbm)
hg = XSteamUS('hV_p',pP); % enthalpy of saturated vapor (Btu/lbm)
mw = 4129.55; % initial mass of liquid inside pressurizer (lbm)
ms = 458.57;  % initial mass of vapor inside pressurizer (lbm)
Vs = 102; % initial volume of vapor inside pressurizer (ft^3)


%%
R = 53.35; % specific gas constant ft*lbf/lb*R
hfP = 0.119; % partial derivative of hf respect to P (Btu/lbm/psi)
vfP = 4e-6; % partial derivative of vf respect to P (ft^3/lbm/psi)
vgP = -0.0002; % partial derivative of vg respect to P (ft^3/lbm/psi)
TsatP = 0.0771; % partial derivative of Tsat respect to P (F/psia)
hhl = XSteamUS('h_pT',1800,555.1); % enthalpy of hot leg (Btu/lbm)
hcl = XSteamUS('h_pT',1800,474); % enthalpy of cold leg (Btu/lbm)

A = (R*(Tsat+460.67)/(Vs - R*ms*TsatP/144 - pP*mw*vfP))/144;
B = pP*vf/(Vs - R*ms*TsatP/144 - pP*mw*vfP);

while ( t <= 300 )
    if ( (t > 19.999) && (t<20.001) )
        Rext = Rext + 0.05;
        hi = hi + 0;
        msi = msi + 0;
        mso = mso + 0;
    end
    if Ws >= 0
        h = hhl;
    elseif Ws < 0
        h = hf;
    end
    cc = XSteamUS('Cp_pt',pres,T1);
    cf = 1*10^-8*(Tf)^2 - 6*10^-5*(Tf) + 0.155;
    q = XSteamUS('rho_pT',pres,T1);
    wc =sqrt(2*q*thex*acc*H*(T1-Tin)/alpha);
    Ro =Rext*beta + (alphac/2)*(T1-515.0085) + (alphac/2)*(T2-555.9913) + alphaf*(Tf-939.4165) + alphap*(pP-1799.88);
    
    ind = zeros(10,10);
    ind(1,1) = -1.2872e-04; ind(1,2) = 4.6421e-05; ind(1,3) = 9.5168e-05; ind(1,4) = -0.0196;
    ind(2,1) = 9.7191e-04; ind(2,2) = -3.463e-04; ind(2,3) = -4.9283e-04; ind(2,4) = 0.2292;
    ind(3,1) = 3.6864e-05; ind(3,2) = 0.0031; ind(3,3) = 0.0064; ind(3,4) = -1.3255;
    ind(4,1) = 0.0062; ind(4,2) = -0.0012; ind(4,3) = 0.2428; ind(4,4) = 1.1051;
    ind(5,1) = -7.7799e-04; ind(5,2) = 2.8058e-4; ind(5,3) = 5.7521e-04; ind(5,4) = -0.1185; ind(5,5) = 1;
    ind(6,6) = 1;
    ind(7,1) = 0.004; ind(7,2) = -0.0014; ind(7,3) = -0.0019; ind(7,4) = 0.9892; ind(7,7) = 1;
    ind(8,1) = -7.1245e-04; ind(8,2) = 2.5694e-04; ind(8,3) = 5.2676e-04; ind(8,4) = -0.1085; ind(8,8) = 1;
    ind(9,9) = 1;
    ind(10,1) = 0.003; ind(10,2) = -0.0011; ind(10,3) = -0.0014; ind(10,4) = 0.7564; ind(10,10) = 1;
    
    RHS1 = msi*(hi-0.2535*pS-323.23) + 32.1951*L1*(Tm1-(195.7 + 0.117887*pS + 0.4784*hi));
    RHS2 = msi*(0.2535*pS+323.23) - mso*(-0.004*pS+1207) + 32.014*L2*(Tm2-(0.2241*pS+355.48));
    RHS3 = mso*(-0.004*pS+1207-ho) + 16.784*(L-L1-L2)*(Tm3-(-542.9+0.21452*pS+0.746*ho));
    RHS4 = msi-mso;
    RHS5 = 5.57978*(Tp1-Tm1) - 1.14*(Tm1-(195.7+.117887*pS+.4784*hi));
    RHS6 = 5.711*(Tp2-Tm2) - 1.1143*(Tm2-(.2241*pS+355.48));
    RHS7 = 5.796*(Tp3-Tm3) - 0.5793*(Tm3-(-542.9+0.21452*pS+0.746*ho));
    RHS8 = (3.96*10^-4)*wc*((2*(Tp1*L2+Tp2*L1)/(L1+L2)) - 2*Tp1) - 0.055*L1*(Tp1-Tm1);
    RHS9 = (6.89*10^-5)*wc*(-Tp1*L2/(L1+L2) + Tp2*((L-L1-L2)/(L-L1)-L1/(L1+L2)) + Tp3*L2/(L-L1)) - (9.261*10^-3)*L2*(Tp2-Tm2);
    RHS10 =(7.49*10^-4)*wc*((Tpi) - (Tp2*(L-L1-L2)+Tp3*L2)/(L-L1)) - 0.09861*(L-L1-L2)*(Tp3-Tm3);
    
    
    dpower =Ro*(power/clambda)-(beta*power)/clambda+Pre*lambda;
    dPre = (beta/clambda)*power - lambda*Pre;
    dTf = (f/(mf*cf))*(3412000/3600)*power - ((Ufc*Afc)/(mf*cf))*(1/3600)*(Tf-T1);
    dT1 = ((1-f)/(2*mc*cc))*(3412000/3600)*power + ((Ufc*Afc)/(2*mc*cc))*(1/3600)*(Tf-T1) - (wc/mc)*(T1-(Tin));
    dT2 = ((1-f)/(2*mc*cc))*(3412000/3600)*power + ((Ufc*Afc)/(2*mc*cc))*(1/3600)*(Tf-T1) - (wc/mc)*(T2-T1);
    
    dTpi = (T2 - Tpi - 0.8207)/10.13;
    
    dL1 = ind(1,1)*RHS1 + ind(1,2)*RHS2 + ind(1,3)*RHS3 + ind(1,4)*RHS4;
    dL2 = ind(2,1)*RHS1 + ind(2,2)*RHS2 + ind(2,3)*RHS3 + ind(2,4)*RHS4;
    dpS = ind(3,1)*RHS1 + ind(3,2)*RHS2 + ind(3,3)*RHS3 + ind(3,4)*RHS4;
    dho = 0;%ind(4,1)*RHS1 + ind(4,2)*RHS2 + ind(4,3)*RHS3 + ind(4,4)*RHS4;
    dTm1 = ind(5,1)*RHS1 + ind(5,2)*RHS2 + ind(5,3)*RHS3 + ind(5,4)*RHS4 + ind(5,5)*RHS5;
    dTm2 = ind(6,6)*RHS6;
    dTm3 = ind(7,1)*RHS1 + ind(7,2)*RHS2 + ind(7,3)*RHS3 + ind(7,4)*RHS4 + ind(7,7)*RHS7;
    dTp1 = ind(8,1)*RHS1 + ind(8,2)*RHS2 + ind(8,3)*RHS3 + ind(8,4)*RHS4 + ind(8,8)*RHS8;
    dTp2 = ind(9,9)*RHS9;
    dTp3 = ind(10,1)*RHS1 + ind(10,2)*RHS2 + ind(10,3)*RHS3 + ind(10,4)*RHS4 + ind(10,10)*RHS10;
    
    dTin = (Tp1 - Tin - 7.3946 )/30.8;
    
     
    RHS = (mw*(hfP - vf*144/778.17) + (hg-hf)/A + B*(hg-hf)/(A*(A-B)));
    dpP = (Q*.948 + (h - hf + B*(hg-hf)/(A-B))*Ws + (hcl - hf + B*(hg-hf)/(A-B))*Wsp)/RHS;
    Ws = dT1*3.795 + dTpi*23.46 + dTp1*22.02 + dTin*47.22;
    
    power = power + (dpower * delt);
    Pre = Pre + (dPre * delt);
    Tf = Tf + (dTf * delt);
    T1 = T1 + (dT1 * delt);
    T2 = T2 + (dT2 * delt);
    Tpi = Tpi + (dTpi * delt);
    L1 = L1 + (dL1 * delt);
    L2 = L2 + (dL2 * delt);
    pS = pS + (dpS * delt);
    Tm1 = Tm1 + (dTm1 * delt);
    Tm2 = Tm2 + (dTm2 * delt);
    Tm3 = Tm3 + (dTm3 * delt);
    Tp1 = Tp1 + (dTp1 * delt);
    Tp2 = Tp2 + (dTp2 * delt);
    Tp3 = Tp3 + (dTp3 * delt);
    Tin = Tin + (dTin * delt);
    pP = pP + (delt * dpP);
    
    vf = XSteamUS('vL_p',pP);
    vg = XSteamUS('vV_p',pP);
    hf = XSteamUS('hL_p',pP); 
    hg = XSteamUS('hV_p',pP);
    A = (R*(Tsat+460.67)/(Vs - R*ms*TsatP/144 - pP*mw*vfP))/144;
    B = pP*vf/(Vs - R*ms*TsatP/144 - pP*mw*vfP);
    
  
    chan(i,1) = t;
    chan(i,2) = power;
    chan(i,3) = Tf;
    chan(i,4) = T1;
    chan(i,5) = T2;
    chan(i,6) = wc;
    chan(i,7) = Ro;
    
    chan(i,8) = Tpi;
    chan(i,9) = L1;
    chan(i,10) = L2;
    chan(i,11) = pS;
    chan(i,12) = Tm1;
    chan(i,13) = Tm2;
    chan(i,14) = Tm3;
    chan(i,15) = Tp1;
    chan(i,16) = Tp2;
    chan(i,17) = Tp3;
    
    chan(i,18) = Tin;
    chan(i,19) = Pre;
    
    chan(i,20) = pP;
    
    i = i+1;
    t = t + delt;
    
end

figure(1)
plot(chan(:,1),chan(:,2),'LineWidth',2);
title('Change in Reactor Thermal Power for 1 cent External Reactivity Insertion')
ylabel('Reactor Thermal Power (MW)')
xlabel('Time (sec)')
grid on

figure(2)
plot(chan(:,1),(chan(:,3)),'LineWidth',2);
title('Change in Fuel Temperature for 1 cent Increase in Reactivity')
ylabel('Fuel Temperature (F)')
xlabel('Time (sec)')
grid on

figure(3)
plot(chan(:,1),(chan(:,4)),'LineWidth',2)
title('Change in Coolant Node 1 for 1 cent External Reactivity Insertion')
ylabel('Coolant Node 1 Temperature (F)')
xlabel('Time (sec)')
grid on

figure(4)
plot(chan(:,1),(chan(:,5)),'LineWidth',2);
title('Change in Coolant Node 2 for 1 cent External Reactivity Insertion')
ylabel('Coolant Node 2 Temperature (F)')
xlabel('Time (sec)')
grid on

figure(5)
plot(chan(:,1),chan(:,6),'LineWidth',2);
title('Change in Coolant Mass Flow Rate for 1 cent External Reactivity Insertion')
ylabel('Coolant Mass Flow Rate (lbm/s)')
xlabel('Time (sec)')
grid on

figure(6)
plot(chan(:,1),chan(:,7),'LineWidth',2);
title('')
ylabel('System Reactivity')
xlabel('Time (sec)')
grid on

figure(7)
subplot(311)
plot(chan(:,1),chan(:,9),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Subcooled (ft)')
xlabel('time (sec)')
title('')
subplot(312)
plot(chan(:,1),chan(:,10),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Boiling (ft)')
xlabel('time (sec)')
subplot(313)
plot(chan(:,1),73-chan(:,9)-chan(:,10),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Superheated (ft)')
xlabel('time (sec)')

figure(8)
plot(chan(:,1),chan(:,11),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Steam generator pressure (psia)')
xlabel('time (sec)')
title('')


figure(9)
plot(chan(:,1),chan(:,12)-463.9013,chan(:,1),chan(:,13)-521.3345,chan(:,1),chan(:,14)-547.2716,'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Tube metal temperature (F)')
xlabel('time (sec)')
title('')
legend('Tm1','Tm2','Tm3','Location','South')

figure(10)
plot(chan(:,1),chan(:,15)-481.4203,chan(:,1),chan(:,16)-534.0132,chan(:,1),chan(:,17)-553.8418,'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Primary fluid temperature (F)')
xlabel('time (sec)')
title('')
legend('Tp1','Tp2','Tp3','Location','South')

figure(11)
plot(chan(:,1),chan(:,20),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Primary Coolant Pressure (psia)')
xlabel('time (sec)')
title('')


