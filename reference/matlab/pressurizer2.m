clc
clear;
delt =0.005;
t=0;
i=1;
% pressurizer model developed by utilizing approach 2 

%% initial values %%
P = 1800; % Pressurizer pressure (psia)
Q = 0; % Heater Input (kw)
Wsp = 0; % Sparaying rate (lb/sec)
Ws = 0; % Surging rate (lb/sec)
Tsat = XSteamUS('Tsat_p',P); % saturation temperature (F)
vf = XSteamUS('vL_p',P); % specific volume of saturated liquid (ft^3/lbm)
vg = XSteamUS('vV_p',P); % specific volume of saturated vapor (ft^3/lbm)
hf = XSteamUS('hL_p',P); % enthalpy of saturated liquid (Btu/lbm)
hg = XSteamUS('hV_p',P); % enthalpy of saturated vapor (Btu/lbm)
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

A = (R*(Tsat+460.67)/(Vs - R*ms*TsatP/144 - P*mw*vfP))/144
B = P*vf/(Vs - R*ms*TsatP/144 - P*mw*vfP)
%%

while ( t <=120)
    if ( (t > 4.996) && (t<5.004) )
        Q = Q + 0;
        Ws = Ws + (0);
        Wsp = Wsp + 0;
    end
    if Ws >= 0
        h = hhl;
    elseif Ws < 0
        h = hf;
    end
    RHS = (mw*(hfP - vf*144/778.17) + (hg-hf)/A + B*(hg-hf)/(A*(A-B)));
    dP = (Q*.948 + (h - hf + B*(hg-hf)/(A-B))*Ws + (hcl - hf + B*(hg-hf)/(A-B))*Wsp)/RHS;  
    
  
    P = P + (delt * dP);
    
    vf = XSteamUS('vL_p',P);
    vg = XSteamUS('vV_p',P);
    hf = XSteamUS('hL_p',P); 
    hg = XSteamUS('hV_p',P);
    A = (R*(Tsat+460.67)/(Vs - R*ms*TsatP/144 - P*mw*vfP))/144;
    B = P*vf/(Vs - R*ms*TsatP/144 - P*mw*vfP);
    
    chan(i,1) = t;
    chan(i,2) = P;
    i = i+1;
    t = t + delt;
    
end
clf
figure(2);
plot(chan(:,1),chan(:,2),'r');
ylabel('Pressure (psia)');xlabel('Time (sec)')
grid on