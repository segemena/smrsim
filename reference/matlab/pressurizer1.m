clc
clear all;
delt =0.005;
t=0;
i=1;
% pressurizer model developed by utilizing approach 1 

%% initial values %%
P= 1800; % Pressurizer pressure (psia)
Q = 0; % Heater Input (kw)
Wsp = 0; % Sparaying rate (lb/sec)
Ws = 0; % Surging rate (lb/sec)
vf = XSteamUS('vL_p',P); % specific volume of saturated liquid (ft^3/lbm)
vg = XSteamUS('vV_p',P); % specific volume of saturated vapor (ft^3/lbm)
hf = XSteamUS('hL_p',P); % enthalpy of saturated liquid (Btu/lbm)
hg = XSteamUS('hV_p',P); % enthalpy of saturated vapor (Btu/lbm)
a= (hg-hf)/(vg-vf);
mw = 4129.55; % initial mass of liquid inside pressurizer (lbm)
ms = 458.57;  % initial mass of vapor inside pressurizer (lbm)
%%

hfP = 0.119; % partial derivative of hf respect to P (Btu/lbm/psi)
vfP = 4e-6; % partial derivative of vf respect to P (ft^3/lbm/psi)
vgP = -0.0002; % partial derivative of vg respect to P (ft^3/lbm/psi)
hhl = XSteamUS('h_pT',1800,555.1); % enthalpy of hot leg (Btu/lbm)
hcl = XSteamUS('h_pT',1800,474); % enthalpy of cold leg (Btu/lbm)

%%

while ( t <=120)
    if ( (t > 9.996) && (t<10.004) )
        Q = Q + 50;
        Ws = Ws + (0);
        Wsp = Wsp + 0;
    end
    if Ws >= 0
        h = hhl;
    elseif Ws < 0
        h = hf;
    end
    RHS = (mw*(hfP - vf*144/778.17) - a*(mw*vfP + ms*vgP));
    dP = (Q*.948 + (h - hf + a*vf)*Ws + (hcl - hf + a*vf)*Wsp)/RHS;  
    
  
    P = P + (delt * dP);
    
    vf = XSteamUS('vL_p',P);
    vg = XSteamUS('vV_p',P);
    hf = XSteamUS('hL_p',P); 
    hg = XSteamUS('hV_p',P);
    a= (hg-hf)/(vg-vf);
    
    chan(i,1) = t;
    chan(i,2) = P;
    i = i+1;
    t = t + delt;
    
end
clf
figure(1);
plot(chan(:,1),chan(:,2),'r');
ylabel('Pressure (psia)');xlabel('Time (sec)')
grid on
