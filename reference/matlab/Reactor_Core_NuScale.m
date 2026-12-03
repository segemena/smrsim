clc
clear all
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% NuScale Reactor Analysis %%
%                   Fuel Assembly
% 1/2 Height of Standard 17x17 PWR Enriched UO2 Fuel              
% Zircaloy Cladding, 
% Each has 24 guide tube locations and a central instrument tube,
% Core consists of 37 fuel assembly.
% assembly pitch                    8.466 in
% fuel rod outside diameter         .374 in
% pellet outside diamater           .322 in
% clad thickness                    .0224 in
% gap thickness                     3.6*10^-3 in
% pin pitch                         .496 in
%                   Thermodynamics
% reactor thermal power             160 MWt
% cold leg temperature              247.9 C (478.1 F) 474
% hot log temperature               288.85 C (551.9 F) 556                                          
% reactor core avg coolant temp     268.375 C (515 F) 
% operating pressure                12.76 Mpa (1850 psia)
% density of ordinary water         48.54 lb/ft^3
%                                   @ 2000 psia & 520 F
% viscosity of ordinary water       .249 lb/hr-ft
%                                   @ 2000 psia & 520 F
% specific heat of ordinary water   1.19 Btu/lb-F
%                                   @ 2000 psia & 520 F
% thermal conductivity              .346 Btu/hr-ft-F
%                                   @ 2000 psia & 520 F
% coolant mass flow rate            700 kg/s (1543.2 lb/s)
% thermal conductivity Zirconium    ~11 Btu/hr-ft-F 
% thermal conductivity UO2          2.4 Btu/hr-ft-F @ 1000 F
% gap heat transfer coeff. (PWR)    1000 Btu/hr-ft^2-F
% specific heat of UO2              .1115 Btu/lb-F
% density of UO2                    10.96 g/cm^3
%%
p = .496; 
d = .374;
rf = .322/2;
tc = 0.0224;
tg = 3.6*10^-3;
f = .975;
Nfa = 37;
Nrod = 289;
Nfrod = 264;
H = 2/(.3048); % active core height (ft)
wc = 1543.2; % mass flow rate of coolant (lb/s), ~700 kg/s (1561.5)
kc = 11;
kf = 2.4;
Pth = 160;
Tcavg= 515;
Tcin = 474;
cc = XSteamUS('Cp_pt',1850,Tcavg);
mu = XSteamUS('my_pT',1850,Tcavg);
k = .346;
q = XSteamUS('rho_pT',1850,Tcavg); % average density of water in the core (lb/ft^3)
hg = 1000;
qf = 10.96;

Afch = p^2 - pi*(d/2)^2 % single channel flow area (in^2)
Pwch = pi*d % wetted perimeter (in)
De = 4*(Afch)/(Pwch) % single channel equivalent(hydraulic) diameter (in)
Af = Nfa*Nrod*Afch*(1/12)^2 % total flow area in the core (ft^2)
Vcore = H*Af % total coolant volume in the core (ft^3)
mc = Vcore*q % coolant mass in the core (lb)
v = wc*H/mc % average velocity of coolant in the core (ft/s) 
Re = (De*v*q*3600)/(mu*12) % Reynolds number
% Re<2100 laminar flow: Re>4000 turbulent flow
% Dittus-Boelter Correlation
Pr = (cc*mu)/k % Prandtl number
C = 0.042*(p/d)-0.024
hs = C*(k*12/De)*Re^0.8*Pr^(1/3) % surface heat transfer coefficient (Btu/hr-ft^2-F)
Ach = pi*(d/12)*H % heat transfer area for single
Afc = Nfa*Nfrod*Ach % total heat transfer area
qavg = Pth*1000/(H*Nfa*Nfrod)% average rod linear power (kw/ft)
Rs = 1/(hs*pi*(d/12)*H)% surface heat transfer resistance
deltaT1 = qavg*f*Rs*3412*H
Ts = deltaT1 + Tcavg % cladding surface temperature
Rc = (1/(2*pi*kc*H))*log((rf+tg+tc)/(rf+tg))% cladding heat transfer coefficient
deltaT2 = qavg*f*Rc*3412*H
Tg = deltaT2 + Ts % cladding inner surface temperature
Rg = 1/(2*pi*(rf/12)*hg*H)
deltaT3 = qavg*f*Rg*3412*H
Tf = deltaT3 + Tg % fuel pellet surface temperature
Rf = 1/(4*pi*kf*H)
deltaT4 = qavg*f*Rf*3412*H
Tm = deltaT4 + Tf
R = Rs + Rc + Rg + Rf
Ufc = 1/(R*pi*(d/12)*H)% overall heat transfer coefficient
%%
% *************this a check point where we can compare the calculated 
% result with the given data ****************************************
Error1 = Pth*1000*f - Ufc*Afc*(Tm-Tcavg)/3412 %thermal power match

wccal = ((((1-f)/2)*(Pth*1000)+ (Ufc*Afc)*(Tm-Tcavg)/(2*3412))/(cc*(Tcavg-Tcin)/3412))/3600
Error2 = wc*.4536 - (wccal*.4536)
%%
Vfs = pi*(rf*2.54)^2*(H*.3048*100)% fuel volume inside one fuel rod (cm^3)
Vfuel = Vfs*Nfrod*Nfa
mf = Vfuel*qf/(.4536*1000) % total fuel mass in the core (lb)
