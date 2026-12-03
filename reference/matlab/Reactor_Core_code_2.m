clc

%% non-constant specific heat for fuel and coolant %%
delt =0.005;
t=0;
i=1;

beta=0.007;
lambda=0.1;
clambda=20*10^-6;
Rext=0;
alphac=-1*10^-4; 
alphaf=-1.2*10^-5; 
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
power = 160.000;
Pre = 560000;
Tf = 939.575;
T1 = 514.9942;
Oin = 474;
T2 = 555.988;
cc = XSteamUS('Cp_pt',pres,T1);
cf = 1*10^-8*(Tf)^2 - 6*10^-5*(Tf) + 0.155;
q = XSteamUS('rho_pT',pres,T1);

while ( t <=140 )
    if ( (t > 9.999) && (t<10.001) )
        Rext = Rext + 0.01;
        Oin = Oin + 0;
        pres = pres + 0;
    end
    cc = XSteamUS('Cp_pt',pres,T1);
    cf = 1*10^-8*(Tf)^2 - 6*10^-5*(Tf) + 0.155;
    q = XSteamUS('rho_pT',pres,T1);
    wc =sqrt(2*q*thex*acc*H*(T1-Oin)/alpha);
    Ro =Rext*beta + (alphac/2)*(T1-514.9942) + (alphac/2)*(T2-555.988) + alphaf*(Tf-939.575);
    
    
    dpower =Ro*(power/clambda)-(beta*power)/clambda+Pre*lambda;
    dPre = (beta/clambda)*power - lambda*Pre;
    dTf = (f/(mf*cf))*(3412000/3600)*power - ((Ufc*Afc)/(mf*cf))*(1/3600)*(Tf-T1);
    dT1 = ((1-f)/(2*mc*cc))*(3412000/3600)*power + ((Ufc*Afc)/(2*mc*cc))*(1/3600)*(Tf-T1) - (wc/mc)*(T1-Oin);
    dT2 = ((1-f)/(2*mc*cc))*(3412000/3600)*power + ((Ufc*Afc)/(2*mc*cc))*(1/3600)*(Tf-T1) - (wc/mc)*(T2-T1);
    
    power = power + (dpower * delt);
    Pre = Pre + (dPre * delt);
    Tf = Tf + (dTf * delt);
    T1 = T1 + (dT1 * delt);
    T2 = T2 + (dT2 * delt);
  
    chan(i,1) = t;
    chan(i,2) = power;
    chan(i,3) = Tf;
    chan(i,4) = T1;
    chan(i,5) = T2;
    chan(i,6) = wc;
    chan(i,7) = Ro;
    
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
plot(chan(:,1),(chan(:,3)-32)*5/9 - 0.207,'LineWidth',2);
title('Change in Fuel Temperature for 1 cent Increase in Reactivity')
ylabel('Fuel Temperature (F)')
xlabel('Time (sec)')
grid on
figure(3)
plot(chan(:,1),(chan(:,4)-32)*5/9 + 0.17,'LineWidth',2)
title('Change in Coolant Node 1 for 1 cent External Reactivity Insertion')
ylabel('Coolant Node 1 Temperature (F)')
xlabel('Time (sec)')
grid on
figure(4)
plot(chan(:,1),(chan(:,5)-32)*5/9 - 0.1045,'LineWidth',2);
title('Change in Coolant Node 2 for 1 cent External Reactivity Insertion')
ylabel('Coolant Node 2 Temperature (F)')
xlabel('Time (sec)')
grid on
figure(5)
plot(chan(:,1),chan(:,6)*.453592 - 0.38,'LineWidth',2);
title('Change in Coolant Mass Flow Rate for 1 cent External Reactivity Insertion')
ylabel('Coolant Mass Flow Rate (lbm/s)')
xlabel('Time (sec)')
grid on
figure(6)
plot(chan(:,1),chan(:,7),'LineWidth',2);
title('Change in System Reactivity for 1 cent External Reactivity Insertion')
ylabel('System Reactivity')
xlabel('Time (sec)')
