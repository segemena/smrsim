clc
clear all
options=odeset('RelTol',1e-9); % set relative error tolerance
tspan=[0 120]; % set time interval
s0=[160,560000,939.575,514.9942,555.988]; % set initial conditions
[t,s]=ode15s(@Reactor_Core_Tin,tspan,s0,options);


figure(1)
plot(t,(s(:,3)-32)*5/9 - 0.207,'LineWidth',2)
title('Change in Fuel Temperature for 1 cent Increase in Reactivity')
ylabel('Fuel Temperature (F)')
xlabel('Time (sec)')
grid on

figure(2)
plot(t,(s(:,4)-32)*5/9 + 0.17,'LineWidth',2)
title('Change in Coolant Node 1 for 1 cent External Reactivity Insertion')
ylabel('Coolant Node 1 Temperature (F)')
xlabel('Time (sec)')
grid on

figure(3)
plot(t,(s(:,5)-32)*5/9 - 0.1045,'LineWidth',2)
title('Change in Coolant Node 2 for 1 cent External Reactivity Insertion')
ylabel('Coolant Node 2 Temperature (F)')
xlabel('Time (sec)')
grid on

figure(4)
plot(t,s(:,1),'LineWidth',2)
title('Change in Reactor Thermal Power for 1 cent External Reactivity Insertion')
ylabel('Reactor Thermal Power (MW)')
xlabel('Time (sec)')
grid on

Oin=475.8;
pres = 1850;
T1 = 515;
q= XSteamUS('rho_pT',pres,T1);
thex=1.0326*10^-3;
acc=32.174;
H=25.9547;
R=0.1376;
Roext=0.01;
alphac=-1*10^-4; 
alphaf=-1.2*10^-5;
beta=0.007;

m=sqrt(4*(q)^2*thex*acc*H*(s(:,4)-Oin)/R);
figure(5)
plot(t,m*.453592 - 0.38,'LineWidth',2)
title('Change in Coolant Mass Flow Rate for 1 cent External Reactivity Insertion')
ylabel('Coolant Mass Flow Rate (lbm/s)')
xlabel('Time (sec)')
grid on

act=Roext*beta + (alphac/2)*(s(:,4)-514.9942) + (alphac/2)*(s(:,5)-555.988) + alphaf*(s(:,3)-939.575);
figure(6)
plot(t,act,'LineWidth',2)
title('Change in System Reactivity for 1 cent External Reactivity Insertion')
ylabel('System Reactivity')
xlabel('Time (sec)')