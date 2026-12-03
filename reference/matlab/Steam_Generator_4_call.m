clc
clf
clear all

global Tpi mpi msi mso hi

Tpi = 555.1627;                 % 1.05*Tpi=582.92
mpi = 1561.5;                   % 1.05*mpi=1639.575
msi = 157.143;                  % 1.05*msi=165
mso = 157.143;
hi = 275.4635;

options=odeset('RelTol',1e-6); % set relative error tolerance
tspan=[0 100]; % set time interval
s0=[9.5, 58, 450, 1243.8, 463.8838, 521.3037, 547.2620, 481.4006, 533.9836, 553.8336]; % set initial conditions
[t,s]=ode45(@Steam_Generator_4,tspan,s0,options);


figure(1);
subplot(311)
plot(t,s(:,1)-9.5,'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Subcooled (ft)')
xlabel('time (sec)')
title('')
subplot(312)
plot(t,s(:,2)-58,'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Boiling (ft)')
xlabel('time (sec)')
subplot(313)
plot(t,73-s(:,1)-s(:,2)-5.5,'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Superheated (ft)')
xlabel('time (sec)')

figure(2)
plot(t,s(:,3)-450,'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Steam generator pressure (psia)')
xlabel('time (sec)')
title('')

figure(3)
plot(t,s(:,4),'LineWidth',2);
grid on
set(gca,'Fontsize',12)
ylabel('Steam outler enthalpy (Btu/lbm)')
xlabel('time (sec)')
title('')

figure(4)
plot(t,s(:,5)-463.8838,t,s(:,6)-521.3037,t,s(:,7)-547.2620,'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Tube metal temperature (F)')
xlabel('time (sec)')
title('')
legend('Tm1','Tm2','Tm3','Location','South')

figure(5)
plot(t,s(:,8)-481.4,t,s(:,9)-533.98,t,s(:,10)-553.83,'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Primary fluid temperature (F)')
xlabel('time (sec)')
title('')
legend('Tp1','Tp2','Tp3','Location','South')
