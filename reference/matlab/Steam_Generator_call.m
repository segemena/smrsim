clc
clear all
options=odeset('RelTol',1e-6); % set relative error tolerance
tspan=[0 100]; % set time interval
s0=[13.2821, XSteamUS('h_pT',450,300), 0.15528189503733, 71.3279, XSteamUS('h_pT',450,470), 457.2495, 496.1757, 528.2723]; % set initial conditions
[t,s]=ode15s(@Steam_Generator_2,tspan,s0,options);


figure(1)
plot(t,s(:,1),'LineWidth',2)
title('Helical-coil steam generator')
ylabel('Subcooled Region Length L_1_3 (ft)')
xlabel('Time (sec)')
grid on

figure(2)
plot(t,s(:,2),'LineWidth',2)
title('Helical-coil steam generator')
ylabel('Feedwater enthalpy (Btu/lbm)')
xlabel('Time (sec)')
grid on

figure(3)
plot(t,s(:,3),'LineWidth',2)
title('Helical-coil steam generator')
ylabel('Feedwater flow rate (lbm/s)')
xlabel('Time (sec)')
grid on

figure(4)
plot(t,s(:,4)-s(:,1),'LineWidth',2)
title('Helical-coil steam generator')
ylabel('Boiling Region Length L_3_5 (ft)')
xlabel('Time (sec)')
grid on

figure(5)
plot(t,73-s(:,4),'LineWidth',2)
title('Helical-coil steam generator')
ylabel('Superheated Region Length L_5_7 (ft)')
xlabel('Time (sec)')
grid on

figure(6)
plot(t,s(:,5),'LineWidth',2)
title('Helical-coil steam generator')
ylabel('Superheated region enthalpy (Btu/lbm)')
xlabel('Time (sec)')
grid on

figure(7)
plot(t,s(:,6),t,s(:,7),t,s(:,8),'LineWidth',2)
title('Helical-coil steam generator')
ylabel('tube metal temperatures (F)')
xlabel('Time (sec)')
grid on
legend('Subcooled T_m_2','Boiling T_m_4','Superheated T_m_6','Location','East')

