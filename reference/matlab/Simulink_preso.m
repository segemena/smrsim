% code for getting plots from MATLAB/Simulink Complete Model
% The Complete Nonlinear Model with Steam Valve Equation and Turbine Model
% results modified for the Comprehensive Exam

clc

figure(1)
plot(tout,P,'b','LineWidth',2);
title('Reactor Power Profile')
ylabel('Reactor Thermal Power (MW)')
xlabel('Time (sec)')
set(gca,'Fontsize',14)
grid on


figure(2)
plot(tout,(Tf-32)*5/9-0.207,'b','LineWidth',2);
title('Fuel Temperature Profile')
ylabel('Fuel Temperature (^oC)')
xlabel('Time (sec)')
set(gca,'Fontsize',14)
grid on


figure(3)
set(gca,'Fontsize',12)
plot(tout,(Tc1-32)*5/9+.17,'b','LineWidth',2);
title('Coolant Node 1 Temperature Profile')
ylabel('Coolant Node 1 Temperature (^oC)')
xlabel('Time (sec)')
grid on


figure(4)
set(gca,'Fontsize',12)
plot(tout,(Tc2-32)*5/9-.1,'b','LineWidth',2);
title('Coolant Node 2 Temperature Profile')
ylabel('Coolant Node 2 Temperature (^oC)')
xlabel('Time (sec)')
grid on


figure(5)
plot(tout,Mc*0.453592,'b','LineWidth',2);
title('Coolant Mass Flow Rate Profile')
ylabel('Coolant Mass Flow Rate (kg/s)')
xlabel('Time (sec)')
set(gca,'Fontsize',14)
grid on


figure(6)
plot(tout,Rho,'b','LineWidth',2);
title('System Reactivity Profile')
ylabel('System Reactivity')
xlabel('Time (sec)')
grid on
set(gca,'Fontsize',14)


figure(7)
subplot(311)
set(gca,'Fontsize',12)
plot(tout,L1*0.3048+0.004,'b','LineWidth',2);
grid on
ylabel({'a';'Subcooled (m)'})
title('Region Length Profiles')
subplot(312)
set(gca,'Fontsize',12)
plot(tout,L2*0.3048-0.08,'b','LineWidth',2);
grid on
ylabel({'b';'Two-phase (m)'})
subplot(313)
set(gca,'Fontsize',12)
plot(tout,(73-L1-L2)*0.3048+0.074,'b','LineWidth',2);
grid on
ylabel({'c';'Superheated (m)'})
xlabel('Time (sec)')



figure(8)
plot(tout,(pS)/145.0377-0.003,'b','LineWidth',2);
title('Steam Pressure Profile')
ylabel('Steam Pressure (MPa)')
xlabel('Time (sec)')
set(gca,'Fontsize',14)
grid on


figure(9)
set(gca,'Fontsize',12)
plot(tout,(Tp1-32)*5/9-0.15,'b','LineWidth',2);
title('Primary Coolant Outlet Temperature Profile')
ylabel('Primary Coolant Outlet Temperature (^oC)')
xlabel('Time (sec)')
grid on


figure(10)
plot(tout,(pP)/145.0377,'b','LineWidth',2);
grid on
ylabel('Pressurizer Pressure (MPa)')
xlabel('Time (sec)')
title('Pressurizer Pressure Profile')
ylim([12.3 12.5])
set(gca,'Fontsize',14)


figure(11)
plot(tout,Pmech,'b','LineWidth',2);
grid on
ylabel('Maximum Attainable Power (MW)')
xlabel('Time (sec)')
title('Maximum Attainable Power Profile')
set(gca,'Fontsize',14)


figure(12)
set(gca,'Fontsize',12)
plot(tout,(Tc2-555.96)*5/9,'b--',tout,(Tavg-514.55)*5/9,'r',tout,(Tdr-473.97)*5/9,'k:','LineWidth',2);  
title('Primary Coolant Temperatures without Control System')
ylabel('Change in Primary Coolant Temperatures (^oC)')
xlabel('Time (sec)')
grid on
legend('Hot leg riser temperature','Primary coolant average temperature','Downcomer temperature','Location','East')


figure(13)
set(gca,'Fontsize',12)
plot(tout,Error,'b','LineWidth',2);
grid on
ylabel('Error Signal')
xlabel('Time (sec)')
title('Temperature Error Signal Profile')


figure(14)
plot(tout,Tc2/Tc2(1)-Tci/Tci(1),'b','LineWidth',2);
grid on
ylabel('Normalized Temperature Difference')
xlabel('Time (sec)')
title({'Normalized Temperature Difference'; 'Profile'})
set(gca,'Fontsize',14)


figure(15)
set(gca,'Fontsize',12)
plot(tout,qCore,'b','LineWidth',2);
grid on
ylabel('Density (lbm/ft^3)')
xlabel('Time (sec)')
title('Core Coolant Density Profile')

figure(16)
set(gca,'Fontsize',12)
plot(tout,(ref-32)*5/9-0.5,'b','LineWidth',2);
title('Controller Reference Temperature Profile')
ylabel({'Controller Reference'; 'Temperature (^oC)'})
xlabel('Time (sec)')
set(gca,'Fontsize',14)
grid on
