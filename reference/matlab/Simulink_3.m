clc
% code for getting plots from MATLAB/Simulink Complete Model_5
% The combination of Reactor Core, Steam Generator and Pressurizer Models

figure(1)
plot(tout,P,'LineWidth',2);
title('Reactor Power Profile')
ylabel('Reactor Thermal Power (MW)')
xlabel('Time (sec)')
grid on


figure(2)
plot(tout,Tf,'LineWidth',2);
title('')
ylabel('Fuel Temperature (^oC)')
xlabel('Time (sec)')
grid on
figure(3)
plot(tout,Tc1,'LineWidth',2)
title('')
ylabel('Coolant Node 1 Temperature (^oC)')
xlabel('Time (sec)')
grid on
figure(4)
plot(tout,Tc2,'LineWidth',2);
title('')
ylabel('Coolant Node 2 Temperature (^oC)')
xlabel('Time (sec)')
grid on
figure(5)
plot(tout,Mc,'LineWidth',2);
title('')
ylabel('Coolant Mass Flow Rate (kg/s)')
xlabel('Time (sec)')
grid on
figure(6)
plot(tout,Rho,'LineWidth',2);
title('')
ylabel('System Reactivity')
xlabel('Time (sec)')
grid on

figure(7);
subplot(311)
plot(tout,(L1),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Subcooled (m)')
xlabel('time (sec)')
title('')
subplot(312)
plot(tout,(L2),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Boiling (m)')
xlabel('time (sec)')
subplot(313)
plot(tout,(73-L1-L2),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Superheat (m)')
xlabel('time (sec)')

figure(8)
plot(tout,(pS),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Steam generator pressure (MPa)')
xlabel('time (sec)')
title('')


figure(9)
plot(tout,Tm1-463.848088152993,'r',tout,Tm2-521.280328824006,'b',tout,Tm3-547.238334885627,'m','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Tube metal temperatures (^oF)')
xlabel('time (sec)')
title('')
legend('Tm1','Tm2','Tm3','Location','South')

figure(10)
plot(tout,Tp1-481.362217004196,'r',tout,Tp2-533.959435528488,'b',tout,Tp3-553.810514165757,'m','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Primary coolant temperatures (^oC)')
xlabel('time (sec)')
title('')
legend('Tp1','Tp2','Tp3','Location','South')


figure(11)
plot(tout,pP,'Linewidth',2)
grid on
set(gca,'Fontsize', 12)
ylabel('Primary coolant pressure (psi)')
xlabel('time (sec)')
title('')
legend('pP','Location','South')

figure(12)
plot(tout,Pmech,'Linewidth',2)
grid on
set(gca,'Fontsize', 12)
ylabel('Mechanical Power (MW)')
xlabel('time (sec)')
title('')
legend('Pmech','Location','South')
