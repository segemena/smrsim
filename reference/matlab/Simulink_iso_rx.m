% Code for Getting Plots for Isolated Reactor Core Model
% Using ReactorCore3 Simulink Model

clc

figure(1)
set(gca,'Fontsize',12)
plot(tout,P_1,'--b',tout,P,'r','LineWidth',2);
title('Reactor Power Profile')
ylabel('Reactor Thermal Power (MW)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Temperature input step','Location','East')

figure(2)
set(gca,'Fontsize',12)
plot(tout,(Tf_1-32)*5/9-0.207,'--b',tout,(Tf-32)*5/9-0.207,'r','LineWidth',2);
title('Fuel Temperature Profile')
ylabel('Fuel Temperature (^oC)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Temperature input step','Location','East')

figure(3)
set(gca,'Fontsize',12)
plot(tout,(Tc2_1-32)*5/9-0.1045,'--b',tout,(Tc2-32)*5/9-0.1045,'r','LineWidth',2);
title('Coolant Node 2 Temperature Profile')
ylabel('Coolant Node 2 Temperature (^oC)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Temperature input step','Location','North')

figure(4)
set(gca,'Fontsize',12)
plot(tout,(Tc1_1-32)*5/9+.17,'--b',tout,(Tc1-32)*5/9+.17,'r','LineWidth',2);
title('Coolant Node 1 Temperature Profile')
ylabel('Coolant Node 1 Temperature (^oC)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Temperature input step','Location','North')

figure(5)
set(gca,'Fontsize',12)
plot(tout,mc_1*0.453592-0.38,'--b',tout,mc*0.453592-0.38,'r','LineWidth',2);
title('Coolant Mass Flow Rate Profile')
ylabel('Coolant Mass Flow Rate (kg/s)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Temperature input step','Location','South')
ylim([665 715])

figure(6)
set(gca,'Fontsize',12)
plot(tout,Rho_1,'--b',tout,Rho,'r','LineWidth',2);
title('System Reactivity Profile')
ylabel('System Reactivity')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Temperature input step','Location','South')

