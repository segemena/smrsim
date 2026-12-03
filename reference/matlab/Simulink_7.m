% Code for Getting Plots for Isolated Steam Generator Model
% Using Steam_Gen_7 Simulink Model

clc

figure(7);
subplot(311)
plot(tout,L1*0.3048+0.004,'b','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel({'a';'Subcooled (m)'})
title('Region Length Profiles')
subplot(312)
plot(tout,L2*0.3048-0.08,'b','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel({'b';'Two-phase (m)'})
subplot(313)
plot(tout,(73-L1-L2)*0.3048+0.074,'b','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel({'c';'Superheated (m)'})
xlabel('Time (sec)')


figure(8)
plot(tout,pS/145.0377-0.0019,'b','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Steam Pressure (MPa)')
xlabel('Time (sec)')
title('Steam Pressure Profile')


figure(9)
subplot(311)
plot(tout,(Tm1-32)*5/9,'b','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel({'a';'Subcooled (^oC)'})
title('Tube Metal Temperature Profiles')
subplot(312)
plot(tout,(Tm2-32)*5/9,'b','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel({'b';'Two-phase (^oC)'})
subplot(313)
plot(tout,(Tm3-32)*5/9,'b','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel({'c';'Superheated (^oC)'})
xlabel('Time (sec)')


figure(10)
subplot(311)
plot(tout,(Tp1-32)*5/9-0.15,'b','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel({'a';'Subcooled (^oC)'})
title('Primary Coolant Temperature Profiles')
subplot(312)
plot(tout,(Tp2-32)*5/9,'b','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel({'b';'Two-phase (^oC)'})
subplot(313)
plot(tout,(Tp3-32)*5/9,'b','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel({'c';'Superheated (^oC)'})
xlabel('Time (sec)')