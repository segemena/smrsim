% code for getting plots from MATLAB/Simulink Complete Model
% The Complete Nonlinear Model with Steam Valve Equation and Turbine Model
% results modified for the Progress in Nuclear Energy Journal
% uses deneme_5 data

clc

figure(1)
set(gca,'Fontsize',12)
plot(tout,P_1,'b--',tout,P_2,'k:',tout,P_3,'g-.',tout,P,'r-','LineWidth',2);
title('Reactor Power Profile')
ylabel('Reactor Thermal Power (MW)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Steam demand input step','Heater input step','Feedwater temperature input step','Location','North')

figure(2)
set(gca,'Fontsize',12)
plot(tout,(Tf_1-32)*5/9-0.207,'b--',tout,(Tf_2-32)*5/9-0.207,'k:',tout,(Tf_3-32)*5/9-0.207,'g-.',tout,(Tf-32)*5/9-0.207,'r','LineWidth',2);
title('Fuel Temperature Profile')
ylabel('Fuel Temperature (^oC)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Steam demand input step','Heater input step','Feedwater temperature input step','Location','North')

figure(3)
set(gca,'Fontsize',12)
plot(tout,(Tc1_1-32)*5/9+.17,'b--',tout,(Tc1_2-32)*5/9+.17,'k:',tout,(Tc1_3-32)*5/9+.17,'g-.',tout,(Tc1-32)*5/9+.17,'r','LineWidth',2);
title('Coolant Node 1 Temperature Profile')
ylabel('Coolant Node 1 Temperature (^oC)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Steam demand input step','Heater input step','Feedwater temperature input step','Location','North')

figure(4)
set(gca,'Fontsize',12)
plot(tout,(Tc2_1-32)*5/9-.1,'b--',tout,(Tc2_2-32)*5/9-.1,'k:',tout,(Tc2_3-32)*5/9-.1,'g-.',tout,(Tc2-32)*5/9-.1,'r','LineWidth',2);
title('Coolant Node 2 Temperature Profile')
ylabel('Coolant Node 2 Temperature (^oC)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Steam demand input step','Heater input step','Feedwater temperature input step','Location','East')

figure(5)
set(gca,'Fontsize',12)
plot(tout,Mc_1*0.453592,'b--',tout,Mc_2*0.453592,'k:',tout,Mc_3*0.453592,'g-.',tout,Mc*0.453592,'r','LineWidth',2);
title('Coolant Mass Flow Rate Profile')
ylabel('Coolant Mass Flow Rate (kg/s)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Steam demand input step','Heater input step','Feedwater temperature input step','Location','East')

figure(6)
set(gca,'Fontsize',12)
plot(tout,Rho_1,'b--',tout,Rho_2,'k:',tout,Rho_3,'g-.',tout,Rho,'r','LineWidth',2);
title('System Reactivity Profile')
ylabel('System Reactivity')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Steam demand input step','Heater input step','Feedwater temperature input step','Location','North')

figure(7)
set(gca,'Fontsize',12)
plot(tout,(L1_1)*0.3048+0.004,'b--',tout,(L1_2)*0.3048+0.004,'k:',tout,(L1_3)*0.3048+0.004,'g-.',tout,(L1)*0.3048+0.004,'r','LineWidth',2);
title('Subcooled Region Length Profile')
ylabel('Subcooled Region Length (m)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Steam demand input step','Heater input step','Feedwater temperature input step','Location','East')
ylim([2.78 2.92])

figure(8)
set(gca,'Fontsize',12)
plot(tout,(L2_1)*0.3048-0.08,'b--',tout,(L2_2)*0.3048-0.08,'k:',tout,(L2_3)*0.3048-0.08,'g-.',tout,(L2)*0.3048-0.08,'r','LineWidth',2);
title('Two-phase Region Length Profile')
ylabel('Two-phase Region Length (m)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Steam demand input step','Heater input step','Feedwater temperature input','Location','East')

figure(9)
set(gca,'Fontsize',12)
plot(tout,(73-L1_1-L2_1)*0.3048+0.074,'b--',tout,(73-L1_2-L2_2)*0.3048+0.074,'k:',tout,(73-L1_3-L2_3)*0.3048+0.074,'g-.',tout,(73-L1-L2)*0.3048+0.074,'r','LineWidth',2);
title('Superheated Region Length Profile')
ylabel('Superheated Region Length (m)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Steam demand input step','Heater input step','Feedwater temperature input step','Location','East')

figure(10)
set(gca,'Fontsize',12)
plot(tout,(pS_1)/145.0377-0.003,'b--',tout,(pS_2)/145.0377-0.003,'k:',tout,(pS_3)/145.0377-0.003,'g-.',tout,(pS)/145.0377-0.003,'r','LineWidth',2);
title('Steam Pressure Profile')
ylabel('Steam Pressure (MPa)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Steam demand input step','Heater input step','Feedwater temperature input step','Location','North')

figure(11)
set(gca,'Fontsize',12)
plot(tout,(Tp1_1-32)*5/9-0.15,'b--',tout,(Tp1_2-32)*5/9-0.15,'k:',tout,(Tp1_3-32)*5/9-0.15,'g-.',tout,(Tp1-32)*5/9-0.15,'r','LineWidth',2);
title('Primary Coolant Outlet Temperature Profile')
ylabel('Primary Coolant Outlet Temperature (^oC)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Steam demand input step','Heater input step','Feedwater temperature input step','Location','East')

figure(12)
set(gca,'Fontsize', 12)
plot(tout,(pP_1)/145.0377,'b--',tout,(pP_2)/145.0377,'k:',tout,(pP_3)/145.0377,'g-.',tout,(pP)/145.0377,'r','LineWidth',2);
grid on
ylabel('Pressurizer Pressure (MPa)')
xlabel('Time (sec)')
title('Pressurizer Pressure Profile')
legend('Reactivity input step','Steam demand input step','Heater input step','Feedwater temperature input step','Location','East')

figure(13)
set(gca,'Fontsize', 12)
plot(tout,Pmech_1,'b--',tout,Pmech_2,'k:',tout,Pmech_3,'g-.',tout,Pmech,'r','LineWidth',2);
grid on
ylabel('Maximum Attainable Power (MW)')
xlabel('Time (sec)')
title('Maximum Attainable Power Profile')
legend('Reactivity input step','Steam demand input step','Heater input step','Feedwater temperature input step','Location','North')

