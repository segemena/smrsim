% code for getting plots from MATLAB/Simulink Complete Model
% The combination of Reactor Core and Steam Generator Models
% results modified for the Nuclear Engineering and Design Journal

clc

figure(1)
set(gca,'Fontsize',12)
plot(tout,P_1,'--b',tout,P_2,'r',tout,P,':k','LineWidth',2);
title('Reactor Power Profile')
ylabel('Reactor Thermal Power (MW)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Feedwater temperature step','Feedwater flow input step','Location','North')

figure(2)
set(gca,'Fontsize',12)
plot(tout,(Tf_1-32)*5/9-0.207,'--b',tout,(Tf_2-32)*5/9-0.207,'r',tout,(Tf-32)*5/9-0.207,':k','LineWidth',2);
title('Fuel Temperature Profile')
ylabel('Fuel Temperature (^oC)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Feedwater temperature step','Feedwater flow input step','Location','North')

figure(3)
set(gca,'Fontsize',12)
plot(tout,(Tc2_1-32)*5/9-0.1045,'--b',tout,(Tc2_2-32)*5/9-0.1045,'r',tout,(Tc2-32)*5/9-0.1045,':k','LineWidth',2);
title('Coolant Node 2 Temperature Profile')
ylabel('Coolant Node 2 Temperature (^oC)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Feedwater temperature step','Feedwater flow input step','Location','North')

figure(4)
set(gca,'Fontsize',12)
plot(tout,Mc_1*0.453592-0.38,'--b',tout,Mc_2*0.453592-0.38,'r',tout,Mc*0.453592-0.38,':k','LineWidth',2);
title('Coolant Mass Flow Rate Profile')
ylabel('Coolant Mass Flow Rate (kg/s)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Feedwater temperature step','Feedwater flow input step','Location','North')

figure(5)
set(gca,'Fontsize',12)
plot(tout,Rho_1,'--b',tout,Rho_2,'r',tout,Rho,':k','LineWidth',2);
title('System Reactivity Profile')
ylabel('System Reactivity')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Feedwater temperature step','Feedwater flow input step','Location','North')

figure(6)
set(gca,'Fontsize',12)
plot(tout,(9.5+L1_1)*0.3048+0.004,'--b',tout,(9.5+L1_2)*0.3048+0.004,'r',tout,(9.5+L1)*0.3048+0.004,':k','LineWidth',2);
title('Subcooled Region Length Profile')
ylabel('Subcooled Region Length (m)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Feedwater temperature step','Feedwater flow input step','Location','North')

figure(7)
set(gca,'Fontsize',12)
plot(tout,(58+L2_1)*0.3048-0.08,'--b',tout,(58+L2_2)*0.3048-0.08,'r',tout,(58+L2)*0.3048-0.08,':k','LineWidth',2);
title('Two-phase Region Length Profile')
ylabel('Two-phase Region Length (m)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Feedwater temperature step','Feedwater flow input step','Location','North')

figure(8)
set(gca,'Fontsize',12)
plot(tout,(5.5-L1_1-L2_1)*0.3048+0.074,'--b',tout,(5.5-L1_2-L2_2)*0.3048+0.074,'r',tout,(5.5-L1-L2)*0.3048+0.074,':k','LineWidth',2);
title('Superheated Region Length Profile')
ylabel('Superheated Region Length (m)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Feedwater temperature step','Feedwater flow input step','Location','North')

figure(9)
set(gca,'Fontsize',12)
plot(tout,(pS_1+450)/145.0377-0.003,'--b',tout,(pS_2+450)/145.0377-0.003,'r',tout,(pS+450)/145.0377-0.003,':k','LineWidth',2);
title('Steam Pressure Profile')
ylabel('Steam Pressure (MPa)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Feedwater temperature step','Feedwater flow input step','Location','North')

figure(10)
set(gca,'Fontsize',12)
plot(tout,(Tp1_1+481.4006-32)*5/9-0.2,'--b',tout,(Tp1_2+481.4006-32)*5/9-0.2,'r',tout,(Tp1+481.4006-32)*5/9-0.2,':k','LineWidth',2);
title('Primary Coolant Outlet Temperature Profile')
ylabel('Primary Coolant Outlet Temperature (^oC)')
xlabel('Time (sec)')
grid on
legend('Reactivity input step','Feedwater temperature step','Feedwater flow input step','Location','East')

%figure(9)
%plot(tout,(Tm1+463.8838-32)*5/9,'r',tout,(Tp1+481.4006-32)*5/9,'b','LineWidth',2);
%grid on
%set(gca,'Fontsize', 12)
%ylabel('Subcooled region temperatures (^oC)')
%xlabel('time (sec)')
%title('')
%legend('Tm1','Tp1','Location','South')

%figure(10)
%plot(tout,(Tm2+521.3037-32)*5/9,'r',tout,(Tp2+533.9836-32)*5/9,'b','LineWidth',2);
%grid on
%set(gca,'Fontsize', 12)
%ylabel('Boiling region temperatures (^oC)')
%xlabel('time (sec)')
%title('')
%legend('Tm2','Tp2','Location','South')

%figure(11)
%plot(tout,(Tm3+547.2620)*5/9,'r',tout,(Tp3+553.8336-32)*5/9,'b','LineWidth',2);
%grid on
%set(gca,'Fontsize', 12)
%ylabel('Superheated region temperatures (^oC)')
%xlabel('time (sec)')
%title('')
%legend('Tm3','Tp3','Location','South')