% code for getting plots from MATLAB/Simulink Complete Model
% The Complete Nonlinear Model with Steam Valve Equation and Turbine Model
% Effect of Control Systems

clc

figure(8)
plot(tout,P_1,'b--',tout,P,'r','Linewidth',2);
title('Reactor Power Profile')
ylabel(' Reactor Thermal Power (MW)')
xlabel('Time (sec)')
grid on
set(gca,'Fontsize',14)
legend('With control systems','Without control systems','Location','North')

figure(9)
plot(tout,Pmech_1,'b--',tout,Pmech,'r','Linewidth',2);
title('Maximum Attainable Power Profile')
ylabel('Maximum Attainable  Power (MW)')
xlabel('Time (sec)')
grid on
set(gca,'Fontsize',14)
legend('With control systems','Without control systems','Location','North')

figure(10)
plot(tout,(pS_1)/145.0377-0.003,'b--',tout,(pS)/145.0377-0.003,'r','LineWidth',2);
title('Steam Pressure Profile')
ylabel('Steam Pressure (MPa)')
xlabel('Time (sec)')
grid on
set(gca,'Fontsize',14)
legend('With control systems','Without control systems','Location','North')

figure(11)
plot(tout,(Tc2_1-555.96)*5/9,'b--',tout,(Tavg_1-514.55)*5/9,'r',tout,(Tdr_1-473.97)*5/9,'k:','LineWidth',2);  
title({'Primary Coolant Temperatures'; 'with Control Systems'})
ylabel({'Change in Primary Coolant';'Temperatures (^oC)'})
xlabel('Time (sec)')
grid on
set(gca,'Fontsize',14)
legend('Hot leg riser temperature','Primary coolant average temperature','Downcomer temperature','Location','East')

figure(12)
plot(tout,(Tc2-555.96)*5/9,'b--',tout,(Tavg-514.55)*5/9,'r',tout,(Tdr-473.97)*5/9,'k:','LineWidth',2);  
title({'Primary Coolant Temperatures'; 'without Control Systems'}) 
ylabel({'Change in Primary Coolant';'Temperatures (^oC)'})
xlabel('Time (sec)')
grid on
set(gca,'Fontsize',14)
legend('Hot leg riser temperature','Primary coolant average temperature','Downcomer temperature','Location','East')

figure(13)
plot(tout,(pP_1)/145.0377,'b--',tout,(pP)/145.0377,'r','LineWidth',2);
grid on
ylabel('Pressurizer Pressure (MPa)')
xlabel('Time (sec)')
title('Pressurizer Pressure Profile')
set(gca,'Fontsize', 14)
legend('With control systems','Without control systems','Location','East')

figure(14)
plot(tout,P_1-160.3,'b--',tout,Pmech_1-45.33,'r','LineWidth',2);
grid on
ylabel('Change in Power (MW)')
xlabel('Time (sec)')
title({'Reactor Thermal Power vs Maxiumum'; 'Attainable Power'})
legend('Reactor thermal power','Maxiumum Attainable Power','Location','North')
set(gca,'Fontsize', 14)
ylim([0,12])

