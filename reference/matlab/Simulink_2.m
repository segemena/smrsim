% code for getting the plots from MATLAB/Simulink Steam Generator Models (Steam_Gen)
clc

figure(7);
subplot(311)
plot(tout,L1,'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Subcooled (ft)')
xlabel('time (sec)')
title('')
subplot(312)
plot(tout,L2,'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Boiling (ft)')
xlabel('time (sec)')
subplot(313)
plot(tout,73-L1-L2,'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Superheat (ft)')
xlabel('time (sec)')

figure(8)
plot(tout,pS,'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Steam generator pressure (psia)')
xlabel('time (sec)')
title('')


figure(9)
plot(311)
plot(tout,Tm1-463.8943,'r',tout,Tm2-521.3252,'b',tout,Tm3-547.2637,'m','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Tube metal temperatures (F)')
xlabel('time (sec)')
title('')
legend('Tm1','Tm2','Tm3','Location','South')

figure(10)
plot(tout,Tp1-481.4129,'r',tout,Tp2-534.004,'b',tout,Tp3-553.8340,'m','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Primary fluid temperature (F)')
xlabel('time (sec)')
title('')
legend('Tp1','Tp2','Tp3','Location','South')