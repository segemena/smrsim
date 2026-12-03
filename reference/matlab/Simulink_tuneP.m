figure(1)
set(gca,'Fontsize',12)
plot(tout,P_1,'b--',tout,P_2,'k',tout,P,'r-.','LineWidth',2);
title('Reactor Power Profile')
ylabel('Reactor Thermal Power (MW)')
xlabel('Time (sec)')
grid on
legend('Kp = 0.9, Ki = 0.010','Kp = 0.9, Ki = 0.023','Kp = 0.9, Ki = 0.030','Location','South')

figure(2)
set(gca,'Fontsize',12)
plot(tout,(Tdr_1-32)*5/9,'b--',tout,(Tdr_2-32)*5/9,'k',tout,(Tdr-32)*5/9,'r-.','LineWidth',2);
title('Downcomer Temperature Profile')
ylabel('Downcomer Temperature (^oC)')
xlabel('Time (sec)')
grid on
legend('Kp = 0.9, Ki = 0.010','Kp = 0.9, Ki = 0.023','Kp = 0.9, Ki = 0.030','Location','South')
