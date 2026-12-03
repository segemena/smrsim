
figure(11)
set(gca,'Fontsize', 12)
plot(tout,(pP_1)/145.0377,'b--',tout,(pP_2)/145.0377,'r',tout,(pP_3)/145.0377,'g-.',tout,(pP)/145.0377,'k:','LineWidth',2);
grid on
ylabel('Pressurizer Pressure (MPa)')
xlabel('Time (sec)')
title('Pressurizer Pressure Profile')
legend('Heater input step','Insurge flow input step','Spray flow input step','Outsurge flow input step','Location','West')