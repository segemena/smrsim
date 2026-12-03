% code for getting the plots from MATLAB/Simulink Reactor Core Model

figure(1)
plot(tout,P,'LineWidth',2);
title('Change in Reactor Thermal Power for 1 cent External Reactivity Insertion')
ylabel('Reactor Thermal Power (MW)')
xlabel('Time (sec)')
grid on
figure(2)
plot(tout,(Tf-32)*5/9 - 0.207,'LineWidth',2);
title('Change in Fuel Temperature for 1 cent Increase in Reactivity')
ylabel('Fuel Temperature (^oC)')
xlabel('Time (sec)')
grid on
figure(3)
plot(tout,(Tc1-32)*5/9 + 0.17,'LineWidth',2)
title('Change in Coolant Node 1 for 1 cent External Reactivity Insertion')
ylabel('Coolant Node 1 Temperature (^oC)')
xlabel('Time (sec)')
grid on
figure(4)
plot(tout,(Tc2-32)*5/9 - 0.1045,'LineWidth',2);
title('Change in Coolant Node 2 for 1 cent External Reactivity Insertion')
ylabel('Coolant Node 2 Temperature (^oC)')
xlabel('Time (sec)')
grid on
figure(5)
plot(tout,mc*.453592 - 0.38,'LineWidth',2);
title('Change in Coolant Mass Flow Rate for 1 cent External Reactivity Insertion')
ylabel('Coolant Mass Flow Rate (kg/s)')
xlabel('Time (sec)')
grid on
figure(6)
plot(tout,Rho,'LineWidth',2);
title('Change in System Reactivity for 1 cent External Reactivity Insertion')
ylabel('System Reactivity')
xlabel('Time (sec)')
grid on