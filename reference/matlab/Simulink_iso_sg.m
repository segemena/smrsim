clc

figure(6)
set(gca,'Fontsize',12)
plot(tout,(L1_1)*0.3048+0.004,'b--',tout,(L1_2)*0.3048+0.004,'g-.',tout,(L1_3)*0.3048+0.004,'r',tout,(L1)*0.3048+0.004,'k:','LineWidth',2);
title('Subcooled Region Length Profile')
ylabel('Subcooled Region Length (m)')
xlabel('Time (sec)')
grid on
legend('Primary coolant temperature input step','Primary coolant flow rate input step','Feedwater temperature input step','Steam demand input step','Location','East')

figure(7)
set(gca,'Fontsize',12)
plot(tout,(L2_1)*0.3048-0.08,'b--',tout,(L2_2)*0.3048-0.08,'g-.',tout,(L2_3)*0.3048-0.08,'r',tout,(L2)*0.3048-0.08,'k:','LineWidth',2);
title('Two-phase Region Length Profile')
ylabel('Two-phase Region Length (m)')
xlabel('Time (sec)')
grid on
legend('Primary coolant temperature input step','Primary coolant flow rate input step','Feedwater temperature input step','Steam demand input step','Location','East')

figure(8)
set(gca,'Fontsize',12)
plot(tout,(73-L1_1-L2_1)*0.3048+0.074,'b--',tout,(73-L1_2-L2_2)*0.3048+0.074,'g-.',tout,(73-L1_3-L2_3)*0.3048+0.074,'r',tout,(73-L1-L2)*0.3048+0.074,'k:','LineWidth',2);
title('Superheated Region Length Profile')
ylabel('Superheated Region Length (m)')
xlabel('Time (sec)')
grid on
legend('Primary coolant temperature input step','Primary coolant flow rate input step','Feedwater temperature input step','Steam demand input step','Location','East')

figure(9)
set(gca,'Fontsize',12)
plot(tout,(pS_1)/145.0377-0.003,'b--',tout,(pS_2)/145.0377-0.003,'g-.',tout,(pS_3)/145.0377-0.003,'r',tout,(pS)/145.0377-0.003,'k:','LineWidth',2);
title('Steam Pressure Profile')
ylabel('Steam Pressure (MPa)')
xlabel('Time (sec)')
grid on
legend('Primary coolant temperature input step','Primary coolant flow rate input step','Feedwater temperature input step','Steam demand input step','Location','East')

figure(10)
set(gca,'Fontsize',12)
plot(tout,(Tp1_1-32)*5/9-0.15,'b--',tout,(Tp1_2-32)*5/9-0.15,'g-.',tout,(Tp1_3-32)*5/9-0.15,'r',tout,(Tp1-32)*5/9-0.15,'k:','LineWidth',2);
title('Primary Coolant Outlet Temperature Profile')
ylabel('Primary Coolant Outlet Temperature (^oC)')
xlabel('Time (sec)')
grid on
legend('Primary coolant temperature input step','Primary coolant flow rate input step','Feedwater temperature input step','Steam demand input step','Location','East')

figure(11)
set(gca,'Fontsize',12)
plot(tout,(ho_1+7.8)*2.326,'b--',tout,(ho_2+7.8)*2.326,'g-.',tout,(ho_3+7.8)*2.326,'r',tout,(ho+7.8)*2.326,'k:','LineWidth',2);
grid on
ylabel('Superheated Steam Enthalpy (kJ/kg)')
xlabel('Time (sec)')
title('Superheated Steam Enthalpy Profile')
legend('Primary coolant temperature input step','Primary coolant flow rate input step','Feedwater temperature input step','Steam demand input step','Location','East')

