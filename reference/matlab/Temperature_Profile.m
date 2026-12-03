clf
T_m2 =(T_m2i+T_m2o)/2;
T_m4 =(T_m4i+T_m4o)/2;
T_m6 =(T_m6i+T_m6o)/2;
T_m3 = (L_35*T_m2+L_13*T_m4)/(L_13+L_35);
T_m5 = (L_57*T_m4+L_35*T_m6)/(L_35+L_57);
T_m1 = 2*T_m2 - T_m3;
T_m7 = 2*T_m6 - T_m5;

T_p = [T_p1 T_p2 T_p3 T_p5 T_p6 T_p7];
T_p = (T_p-32)*5/9;
T_s = [T_1 T_2 T_3 T_4 T_5 T_6 T_7];
T_s = (T_s-32)*5/9;
T_m = [T_m1 T_m2 T_m3 T_m5 T_m6 T_m7]; % average
T_m = (T_m-32)*5/9;

Length = [0 L_13/2 L_13 (L_13+L_35)/2 L_13+L_35 (L+L_13+L_35)/2 L]
Length = Length*.3048;
Length_1 = [0 L_13/2 L_13 L_13+L_35 (L+L_13+L_35)/2 L]
Length_1 = Length_1*.3048;

figure(1)
set(gca,'Fontsize',12);   
hold on  
plot(Length_1,T_p,'r','LineWidth',2);  
plot(Length,T_s,'--b','LineWidth',2);  
plot(Length_1, T_m,':k','Linewidth', 2)
grid on   
xlabel('Tube Length (m)')   
ylabel('Temperature (^oC)');  
title('');
xlim([0 22.25])
legend('primary','secondary','tube metal','Location','South');


x = [0.23 0.16];
y = [0.2 0.3];
a = annotation('textarrow',x,y,'String','Subcooled');
a.FontSize = 14;


x1 = [0.5 0.5];
y1 = [0.5 0.6];
b = annotation('textarrow',x1,y1,'String','Two-phase');
b.FontSize = 14;

x2 = [0.8 0.88];
y2 = [0.7 0.7];
c = annotation('textarrow',x2,y2,'String','Superheated');
c.FontSize = 14;