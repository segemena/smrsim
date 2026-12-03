A1 = zeros(10,10);
A1(1,1) = -1.75;
A1(1,4) = 0.6407;
A1(1,5) = 0.4987;
A1(1,6) = -0.2394;
A1(1,8) = -0.1614;
A1(1,9) = 0.5219;
A1(1,10) = -2.1976;

A1(2,1) = 0.1075;
A1(2,2) = -0.6423;
A1(2,4) = -0.0067;
A1(2,5) = 0.4077;
A1(2,6) = 0.0622;
A1(2,8) = 0.0411;
A1(2,9) = -0.179;
A1(2,10) = 0.6423;

A1(3,2) = 0.6176;
A1(3,3) = -1.14;
A1(3,4) = 0.0065;
A1(3,5) = 0.0637;
A1(3,6) = 0.4909;
A1(3,8) = -0.0206;
A1(3,9) = -0.0065;
A1(3,10) = -1.3175;

A1(4,1) = 6.25;
A1(4,4) = -6.6871;
A1(4,5) = 1.3182;
A1(4,6) = -0.6343;
A1(4,8) = -0.3066;
A1(4,9) = -0.2319;
A1(4,10) = -7.4324;

A1(5,2) = 5.692;
A1(5,4) = -0.0103;
A1(5,5) = -6.9857;
A1(5,6) = 0.0885;
A1(5,8) = 0.3084;
A1(5,9) = -0.0794;
A1(5,10) = 0.9212;

A1(6,3) = 5.577;
A1(6,4) = 0.0071;
A1(6,5) = 0.0694;
A1(6,6) = -6.7505;
A1(6,8) = 0.1042;
A1(6,9) = -0.0071;
A1(6,10) = -0.3873;

A1(8,4) = 0.5644;
A1(8,5) = 5.5213;
A1(8,6) = 0.0108;
A1(8,8) = -1.1414;
A1(8,9) = -0.5615;
A1(8,10) = -6.6506;

A1(9,4) = -0.0424;
A1(9,5) = -0.61;
A1(9,6) = 0.2974;
A1(9,8) = 0.1973;
A1(9,9) = -.1765;
A1(9,10) = 3.1907;

A1(10,4) = 0.0083;
A1(10,5) = 0.0817;
A1(10,6) = -0.0394;
A1(10,8) = -0.0264;
A1(10,9) = -0.0083;
A1(10,10) = -0.4552;

A1
eig(A1)

B1(1,1) = 0.1605;
B1(1,2) = -0.2601;
B1(1,3) = -0.0064;
B1(1,4) = 1.168;

B1(2,1) = -0.0091;
B1(2,2) = 0.0304;
B1(2,3) = 0.0017;

B1(3,1) = 0.0173;
B1(3,2) = -0.0296;
B1(3,3) = -0.0008;

B1(4,1) = 0.3906;
B1(4,2) = -0.6494;
B1(4,3) = -0.017;

B1(5,1) = -0.0157;
B1(5,2) = 0.0465;
B1(5,3) = 0.0024;

B1(6,1) = 0.0188;
B1(6,2) = -0.0322;
B1(6,3) = 0.5541;

B1(8,1) = 0.0384;
B1(8,2) = -2.5634;
B1(8,3) = 0.0003;

B1(9,1) = -0.042;
B1(9,2) = 0.192;
B1(9,3) = 0.008;

B1(10,1) = 0.0221;
B1(10,2) = -0.0379;
B1(10,3) = -0.0011;

B1


C = eye(10,10)

SYS = ss(A1,B1,C,0);
t = 0:0.001:250;
u =[10; 0; 0; 0]*ones(size(t));
[y,t]=lsim(SYS,u,t);

figure(1);
subplot(311)
plot(t,y(:,9),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Subcooled (ft)')
xlabel('time (sec)')
title('1 F change in primary inlet temp')
subplot(312)
plot(t,y(:,10),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Boiling (ft)')
xlabel('time (sec)')
subplot(313)
plot(t,-y(:,9)-y(:,10),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Superheat (ft)')
xlabel('time (sec)')

figure(2)
plot(t,y(:,8),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Steam generator pressure (psia)')
xlabel('time (sec)')
title('1 F change in primary inlet temp')

figure(3)
plot(t,y(:,7),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Superheated enthalpy')
xlabel('time (sec)')
title('1 F change in primary inlet temp')

figure(4)
plot(t,y(:,6),'r','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Tube metal temperature (F)')
xlabel('time (sec)')
title('1 F change in primary inlet temp')
hold on
plot(t,y(:,5),'b','LineWidth',2);
hold on
plot(t,y(:,4),'m','LineWidth',2);
legend('Tm1','Tm2','Tm3','Location','South')

figure(5)
plot(t,y(:,3),'r','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Primary fluid temperature (F)')
xlabel('time (sec)')
title('1 F change in primary inlet temp')
hold on
plot(t,y(:,2),'b','LineWidth',2);
hold on
plot(t,y(:,1),'m','LineWidth',2);
legend('Tp1','Tp2','Tp3','Location','South')
