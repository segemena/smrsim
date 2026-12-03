clc
clf
clear all
Z = zeros(10,10);
Z(1,1) = -7735; % minus sign 
Z(1,3) = 114.4316;
Z(2,1) = 38656.39;
Z(2,2) = 5191.08;
Z(2,3) = 314.8750; % 333 tu
Z(2,4) = -12.96;
Z(3,1) = -30.3;
Z(3,2) = -30.3;
Z(3,3) = -1.37;
Z(3,4) = 4.105;
Z(4,1) = 91.145;
Z(4,2) = 12.14;
Z(4,3) = -0.0125;
Z(4,4) = -0.0107;
Z(5,1) = -6.044;
Z(5,5) = 1;
Z(6,1) = 0;
Z(6,2) = 0;
Z(6,6) = 1;
Z(7,1) = -4.72;
Z(7,2) = -4.72;
Z(7,7) = 1;
Z(8,1) = -5.5348;
Z(8,8) = 1;
Z(9,1) = 0;
Z(9,2) = 0;
Z(9,9) = 1;
Z(10,1) = -3.61;
Z(10,2) = -3.61;
Z(10,10) = 1;

Z
inZ=inv(Z)

Fx = zeros(10,10);
Fx(1,1) = 2760.2256;
Fx(1,3) = -73.8333;
Fx(1,5) = 305.87;
Fx(2,2) = 2080.517;
Fx(2,3) = -376.742;
Fx(2,6) = 1856.93;
Fx(3,1) = -1103.76;
Fx(3,2) = -1103.76;
Fx(3,3) = -19.6543; %-3.9 tu
Fx(3,4) = -223.1839; %-169.15 tu
Fx(3,7) = 92.315;
Fx(5,3) = 0.1267;
Fx(5,5) = -6.72;
Fx(5,8) = 5.577;
Fx(6,3) = 0.25;
Fx(6,6) = -6.805;
Fx(6,9) = 5.692;
Fx(7,3) = 0.12;
Fx(7,4) = 0.4143;
Fx(7,7) = -6.83;
Fx(7,10) = 5.79;
Fx(8,1) = -.9624;
Fx(8,5) = 0.5216;
Fx(8,8) = -1.14;
Fx(8,9) = 0.6176;
Fx(9,2) = -0.1173;
Fx(9,6) = 0.5347;
Fx(9,9) = -0.6423;
Fx(9,10) = 0.1075;
Fx(10,1) = .6472;
Fx(10,2) = .6472;
Fx(10,7) = 0.5835;
Fx(10,10) = -1.72;


Fx
A = inZ*Fx
eig(A)
A(:,4) = 0
A(4,:) = 0
eig(A)

Fu=zeros(10,4);
Fu(1,1) = -166.8665;
Fu(1,3) = 8.185;
Fu(2,1) = 437.33;
Fu(2,2) = -1205.2;
Fu(3,2) = -38.6;
Fu(4,1) = 1;
Fu(4,2) = -1;
Fu(5,3) = 0.555;
Fu(10,4) = 1.169;

Fu
B = inZ*Fu
B(4,:) = 0


C = eye(10,10)

SYS = ss(A,B,C,0);
t = 0:0.01:250;
u =[5; 0; 0; 0]*ones(size(t));
[y,t]=lsim(SYS,u,t);

figure(1);
subplot(311)
plot(t,y(:,1),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Subcooled (ft)')
xlabel('time (sec)')
title('1 F change in primary inlet temp')
subplot(312)
plot(t,y(:,2),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Boiling (ft)')
xlabel('time (sec)')
subplot(313)
plot(t,-y(:,1)-y(:,2),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Superheat (ft)')
xlabel('time (sec)')

figure(2)
plot(t,y(:,3),'LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Steam generator pressure (psia)')
xlabel('time (sec)')
title('1 F change in primary inlet temp')


figure(4)
plot(t,y(:,5),'r',t,y(:,6),'b',t,y(:,7),'m','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Tube metal temperatures (F)')
xlabel('time (sec)')
title('1 F change in primary inlet temp')
legend('Tm1','Tm2','Tm3','Location','South')

figure(5)
plot(t,y(:,8),'r',t,y(:,9),'b',t,y(:,10),'m','LineWidth',2);
grid on
set(gca,'Fontsize', 12)
ylabel('Primary fluid temperature (F)')
xlabel('time (sec)')
title('1 F change in primary inlet temp')
legend('Tp1','Tp2','Tp3','Location','South')
