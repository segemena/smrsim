clc
clear all;
delt = 0.005; 

% initial condtions
Tp3=0; Tp2=0; Tp1=0;
Tw3=0; Tw2=0; Tw1=0;
L1=0; L2=0; P=0; Hout=0;
dP=0; dL1=0; dL2=0; dHout=0;

%inputs
Tpi=0;
Min=0; Tin=0; 

t=0;
i=1;
while ( t <=200)
    if ( (t > 4.995) && (t<5.005) )
        Min = Min + 0;
        Tpi = Tpi + 0;
        Tin = Tin + 5;
    end
    dTp3 = -1.7500*Tp3 +0.6407*Tw3 +0.4987*Tw2 -0.2394*Tw1 -0.1614*P +0.5219*L2 -2.1976*L1 +0.1605*Min -0.0064*(1.027*Tin + (1.85*10^-3)*P) +1.168*Tpi;
    dTp2 = +0.1075*Tp3 -0.6423*Tp2 -0.0067*Tw3 +0.4077*Tw2 +0.0622*Tw1 +0.0411*P -0.1790*L2 +0.6423*L1 -0.0091*Min +0.0017*(1.027*Tin + (1.85*10^-3)*P);
    dTp1 = +0.6176*Tp2 -1.1400*Tp1 +0.0065*Tw3 +0.0637*Tw2 +0.4909*Tw1 -0.0206*P -0.0065*L2 -1.3175*L1 +0.0173*Min -0.0008*(1.027*Tin + (1.85*10^-3)*P);
    dTw3 = +6.2500*Tp3 -6.6871*Tw3 +1.3182*Tw2 -0.6343*Tw1 -0.3066*P -0.2319*L2 -7.4324*L1 +0.3906*Min -0.0170*(1.027*Tin + (1.85*10^-3)*P);
    dTw2 = +5.6920*Tp2 -0.0103*Tw3 -6.9857*Tw2 +0.0885*Tw1 +0.3084*P -0.0794*L2 +0.9212*L1 -0.0157*Min +0.0024*(1.027*Tin + (1.85*10^-3)*P);
    dTw1 = +5.5770*Tp1 +0.0071*Tw3 +0.0694*Tw2 -6.7505*Tw1 +0.1042*P -0.0071*L2 -0.3873*L1 +0.0188*Min +0.5541*(1.027*Tin + (1.85*10^-3)*P);
    dHout = 0;
    dP  = +0.5644*Tw3 +5.5213*Tw2 +0.0108*Tw1 -1.1414*P -0.5615*L2 -6.6506*L1 +0.0384*Min +0.0003*(1.027*Tin + (1.85*10^-3)*P);
    dL2 = -0.0424*Tw3 -0.6100*Tw2 +0.2974*Tw1 +0.1973*P -0.1765*L2 +3.1907*L1 -0.0420*Min +0.0080*(1.027*Tin + (1.85*10^-3)*P); 
    dL1 = +0.0083*Tw3 +0.0817*Tw2 -0.0394*Tw1 -0.0264*P -0.0083*L2 -0.4552*L1 +0.0221*Min -0.0011*(1.027*Tin + (1.85*10^-3)*P);
    
    
    Tp3 = Tp3 + (delt * dTp3);
    Tp2 = Tp2 + (delt * dTp2);
    Tp1 = Tp1 + (delt * dTp1);
    Tw3 = Tw3 + (delt * dTw3);
    Tw2 = Tw2 + (delt * dTw2);
    Tw1 = Tw1 + (delt * dTw1);
    L1 = L1 + (delt * dL1);
    L2 = L2 + (delt * dL2);
    P = P + (delt * dP);
    Hout = Hout + (delt * dHout);
    
    
    
    chan(i,1) = t;
    chan(i,2) = Tp3;
    chan(i,3) = Tp2;
    chan(i,4) = Tp1;
    chan(i,5) = Tw3;
    chan(i,6) = Tw2;
    chan(i,7) = Tw1;
    chan(i,8) = L1;
    chan(i,9) = L2;
    chan(i,10) = P;
    chan(i,11) = Hout;
    i = i+1;
    t = t + delt;
    
end
clf
set(gca,'Fontsize', 12)
figure(1);
plot(chan(:,1),chan(:,8),'r',chan(:,1),chan(:,9),'b',chan(:,1),-chan(:,8)-chan(:,9),'m','LineWidth',2);
grid on
legend('L1','L2','L3','Location','South')

figure(2);
plot(chan(:,1),chan(:,2),'r',chan(:,1),chan(:,3),'g',chan(:,1),chan(:,4),'b','LineWidth',2);
grid on
legend('Tp1','Tp2','Tp3','Location','South')

figure(3);
plot(chan(:,1),chan(:,5),'r',chan(:,1),chan(:,6),'g',chan(:,1),chan(:,7),'b','LineWidth',2);
grid on
legend('Tm1','Tm2','Tm3','Location','South')

figure(4);
plot(chan(:,1),chan(:,10),'r','LineWidth',2);
grid on
legend('P','Location','South')
