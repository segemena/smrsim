clc
clear all;
%% constant specific heat for fuel and coolant %%
delt =0.005;
t=0;
i=1;

beta=0.007;
lambda=0.1;
clambda=20*10^-6;
Rext=0;
alphac=-1*10^-4; 
alphaf=-1.2*10^-5; 
f=0.975;
mf = 22677;
cf = 0.1115;
Ufc=199.6412;
Afc=6275.7;
mc = 3211;
cc = 1.2;
q = 48.4;
thex = 1.04*10^-3;
acc=32.174;
H=32.8;
alpha=1.834*10^-3;


power = 160;
Pre = 560000;
Tf = 939.83;
T1 = 515;
Oin = 474;
T2 = 556;

while ( t <=125 )
    if ( (t > 4.999) && (t<5.001) )
        Rext = Rext + 0.01;
    end
    
    wc =sqrt(2*q*thex*acc*H*(T1-Oin)/alpha);
    Ro =Rext*beta + (alphac/2)*(T1-515) + (alphac/2)*(T2-556) + alphaf*(Tf-939.83);
    
    dpower =Ro*(power/clambda)-(beta*power)/clambda+Pre*lambda;
    dPre = (beta/clambda)*power - lambda*Pre;
    dTf = (f/(mf*cf))*(3412000/3600)*power - ((Ufc*Afc)/(mf*cf))*(1/3600)*(Tf-T1);
    dT1 = ((1-f)/(2*mc*cc))*(3412000/3600)*power + ((Ufc*Afc)/(2*mc*cc))*(1/3600)*(Tf-T1) - (wc/mc)*(T1-Oin);
    dT2 = ((1-f)/(2*mc*cc))*(3412000/3600)*power + ((Ufc*Afc)/(2*mc*cc))*(1/3600)*(Tf-T1) - (wc/mc)*(T2-T1);
    
    power = power + (dpower * delt);
    Pre = Pre + (dPre * delt);
    Tf = Tf + (dTf * delt);
    T1 = T1 + (dT1 * delt);
    T2 = T2 + (dT2 * delt);
  
    chan(i,1) = t;
    chan(i,2) = power;
    chan(i,3) = Tf;
    chan(i,4) = T1;
    chan(i,5) = T2;
    chan(i,6) = wc;
    chan(i,7) = Ro;
    
    i = i+1;
    t = t + delt;
    
end


figure(1)
plot(chan(:,1),chan(:,2),'k');
figure(2)
plot(chan(:,1),chan(:,3),'b');
figure(3)
plot(chan(:,1),chan(:,4))
figure(4)
plot(chan(:,1),chan(:,5));
figure(5)
plot(chan(:,1),chan(:,6));
figure(6)
plot(chan(:,1),chan(:,7));
