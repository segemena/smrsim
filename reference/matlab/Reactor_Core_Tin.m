function dzdt = Reactor_Core_Tin(t,s)
 beta=0.007; lambda=0.1; clambda=20*10^-6;
 Roext=0.00; alphac=-1*10^-4; alphaf=-1.2*10^-5;
 mf=22677;
 f=0.975;
 Ufc=199.7632;
 Afc=6275.7;
 mc=3231.6;
 Oin=475.8;
 thex=1.0326*10^-3;
 acc=32.174;
 H=25.9547;
 alpha=1.412*10^-3;
 pres =1850;
 
 
 s1=s(1); 
 s2=s(2); 
 s3=s(3);
 s4=s(4);
 s5=s(5);
 
 cf=1*10^-8*(s3)^2 - 6*10^-5*(s3) + 0.155;
 cc=XSteamUS('Cp_pt',pres,s4);
 q = XSteamUS('rho_pT',pres,s4);
 wc =sqrt(2*q*thex*acc*H*(s4-Oin)/alpha);
 Ro =Roext*beta + (alphac/2)*(s4-514.9942) + (alphac/2)*(s5-555.988) + alphaf*(s3-939.575);
 
 dzdt = [(Ro/clambda)*s1 + lambda*s2 - (beta/clambda)*s1 ; 
         (beta/clambda)*s1 - lambda*s2;
        (f/(mf*cf))*(3412000/3600)*s1 - ((Ufc*Afc)/(mf*cf))*(1/3600)*(s3-s4);
        ((1-f)/(2*mc*cc))*(3412000/3600)*s1 + ((Ufc*Afc)/(2*mc*cc))*(1/3600)*(s3-s4) - (wc/mc)*(s4-Oin);
        ((1-f)/(2*mc*cc))*(3412000/3600)*s1 + ((Ufc*Afc)/(2*mc*cc))*(1/3600)*(s3-s4) - (wc/mc)*(s5-s4)];
end