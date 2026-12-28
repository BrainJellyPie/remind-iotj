"""Calibration of REMIND for the tenth of the sensors with the highest error rates.  usage: run_calib_tenth.py <dataset ...>
Same simulation, hours and bins as kind 'calib' of run_conditions.py, but the counts are kept per sensor.  The tenth is taken from the error rates of the main comparison at a rate of 10%,
and, so that the choice does not depend on the hours evaluated, also from the validation period."""
from run_more import *;from run_more import _u
KS=(0,1,6,12,24);edges=np.linspace(0,1,11)
for ds in sys.argv[1:]:
    seed=0;net=Net(ds,seed);t0,TS=span(net);N=net.N;own=load(f'{MD}/mem_{ds}_{seed}.pt');B=max(1,round(.1*N))
    nv=min(1000,net.n1-net.nv-1);val=run(net,Memory(own),B,net.nv,nv)['per_sensor'];test=json.load(open(f'{RES}/main/{ds}_{seed}.json'))['0.1']['REMIND']['per']
    E=Env(net,t0);p=Memory(own);p.reset(E,B);A={k:np.zeros((3,N,10)) for k in [f'{g}{h}' for g in 'uw' for h in KS]};ix=np.arange(N)
    def add(a,F,Y,ok): i=np.clip(np.digitize(F,edges)-1,0,9);a[0,ix,i]+=ok;a[1,ix,i]+=F*ok;a[2,ix,i]+=Y*ok
    for _ in range(TS-25):
        h=E.t;s=p.select(E);vf=net.vol[net.tod[net.fut[h,:25]]];S=np.zeros(N)
        for k in range(25):
            if k: S=net.rho**2*S+p.kap**2*net.q*vf[k]**2
            if k in KS:
                ok=net.M[h+k];y=net.D[h+k];r=net.rho**k;add(A[f'u{k}'],1.-_u(net.eps**2/np.maximum(S+p.m**2*E.v*r*r,1e-12)),np.abs(y-r*E.xp)>net.eps,ok)
                if k: add(A[f'w{k}'],1.-_u(net.eps**2/np.maximum(S,1e-12)),np.abs(y-r*net.D[h])>net.eps,ok&net.M[h])
        E.step(s)
    json.dump(dict(val=val,test=test,counts={k:v.tolist() for k,v in A.items()}),open(f'{RD}/tenth_{ds}_0.json','w'));print(ds,flush=True)
