"""Choice of the threshold b_0 and the slope gamma of the added variance in the validation period.  usage: choose_added_variance.py <dataset ...>
First random subset of sensors, polling rates of 5 and 20%, original readings and readings in which 5% of the sensors break after a quarter of the validation period.
The memory model is trained without added variance, and the error is measured for the sensors that do not break."""
import env
from run_extra import *
CAND=((9.,0.),(0.,1.),(.3,1.),(.3,2.),(.4,3.),(.5,1.),(.5,2.),(.7,3.))                       # (b_0, gamma); the first pair means no added variance
if __name__=='__main__':
    for ds in sys.argv[1:]:
        net=Net(ds,0);tv=net.nv;T=min(1000,net.n1-net.nv-1);g=f'{MD}/plain_{ds}_0.pt';f=f'{RD}/variance_{ds}_0.json';env.TH,env.SL=CAND[0]
        if not os.path.exists(g): save(train_memory(net,mixB(net),0),g)
        own=load(g);D0=net.D.copy();O={};r=np.random.default_rng(5);bad=r.permutation(net.N)[:max(2,round(.05*net.N))];good=np.setdiff1d(np.arange(net.N),bad);D1=D0.copy();a=tv+T//4;n=net.T-a
        for q,i in enumerate(bad): D1[a:,i]=D0[a,i]+r.choice([-1,1])*2.5+.05*r.normal(size=n) if q%3==0 else D0[a:,i]+r.choice([-1,1])*3 if q%3==1 else r.normal(size=n)*2.5      # stuck, shifted, noisy
        for env.TH,env.SL in CAND:
            for cond,D in (('original',D0),('broken',D1)):
                net.D=D
                for bf in (.05,.2): O[f'{env.TH:g},{env.SL:g}|{cond}|{bf}']=float(np.mean(np.array(run(net,Memory(own),max(1,round(bf*net.N)),tv,T)['per_sensor'])[good]))
        json.dump(O,open(f,'w'));print(ds,{k:round(100*v,2) for k,v in O.items()},flush=True)
