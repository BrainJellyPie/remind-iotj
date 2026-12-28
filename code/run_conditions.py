"""Index policies, look-ahead tuned in the validation period, start of polling, drift and calibration.  usage: run_conditions.py <start|path|drift|calib|dqnlong> <seed> <dataset ...>
start    twin of all policies estimated from the last 4 to 60 weeks before the test, with the tolerances of the main comparison
path     ranking by the Whittle index W_i of the forecast curves with and without memory model; curves of the twin alone; look-ahead tuned in the validation period
drift    a share of the sensors drifts slowly away from the truth
calib    forecast and observed frequency of errors at several horizons, with and without a reading, for all sensors and hours
dqnlong  deep Q-network trained four times as long"""
from run_more import *;from run_more import _u
class IndexW(Memory):
    """W_i = max_tau sum_{k<tau}[M_i-G_i(k)] with M_i the lowest mean chance of an error over any waiting time"""
    def select(s,E):
        n=E.net;m,kp=s.scales(E);vf=n.vol[n.tod[n.fut[E.t]]].T;S=np.zeros((E.N,HF));q=kp**2*n.q;k=np.arange(HF)
        for j in range(1,HF): S[:,j]=n.rho**2*S[:,j-1]+q*vf[:,j]**2
        e2=n.eps[:,None]**2;G=np.where(S>0,1.-_u(e2/np.maximum(S,1e-12)),0.);F=1.-_u(e2/np.maximum(S+(m**2*E.v)[:,None]*n.rho[:,None]**(2*k),1e-12))
        M=(np.cumsum(F,1)/(k+1)).min(1);return top(np.cumsum(M[:,None]-G,1).max(1),s.B,s.rng)
class Matched(Memory):
    """no difficulty and no memory model; the scale of the Student-t curve gives the variance of the twin"""
    def scales(s,E): g=np.full(s.N,2**-.5);return g,g.copy()
def main(kind,seed,ds):
    f=f'{RD}/{kind}_{ds}_{seed}.json';out=rd(f);net=Net(ds,seed);t0,TS=span(net);N=net.N;own=load(f'{MD}/mem_{ds}_{seed}.pt');z=lambda b:max(1,round(b*N));TM=min(4000,net.T-t0-1)
    if kind=='start':
        tol=net.naive*net.sd
        for w in (4,8,16,32,60):
            if w*168>net.n1: continue
            n2=Net(ds,seed,hist=w*168,tol=tol);t2,T2=span(n2)
            for k,q in {**best4(ds,seed,.1),'Plan only':Memory(None)}.items(): go(out,f,f'{w}|{k}',n2,q,z(.1),t2,T2)
    if kind=='path':
        nv=min(1000,net.n1-net.nv-1)
        for bf in (.05,.1,.2):
            for k,p in {'index own':IndexW(own),'index difficulty':IndexW(None),'twin matched':Matched(None)}.items(): go(out,f,f'{bf}|{k}',net,p,z(bf),t0,TS)
            if f'pick|{bf}' not in out:
                r=[(run(net,Memory(own,h=h,gam=1.),z(bf),net.nv,nv)['miss'],h) for h in (4,8,24,72)];out[f'pick|{bf}']=[min(r)[1],[round(a,5) for a,_ in r]];json.dump(out,open(f,'w'))
    if kind=='drift':
        r=np.random.default_rng(300+seed);o=r.permutation(N);S0=TS//3;D=net.X.copy();a=t0+r.integers(24,S0,N)                       # the same sensors and starting times as in the other test of broken sensors
        for q,i in enumerate(o[:round(.2*N)]): D[a[i]:,i]+=r.choice([-1,1])*np.minimum(np.arange(net.T-a[i])/720,1)*2.5     # 2.5 standard deviations within 30 days, then constant
        for p in (.1,.2):
            k_=round(p*N);n2=copy.copy(net);n2.D=net.D.copy();n2.D[:,o[:k_]]=(D-net.prof[net.tod])[:,o[:k_]];h=o[round(.2*N):]
            for k,q in {**best4(ds,seed,.1),'REMIND':Memory(own),'equal trust':Memory(own)}.items():
                key=f'{p}|{k}'
                if key in out: continue
                n3=copy.copy(n2);n3.trust=k!='equal trust';y=run(n3,q,z(.1),t0,TS);out[key]=dict(miss=float(np.mean(np.array(y['per_sensor'])[h])),rmse=y['rmse']);json.dump(out,open(f,'w'))
    if kind=='calib':
        KS=(0,1,6,12,24);edges=np.linspace(0,1,11);E=Env(net,t0);p=Memory(own);p.reset(E,z(.1));ac={k:np.zeros((3,10)) for k in [f'{g}{h}' for g in 'uw' for h in KS]};tw={k:np.zeros((3,10)) for k in ac}
        def add(A,F,Y,ok): i=np.clip(np.digitize(F[ok],edges)-1,0,9);A[0]+=np.bincount(i,minlength=10);A[1]+=np.bincount(i,F[ok],10);A[2]+=np.bincount(i,Y[ok].astype(float),10)
        for _ in range(TS-25):
            t=E.t;s=p.select(E);vf=net.vol[net.tod[net.fut[t,:25]]]
            for A,m,kp in ((ac,p.m,p.kap),(tw,np.full(N,2**-.5),np.full(N,2**-.5))):
                S=np.zeros(N)
                for k in range(25):
                    if k: S=net.rho**2*S+kp**2*net.q*vf[k]**2
                    if k in KS:
                        ok=net.M[t+k];y=net.D[t+k];r=net.rho**k
                        add(A[f'u{k}'],1.-_u(net.eps**2/np.maximum(S+m**2*E.v*r*r,1e-12)),np.abs(y-r*E.xp)>net.eps,ok)
                        if k: add(A[f'w{k}'],1.-_u(net.eps**2/np.maximum(S,1e-12)),np.abs(y-r*net.D[t])>net.eps,ok&net.M[t])
            E.step(s)
        out=dict(remind={k:v.tolist() for k,v in ac.items()},twin={k:v.tolist() for k,v in tw.items()});json.dump(out,open(f,'w'))
    if kind=='dqnlong':
        if 'long' not in out:
            base=transitions(net,mixB(net),[Mix(md=k%3) for k in range(6)],250,seed*77+3);q=train_dqn(net,z(.1),seed,base,ST=5200);go(out,f,'long',net,DQNc(q),z(.1),t0,TS)
    print(kind,ds,seed,flush=True)
if __name__=='__main__':
    for d in sys.argv[3:]: main(sys.argv[1],int(sys.argv[2]),d)
