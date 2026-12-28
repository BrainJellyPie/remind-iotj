"""Ablation and robustness tests.  usage: run_extra.py <ablation|curve|loss|fault|tolerance|twin> <seed> <dataset ...>
ablation   changes of single elements of REMIND
curve      polling rates from 2 to 40%
loss       polls that remain without a reply
fault      broken sensors, with and without the added variance
tolerance  halved and doubled tolerances, without new training
twin       a twin that holds the last reading, an uncoupled twin and the coupled twin"""
import json,copy;from train_memory import *
RD=RES+'/extra';os.makedirs(RD,exist_ok=True)
HP=lambda ds,seed,bf,k:json.load(open(f'{RES}/main/{ds}_{seed}.json'))[str(bf)][k]['hp']           # tuned settings of the baselines from the main comparison
def span(net,m=3000): t0=net.n1+24;return t0,min(m,net.T-t0-1)
def best4(ds,seed,bf):
    """the baselines carried into the stress tests, with their tuned settings"""
    return {'Round robin':MaxAge(),'Whittle AoI':WhittleAge(),'MGF':MGF(**HP(ds,seed,bf,'MGF')),'AoII greedy':AoIIGauss(),'AIMD':Adapt(**HP(ds,seed,bf,'AIMD'))}
def go(out,f,key,net,p,B,t0,TS,**kw):
    if key in out: return
    r=run(net,p,B,t0,TS,**kw);out[key]=dict(miss=r['miss'],rmse=r['rmse']);json.dump(out,open(f,'w'))
class Loss:
    """polls that remain without a reply, independent of each other"""
    def __init__(s,p,N,T,seed): s.bad=np.random.default_rng(seed).random((T,N))<p
    def __call__(s,E,sel): return ~s.bad[E.t%len(s.bad),sel]
def main(kind,seed,ds):
    f=f'{RD}/{kind}_{ds}_{seed}.json';out=json.load(open(f)) if os.path.exists(f) else {};net=Net(ds,seed);t0,TS=span(net);N=net.N;own=load(f'{MD}/mem_{ds}_{seed}.pt');z=lambda b:max(1,round(b*N))
    if kind=='ablation':
        for bf in (.05,.1,.2):
            B=z(bf)
            for k,p in {'full':Memory(own),'no network':Memory(None),'no coupling':Memory(own,assoc=0.),'one-hour look-ahead':Memory(own,h=1,gam=1.),'no volatility output':Memory(own,const_kap=1)}.items(): go(out,f,f'{bf}|{k}',net,p,B,t0,TS)
            n2=copy.copy(net);n2.trust=False;go(out,f,f'{bf}|equal trust',n2,Memory(own),B,t0,TS)
    if kind=='loss':
        B=z(.1)
        for p in (0.,.1,.2,.3,.4):
            L=Loss(p,N,net.T,99+seed)
            for k,q in {**best4(ds,seed,.1),'Plan only':Memory(None),'REMIND':Memory(own)}.items(): go(out,f,f'{p}|{k}',net,q,B,t0,TS,loss=L)
    if kind=='fault':                                                                       # some sensors break for good during the first third of the test span; the error is counted on the healthy ones
        r=np.random.default_rng(300+seed);o=r.permutation(N);S0=TS//3;D=net.X.copy();a=t0+r.integers(24,S0,N)
        for q,i in enumerate(o[:round(.2*N)]):
            n=net.T-a[i];w=D[a[i]:,i]
            D[a[i]:,i]=np.full(n,w[0]) if q%3==0 else w+r.choice([-1,1])*2.5 if q%3==1 else w+2*r.normal(size=n)             # stuck, shifted, or noisy
        for p in (0.,.02,.05,.1,.2):
            k_=round(p*N);n2=copy.copy(net);n2.D=net.D.copy();n2.D[:,o[:k_]]=(D-net.prof[net.tod])[:,o[:k_]];h=o[round(.2*N):]          # the same healthy sensors are scored at every share
            for k,q in {**best4(ds,seed,.1),'Plan only':Memory(None),'REMIND':Memory(own),'equal trust':Memory(own)}.items():
                key=f'{p}|{k}'
                if key in out: continue
                n3=copy.copy(n2);n3.trust=k!='equal trust';y=run(n3,q,z(.1),t0,TS);out[key]=dict(miss=float(np.mean(np.array(y['per_sensor'])[h])),rmse=y['rmse']);json.dump(out,open(f,'w'))
    if kind=='tolerance':                                                                   # the memory model keeps its weights: it forecasts scales, and the tolerance enters through the curves
        for c in (.5,2.):
            n2=Net(ds,seed,eps=c)
            for k,q in {**best4(ds,seed,.1),'Plan only':Memory(None),'REMIND':Memory(own)}.items(): go(out,f,f'{c}|{k}',n2,q,z(.1),t0,TS)
    if kind=='curve':
        for bf in (.02,.03,.05,.07,.1,.14,.2,.28,.4):
            h=min((.05,.1,.2),key=lambda x:abs(np.log(x/bf)))
            for k,q in {**best4(ds,seed,h),'Plan only':Memory(None),'REMIND':Memory(own)}.items(): go(out,f,f'{bf}|{k}',net,q,z(bf),t0,TS)
    if kind=='twin':
        for tw in ('hold','diag','full'):
            n2=Net(ds,seed,twin=tw);m=own if tw=='full' else None if f'{tw}|REMIND' in out else train_memory(n2,mixB(n2),seed)
            for k,q in {**best4(ds,seed,.1),'Plan only':Memory(None),'REMIND':Memory(m)}.items(): go(out,f,f'{tw}|{k}',n2,q,z(.1),t0,TS)
    print(kind,ds,seed,flush=True)
if __name__=='__main__':
    for d in sys.argv[3:]: main(sys.argv[1],int(sys.argv[2]),d)
