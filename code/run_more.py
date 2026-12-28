"""Further tests.  usage: run_more.py <plan|cov|fine|dqn|history|ownpolls|sens> <seed> <dataset ...>
plan      fixed look-aheads
cov       variance-based rules with variances in units of the tolerance and corrected by the difficulty
fine      REMIND with polling rates of 6 to 9% in the test period of the main comparison
dqn       deep Q-network with other polling rates, lost polls and broken sensors
history   twin and memory model from the last 4 to 60 weeks before the test, with the tolerances of the main comparison
ownpolls  memory model learned only from readings that the gateway requested while it polled 10% of the sensors
sens      each of five constants halved and doubled"""
import env
from run_extra import *
def _u(z2): u=np.sqrt(z2/(4+z2));return u*(1.5-.5*u*u)
class CovRule(Pol):
    """kind 'var': largest v e^{2b}/eps^2; 'trace': greedy drop of the trace of the covariance in these units"""
    def init(s,E): s.p=np.linspace(0,1,LG)**2
    def select(s,E):
        w=E.v/E.net.eps**2*(np.exp(2*E.b) if s.k['cal'] else 1.)
        return top(w,s.B,s.rng) if s.k['kind']=='var' else greedy(E,np.ascontiguousarray(w[:,None]*s.p[None]),s.B)[0]
def polled_log(net,start,end,B,seed,rnd=.2):
    """The gateway asks B sensors per hour from hour start to hour end, a share rnd of them at random and the others by REMIND without memory model.
    Every reading that it receives is compared with the predictions made 0 to 24 h earlier and with the preceding reading of the same sensor.
    Returns the examples, the hour of each reply, and whether the poll was random."""
    n1=net.n1;net.n1=end;rng=np.random.default_rng(seed);E=Env(net,start);p=Memory(None);p.reset(E,B);T0,T1=start,end-1;N=net.N;Fb=np.zeros((T1-T0,N,31),'float32');Xp,V,Bd=[np.zeros((T1-T0,N)) for _ in range(3)];last=np.full(N,-1);yl=np.zeros(N);rows=[];r=net.rho
    for t in range(T0,T1):
        h=t-T0;Fb[h]=E.feat();Xp[h]=E.xp;V[h]=E.v;Bd[h]=E.b;s=p.select(E);m=rng.random(len(s))<rnd;q=rng.permutation(N)[:m.sum()];rq=set(q.tolist());s=np.unique(np.concatenate([s[~m],q]));s=s[~E.ban[s]];ok=net.M[t]
        for i in s[ok[s]]:
            y=net.D[t,i]
            for k in (0,1,3,6,12,24):
                if h-k>=0: rows.append((h-k,i,k,0,abs(y-r[i]**k*Xp[h-k,i]),h,i in rq))
            l=last[i]
            if l>=0 and 0<h-l<=72: rows.append((l,i,h-l,1,abs(y-r[i]**(h-l)*yl[i]),h,i in rq))
        j=s[ok[s]];last[j]=h;yl[j]=net.D[t,j];E.step(s)
    net.n1=n1;R=np.array(rows);t,i,k=R[:,0].astype(int),R[:,1].astype(int),R[:,2].astype(int);g=R[:,3]==1;S=np.zeros(len(t))
    for c in range(1,73): a=k>=c;S[a]=r[i[a]]**2*S[a]+net.q[i[a]]*net.vol[net.tod[T0+t[a]+c],i[a]]**2
    e=R[:,4];return dict(f=Fb[t,i],i=i,v=V[t,i],b=Bd[t,i],S=S[:,None],SU=S[:,None],r2=(r[i]**(2*k))[:,None],eg=e[:,None],og=g[:,None],eu=e[:,None],ou=~g[:,None],e=net.naive[i]),R[:,5],R[:,6]==1
def fit_held_out(O,h,seed,ST=3000,every=250,hold=.15):
    """training with the most recent share of the examples held out; the state with the lowest loss on them is kept, the untrained model included"""
    T={k:torch.from_numpy(np.asarray(O[k],dtype='float32' if O[k].dtype.kind=='f' else O[k].dtype)) for k in LOGK};c=np.quantile(h,1-hold);tr,va=[torch.from_numpy(np.where(x)[0]) for x in (h<=c,h>c)];torch.manual_seed(seed);m=Enc(1,T['f'].shape[1],2,h=96,zero=[0.,0.],emb=False,drop=.1);norm_(m,T['f'][tr]);z=torch.zeros(1024,dtype=torch.long)
    def val():
        m.eval()
        with torch.no_grad(): l=float(recall_loss(m(T['f'][va],torch.zeros(len(va),dtype=torch.long)),T,va))
        m.train();return l
    o=torch.optim.AdamW(m.parameters(),4e-3/3,weight_decay=1e-2);sch=torch.optim.lr_scheduler.OneCycleLR(o,4e-3,total_steps=ST,pct_start=.2);best=val();keep=copy.deepcopy(m.state_dict());m.train()
    for k in range(ST):
        b=tr[torch.randint(0,len(tr),(1024,))];l=recall_loss(m(T['f'][b],z),T,b);o.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);o.step();sch.step()
        if (k+1)%every==0:
            v=val()
            if v<best: best,keep=v,copy.deepcopy(m.state_dict())
    m.load_state_dict(keep);return m.eval()
def rd(f): return json.load(open(f)) if os.path.exists(f) else {}
def main(kind,seed,ds):
    f=f'{RD}/{kind}_{ds}_{seed}.json';out=rd(f);net=Net(ds,seed);t0,TS=span(net);N=net.N;own=load(f'{MD}/mem_{ds}_{seed}.pt');z=lambda b:max(1,round(b*N));TM=min(4000,net.T-t0-1)
    if kind=='plan':
        for bf in (.05,.1,.2):
            for k,p in {'full':Memory(own),**{f'look {h}':Memory(own,h=h,gam=1.) for h in (4,8,24,72)}}.items(): go(out,f,f'{bf}|{k}',net,p,z(bf),t0,TS)
    if kind=='cov':
        for bf in (.05,.1,.2):
            for k,p in {'var tol':CovRule(kind='var',cal=0),'var tol dif':CovRule(kind='var',cal=1),'trace tol dif':CovRule(kind='trace',cal=1)}.items(): go(out,f,f'{bf}|{k}',net,p,z(bf),t0,TM)
    if kind=='fine':
        for bf in (.06,.07,.08,.09): go(out,f,f'{bf}|REMIND',net,Memory(own),z(bf),t0,TM)
    if kind=='dqn':
        base=None;Q={}
        for h in (.05,.1,.2):
            g=f'{MD}/dqn_{ds}_{seed}_{h}.pt'
            if not os.path.exists(g):
                base=base or transitions(net,mixB(net),[Mix(md=k%3) for k in range(6)],250,seed*77+3);save(train_dqn(net,z(h),seed,base),g)
            Q[h]=load(g)
        for bf in (.02,.03,.05,.07,.1,.14,.2,.28,.4): go(out,f,f'curve|{bf}',net,DQNc(Q[min((.05,.1,.2),key=lambda x:abs(np.log(x/bf)))]),z(bf),t0,TS)
        r=np.random.default_rng(300+seed);o=r.permutation(N);S0=TS//3;D=net.X.copy();a=t0+r.integers(24,S0,N)                                           # the same broken sensors as in run_extra
        for q,i in enumerate(o[:round(.2*N)]): n=net.T-a[i];w=D[a[i]:,i];D[a[i]:,i]=np.full(n,w[0]) if q%3==0 else w+r.choice([-1,1])*2.5 if q%3==1 else w+2*r.normal(size=n)
        for p in (0.,.02,.05,.1,.2):
            key=f'fault|{p}'
            if key in out: continue
            k_=round(p*N);n2=copy.copy(net);n2.D=net.D.copy();n2.D[:,o[:k_]]=(D-net.prof[net.tod])[:,o[:k_]];h=o[round(.2*N):];y=run(n2,DQNc(Q[.1]),z(.1),t0,TS);out[key]=dict(miss=float(np.mean(np.array(y['per_sensor'])[h])),rmse=y['rmse']);json.dump(out,open(f,'w'))
        for p in (0.,.1,.2,.3,.4): go(out,f,f'loss|{p}',net,DQNc(Q[.1]),z(.1),t0,TS,loss=Loss(p,N,net.T,99+seed))
    if kind=='history':
        tol=net.naive*net.sd
        for w in (4,8,16,32,60):
            if w*168>net.n1: continue
            n2=Net(ds,seed,hist=w*168,tol=tol);t2,T2=span(n2);m=None if f'{w}|REMIND' in out else train_memory(n2,mixB(n2),seed)
            for k,q in {**best4(ds,seed,.1),'Plan only':Memory(None),'REMIND':Memory(m)}.items(): go(out,f,f'{w}|{k}',n2,q,z(.1),t2,T2)
    if kind=='ownpolls':                                                                    # the twin of the main comparison; the memory model sees only readings that the gateway requested
        O,h,_=polled_log(net,60,net.n1,z(.1),seed*31+5);out['rows']=len(h);a=fit_held_out(O,h,seed*10);save(a,f'{MD}/ownpolls_{ds}_{seed}.pt')
        for bf in (.05,.1,.2): go(out,f,f'{bf}|own polls',net,Memory(a),z(bf),t0,TS)
    if kind=='sens':
        D0=(env.ETA,env.FG,env.TH,env.SL)
        for k,(e,g,h,s,b) in {'base':(.1,.02,.7,3.,.05),'eta half':(.05,.02,.7,3.,.05),'eta double':(.2,.02,.7,3.,.05),'zeta half':(.1,.01,.7,3.,.05),'zeta double':(.1,.04,.7,3.,.05),'b0 half':(.1,.02,.35,3.,.05),'b0 double':(.1,.02,1.4,3.,.05),'gamma half':(.1,.02,.7,1.5,.05),'gamma double':(.1,.02,.7,6.,.05),'beta half':(.1,.02,.7,3.,.025),'beta double':(.1,.02,.7,3.,.1)}.items():
            env.ETA,env.FG,env.TH,env.SL=e,g,h,s;go(out,f,k,net,Memory(own,eta=b),z(.1),t0,TS)
        env.ETA,env.FG,env.TH,env.SL=D0
    print(kind,ds,seed,flush=True)
if __name__=='__main__':
    for d in sys.argv[3:]: main(sys.argv[1],int(sys.argv[2]),d)
