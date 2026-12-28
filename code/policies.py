"""Polling policies.  Every class answers one question, 'which B sensors are asked now?', and sees only what a gateway would know."""
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from scipy.special import erfc,erf
from env import Env,run,greedy,_L,OM,HF,K
torch.set_num_threads(1);LG=17
def top(w,B,rng):
    b=Env.cur.ban;n=int((~b).sum());B=min(B,n)
    return np.argpartition(-(np.where(b,-1e12,w)+1e-9*rng.random(len(w))),B-1)[:B] if B else np.zeros(0,int)
class Pol:
    def __init__(s,**k): s.k=k
    def reset(s,E,B): s.B=B;s.rng=np.random.default_rng(12345+E.net.seed);s.N=E.N;s.init(E)
    def init(s,E): pass
# ---------------------------------------------------------------- age based
class Random(Pol):
    def select(s,E): return top(s.rng.random(s.N),s.B,s.rng)
class MaxAge(Pol):                                                                       # round robin / maximum age first
    def select(s,E): return top(E.a+1e-3*s.rng.random(s.N),s.B,s.rng)
_cur={}
def age_curves(net,H=HF):
    """empirical forgetting curve f_i(a): how often an AR(1) hold of an a-hour-old reading leaves the tolerance (training span)"""
    k=(net.ds,net.seed,net.c,H,net.N,net.n1,net.twin)
    if k not in _cur:
        D,M,r,n1=net.D[:net.n1],net.M[:net.n1],net.rho,net.n1;f=np.zeros((H+1,net.N))
        for a in range(1,H+1): ok=M[a:]&M[:-a];f[a]=((np.abs(D[a:]-r**a*D[:-a])>net.eps)&ok).sum(0)/np.maximum(ok.sum(0),1)
        _cur[k]=np.maximum.accumulate(f,0)
    return _cur[k]
class WhittleAge(Pol):                                                                    # Whittle index of the empirical age penalty (average cost)
    def init(s,E): f=age_curves(E.net);a=np.arange(HF+1)[:,None];s.W=a*f-(np.cumsum(f,0)-f)
    def select(s,E): a=np.minimum(E.a.astype(int),HF);w=s.W[a,np.arange(s.N)]+np.maximum(E.a-HF,0)*age_curves(E.net)[HF]*.2;return top(w,s.B,s.rng)
class MGF(Pol):                                                                           # Maximum Gain First, Shisher et al. 2026: discounted Bellman gain of the empirical age penalty
    def init(s,E):
        f=age_curves(E.net);g=s.k.get('gam',.95);N=s.N;lo,hi=0.,20.
        def solve(l):
            J=np.zeros((HF+1,N))
            for _ in range(int(min(400,6/(1-g)))): nx=np.vstack([J[1:],J[-1:]]);J=f+np.minimum(l+g*J[1],g*nx)
            nx=np.vstack([J[1:],J[-1:]]);al=nx-J[1];th=np.array([(np.argmax(g*al[1:,i]>=l)+1) if (g*al[1:,i]>=l).any() else 10*HF for i in range(N)]);return J,al,(1/th).sum()
        for _ in range(18):
            l=(lo+hi)/2;J,al,r=solve(l)
            if r>s.B: lo=l
            else: hi=l
        s.al=al
    def select(s,E): a=np.minimum(E.a.astype(int),HF);return top(s.al[a,np.arange(s.N)]+1e-4*E.a,s.B,s.rng)
class WAoII(Pol):                                                                         # online Whittle AoII, Jonah et al. 2026: elapsed time x |rate of change| reported at the last reading
    def init(s,E):
        n=E.net;b=s.k.get('b',.3);k=(n.ds,n.seed,b)
        if WAoII.c.get('k')!=k:
            X=n.X;x2=np.zeros_like(X)
            for t in range(1,len(X)): x2[t]=b*(X[t]-X[t-1])+(1-b)*x2[t-1]
            WAoII.c={'k':k,'x2':np.abs(x2)}
        s.x2=WAoII.c['x2']
    c={}
    def select(s,E): return top(E.a*(s.x2[np.maximum(E.t-E.a.astype(int),0),np.arange(s.N)]+1e-3),s.B,s.rng)
# ---------------------------------------------------------------- covariance based (same twin)
class MaxVar(Pol):
    def select(s,E): return top(E.v,s.B,s.rng)
class AOpt(Pol):                                                                          # value-of-information (trace) greedy
    def init(s,E): s.p=np.linspace(0,1,LG)**2
    def select(s,E): return greedy(E,np.ascontiguousarray(E.v[:,None]*s.p[None]),s.B)[0]
class DOpt(Pol):
    def select(s,E): r=np.zeros(min(s.B,int((~E.ban).sum())),np.int32);_L.dopt(s.N,E.Cp,len(r),OM,E.ban.astype(np.uint8),r);return r
class AoIIGauss(Pol):                                                                     # one-step drop of the Gaussian out-of-tolerance probability, all sensors counted
    def select(s,E): sd=E.sd[:,None]*np.linspace(0,1,LG)[None];return greedy(E,np.ascontiguousarray(erfc(E.net.eps[:,None]/np.maximum(sd,1e-9)/np.sqrt(2))),s.B)[0]
# ---------------------------------------------------------------- adaptive intervals
class Adapt(Pol):
    def init(s,E): N=s.N;s.I=np.full(N,N/s.B);s.box=np.ones(N);s.ef=np.full(N,2.)
    def select(s,E): return top(E.a/s.I+1e-3*s.rng.random(s.N),s.B,s.rng)
    def observe(s,E):
        j,a,e=E.last;k=s.k;q=e/E.net.eps[j];bad=q>k.get('thr',1.)
        if k['kind']=='AIMD': s.I[j]=np.clip(np.where(bad,s.I[j]*k.get('dec',.5),s.I[j]+k.get('inc',1.)),1,240)
        elif k['kind']=='Leitner': s.box[j]=np.clip(np.where(bad,1 if k.get('hard',1) else s.box[j]-1,s.box[j]+1),1,8);s.I[j]=k.get('base',2.)**(s.box[j]-1)
        elif k['kind']=='SM2': g=np.clip(5-2*q,0,5);s.ef[j]=np.clip(s.ef[j]+.1-(5-g)*(.08+(5-g)*.02),1.3,3);s.I[j]=np.clip(np.where(bad,1,np.maximum(s.I[j]*s.ef[j],2)),1,240)
# ---------------------------------------------------------------- reinforcement learning
class WIQL(Pol):                                                                          # Whittle-index Q-learning with a UCB bonus (WIQL-UCB, 2026).  State: age of incorrectness proxy = age bin x last-surprise bin
    NA,NQ=12,3
    def st(s,E): a=np.minimum(np.log2(E.a)*2,s.NA-1).astype(int);q=np.digitize(E.lastabs/E.net.eps,[.5,1.]);return a*s.NQ+q
    def init(s,E):
        if s.k.get('keep') is not None: s.Q,s.c,s.n=[q.copy() if hasattr(q,'copy') else q for q in s.k['keep']]
        else: s.Q=np.zeros((s.N,s.NA*s.NQ,2));s.c=np.zeros((s.N,s.NA*s.NQ,2));s.n=1
        s.p=None;s.f=age_curves(E.net)
    def select(s,E):
        i=np.arange(s.N);x=s.st(E);lam=s.Q[i,x,1]-s.Q[i,x,0]+s.k.get('ucb',1.)*np.sqrt(2*np.log(s.n+1)/(1+s.c[i,x].sum(1)));sel=top(lam,s.B,s.rng);s.p=(x,sel,E.a.astype(int).copy());return sel
    def observe(s,E):
        x,sel,a0=s.p;i=np.arange(s.N);a=np.zeros(s.N,int);a[sel]=1;r=-np.where(a==1,0,s.f[np.minimum(a0,HF),i]);y=s.st(E);s.c[i,x,a]+=1;al=1/(1+s.c[i,x,a])**s.k.get('pw',.7);s.Q[i,x,a]+=al*(r+s.k.get('g',.95)*s.Q[i,y].max(1)-s.Q[i,x,a]);s.n+=1
# ---------------------------------------------------------------- neural models
LOGK=('f','i','v','b','S','SU','r2','eg','og','eu','ou','e')
class Enc(nn.Module):
    """review history + context -> output.  kind selects how the last K reviews are read"""
    def __init__(s,N,d,no,kind='MLP',h=96,zero=None,emb=True,drop=0.):
        super().__init__();s.kind=kind;s.emb=emb;s.e=nn.Embedding(N,8);z=0 if kind=='MLP' else 32;nn.init.normal_(s.e.weight,0,.1)
        if kind in('GRU','LSTM'): s.r=getattr(nn,kind)(2,32,batch_first=True)
        if kind=='Transformer': s.i=nn.Linear(2,32);s.pe=nn.Parameter(torch.zeros(1,K,32));s.r=nn.TransformerEncoderLayer(32,4,64,batch_first=True,dropout=0.)
        s.f=nn.Sequential(nn.Linear(d+8+z,h),nn.GELU(),nn.Dropout(drop),nn.Linear(h,h),nn.GELU(),nn.Dropout(drop),nn.Linear(h,no));s.register_buffer('m',torch.zeros(d));s.register_buffer('s',torch.ones(d));s.register_buffer('lo',torch.full((d,),-1e9));s.register_buffer('hi',torch.full((d,),1e9))
        if zero is not None: nn.init.zeros_(s.f[-1].weight);s.f[-1].bias.data=torch.tensor(zero,dtype=torch.float32)
    def forward(s,f,i):
        f=((torch.minimum(torch.maximum(f,s.lo),s.hi)-s.m)/s.s).clamp(-6,6);x=[f,s.e(i)*float(s.emb)]
        if s.kind!='MLP': q=torch.stack([f[:,2:2+K],f[:,2+K:2+2*K]],-1).flip(1);x.append(s.r(q)[0][:,-1] if s.kind!='Transformer' else s.r(s.i(q)+s.pe).mean(1))
        return s.f(torch.cat(x,1))
def fit(net,loss,n,ST,seed,bs=1024,lr=4e-3,wd=1e-2):
    torch.manual_seed(seed);o=torch.optim.AdamW(net.parameters(),lr/3,weight_decay=wd);sch=torch.optim.lr_scheduler.OneCycleLR(o,lr,total_steps=ST,pct_start=.2);net.train();tot=0
    for k in range(ST):
        l=loss(torch.randint(0,n,(bs,)));o.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);o.step();sch.step();tot=.98*tot+.02*float(l.detach()) if k else float(l.detach())
    net.eval();return tot
def tail4(z2): u2=z2/(4+z2);u=torch.sqrt(u2+1e-12);return 1-u*(1.5-.5*u2)
KS=(1,2,3,5,8,13,21,34);KU=(0,1,3,6,12,24)
def norm_(net,f):
    net.m.copy_(f.mean(0));net.s.copy_(f.std(0)+1e-4);j=torch.randperm(len(f))[:60000];net.lo.copy_(f[j].quantile(.002,0));net.hi.copy_(f[j].quantile(.998,0))
class Mix(Pol):
    """behaviour policy for data collection: random mixture of age, variance and uniform rules, or a given policy with exploration"""
    def init(s,E): s.md=s.k.get('md',0);s.p=s.k.get('pol'); s.p and s.p.reset(E,s.B)
    def select(s,E):
        if s.p is not None:
            r=s.p.select(E);m=s.rng.random(len(r))<.15;r=np.unique(np.concatenate([r[~m],s.rng.permutation(s.N)[:m.sum()]]));return r[~E.ban[r]]
        return top(s.rng.random(s.N)*(E.a if s.md==0 else E.v if s.md==1 else 1.),s.B,s.rng)
    def observe(s,E):
        if s.p is not None and hasattr(s.p,'observe'): s.p.observe(E)
def collect(net,B,pols,L,seed,lo=60,hi=None,keep=30,frac=.3):
    """one pass through the whole training span.  The behaviour policy and the budget change every L hours; a random part of the hours and sensors is logged,
    so that the rows cover every season of the span: what the gateway knew, plus the true errors of the unasked twin at several horizons"""
    rng=np.random.default_rng(seed);hi=(hi or net.nv)-max(KS)-2;O=dict(f=[],i=[],t=[],xp=[],v=[],b=[]);N=net.N;Bs=B if isinstance(B,(list,tuple)) else [B];E=Env(net,lo);z=0
    while E.t<hi:
        p=pols[z%len(pols)];p.reset(E,Bs[rng.integers(len(Bs))]);z+=1
        for _ in range(int(min(L,hi-E.t))):
            if rng.random()<frac: j=rng.permutation(N)[:keep];O['f'].append(E.feat()[j]);O['i'].append(j);O['t'].append(np.full(len(j),E.t));O['xp'].append(E.xp[j]);O['v'].append(E.v[j]);O['b'].append(E.b[j])
            E.step(p.select(E)); hasattr(p,'observe') and p.observe(E)
    O={k:np.concatenate(v) for k,v in O.items()};i,t=O['i'],O['t'];D,M,r=net.D,net.M,net.rho[i];tod=net.tod;H=max(KS)+1
    S=np.zeros((len(i),H));vf=net.vol[tod[net.fut[t,:H]],i[:,None]]
    for k in range(1,H): S[:,k]=r**2*S[:,k-1]+net.q[i]*vf[:,k]**2
    d0=D[t,i];ok0=M[t,i];O['e']=net.naive[i];O['S']=S[:,list(KS)];O['SU']=S[:,list(KU)];O['r2']=r[:,None]**(2*np.array(KU))
    O['eg']=np.stack([np.abs(D[t+k,i]-r**k*d0) for k in KS],1);O['og']=np.stack([M[t+k,i]&ok0 for k in KS],1);O['eu']=np.stack([np.abs(D[t+k,i]-r**k*O['xp']) for k in KU],1);O['ou']=np.stack([M[t+k,i] for k in KU],1)
    return O
def cat(L): return {k:np.concatenate([o[k] for o in L]) for k in L[0]}
class Ens(nn.Module):
    def __init__(s,*m): super().__init__();s.m=nn.ModuleList(m);s.emb=False
    def forward(s,f,i): return sum(q(f,i) for q in s.m)/len(s.m)
class NpNet:
    """numpy copy of a trained memory network (or of an average of several): same numbers, less call overhead inside the simulation loop"""
    def __init__(s,net):
        s.P=[]
        for m in (net.m if isinstance(net,Ens) else [net]):
            q=[x for x in m.f if isinstance(x,nn.Linear)];s.P.append((m.lo.numpy(),m.hi.numpy(),m.m.numpy(),m.s.numpy(),(m.e.weight[0].detach().numpy()*float(m.emb)),[(l.weight.detach().numpy().T.copy(),l.bias.detach().numpy()) for l in q]))
    def __call__(s,f):
        o=0;f=f.astype('float32')
        for lo,hi,m,sd,e,Ls in s.P:
            x=np.concatenate([np.clip((np.clip(f,lo,hi)-m)/sd,-6,6),np.broadcast_to(e,(len(f),8))],1)
            for k,(Wt,b) in enumerate(Ls):
                x=x@Wt+b
                if k<len(Ls)-1: x=x*(.5*(1+erf(x*.70710678)))
            o=o+x
        return (o/len(s.P)).astype(float)
class Memory(Pol):
    """REMIND.  A network reads each sensor's review history and returns the scale of the present doubt (m) and of the coming volatility (kappa).
    They set the forgetting curves; the value table turns the curves into a potential, and sensors are asked in the order of the potential drop."""
    def __init__(s,net=None,**k): super().__init__(**k);s.net=net;s.np=None if net is None else NpNet(net.eval())
    def init(s,E): s.lam=None;s.idx=torch.arange(s.N) if s.net is None or s.net.emb else torch.zeros(s.N,dtype=torch.long);s.n=0;s.Ht=np.zeros((s.N,LG));s.rent,s.tau,s.F0=np.zeros(s.N),np.zeros(s.N),np.zeros(s.N)
    def scales(s,E):
        b=E.b if s.k.get('strength',1) else np.zeros(s.N)
        if s.net is None: g=np.exp(b);return g,g.copy()
        o=s.np(E.feat())
        return np.exp(np.clip(o[:,0]+b,-3,3)),np.exp(np.clip(o[:,1]+b,-3,3))
    def select(s,E):
        n=E.net;m,kp=s.scales(E);
        if s.k.get('const_kap'): kp=np.exp(E.b)
        vf=np.ascontiguousarray(n.vol[n.tod[n.fut[E.t]]].T);s.m,s.kap=m,kp;c=s.k.get('assoc',1.);h=s.k.get('h')
        if h: _L.lookahead_tables(s.N,LG,h,s.k.get('gam',.9),E.v,m,kp,n.rho,n.q,vf,HF,n.eps,0,s.Ht);sel,g=greedy(E,s.Ht,s.B,c);s.gain=g;return sel
        if s.lam is None:                                                                 # first price: about N/B hours of average forgetting
            s.lam=.3*min(s.N/s.B,20)*.3
            for _ in range(30): _L.value_tables(s.N,LG,HF,E.v,m,kp,n.rho,n.q,vf,n.eps,s.lam,s.Ht,s.rent,s.tau,s.F0);r=(1/s.tau).sum();s.lam*=np.clip((r/s.B)**.7,.6,1.6)
        _L.value_tables(s.N,LG,HF,E.v,m,kp,n.rho,n.q,vf,n.eps,s.lam*s.k.get('pr',1.),s.Ht,s.rent,s.tau,s.F0);sel,g=greedy(E,s.Ht,s.B,c);s.gain=g
        s.lam=float(np.clip(s.lam+s.k.get('eta',.05)*(max(g[-1],0)-s.lam),1e-3,50)) if len(g) else s.lam;return sel
def train_memory(net,B,seed,rounds=3,ST=(1000,1000,3000),L=250,onpolicy=True,ret=False,**kw):
    """round 0 learns from mixed simple policies; later rounds add logs of the current model's own plan, so that it is accurate where it will be used"""
    logs=[collect(net,B,[Mix(md=k%3) for k in range(6)],L,seed*100+1+q) for q in range(2)];mem=None
    for r in range(rounds):
        O=cat(logs);mem=fit_memory(O,seed*10+r,ST[r],**kw)
        if r<rounds-1: logs.append(collect(net,B,[Mix(pol=Memory(mem))] if onpolicy else [Mix(md=k%3) for k in range(3)],L,seed*100+3+r))
    return (mem,cat(logs)) if ret else mem
def fit_memory(O,seed,ST=1500,h=96,loss_kind='recall',wd=1e-2,drop=.1,K_ens=1,bs=1024,lr=4e-3):
    T={k:torch.from_numpy(np.asarray(O[k],dtype='float32' if O[k].dtype.kind=='f' else O[k].dtype)) for k in LOGK};n=len(T['i']);z=torch.zeros(bs,dtype=torch.long);R=[]
    for q in range(K_ens): torch.manual_seed(seed*7+q);m=Enc(1,T['f'].shape[1],2,h=h,zero=[0.,0.],emb=False,drop=drop);norm_(m,T['f']);fit(m,lambda b:recall_loss(m(T['f'][b],z),T,b,kind=loss_kind),n,ST,seed*7+q,bs=bs,lr=lr,wd=wd);R.append(m)
    return R[0] if K_ens==1 else Ens(*R)
class Predictor(Pol):                                                                     # ask where a network expects the largest chance of error
    def __init__(s,net,**k): super().__init__(**k);s.net=net
    def init(s,E): s.idx=torch.arange(s.N)
    def select(s,E):
        with torch.inference_mode(): return top(s.net(torch.from_numpy(E.feat().astype('float32')),s.idx)[:,0].numpy().astype(float),s.B,s.rng)
def train_predictors(net,B,seed,ST=1500,L=250):
    """four networks that forecast the chance of error of every sensor, trained on mixed logs plus logs collected while asking the sensors with the largest forecast"""
    logs=[collect(net,B,[Mix(md=k%3) for k in range(6)],L,seed*100+1+q) for q in range(2)];R={}
    def tr(kind,O,sd):
        f,i,y,o=torch.from_numpy(O['f'].astype('float32')),torch.from_numpy(O['i']),torch.from_numpy((O['eu'][:,0]>net.eps[O['i']]).astype('float32')),torch.from_numpy(O['ou'][:,0].astype('float32'));torch.manual_seed(sd);m=Enc(net.N,f.shape[1],1,kind,drop=.1);norm_(m,f)
        fit(m,lambda b:(F.binary_cross_entropy_with_logits(m(f[b],i[b])[:,0],y[b],reduction='none')*o[b]).sum()/o[b].sum(),len(i),ST,sd,bs=512 if kind!='MLP' else 1024);return m
    m0=tr('MLP',cat(logs),seed*10);logs.append(collect(net,B,[Mix(pol=Predictor(m0))],L,seed*100+3));O=cat(logs)
    for k in ('MLP','GRU','LSTM','Transformer'): R[k]=tr(k,O,seed*10+1)
    return R
# ---------------------------------------------------------------- deep Q-learning with one network shared by all sensors
class DQN(Pol):
    """per-sensor DQN: Q(s,ask)-Q(s,skip) ranks the sensors; a price on asking, adjusted to the budget during training, makes the two actions comparable"""
    def __init__(s,net,**k): super().__init__(**k);s.net=net
    def init(s,E): s.idx=torch.arange(s.N)
    def select(s,E):
        with torch.inference_mode(): q=s.net(torch.from_numpy(E.feat().astype('float32')),s.idx).numpy().astype(float)
        return top(q[:,1]-q[:,0],s.B,s.rng)
def transitions(net,Bs,pols,L,seed,keep=40,frac=.25):
    rng=np.random.default_rng(seed);O=dict(f=[],i=[],a=[],c=[],g=[],w=[]);N=net.N;E=Env(net,60);z=0
    while E.t<net.nv-2:
        p=pols[z%len(pols)];p.reset(E,Bs[rng.integers(len(Bs))]);z+=1
        for _ in range(int(min(L,net.nv-2-E.t))):
            r=rng.random()<frac
            if r: j=rng.permutation(N)[:keep];O['f'].append(E.feat()[j])
            sel=p.select(E);e,m=E.step(sel);hasattr(p,'observe') and p.observe(E)
            if r: a=np.zeros(N,int);a[sel]=1;O['i'].append(j);O['a'].append(a[j]);O['c'].append((e>net.eps)[j].astype('float32'));O['w'].append(m[j].astype('float32'));O['g'].append(E.feat()[j])
    return {k:np.concatenate(v) for k,v in O.items()}
def train_dqn(net,B,seed,base,rounds=2,ST=1300,gam=.92):
    """base: transitions of mixed simple policies, shared by all budgets"""
    logs=[base];Q=T=None;lam=.5
    for r in range(rounds):
        O=cat(logs);t={k:torch.from_numpy(v.astype('float32') if v.dtype.kind=='f' else v) for k,v in O.items()};n=len(O['i']);torch.manual_seed(seed+r)
        if Q is None: Q=Enc(net.N,O['f'].shape[1],2);norm_(Q,t['f']);T=Enc(net.N,O['f'].shape[1],2);T.load_state_dict(Q.state_dict())
        o=torch.optim.AdamW(Q.parameters(),1.5e-3,weight_decay=1e-3)
        for k in range(ST):
            b=torch.randint(0,n,(1024,))
            with torch.no_grad(): q1=Q(t['g'][b],t['i'][b]);y=t['c'][b]+lam*t['a'][b].float()+gam*T(t['g'][b],t['i'][b]).gather(1,q1.argmin(1,keepdim=True))[:,0]   # costs are minimised
            q=Q(t['f'][b],t['i'][b]);l=(F.smooth_l1_loss(q.gather(1,t['a'][b][:,None])[:,0],y,reduction='none')*t['w'][b]).mean();o.zero_grad();l.backward();nn.utils.clip_grad_norm_(Q.parameters(),1.);o.step()
            if k%5==0:
                with torch.no_grad(): lam=float(np.clip(lam*np.exp(.1*(float((q[:,1]<q[:,0]).float().mean())/(B/net.N)-1)).clip(.8,1.25),.02,20))
                for a_,b_ in zip(T.parameters(),Q.parameters()): a_.data.mul_(.93).add_(b_.data,alpha=.07)
        if r<rounds-1: logs.append(transitions(net,[B],[Mix(pol=DQNc(Q))],400,seed*77+4+r))
    return Q.eval()
class DQNc(DQN):                                                                          # costs instead of rewards: the ask advantage is Q(skip)-Q(ask)
    def select(s,E):
        with torch.inference_mode(): q=s.net(torch.from_numpy(E.feat().astype('float32')),s.idx).numpy().astype(float)
        return top(q[:,0]-q[:,1],s.B,s.rng)
def warm_wiql(net,B,TS=6000,**k):
    p=WIQL(**k);run(net,p,B,60,min(TS,net.nv-80));return (p.Q,p.c,p.n)
def recall_loss(o,T,b,ths=(1.,.5,2.),W=(1.,.35,.35),kind='recall'):
    lm,lk=(o[:,:1]+T['b'][b][:,None]).clamp(-3,3),(o[:,1:2]+T['b'][b][:,None]).clamp(-3,3);k2=torch.exp(2*lk);sg=k2*T['S'][b]+1e-9;su=torch.exp(2*lm)*T['v'][b][:,None]*T['r2'][b]+k2*T['SU'][b]+1e-9;eg,og,eu,ou=T['eg'][b],T['og'][b].float(),T['eu'][b],T['ou'][b].float();l=0
    if kind=='nll':
        for s_,e_,o_ in ((sg,eg,og),(su,eu,ou)): l=l+((.5*torch.log(s_)+2.5*torch.log1p(e_**2/s_/4))*o_).sum()/(o_.sum()+1)
        return l
    for th,w in zip(ths,W):
        tt=th*T['e'][b][:,None]
        for s_,e_,o_ in ((sg,eg,og),(su,eu,ou)): p=tail4(tt*tt/s_).clamp(1e-4,1-1e-4);y=(e_>tt).float();l=l-w*((y*torch.log(p)+(1-y)*torch.log(1-p))*o_).sum()/(o_.sum()+1)
    return l
