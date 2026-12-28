"""Polling environment: a digital twin (Kalman filter with full cross-sensor covariance and hour-dependent process noise) that every policy shares.
Only the question 'which B of the N sensors are asked now' differs between policies."""
import os,ctypes as ct,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
ROOT=os.environ.get('REMIND_ROOT',os.path.dirname(HERE))                                   # folder that holds data, models and results
RAW,DATA,MD,RES=ROOT+'/data/raw',ROOT+'/data/processed',ROOT+'/models',ROOT+'/results'      # archives, hourly matrices, trained networks, result files
_L=ct.CDLL(HERE+'/simcore.so');_d=np.ctypeslib.ndpointer(np.float64,flags='C');_i=np.ctypeslib.ndpointer(np.int32,flags='C');_b=np.ctypeslib.ndpointer(np.uint8,flags='C');I,Rr=ct.c_int,ct.c_double
_L.predict.argtypes=[I,_d,_d,_d,_d,_d,_d,_d];_L.update.argtypes=[I,_d,_d,I,_i,_d,Rr]
_L.value_tables.argtypes=[I,I,I]+[_d]*7+[Rr]+[_d]*4;_L.lookahead_tables.argtypes=[I,I,I,Rr]+[_d]*6+[I,_d,I,_d]
_L.greedy.argtypes=[I,_d,_d,I,I,Rr,Rr,ct.c_void_p,_i,_d];_L.dopt.argtypes=[I,_d,I,Rr,_b,_i]
OM=1e-3;K=4;HF=72;ETA,FG=.1,.02;TH,SL=.7,3.                        # reading noise of the twin, remembered reviews, planning horizon (h)

class Net:
    """One sensor network: standardised deviations from the daily profile, and the twin's parameters estimated on the training span only."""
    def __init__(s,ds,seed=0,n=100,eps=1.,train=.6,hist=None,twin='full',est=None,tol=None):
        z=np.load(f'{DATA}/{ds}.npz',allow_pickle=True);X,M,tod=z['X'].astype(float),z['M'].astype(bool),z['tod'].astype(int);names=z['names']
        rng=np.random.default_rng(1000+seed);n=min(n,X.shape[1]) if X.shape[1]>n else max(1,int(round(.9*X.shape[1])));j=np.sort(rng.permutation(X.shape[1])[:n]);X,M=X[:,j],M[:,j];s.names=names[j];s.cols=j
        n1=int(train*len(X))
        if hist: X,M,tod=X[n1-hist:],M[n1-hist:],tod[n1-hist:];n1=hist
        T,N=X.shape;s.T,s.N,s.n1,s.tod,s.M,s.ds,s.seed=T,N,n1,tod,M,ds,seed;s.nv=int(.85*n1)
        if est: n1=est                                                                        # the twin is estimated from the first est hours of the history only
        Mt=M[:n1];w=Mt.sum(0);mu=(X[:n1]*Mt).sum(0)/w;sd=np.sqrt((((X[:n1]-mu)**2)*Mt).sum(0)/w)+1e-9;s.mu,s.sd=mu,sd;X=((X-mu)/sd).clip(-8,8);s.X=X;P=int(tod.max())+1;s.P=P
        pr=np.zeros((P,N))
        for k in range(P): q=tod[:n1]==k;c=Mt[q].sum(0);pr[k]=(X[:n1][q]*Mt[q]).sum(0)/(c+2)
        D=X-pr[tod];s.D=D;s.prof=pr;s.twin=twin;ok=Mt[1:]&Mt[:-1];a,b=D[:n1-1],D[1:n1]
        s.rho=np.clip((a*b*ok).sum(0)/((a*a*ok).sum(0)+1e-9),.3,.9995) if twin!='hold' else np.full(N,.9995);IN=(b-s.rho*a)*ok;va=(IN**2).sum(0)/ok.sum(0)+1e-6;vol=np.zeros((P,N))
        for k in range(P): q=tod[1:n1]==k;c=ok[q].sum(0);vol[k]=((IN[q]**2).sum(0)/va+20)/(c+20)
        s.vol=np.sqrt(vol).clip(.2,4);Z=IN/s.vol[tod[1:n1]];C=(Z.T@Z)/np.maximum(ok.T.astype(float)@ok.astype(float),1);C=(C+C.T)/2;dg=np.diag(np.diag(C)).copy();lam=.03;Q=(1-lam)*C+lam*dg+1e-4*np.eye(N)
        ev,U=np.linalg.eigh(Q);Q=(U*np.maximum(ev,1e-5))@U.T;s.Q=np.ascontiguousarray((Q+Q.T)/2 if twin=='full' else np.diag(np.diag(Q)));s.q=np.diag(s.Q).copy();s.c=float(eps)
        dd=np.abs(X[24:n1]-X[:n1-24]);dm=Mt[24:]&Mt[:-24];s.naive=np.maximum((dd*dm).sum(0)/np.maximum(dm.sum(0),1),1e-3);s.naive=np.maximum(tol/sd,1e-3) if tol is not None else s.naive;s.eps=s.c*s.naive          # tolerance: a fraction of the mean day-to-day change
        cor=s.Q/np.sqrt(np.outer(s.q,s.q));np.fill_diagonal(cor,0);s.cor=cor;s.nb=np.argsort(-np.abs(cor),1)[:,:8];s.nw=np.take_along_axis(np.abs(cor),s.nb,1)
        ix=(np.arange(T)[:,None]+np.arange(HF)[None]).clip(0,T-1);s.fut=ix                     # future time indices
        s.logq=np.log(s.q)/2;s.trust=True

class Env:
    """belief state of the twin and the review history of every sensor (what a gateway really knows).
    A sensor that did not answer k times in a row rests for 2^(k-1)-1 hours (at most 23), whatever the policy.
    s.own is variance that belongs to one sensor alone.  It is zero until the difficulty of the sensor passes TH and then grows fast: the reading of a
    sensor that keeps contradicting the twin (a broken one, as a rule) still replaces its own guess but hardly moves the guesses for its neighbours."""
    def __init__(s,net,t0,loss=None,rng=None):
        s.net=net;s.t=t0;s.x=net.D[t0-1].copy();s.C=np.ascontiguousarray(net.Q.copy());N=net.N;s.N=N;s.a=np.ones(N);s.H=np.zeros((N,K,2));s.g=0.;s.ef=np.full(N,.27);s.es=np.full(N,.27);s.sg=np.zeros(N);s.xp=np.zeros(N);s.Cp=np.zeros((N,N));s.loss=loss;s.rng=rng;s.nrev=np.zeros(N);s.lastabs=np.zeros(N);s.until=np.zeros(N,int);s.bi=np.zeros(N);s.bg=0.;s.b=np.zeros(N);s.pre();s.fail=np.zeros(N);s.until=np.zeros(N,int)
    def pre(s): n=s.net;_L.predict(s.N,n.rho,n.Q,n.vol[n.tod[s.t]],s.x,s.C,s.xp,s.Cp);s.v=np.maximum(np.diag(s.Cp).copy(),1e-9);s.sd=np.sqrt(s.v);s.own=s.v*np.expm1(2*SL*np.clip(s.bi-TH,0,None))*n.trust;s.ban=s.until>s.t;Env.cur=s
    def cov(s): C=s.Cp.copy();C[np.arange(s.N),np.arange(s.N)]+=s.own;return C
    def feat(s):
        n=s.net;t=s.t;h=2*np.pi*(n.tod[t]%24)/24;we=float(n.tod[t]>=24);w=np.exp(-s.a[n.nb]/6)*n.nw;ns=(s.H[n.nb,0,1]*w).sum(1)/(w.sum(1)+.05);vt=n.vol[n.tod[t]];vf=(n.vol[n.tod[n.fut[t,1:7]]]).mean(0);o=np.ones(s.N)
        return np.column_stack([np.log(s.sd/n.naive),np.log(s.a),s.H[:,:,0],s.H[:,:,1],np.log(s.ef+.02),np.log(s.es+.02),s.g*o,ns,w.sum(1),np.abs(s.xp),s.xp,s.sg,np.log(s.lastabs/n.naive+.05),np.log(vt),np.log(vf),np.log1p(-n.rho+1e-4),n.logq-np.log(n.naive),s.b,(s.b[n.nb]*n.nw).sum(1)/(n.nw.sum(1)+.05),s.bg*o,np.sin(h)*o,np.cos(h)*o,np.sin(2*h)*o,np.cos(2*h)*o,we*o])
    def step(s,sel):
        """ask the sensors in sel; returns per-sensor absolute error of the twin and the validity mask of the truth"""
        n=s.net;t=s.t;sel=np.asarray(sel,np.int32);y=n.D[t];ok=n.M[t,sel].copy()
        if s.loss is not None: ok&=s.loss(s,sel)
        s.fail[sel]=np.where(ok,0,s.fail[sel]+1);s.until[sel]=t+1+np.where(ok,0,np.minimum(2**np.minimum(s.fail[sel],6)//2-1,23)).astype(int);j=sel[ok];s.last=(j,s.a[j].copy(),np.abs(y-s.xp)[j]);d=(y-s.xp)[j];q=np.minimum(np.abs(d)/s.sd[j],8)/3
        s.H[j,1:]=s.H[j,:-1];s.H[j,0,0]=np.log1p(s.a[j])/3;s.H[j,0,1]=q;s.ef[j]=.6*s.ef[j]+.4*q;s.es[j]=.93*s.es[j]+.07*q;s.sg[j]=np.clip(d/s.sd[j],-8,8)/3;s.lastabs[j]=np.abs(d);s.nrev[j]+=1
        if len(j):                                                                       # difficulty of each sensor: a gradient step of the Student-t review likelihood on a log-scale offset, plus a network-wide one
            s.g=.7*s.g+.3*q.mean();z2=d*d/(s.v[j]*np.exp(2*s.b[j])+1e-12);u=5*z2/(4+z2)-1;s.bi[j]=(1-FG)*s.bi[j]+ETA*u;s.bg=.999*s.bg+.1*ETA*u.mean();s.b=np.clip(s.bi+s.bg,-2.5,2.5)
        x=s.xp.copy();C=s.cov()
        if len(j): _L.update(s.N,x,C,len(j),np.ascontiguousarray(j),np.ascontiguousarray(y[j]),OM)
        r=np.setdiff1d(np.arange(s.N),j);C[r,r]=np.maximum(C[r,r]-s.own[r],1e-9)
        e=np.abs(y-x);e[j]=0;s.x,s.C=x,C;s.a+=1;s.a[j]=1;s.t+=1;s.pre();return e,n.M[t]

def greedy(E,Ht,B,assoc=1.):
    B=min(B,int((~E.ban).sum()));sel=np.zeros(B,np.int32);g=np.zeros(B);bn=np.ascontiguousarray(E.ban.astype(np.uint8));bp=bn.ctypes.data_as(ct.c_void_p);_L.greedy(E.N,E.cov(),Ht,Ht.shape[1],B,assoc,OM,bp,sel,g);return sel,g
def run(net,pol,B,t0,TS,loss=None,seed=0,trace=False):
    """simulate TS hours from t0.  Returns miss rate, RMSE and (optionally) the full trace"""
    E=Env(net,t0,loss,np.random.default_rng(seed));pol.reset(E,B);mi=se=c=0;tr=dict(miss=[],sel=[],se=[]);pn=np.zeros(net.N);pc=np.zeros(net.N)
    for _ in range(TS):
        sel=pol.select(E);t=E.t;e,m=E.step(sel);b=(e>net.eps)&m;mi+=b.sum();se+=(e[m]**2).sum();c+=m.sum();pn+=b;pc+=m
        if trace: tr['miss'].append(b.sum()/max(m.sum(),1));tr['sel'].append(np.asarray(sel).copy())
        if hasattr(pol,'observe'): pol.observe(E)
    out=dict(miss=float(mi/c),rmse=float(np.sqrt(se/c)),per_sensor=(pn/np.maximum(pc,1)).tolist())
    if trace: out['trace']=np.array(tr['miss']);out['sel']=tr['sel']
    return out
