"""Start with four weeks of complete readings, weights for single sensors, and transmissions triggered by the nodes.  usage: run_operation.py <deploy|weights|anchor> <seed> <dataset ...>
deploy   four weeks of complete readings directly before the test, afterwards only polls.  'Plan only' is REMIND without memory model.  'REMIND online' also trains a memory
         model every four weeks from all replies received so far; the most recent 15% of the examples decide whether and when a trained model is used
weights  a tenth of the sensors, drawn at random, counts three times in the objective
anchor   error rate without any poll, and transmissions of nodes that send whenever a predictor of their own sensor leaves the tolerance"""
from run_conditions import *;from env import _L
class Online(Memory):
    """REMIND that learns its memory model during operation"""
    KS=(0,1,3,6,12,24)
    def init(s,E):
        super().init(E);n=E.net;s.t0=E.t;s.last=np.full(s.N,-1);s.yl=np.zeros(s.N);s.rows=[];s.L={k:[] for k in 'fxvb'};s.used=[]
    def select(s,E):
        s.L['f'].append(E.feat().astype('float32'));s.L['x'].append(E.xp.copy());s.L['v'].append(E.v.copy());s.L['b'].append(E.b.copy());h=E.t-s.t0
        if h and h%672==0: s.train(E.net,h)
        return super().select(E)
    def observe(s,E):
        n=E.net;t=E.t-1;h=t-s.t0;j=E.last[0]
        for i in j:
            y=n.D[t,i]
            for k in s.KS:
                if h-k>=0: s.rows.append((h-k,i,k,0,abs(y-n.rho[i]**k*s.L['x'][h-k][i]),h))
            l=s.last[i]
            if l>=0 and 0<h-l<=72: s.rows.append((l,i,h-l,1,abs(y-n.rho[i]**(h-l)*s.yl[i]),h))
        s.last[j]=h;s.yl[j]=n.D[t,j]
    def train(s,n,h):
        R=np.array(s.rows);t,i,k=R[:,0].astype(int),R[:,1].astype(int),R[:,2].astype(int);g=R[:,3]==1;S=np.zeros(len(t));r=n.rho;F,V,B=[np.array(s.L[q]) for q in 'fvb']
        for c in range(1,73): a=k>=c;S[a]=r[i[a]]**2*S[a]+n.q[i[a]]*n.vol[n.tod[s.t0+t[a]+c],i[a]]**2
        e=R[:,4];O=dict(f=F[t,i],i=i,v=V[t,i],b=B[t,i],S=S[:,None],SU=S[:,None],r2=(r[i]**(2*k))[:,None],eg=e[:,None],og=g[:,None],eu=e[:,None],ou=~g[:,None],e=n.naive[i]);m=fit_held_out(O,R[:,5],h);s.net=m;s.np=NpNet(m);s.used.append(float(sum(p.abs().sum() for p in m.f[-1].parameters()).detach()))
class Weighted(Memory):
    """errors of sensor j count w_j times: H_j is computed at the price lam/w_j and multiplied by w_j"""
    def select(s,E):
        n=E.net;m,kp=s.scales(E);w=s.k['w'];vf=np.ascontiguousarray(n.vol[n.tod[n.fut[E.t]]].T);H=np.zeros((s.N,LG))
        if s.lam is None: s.lam=1.
        for u in np.unique(w): Ht=np.zeros((s.N,LG));_L.value_tables(s.N,LG,HF,E.v,m,kp,n.rho,n.q,vf,n.eps,s.lam/u,Ht,s.rent,s.tau,s.F0);H[w==u]=u*Ht[w==u]
        sel,g=greedy(E,np.ascontiguousarray(H),s.B,1.);s.lam=float(np.clip(s.lam+.05*(max(g[-1],0)-s.lam),1e-3,50));return sel
def main(kind,seed,ds):
    f=f'{RD}/{kind}_{ds}_{seed}.json';out=rd(f);net=Net(ds,seed);t0,TS=span(net);N=net.N;z=lambda b:max(1,round(b*N))
    if kind=='deploy':
        tol=net.naive*net.sd;n2=Net(ds,seed,hist=4*168,tol=tol);t2=n2.n1+24;T2=min(4000,n2.T-t2-1);h=lambda k:HP(ds,seed,.1,k)
        P={'REMIND online':Online(None),'Plan only':Memory(None),'Random':Random(),'Round robin':MaxAge(),'Whittle AoI':WhittleAge(),'MGF':MGF(**h('MGF')),'WAoII':WAoII(**h('WAoII')),'KF variance':MaxVar(),'VoI trace':AOpt(),'D-optimal':DOpt(),'AoII greedy':AoIIGauss(),'AIMD':Adapt(**h('AIMD')),'Leitner':Adapt(**h('Leitner')),'SM-2':Adapt(**h('SM-2'))}
        for k,p in P.items():
            if k in out: continue
            r=run(n2,p,z(.1),t2,T2,trace=True);q=r['trace'];out[k]=dict(miss=r['miss'],rmse=r['rmse'],month=[float(q[a:a+672].mean()) for a in range(0,len(q)-100,672)],**({'used':p.used} if k=='REMIND online' else {}));json.dump(out,open(f,'w'))
    if kind=='weights':
        own=load(f'{MD}/mem_{ds}_{seed}.pt');r=np.random.default_rng(900+seed);w=np.ones(N);j=r.permutation(N)[:max(1,round(.1*N))];w[j]=3.
        for k,p in {'equal':Memory(own),'weighted':Weighted(own,w=w)}.items():
            y=np.array(run(net,p,z(.1),t0,TS)['per_sensor']);out[k]=dict(marked=float(y[j].mean()),others=float(np.delete(y,j).mean()),all=float(y.mean()))
        json.dump(out,open(f,'w'))
    if kind=='anchor':
        TM=min(4000,net.T-t0-1);D=net.D[t0:t0+TM];M=net.M[t0:t0+TM];out['no polls']=float((np.abs(D)>net.eps)[M].mean());x=net.D[t0-1].copy();S=np.zeros((TM,N),bool)
        for h in range(TM): x=net.rho*x;s=M[h]&(np.abs(D[h]-x)>net.eps);x=np.where(s,D[h],x);S[h]=s
        q=S.mean(1);out['event']=dict(mean=float(S[M].mean()),p99=float(np.quantile(q,.99)),max=float(q.max()));json.dump(out,open(f,'w'))
    print(kind,ds,seed,flush=True)
if __name__=='__main__':
    for d in sys.argv[3:]: main(sys.argv[1],int(sys.argv[2]),d)
