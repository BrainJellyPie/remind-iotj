"""Networks of four sensors with known parameters: excess cost of simple rules over the best periodic schedule with a period of up to ten hours.  usage: theory.py [networks per coupling]"""
import ctypes as ct,numpy as np,json,sys,os
from env import _L,_d,_i,HF,HERE,RES
T=ct.CDLL(HERE+'/theory.so');T.exhaust.argtypes=[ct.c_int,_d,_d,_d,ct.c_int,_i,_i];T.exhaust.restype=ct.c_double;LG=17
def tail4(z2): u2=z2/(4+z2);u=np.sqrt(u2);return 1-u*(1.5-.5*u2)
def policy_cost(rule,rho,Q,eps,TS=720):
    N=len(rho);C=Q/(1-np.outer(rho,rho));o=np.ones(N);vf=np.ones((N,HF));lam=None;Ht=np.zeros((N,LG));a,b,c=np.zeros(N),np.zeros(N),np.zeros(N);cost=[];age=np.ones(N);p2=np.linspace(0,1,LG)
    for t in range(TS):
        C=np.ascontiguousarray(rho[:,None]*C*rho[None]+Q);v=np.diag(C).copy();s=np.zeros(1,np.int32);g=np.zeros(1);assoc=0. if rule=='Potential, no coupling' else 1.
        if rule.startswith('Potential'):
            if lam is None: lam=1.
            _L.value_tables(N,LG,HF,v,o,o,rho,np.diag(Q).copy(),vf,eps,lam,Ht,a,b,c);_L.greedy(N,C,Ht,LG,1,assoc,1e-6,None,s,g);lam=float(np.clip(lam+.05*(max(g[0],0)-lam),1e-3,50));i=s[0]
        elif rule=='Myopic': H1=np.ascontiguousarray(tail4(eps[:,None]**2/np.maximum(v[:,None]*p2[None]**2,1e-12)));_L.greedy(N,C,H1,LG,1,1.,1e-6,None,s,g);i=s[0]
        elif rule=='Trace': H1=np.ascontiguousarray(v[:,None]*p2[None]**2);_L.greedy(N,C,H1,LG,1,1.,1e-6,None,s,g);i=s[0]
        elif rule=='Largest doubt': i=int(np.argmax(tail4(eps**2/v)))
        else: i=int(np.argmax(age+1e-6*np.arange(N)))
        k=C[i].copy();C=C-np.outer(k,k)/(C[i,i]+1e-6);v=np.maximum(np.diag(C),1e-12);f=tail4(eps**2/v);f[i]=0;cost.append(f.sum());age+=1;age[i]=1
    return float(np.mean(cost[TS//3:]))
def gaps(n=60,Lmax=10):
    r=np.random.default_rng(1);o=[];rules=['Potential plan','Potential, no coupling','Myopic','Trace','Largest doubt','Round robin']
    for z in range(3*n):
        N=4;rho=r.uniform(.8,.995,N);sq=10**r.uniform(-1.,.25,N);cc=(0.,.5,.85)[z%3];A=r.normal(size=(N,2));A/=np.linalg.norm(A,axis=1,keepdims=True);R_=cc*(A@A.T)+(1-cc)*np.eye(N);Q=np.ascontiguousarray(R_*np.outer(sq,sq));eps=np.ones(N)
        b=np.zeros(16,np.int32);L=np.zeros(1,np.int32);opt=T.exhaust(N,rho,Q,eps,Lmax,b,L);o.append(dict(coupling=cc,opt=opt,L=int(L[0]),**{k:policy_cost(k,rho,Q,eps) for k in rules}))
        if z%15==0: print(z,{k:round(v/opt-1,4) if isinstance(v,float) and k not in('coupling','opt') else v for k,v in o[-1].items()},flush=True)
    return o
if __name__=='__main__':
    b=gaps(int(sys.argv[1]) if len(sys.argv)>1 else 60);os.makedirs(RES,exist_ok=True)
    for c in (0.,.5,.85): print(c,{k:round(float(np.mean([z[k]/z['opt']-1 for z in b if z['coupling']==c])),4) for k in b[0] if k not in('coupling','opt','L')})
    json.dump(dict(gap=b),open(RES+'/theory.json','w'))
