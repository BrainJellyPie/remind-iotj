"""Synthetic networks of 100 sensors with known parameters: two common factors with coupling c, or groups of different size.  usage: synthetic.py
The cost of a rule is its expected number of errors per hour.  For independent sensors (c=0), the file also contains the lower bound for all policies."""
import os,json,numpy as np
from env import _L,HF,RES
LG=17
def tail4(z2): u=np.sqrt(z2/(4+z2));return 1-u*(1.5-.5*u*u)
def groups(r,c=.85):
    """20 single sensors, 10 pairs, 4 groups of 5 and 2 groups of 20; noise correlation c inside a group, 0 outside"""
    z=[1]*20+[2]*10+[5]*4+[20]*2;N=sum(z);R=np.eye(N);j=0
    for n in z: R[j:j+n,j:j+n]=c;j+=n
    np.fill_diagonal(R,1);rho=r.uniform(.8,.995,N);sq=10**r.uniform(-1.,.25,N);return rho,np.ascontiguousarray(R*np.outer(sq,sq)),np.ones(N)
def gen(r,N,c):
    rho=r.uniform(.8,.995,N);sq=10**r.uniform(-1.,.25,N);A=r.normal(size=(N,2));A/=np.linalg.norm(A,axis=1,keepdims=True);R_=c*(A@A.T)+(1-c)*np.eye(N);return rho,np.ascontiguousarray(R_*np.outer(sq,sq)),np.ones(N)
def cost(rule,rho,Q,eps,B,TS=900):
    N=len(rho);C=Q/(1-np.outer(rho,rho));o=np.ones(N);vf=np.ones((N,HF));lam=1.;Ht=np.zeros((N,LG));a,b,c=np.zeros(N),np.zeros(N),np.zeros(N);out=[];p2=np.linspace(0,1,LG);age=np.ones(N);qd=np.diag(Q).copy();S=np.zeros((N,HF))
    for j in range(1,HF): S[:,j]=rho**2*S[:,j-1]+qd
    G=np.where(S>0,tail4(eps[:,None]**2/np.maximum(S,1e-12)),0.);kk=np.arange(HF);cG=np.concatenate([np.zeros((N,1)),np.cumsum(G,1)],1)
    for t in range(TS):
        C=np.ascontiguousarray(rho[:,None]*C*rho[None]+Q);v=np.diag(C).copy();s=np.zeros(B,np.int32);g=np.zeros(B)
        if rule in('remind','nocredit'): _L.value_tables(N,LG,HF,v,o,o,rho,qd,vf,eps,lam,Ht,a,b,c);_L.greedy(N,C,Ht,LG,B,1. if rule=='remind' else 0.,1e-6,None,s,g);lam=float(np.clip(lam+.05*(max(g[-1],0)-lam),1e-3,50))
        elif rule=='onestep': H1=np.ascontiguousarray(tail4(eps[:,None]**2/np.maximum(v[:,None]*p2[None]**2,1e-12)));_L.greedy(N,C,H1,LG,B,1.,1e-6,None,s,g)
        elif rule=='index': F=tail4(eps[:,None]**2/np.maximum(S+v[:,None]*rho[:,None]**(2*kk),1e-12));M=(np.cumsum(F,1)/(kk+1)).min(1);s=np.argsort(-np.cumsum(M[:,None]-G,1).max(1))[:B]
        elif rule=='whittle_age': ag=np.minimum(age.astype(int),HF-1);s=np.argsort(-(ag*G[np.arange(N),ag]-cG[np.arange(N),ag]))[:B]
        elif rule=='rr': s=np.argsort(-age)[:B]
        for i in s: k=C[i].copy();C=C-np.outer(k,k)/(C[i,i]+1e-6)
        v=np.maximum(np.diag(C),1e-12);f=tail4(eps**2/v);f[s]=0;out.append(f.sum());age+=1;age[s]=1
    return float(np.mean(out[TS//3:]))
def bound(rho,q,eps,B,H=600):
    """largest value of sum_i J_i(l)-l*B over the prices l, where J_i(l) is the lowest mean cost of sensor i with intervals of up to H hours or without any poll"""
    S=np.zeros((len(rho),H))
    for k in range(1,H): S[:,k]=rho**2*S[:,k-1]+q
    G=np.where(S>0,tail4(eps[:,None]**2/np.maximum(S,1e-300)),0.);cs=np.cumsum(G,1);ta=np.arange(1,H+1);best=-1
    for l in np.concatenate([[0],np.geomspace(1e-3,60,400)]): best=max(best,np.minimum(((l+cs)/ta).min(1),G[:,-1]).sum()-l*B)
    return best
RU=('remind','nocredit','index','whittle_age','onestep','rr')
if __name__=='__main__':
    O=[];r=np.random.default_rng(11);os.makedirs(RES,exist_ok=True)
    for z in range(20): x=groups(r);O.append(dict(kind='groups',**{k:cost(k,*x,10) for k in RU}))
    r=np.random.default_rng(3)
    for c in (0.,.5,.85):
        for z in range(20): rho,Q,eps=gen(r,100,c);O.append(dict(kind=f'c{c}',**{k:cost(k,rho,Q,eps,10) for k in RU},**({'bound':bound(rho,np.diag(Q),eps,10)} if c==0 else {})))
    json.dump(O,open(RES+'/synthetic.json','w'))
    for kd in ('groups','c0.0','c0.5','c0.85'): q=[d for d in O if d['kind']==kd];print(kd,{k:round(100*(np.mean([d[k]/d['remind'] for d in q])-1),2) for k in RU},flush=True)
