"""Error after a poll as forecast at the time of the poll and as observed, for wind and temperature in Air.  usage: run_curves.py"""
from run_extra import *
def tail(z2): u=np.sqrt(z2/(4+z2));return 1-u*(1.5-.5*u*u)
def curves(ds,seed,H=25,TM=4000):
    net=Net(ds,seed);t0,_=span(net);TS=min(TM,net.T-t0-1);E=Env(net,t0);p=Memory(load(f'{MD}/mem_{ds}_{seed}.pt'));p.reset(E,max(1,round(.1*net.N)));A=[];O=[];I=[]
    for _ in range(TS-H):
        t=E.t;s=p.select(E);j=s[net.M[t,s]];vf=net.vol[net.tod[net.fut[t,:H]]][:,j];S=np.zeros((H,len(j)));q=(p.kap[j]**2)*net.q[j]
        for k in range(1,H): S[k]=net.rho[j]**2*S[k-1]+q*vf[k]**2
        G=np.where(S>0,tail(net.eps[j]**2/np.maximum(S,1e-12)),0.);k=np.arange(H)[:,None];e=np.abs(net.D[t:t+H][:,j]-net.rho[j]**k*net.D[t,j])>net.eps[j];m=net.M[t:t+H][:,j]
        A.append(np.where(m,G,np.nan).T);O.append(np.where(m,e,np.nan).T);I.append(j);E.step(s)
    return net,np.concatenate(A),np.concatenate(O),np.concatenate(I)
if __name__=='__main__':
    net,A,O,I=curves('air',0);nm=np.array([x.split('|')[1] for x in net.names]);R={}
    for v in ('WSPM','TEMP'): k=np.isin(I,np.where(nm==v)[0]);R[v]=dict(n=int(k.sum()),f=np.nanmean(A[k],0).round(4).tolist(),o=np.nanmean(O[k],0).round(4).tolist())
    json.dump(R,open(RES+'/curves_air.json','w'))
