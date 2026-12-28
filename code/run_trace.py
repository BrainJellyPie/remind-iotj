"""Forecasts, polls and errors of REMIND in each hour for the mechanism figure.  usage: run_trace.py <seed> <dataset ...>"""
from train_memory import *
RD=RES+'/trace';os.makedirs(RD,exist_ok=True)
def one(ds,seed,bf=.1,TS=3000):
    """F: forecast chance of an error now; G1: one hour after a reading; sel: polled; ban: resting after unanswered polls"""
    net=Net(ds,seed);B=max(1,round(bf*net.N));t0=net.n1+24;TS=min(TS,net.T-t0-1);E=Env(net,t0);q=Memory(load(f'{MD}/mem_{ds}_{seed}.pt'));q.reset(E,B)
    A=dict(F=np.zeros((TS,net.N),'float32'),G1=np.zeros((TS,net.N),'float32'),sel=np.zeros((TS,net.N),bool),ban=np.zeros((TS,net.N),bool))
    for t in range(TS):
        A['ban'][t]=E.ban;s=q.select(E);A['F'][t]=q.F0;z2=net.eps**2/(q.kap**2*net.q*net.vol[net.tod[min(E.t+1,net.T-1)]]**2);u=np.sqrt(z2/(4+z2));A['G1'][t]=1-u*(1.5-.5*u*u);A['sel'][t,s]=True;E.step(s)
    np.savez_compressed(f'{RD}/{ds}_{seed}.npz',names=net.names,**{k:(v.astype('float16') if v.dtype=='float32' else v) for k,v in A.items()});print('trace',ds,seed,flush=True)
if __name__=='__main__':
    for d in sys.argv[2:]: one(d,int(sys.argv[1]))
