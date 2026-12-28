"""Main comparison of REMIND and AIMD when sensors without a valid reading in the hour before the test period start from the prediction of their last valid reading,
in place of the value interpolated between the neighboring readings.  usage: run_initial.py <seed> <dataset ...>   Networks without such sensors are left out."""
from run_extra import *
if __name__=='__main__':
    s=int(sys.argv[1])
    for ds in sys.argv[2:]:
        n=Net(ds,s);t0=n.n1+24;TS=min(4000,n.T-t0-1);m=np.where(~n.M[t0-1])[0]
        if not len(m): continue
        own=load(f'{MD}/mem_{ds}_{s}.pt');n2=copy.copy(n);n2.D=n.D.copy();O={}
        for i in m:
            a=t0-1
            while not n.M[a,i]: a-=1
            n2.D[t0-1,i]=n.rho[i]**(t0-1-a)*n.D[a,i]
        for bf in (.05,.1,.2):
            for k,p in {'REMIND':Memory(own),'AIMD':Adapt(**HP(ds,s,bf,'AIMD'))}.items(): go(O,f'{RD}/initial_{ds}_{s}.json',f'{bf}|{k}',n2,p,max(1,round(bf*n.N)),t0,TS)
        print('initial',ds,s,flush=True)
