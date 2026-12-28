"""Main comparison: REMIND and the 18 compared policies with polling rates of 5, 10 and 20%.  usage: run_main.py <seed> <dataset ...>
The parameters of the compared policies are tuned for each network and polling rate in the validation period; REMIND uses the same constants everywhere."""
import json;from train_memory import *
RD=RES+'/main';os.makedirs(RD,exist_ok=True);BF=(.05,.1,.2);TSM=4000
def day(x): n=len(x)//24;return np.round(x[:n*24].reshape(n,24).mean(1),5).tolist()
def pick(net,B,mk,grid,tv,nv):
    r=[(run(net,mk(**g),B,tv,nv)['miss'],k) for k,g in enumerate(grid)];return grid[min(r)[1]]
def main(ds,seed):
    f=f'{RD}/{ds}_{seed}.json';out=json.load(open(f)) if os.path.exists(f) else {};net=Net(ds,seed);t0=net.n1+24;TS=min(TSM,net.T-t0-1);tv=net.nv;nv=min(1000,net.n1-net.nv-1);out['meta']=dict(N=net.N,TS=TS,rho=float(np.median(net.rho)),cor=float(np.median(np.abs(net.cor).max(1))),eps_sd=float(np.median(net.eps)))
    P={};base=None
    def models():
        if not P:
            KN=('MLP','GRU','LSTM','Transformer');g=lambda k:f'{MD}/pred_{k}_{ds}_{seed}.pt'
            if not all(os.path.exists(g(k)) for k in KN): [save(m,g(k)) for k,m in train_predictors(net,mixB(net),seed).items()]
            P.update({k:load(g(k)) for k in KN})
        return P
    own=load(f'{MD}/mem_{ds}_{seed}.pt')
    for bf in BF:
        B=max(1,round(bf*net.N));R=out.setdefault(str(bf),{})
        def rep(k,mk):
            if k in R: return
            p=mk();r=run(net,p,B,t0,TS,trace=True);R[k]=dict(miss=r['miss'],rmse=r['rmse'],per=np.round(r['per_sensor'],4).tolist(),day=day(r['trace']),hp={a:b for a,b in p.k.items() if isinstance(b,(int,float,str))})
        rep('Random',Random);rep('Round robin',MaxAge);rep('Whittle AoI',WhittleAge)
        rep('MGF',lambda:MGF(**pick(net,B,MGF,[dict(gam=g) for g in (.9,.95,.99)],tv,nv)))
        rep('WAoII',lambda:WAoII(**pick(net,B,WAoII,[dict(b=b) for b in (.1,.3,1.)],tv,nv)))
        rep('KF variance',MaxVar);rep('VoI trace',AOpt);rep('D-optimal',DOpt);rep('AoII greedy',AoIIGauss)
        rep('AIMD',lambda:Adapt(**pick(net,B,Adapt,[dict(kind='AIMD',dec=d,inc=i) for d in (.3,.5,.7) for i in (.5,1.,2.)],tv,nv)))
        rep('Leitner',lambda:Adapt(**pick(net,B,Adapt,[dict(kind='Leitner',hard=h,base=b) for h in (0,1) for b in (1.6,2.,3.)],tv,nv)))
        rep('SM-2',lambda:Adapt(**pick(net,B,Adapt,[dict(kind='SM2',thr=h) for h in (.7,1.)],tv,nv)))
        if 'WIQL-UCB' not in R:
            W={u:warm_wiql(net,B,ucb=u) for u in (.05,.3,1.)};u=min(W,key=lambda u:run(net,WIQL(ucb=u,keep=W[u]),B,tv,nv)['miss']);rep('WIQL-UCB',lambda:WIQL(ucb=u,keep=W[u]))
        if 'DQN' not in R: base=base or transitions(net,mixB(net),[Mix(md=k%3) for k in range(6)],250,seed*77+3);q=train_dqn(net,B,seed,base);rep('DQN',lambda:DQNc(q))
        if any(k not in R for k in ('MLP','GRU','LSTM','Transformer')):
            for k,m in models().items(): rep(k,lambda m=m:Predictor(m))
        rep('Plan only',lambda:Memory(None));rep('REMIND',lambda:Memory(own))
        json.dump(out,open(f,'w'));b=min((v['miss'],k) for k,v in R.items() if not k.startswith(('REMIND','Plan')));print(ds,seed,bf,'best compared policy %s %.4f | REMIND %.4f, without memory model %.4f'%(b[1],b[0],R['REMIND']['miss'],R['Plan only']['miss']),flush=True)
if __name__=='__main__':
    for d in sys.argv[2:]: main(d,int(sys.argv[1]))
