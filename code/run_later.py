"""Hours after the test period of the main comparison.  usage: run_later.py <seed> <dataset ...>
Twin, memory model, trained policies and tuned parameters are those of the main comparison.  Policies: REMIND, with and without memory model, and all 18 compared policies."""
import json;from train_memory import *
RD=RES+'/extra';HP=lambda ds,seed,bf,k:json.load(open(f'{RES}/main/{ds}_{seed}.json'))[str(bf)][k]['hp']
def main(ds,seed):
    f=f'{RD}/later_{ds}_{seed}.json';out=json.load(open(f)) if os.path.exists(f) else {};net=Net(ds,seed);t0=net.n1+24+4000;TS=min(4000,net.T-t0-1)
    if TS<2900: print(ds,'no later hours');return
    out['meta']=dict(start=t0,TS=TS,N=net.N,missing_start=int((~net.M[t0-1]).sum()));own=load(f'{MD}/mem_{ds}_{seed}.pt')
    for i in np.where(~net.M[t0-1])[0]: k=np.where(net.M[:t0-1,i])[0][-1];net.D[t0-1,i]=net.rho[i]**(t0-1-k)*net.D[k,i]     # start from the prediction of the last valid reading
    for bf in (.1,.05,.2):
        B=max(1,round(bf*net.N));hp=lambda k:HP(ds,seed,bf,k)
        P={'REMIND':lambda:Memory(own),'AIMD':lambda:Adapt(**HP(ds,seed,bf,'AIMD')),'Whittle AoI':WhittleAge,'DQN':lambda:DQNc(load(f'{MD}/dqn_{ds}_{seed}_{bf}.pt')),'AoII greedy':AoIIGauss,'Round robin':MaxAge,'Plan only':lambda:Memory(None),'Random':Random,'MGF':lambda:MGF(**hp('MGF')),'WAoII':lambda:WAoII(**hp('WAoII')),'KF variance':MaxVar,'VoI trace':AOpt,'D-optimal':DOpt,'Leitner':lambda:Adapt(**hp('Leitner')),'SM-2':lambda:Adapt(**hp('SM-2')),**{k:(lambda k=k:Predictor(load(f'{MD}/pred_{k}_{ds}_{seed}.pt'))) for k in ('MLP','GRU','LSTM','Transformer')},'WIQL-UCB':lambda:WIQL(ucb=hp('WIQL-UCB')['ucb'],keep=warm_wiql(net,B,ucb=hp('WIQL-UCB')['ucb']))}
        for k,mk in P.items():
            if f'{bf}|{k}' in out: continue
            r=run(net,mk(),B,t0,TS,trace=True);x=r['trace'];n=len(x)//24;out[f'{bf}|{k}']=dict(miss=r['miss'],rmse=r['rmse'],per=np.round(r['per_sensor'],4).tolist(),day=np.round(x[:n*24].reshape(n,24).mean(1),5).tolist());json.dump(out,open(f,'w'))
        print(ds,seed,bf,{k:round(100*out[f'{bf}|{k}']['miss'],2) for k in P},flush=True)
if __name__=='__main__':
    for d in sys.argv[2:]: main(d,int(sys.argv[1]))
