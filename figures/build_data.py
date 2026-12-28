"""Collects the numbers behind Figs. 2 to 6 and the tables from the result files in results/ and writes them to results/figure_data.json."""
import json,glob,os,numpy as np
ROOT=os.environ.get('REMIND_ROOT',os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D=ROOT+'/results';DS=('air','meter','road','city','snow','soil','home','plant');BF=('0.05','0.1','0.2')
B18=['Random','Round robin','Whittle AoI','MGF','WAoII','KF variance','VoI trace','D-optimal','AoII greedy','AIMD','Leitner','SM-2','WIQL-UCB','DQN','MLP','GRU','LSTM','Transformer']
def ex(kind):
    """results of one kind of test: {parts of the key: {(network, subset): values}}"""
    R={}
    for f in sorted(glob.glob(f'{D}/extra/{kind}_*.json')):
        _,ds,s=os.path.basename(f)[:-5].split('_')
        for k,v in json.load(open(f)).items():
            if isinstance(v,dict): R.setdefault(tuple(k.split('|')),{})[ds,int(s)]=v
    return R
def main():
    return {(ds,s):json.load(open(f'{D}/main/{ds}_{s}.json')) for ds in DS for s in (0,1,2)}
def per(E,key,seeds=(0,1,2)):
    """mean error (%) per network over the subsets of sensors"""
    return {ds:100*np.mean([E[key][ds,s]['miss'] for s in seeds if (ds,s) in E.get(key,{})]) for ds in DS if any((ds,s) in E.get(key,{}) for s in seeds)}
def ratio(E,key,ref,seeds=(0,1,2)):
    """share (%) of the errors under key that ref avoids, first per network, rate and subset, then averaged per network"""
    o={}
    for ds in DS:
        v=[100*(1-E[(b,)+ref][ds,s]['miss']/E[(b,)+key][ds,s]['miss']) for b in BF for s in seeds if (b,)+key in E and (ds,s) in E[(b,)+key] and (ds,s) in E.get((b,)+ref,{})]
        if v: o[ds]=float(np.mean(v))
    return o
def interp_rate(x,y,target): return float(np.exp(np.interp(-target,-np.array(y),np.log(x))))
def fig2():
    C=ex('curve');Q=ex('dqn');M=main();bf=sorted({float(k[0]) for k in C});o={}
    for ds in DS:
        n=M[ds,0]['meta']['N'];x=[max(1,round(b*n))/n*100 for b in bf];y={k:[per(C,(str(b),k))[ds] for b in bf] for k in ('REMIND','AIMD','Whittle AoI','AoII greedy','Round robin')};y['DQN']=[per(Q,('curve',str(b)))[ds] for b in bf];o[ds]=dict(x=x,y=y)
    return o
def saved():
    """share of polls saved at the error that the best policy and AIMD of the main comparison reach at a rate of 10%"""
    M=main();F=ex('fine');o={}
    for ds in DS:
        n=M[ds,0]['meta']['N'];r=[.05,.06,.07,.08,.09,.1,.2];x=[max(1,round(b*n))/n*100 for b in r];y=[100*np.mean([M[ds,s][str(b)]['REMIND']['miss'] for s in (0,1,2)]) if str(b) in BF else per(F,(str(b),'REMIND'))[ds] for b in r];xx=[];yy=[]
        for a,b in zip(x,y):
            if not xx or a>xx[-1]: xx.append(a);yy.append(b)
        x10=max(1,round(.1*n))/n*100;e={k:100*np.mean([M[ds,s]['0.1'][k]['miss'] for s in (0,1,2)]) for k in B18};b=min(e,key=e.get);o[ds]=dict(best=b,save=100*(1-interp_rate(xx,yy,e[b])/x10),aimd=100*(1-interp_rate(xx,yy,e['AIMD'])/x10))
    return o
def mechanism():
    """96 hours of forecasts and polls in Air, and the share polled by the chance of an error now and one hour after a reading, among the sensors that can be polled"""
    T={ds:np.load(f'{D}/trace/{ds}_0.npz',allow_pickle=True) for ds in ('air','meter','soil','road')};z=T['air'];var=np.array([x.split('|')[1] for x in z['names']]);nl=['PRES','DEWP','TEMP','CO','PM2.5','PM10','SO2','NO2','O3','WSPM'];o=np.concatenate([np.where(var==v)[0] for v in nl]);t0,L=300,96
    q=dict(vars=nl,count=[int((var==v).sum()) for v in nl],recall=np.round(1-z['F'].astype(float)[t0:t0+L][:,o].T,5).tolist(),asked=z['sel'][t0:t0+L][:,o].T.astype(int).tolist())
    X,Y,S=[np.concatenate([(T[d][k].astype(float) if k!='sel' else T[d][k])[~T[d]['ban']] for d in T]) for k in ('F','G1','sel')];ed=[np.linspace(0,1,21),np.linspace(0,.6,13)];X,Y=X.clip(0,1),Y.clip(0,.6);n=np.histogram2d(X,Y,ed)[0];k=np.histogram2d(X[S],Y[S],ed)[0];q['choice']=dict(asked=(100*k/np.maximum(n,1)).T.tolist(),n=n.T.tolist());return q
if __name__=='__main__':
    M=main();O=dict(fig2=fig2(),saved=saved(),fig4=mechanism());A=ex('ablation');P=ex('plan');C=ex('curve');W=ex('ownpolls');Q=ex('dqn');PA=ex('path')
    # comparison with the 18 policies
    mm=lambda k,b,ds:np.mean([M[ds,s][b][k]['miss'] for s in (0,1,2)]);X={k:[float(100*np.mean([1-mm('REMIND',b,ds)/mm(k,b,ds) for b in BF])) for ds in DS] for k in B18};pt=[]
    for ds in sorted(DS):
        for s in (0,1,2):
            for b in BF: g=100*min(M[ds,s][b][k]['miss'] for k in B18);pt.append([ds,s,b,g,100*(100*M[ds,s][b]['REMIND']['miss']/g-1)])
    O['fig3']=dict(extra=X,order=sorted(B18,key=lambda k:np.mean(X[k])),points=pt)
    # changes of single elements, fixed look-aheads and Whittle index policies
    O['abl']={k:ratio(A,(k,),('full',)) for k in ('no network','no coupling','no volatility output','equal trust','one-hour look-ahead')};O['look']={k:ratio(P,(k,),('full',)) for k in ('look 4','look 8','look 24','look 72')};O['look']['look 1']=O['abl']['one-hour look-ahead'];J={}
    for b in BF:
        J[b,'full']=P[b,'full'];J[b,'fixed']=C[b,'Whittle AoI']
        for k in ('index own','index difficulty','twin matched'): J[b,k]=PA[b,k]
    O['path']={k:ratio(J,(k,),('full',)) for k in ('fixed','index difficulty','index own','twin matched')};T={}
    for f in sorted(glob.glob(f'{D}/extra/path_*.json')):
        _,ds,s=os.path.basename(f)[:-5].split('_');z=json.load(open(f))
        for b in BF: h=z[f'pick|{b}'][0];T.setdefault(ds,[]).append(100*(1-P[b,'full'][ds,int(s)]['miss']/P[b,f'look {h}'][ds,int(s)]['miss']))
    O['tuned']={d:float(np.mean(v)) for d,v in T.items()}
    # start of polling, own polls, lost polls and broken sensors
    SX=ex('start');O['start']={k:{w:per(SX,(w,k)) for w in ('4','8','16','32','60')} for k in ('Round robin','Whittle AoI','MGF','AoII greedy','AIMD','Plan only')}
    ow={'own polls':W['0.1','own polls'],'full':P['0.1','full'],'no network':C['0.1','Plan only']};O['own']={k:{ds:100*(per(ow,k)[ds]/per(C,('0.1','AIMD'))[ds]-1) for ds in DS} for k in ow}
    V=ex('fault');L=ex('loss');fm=lambda E,k:float(np.mean(list(per(E,k).values())));K5=('Round robin','Whittle AoI','AoII greedy','AIMD','Plan only','REMIND')
    O['fault']={k:[fm(V,(str(p),k)) for p in (0.,.02,.05,.1,.2)] for k in K5+('equal trust',)};O['loss']={k:[fm(L,(str(p),k)) for p in (0.,.1,.2,.3,.4)] for k in K5};O['fault']['DQN']=[fm(Q,('fault',str(p))) for p in (0.,.02,.05,.1,.2)];O['loss']['DQN']=[fm(Q,('loss',str(p))) for p in (0.,.1,.2,.3,.4)]
    # calibration at several horizons, each network with the same weight
    CB={}
    for f in sorted(glob.glob(f'{D}/extra/calib_*_0.json')):
        z=json.load(open(f))
        for m in ('remind','twin'):
            for k,v in z[m].items(): v=np.array(v);CB.setdefault((m,k),[]).append(v/max(v[0].sum(),1))
    O['calibration']={f'{m}|{k}':(lambda A:dict(x=np.where(A[0]>2e-3,A[1]/np.maximum(A[0],1e-12),np.nan).tolist(),y=np.where(A[0]>2e-3,A[2]/np.maximum(A[0],1e-12),np.nan).tolist(),ece=float(np.mean([np.abs(a[1]-a[2]).sum() for a in L]))))(np.mean(L,0)) for (m,k),L in CB.items()}
    O['curves']=json.load(open(D+'/curves_air.json'));O['synth']=json.load(open(D+'/synthetic.json'));O['gap']=json.load(open(D+'/theory.json'))['gap'];json.dump(O,open(D+'/figure_data.json','w'));print('written',D+'/figure_data.json')
