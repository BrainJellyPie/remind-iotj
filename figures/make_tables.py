"""Tables of the article and of the supplement, and the numbers quoted in their text, computed from the result files.
Run build_data.py first.  Writes results/tables.tex (one tabular per table, with its number) and results/numbers.json."""
from build_data import *
from scipy.stats import wilcoxon
SH=dict(air='Air',meter='Meters',road='Traffic',city='Climate',snow='Snow',soil='Soil',home='Homes',plant='Buildings');PN={'AoII greedy':'One-step greedy','VoI trace':'Trace greedy','KF variance':'Largest variance','Plan only':'REMIND without memory model','equal trust':'REMIND without added variance'}
S3=(0,1,2);M=main();O=json.load(open(D+'/figure_data.json'));nm=lambda k:PN.get(k,k);avg=lambda v:float(np.mean(list(v)));m8=lambda d:avg(d[x] for x in DS);D7=[d for d in DS if d!='home'];AL=B18+['Plan only','REMIND'];WK=('4','8','16','32','60')
pl=lambda x,d=1:('%.*f'%(d,x)).replace('-','$-$');row=lambda *c:' & '.join(map(str,c))+r' \\';T=[];N={}
def table(name,spec,head,rows): T.append(f'% {name}\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head}\\\\\n\\midrule\n'+'\n'.join(rows)+'\n\\bottomrule\n\\end{tabular}\n')
one=lambda E,k:[json.load(open(f'{D}/extra/{E}_{ds}_0.json'))[k] for ds in DS]
# ---- main comparison
miss=lambda k,b,ds,s:100*M[ds,s][b][k]['miss'];mean=lambda k,b,ds:np.mean([miss(k,b,ds,s) for s in S3]);rm=lambda k,ds:np.mean([M[ds,s][b][k]['rmse'] for b in BF for s in S3]);chg=lambda k:{ds:100*np.mean([mean('REMIND',b,ds)/mean(k,b,ds)-1 for b in BF]) for ds in DS};wins=lambda k:sum(miss('REMIND',b,ds,s)<miss(k,b,ds,s) for ds in DS for b in BF for s in S3)
rows=[]
for k in AL: a=[avg(mean(k,b,ds) for ds in DS) for b in BF];rows.append(row(nm(k),*['%.2f'%x for x in a],'%.2f'%np.mean(a),'%.3f'%avg(rm(k,ds) for ds in DS),*(('','') if k=='REMIND' else (pl(avg(chg(k).values())),wins(k)))))
table('Table II, error rate and RMSE','lccccccc',r'Policy & 5\% & 10\% & 20\% & Mean & RMSE & Change (\%) & Lower error in',rows)
best=[miss('REMIND',b,ds,s)/min(miss(k,b,ds,s) for k in B18)-1 for ds in DS for b in BF for s in S3];sv=O['saved']
N['main comparison']={'change against AIMD (%)':avg(chg('AIMD').values()),'difference to AIMD (points)':avg(mean('AIMD',b,d)-mean('REMIND',b,d) for b in BF for d in DS),'cases with a lower error than AIMD':wins('AIMD'),'change against the best of 18 (%)':100*np.mean(best),'cases with a lower error than the best of 18':sum(x<0 for x in best),'polls saved against AIMD (%)':avg(v['aimd'] for v in sv.values()),'polls saved against the best policy (%)':avg(v['save'] for v in sv.values())}
qd=[]
for ds in DS:
    for s in S3: a,b=[np.array(M[ds,s]['0.1'][k]['day']) for k in ('REMIND','AIMD')];n=len(a)//4;qd.append([100*(a[i*n:(i+1)*n].mean()/b[i*n:(i+1)*n].mean()-1) for i in range(4)])
N['change against AIMD in the quarters of the test period (%)']=np.mean(qd,0).tolist()
third=[miss('REMIND',b,ds,2)/miss('AIMD',b,ds,2)-1 for ds in DS for b in BF];t18=[miss('REMIND',b,ds,2)/min(miss(k,b,ds,2) for k in B18)-1 for ds in DS for b in BF];N['third subset']={'change against AIMD (%)':100*np.mean(third),'cases':sum(x<0 for x in third),'change against the best of 18 (%)':100*np.mean(t18),'cases against the best of 18':sum(x<0 for x in t18)}
I={(ds,s):json.load(open(f)) for ds in DS for s in S3 for f in [f'{D}/extra/initial_{ds}_{s}.json'] if os.path.exists(f)};g=lambda k,b,ds,s:100*I[ds,s][f'{b}|{k}']['miss'] if (ds,s) in I else miss(k,b,ds,s);N['start from the last valid reading']={'change against AIMD (%)':100*avg(avg(g('REMIND',b,ds,s) for s in S3)/avg(g('AIMD',b,ds,s) for s in S3)-1 for ds in DS for b in BF),'cases':sum(g('REMIND',b,ds,s)<g('AIMD',b,ds,s) for ds in DS for b in BF for s in S3)}
# ---- constants, variances, start of polling, drift, networks with known parameters, twins and tolerances
SE=ex('sens');f=lambda k:avg(100*(SE[k,][ds,0]['miss']/SE['base',][ds,0]['miss']-1) for ds in DS);C5=('eta','zeta','b0','gamma','beta');table('Table S2, one constant halved or doubled','lccccc',' & '+' & '.join(C5),[row(a,*[pl(f(f'{c} {b}')) for c in C5]) for a,b in (('Half','half'),('Double','double'))])
K=ex('cov');z=lambda k,b:avg(per(K,(b,k)).values());w=lambda k,b:avg(mean(k,b,ds) for ds in DS);L=[('Largest variance, v',w,'KF variance'),('Largest variance, v/eps^2',z,'var tol'),('Largest variance, v e^(2b)/eps^2',z,'var tol dif'),('Trace greedy, v',w,'VoI trace'),('Trace greedy, v e^(2b)/eps^2',z,'trace tol dif'),('AIMD',w,'AIMD'),('REMIND',w,'REMIND')]
table('Table S5, corrected variances','lcccc',r'Policy & 5\% & 10\% & 20\% & Mean',[row(n,*['%.2f'%h(k,b) for b in BF],'%.2f'%avg(h(k,b) for b in BF)) for n,h,k in L])
dk=B18[:12]+['Plan only'];dp={k:[100*v['miss'] for v in one('deploy',k)] for k in dk};table('Table S6, start with four weeks of complete readings','lccccccccc','Policy & '+' & '.join(SH.values())+r' & Change (\%)',[row(nm(k),*['%.2f'%x for x in dp[k]],pl(100*np.mean([a/b-1 for a,b in zip(dp[k],dp['AIMD'])]))) for k in dk])
DR=ex('drift');table('Table S7, drift','lcc',r'Policy & 10\% & 20\%',[row(nm(k),*['%.2f'%avg(100*DR[p,k][ds,0]['miss'] for ds in DS) for p in ('0.1','0.2')]) for k in ('Round robin','Whittle AoI','MGF','AoII greedy','AIMD','equal trust','REMIND')])
G=O['gap'];ga=lambda k,c,h:100*h([o[k]/o['opt']-1 for o in G if o['coupling']==c]);table('Table S8, excess cost with four sensors','lcccccc','Rule & c=0 & & c=0.5 & & c=0.85 &',[row(n,*[pl(ga(k,c,h)+0.).replace('$-$0.0','0.0') for c in (0.,.5,.85) for h in (np.mean,np.median)]) for k,n in (('Potential plan','REMIND'),('Potential, no coupling','No benefit for correlated sensors'),('Myopic','One-step greedy'),('Trace','Trace greedy'),('Largest doubt','Largest chance now'),('Round robin','Round robin'))])
Y=O['synth'];kd=lambda c:[d for d in Y if d['kind']==c];N['100 sensors with known parameters']={'excess of REMIND over the lower bound (%)':100*avg(d['remind']/d['bound']-1 for d in kd('c0.0')),'excess of One-step greedy (%)':100*avg(d['onestep']/d['bound']-1 for d in kd('c0.0')),'change without the benefit for correlated sensors, groups (%)':100*(avg(d['nocredit']/d['remind'] for d in kd('groups'))-1),'change without the benefit for correlated sensors, two factors (%)':100*(avg(d['nocredit']/d['remind'] for c in ('c0.5','c0.85') for d in kd(c))-1)}
TW=ex('twin');TO=ex('tolerance');K6=('Round robin','Whittle AoI','MGF','AoII greedy','AIMD','REMIND');table('Table S9, other twins and tolerances','lccccc','Policy & Last reading & Uncoupled & Coupled & eps/2 & 2 eps',[row(k and nm(k),*['%.2f'%avg(100*E[t,k][ds,0]['miss'] for ds in DS) for E,t in ((TW,'hold'),(TW,'diag'),(TW,'full'),(TO,'0.5'),(TO,'2.0'))]) for k in K6])
# ---- single sensors
sp=lambda k:np.mean([[np.median(p),np.percentile(p,90),np.sort(p)[-max(1,len(p)//10):].mean()] for ds in DS for b in BF for s in S3 for p in [100*np.array(M[ds,s][b][k]['per'])]],0);table('Table S10, error rates of single sensors','lccc',r'Policy & Median & 90\% quantile & Highest tenth',[row(nm(k),*['%.2f'%x for x in sp(k)]) for k in ('Round robin','Whittle AoI','MGF','AoII greedy','AIMD','Leitner','SM-2','DQN','MLP','REMIND')])
c_={}
for d in DS:
    z=json.load(open(f'{D}/extra/tenth_{d}_0.json'));q=np.argsort(z['test'])[-max(1,len(z['test'])//10):]
    for k,v in z['counts'].items():
        if k!='w0':
            for g_,j in (('all sensors',slice(None)),('tenth',q)): a=np.array(v)[:,j].sum(1);a=a/a[0].sum();c_.setdefault((g_,k),[]).append((np.abs(a[1]-a[2]).sum(),a[1].sum(),a[2].sum()))
CA=O['calibration'];N['calibration']={'difference between forecast and frequency, REMIND (points)':100*avg(v['ece'] for k,v in CA.items() if k.startswith('remind') and k!='remind|w0'),'the same, twin alone':100*avg(v['ece'] for k,v in CA.items() if k.startswith('twin') and k!='twin|w0'),'the same, tenth with the highest error rates':100*avg(np.mean(v,0)[0] for (g_,k),v in c_.items() if g_=='tenth'),'forecast and observed chance now for this tenth (%)':(100*np.mean(c_['tenth','u0'],0)[1:]).tolist()}
# ---- comparison with each policy
rows=[]
for k in B18: c=chg(k);a,b_=[[avg(mean(q,b,ds) for b in BF) for ds in DS] for q in ('REMIND',k)];rows.append(row(nm(k),pl(avg(c.values())),pl(max(c.values())),wins(k),pl(100*(avg(rm('REMIND',ds) for ds in DS)/avg(rm(k,ds) for ds in DS)-1)),'%.4f'%wilcoxon(a,b_).pvalue))
table('Table S11, comparison with each policy, with the p value of the signed-rank test','lccccc','Policy & Mean & Smallest & Lower error in & Change in RMSE & p',rows);rows=[]
for ds in DS:
    r=[]
    for b in BF: k=min(B18,key=lambda k:mean(k,b,ds));r+=[nm(k),'%.2f'%mean(k,b,ds),'%.2f'%mean('REMIND',b,ds)]
    rows.append(row(SH[ds],*r))
table('Table S12, best compared policy','lccccccccc','Network & '+' & '.join(['Best policy & Error & REMIND']*3),rows)
hd=' & '.join(SH.values());PT=O['path'];ab=O['abl'];lk=O['look'];L=[('Whittle index, fixed curves (Whittle AoI)',PT['fixed']),('Whittle index, forecast curves with difficulty',PT['index difficulty']),('Whittle index, forecast curves with memory model',PT['index own']),('No memory model',ab['no network']),('No memory model, no difficulty',PT['twin matched']),('Value of the current hour only',ab['one-hour look-ahead']),('No benefit for correlated sensors',ab['no coupling']),('One output',ab['no volatility output']),('No added variance',ab['equal trust'])]+[(f'Fixed look-ahead of {h} hours',lk[f'look {h}']) for h in (4,8,24,72)]+[('Look-ahead tuned on the validation period',O['tuned'])]
table('Table S13, index policies and changes of single elements','lccccccccc',f'Policy or change & {hd} & Mean',[row(n,*[pl(v[d]) for d in DS],pl(m8(v))) for n,v in L])
LT={(d,s):json.load(open(f'{D}/extra/later_{d}_{s}.json')) for d in D7 for s in S3};lm=lambda k,b,d,s:100*LT[d,s][f'{b}|{k}']['miss'];la=lambda k,b,d:avg(lm(k,b,d,s) for s in S3);lc=lambda k,B=BF:avg(100*(la('REMIND',b,d)/la(k,b,d)-1) for d in D7 for b in B);lw=lambda k:sum(lm('REMIND',b,d,s)<lm(k,b,d,s) for d in D7 for b in BF for s in S3)
table('Table S14, hours after the test period','lccccccccc','Policy & '+' & '.join(SH[d] for d in D7)+r' & Change (\%) & Lower error in',[row(nm(k),*['%.2f'%avg(la(k,b,d) for b in BF) for d in D7],*(('','') if k=='REMIND' else (pl(lc(k)),lw(k)))) for k in AL]);x=[lm('REMIND',b,d,s)/min(lm(k,b,d,s) for k in B18)-1 for d in D7 for b in BF for s in S3];h=lambda d,s,k:np.array(M[d,s]['0.1'][k]['day']);n4=lambda d,s:len(h(d,s,'AIMD'))//4
N['hours after the test period']={'change against AIMD (%)':lc('AIMD'),'cases':lw('AIMD'),'change in the test period in the same networks (%)':avg(100*(mean('REMIND',b,d)/mean('AIMD',b,d)-1) for d in D7 for b in BF),'change at a rate of 10%':lc('AIMD',('0.1',)),'change at a rate of 10% in the last quarter of the test period':100*avg(h(d,s,'REMIND')[3*n4(d,s):4*n4(d,s)].mean()/h(d,s,'AIMD')[3*n4(d,s):4*n4(d,s)].mean()-1 for d in D7 for s in S3),'change against the best of 18 (%)':100*np.mean(x),'cases against the best of 18':sum(v<0 for v in x)}
# ---- twin from the last weeks, memory model from own polls
ST=O['start'];st=lambda k,w:avg(100*(ST[k][w][d]/ST['AIMD'][w][d]-1) for d in D7 if d in ST[k][w]);table('Table S15, twin estimated from the last weeks','llccccccccc',f'Weeks & Policy & {hd} & Change (\\%)',[row(w,nm(k),*['%.2f'%ST[k][w][d] if d in ST[k][w] else '--' for d in DS],pl(st(k,w))) for w in WK for k in ST])
ow=O['own'];table('Table S16, memory model learned from polls','lccccccccc',f'Variant & {hd} & Mean',[row(n,*[pl(ow[k][d]) for d in DS],pl(m8(ow[k]))) for k,n in (('no network','Without memory model'),('own polls','Learned from own polls'),('full','Learned from complete readings'))])
# ---- each network
table('Table S17, RMSE','lccccccccc',f'Policy & {hd} & Mean',[row(nm(k),*['%.3f'%rm(k,d) for d in DS],'%.3f'%avg(rm(k,d) for d in DS)) for k in AL])
for b,n in zip(BF,('S18','S19','S20')): table(f'Table {n}, error rate with {round(100*float(b))}% of the sensors polled','lcccccccc',f'Policy & {hd}',[row(nm(k),*['%.2f$\\pm$%.2f'%(mean(k,b,d),np.std([miss(k,b,d,s) for s in S3],ddof=1)) for d in DS]) for k in AL])
# ---- further numbers in the text
FA=O['fault'];N['broken sensors, 10% (error rate in %)']={nm(k):v[3] for k,v in FA.items()};N['broken sensors, 20% (error rate in %)']={nm(k):v[4] for k,v in FA.items()}
A=ex('ablation');CU=ex('curve');N['REMIND without added variance against AIMD (%)']=100*avg(per(A,(b,'equal trust'))[d]/per(CU,(b,'AIMD'))[d]-1 for b in BF for d in DS)
q=O['fig4']['choice'];a,n=np.array(q['asked']),np.array(q['n']);cs=lambda y:float((a[y,10:14]*n[y,10:14]).sum()/n[y,10:14].sum());N['share polled with a chance of 0.5 to 0.7 now (%)']={'below 0.1 one hour after a reading':cs(slice(0,2)),'0.4 to 0.5 one hour after a reading':cs(slice(8,10))}
ev=one('anchor','event');N['transmissions triggered by the nodes (%)']={'mean':100*avg(e['mean'] for e in ev),'lowest and highest share in the busiest hour':[100*min(e['max'] for e in ev),100*max(e['max'] for e in ev)]};N['error rate without any poll (%)']=100*avg(one('anchor','no polls'))
WE=list(zip(one('weights','weighted'),one('weights','equal')));N['weight of three for a tenth of the sensors, change (%)']={n:avg(100*(a[k]/b[k]-1) for a,b in WE) for k,n in (('marked','chosen sensors'),('others','other sensors'),('all','all sensors'))}
N['DQN with four times as many steps (error rate in %)']=[avg(100*ex('dqn')['curve','0.1'][d,0]['miss'] for d in DS),avg(100*ex('dqnlong')['long',][d,0]['miss'] for d in DS)]
r=lambda o:{k:r(v) for k,v in o.items()} if isinstance(o,dict) else [r(v) for v in o] if isinstance(o,(list,tuple)) else round(float(o),2)
open(D+'/tables.tex','w').write('\n'.join(T));json.dump(r(N),open(D+'/numbers.json','w'),indent=1);print(json.dumps(r(N),indent=1))
