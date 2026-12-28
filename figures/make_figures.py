"""Figures 2 to 6, drawn from results/figure_data.json.  usage: python make_figures.py [2 3 4 5 6]
Needs matplotlib and the Inter font (DejaVu Sans is used if it is missing).  The PDF files are written to results/figures."""
import sys
from figstyle import *
style();S=json.load(open(RES+'/figure_data.json'))
DS=('air','meter','road','city','snow','soil','home','plant')
SH=dict(air='Air',meter='Meters',road='Traffic',city='Climate',snow='Snow',soil='Soil',home='Homes',plant='Buildings')
NC=dict(air=BLUE,meter=OCHRE,road=GREY,city=TEAL,snow=SKY,soil=BROWN,home=PLUM,plant=NAVY);MK=dict(air='o',meter='s',road='D',city='^',snow='v',soil='P',home='X',plant='h')
PN={'AoII greedy':'One-step greedy','VoI trace':'Trace greedy','KF variance':'Largest variance'}          # names of the policies in the article
ST={'REMIND':(BRICK,'-','o',1.7),'AIMD':(NAVY,'-','s',1.),'Whittle AoI':(OCHRE,'-','^',1.),'DQN':(PLUM,(0,(4,1.4)),'D',1.),'AoII greedy':(TEAL,(0,(5,1,1,1)),'v',1.),'Round robin':('#7F8691',(0,(1,1.1)),'P',1.1),'equal trust':(BRICK,(0,(1,1)),'X',1.1)}
LAB={'equal trust':'REMIND, full influence of every reading'}
def mk(k): c,l,m,w=ST[k];r=k=='REMIND';return dict(color=c,ls=l,lw=w,marker=m,ms=3.9 if r else 3.,mfc=c if r else lighten(BRICK,.7) if k=='equal trust' else 'white',mec='white' if r else c,mew=.6,zorder=6 if r else 4)
def handles(ks): return [Line2D([],[],**{a:b for a,b in mk(k).items() if a!='zorder'},label=LAB.get(k,PN.get(k,k))) for k in ks]
def spot(ds,s): return dict(marker=MK[ds],color=NC[ds],s=s*{'soil':1.35,'home':1.2}.get(ds,1),ec='none' if ds=='soil' else 'white',lw=0 if ds=='soil' else .3,zorder=4)
def netkeys(**k): return [Line2D([],[],ls='',marker=MK[d],color=NC[d],mec=NC[d] if d=='soil' else 'white',mew=.3,ms=4.3,label=SH[d]) for d in DS]
def gradfill(ax,x,lo,hi,color,a0=.36,a1=.14):
    pc=ax.fill_between(x,lo,hi,color='none',zorder=2);xl,yl=ax.get_xlim(),ax.get_ylim();im=ax.imshow(np.linspace(0,1,64)[:,None],extent=(0,1,0,1),transform=ax.transAxes,origin='lower',aspect='auto',cmap=LinearSegmentedColormap.from_list('g',[to_rgba(color,a0),to_rgba(color,a1)]),zorder=2,interpolation='bicubic');im.set_clip_path(pc.get_paths()[0],ax.transData);ax.set_xlim(xl);ax.set_ylim(yl)
def neg(s): return s.replace('-','\u2212')
def fig2():
    H=2.44;fig,A=canvas(H);ks=[k for k in ('REMIND','AIMD','DQN','Whittle AoI','AoII greedy','Round robin') if k in S['fig2']['air']['y']];w,h,x0,dx=1.455,.80,.45,1.724
    for n,ds in enumerate(DS):
        q=S['fig2'][ds];ax=A(x0+dx*(n%4),(1.355,.345)[n//4],w,h);x=np.array(q['x']);Y={k:np.array(q['y'][k]) for k in ks};b=Y['REMIND'];best=np.min([Y[k] for k in ks[1:]],0);hi=max((Y[k]/b).max() for k in ks);ax.set_xscale('log');ax.set_yscale('log');ax.set_xlim(1.85,44);lo=min(1,min((Y[k]/b).min() for k in ks));u=np.log(hi/lo);ax.set_ylim(np.exp(np.log(lo)-.27*u),np.exp(np.log(hi)+.07*u));gradfill(ax,x,np.ones(len(x)),np.maximum(best/b,1),BRICK)
        for k in ks[::-1]: ax.plot(x,Y[k]/b,**mk(k))
        T=[1,1.1,1.2] if hi<1.35 else [1,1.2,1.4,1.6] if hi<1.75 else [1,1.5,2] if hi<2.6 else [1,2,3] if hi<4.5 else [1,2,4,8];T=[t for t in T if t<=hi*1.02];ax.set_yticks(T);ax.set_yticklabels([f'{t:g}' for t in T]);ax.set_xticks([2,5,10,20,40]);ax.set_xticklabels(['2','5','10','20','40'] if n>3 else []);ax.minorticks_off();grid(ax);head(ax,'abcdefgh'[n],SH[ds],-.19,darken(NC[ds],.12))
        for t in (2,5,10,20,40): m=int(np.argmin(np.abs(np.log(x/t))));ax.annotate(f'{b[m]:.1f}',(x[m],0),xycoords=('data','axes fraction'),xytext=(-2 if t==2 else 3 if t==40 else 0,1.6),textcoords='offset points',ha='left' if t==2 else 'right' if t==40 else 'center',va='bottom',fontsize=BASE-1.,color=darken(BRICK,.1),zorder=9)
    fig.legend(handles=handles(ks),loc='center',ncols=6,bbox_to_anchor=(.53,1-.065/H),columnspacing=1.6,handlelength=2.1)
    fig.text(.008,1.25/H,'Error relative to REMIND',rotation=90,va='center',ha='left',fontsize=BASE);fig.text((x0+dx*1.5+w/2)/W,.03/H,'Sensors polled per hour (%)',ha='center',va='bottom',fontsize=BASE);save(fig,'fig2_rates')
def fig3():
    q=S['fig3'];O=q['order'];n=len(O);H=2.62;fig,A=canvas(H);y0,h=.34,2.12;ax=A(1.02,y0,3.04,h);M=np.array([q['extra'][k] for k in O]);cm=LinearSegmentedColormap.from_list('ex',['#FCF9F1','#F7E9CC','#EFCFA2','#E4AE88','#D88F78']);ax.imshow(M,cmap=cm,norm=mpl.colors.PowerNorm(.8,0,75),aspect='auto',interpolation='nearest')
    for i in range(n):
        for j in range(8): ax.text(j,i+.03,f'{M[i,j]:.0f}',ha='center',va='center',fontsize=BASE-.7)
    ax.set_xticks(range(8));ax.set_xticklabels([SH[d] for d in DS],fontsize=BASE-1.5);ax.xaxis.tick_top();ax.tick_params(length=0,pad=1.4);ax.set_yticks(range(n));ax.set_yticklabels([PN.get(k,k) for k in O],fontsize=BASE-.4);[s.set_visible(False) for s in ax.spines.values()]
    for g in np.arange(.5,8): ax.axvline(g,color='white',lw=.9)
    for g in np.arange(.5,n): ax.axhline(g,color='white',lw=.7)
    ax.annotate('Errors avoided by REMIND (%)',(.5,0),xycoords='axes fraction',xytext=(0,-3),textcoords='offset points',ha='center',va='top',fontsize=BASE);head(ax,'a',dx=-1.0)
    cx=A(4.50,y0,1.24,h);P=q['points'];g=np.array([p[3] for p in P]);d=np.array([p[4] for p in P]);r=g*(1+d/100);lo,hi=min(g.min(),r.min())*.75,g.max()*1.35;cx.set_xscale('log');cx.set_yscale('log');cx.set_xlim(lo,hi);cx.set_ylim(lo,hi);cx.fill_between([lo,hi],[lo,lo],[lo,hi],color=lighten(BRICK,.93),lw=0,zorder=0);cx.plot([lo,hi],[lo,hi],color=INK,lw=.8,zorder=2)
    for ds in DS: u=[(a,b) for p,a,b in zip(P,g,r) if p[0]==ds];cx.scatter(*zip(*u),**spot(ds,16))
    T=[.5,2,10,40]
    for a in (cx.xaxis,cx.yaxis): a.set_ticks(T);a.set_ticklabels([f'{t:g}' for t in T]);a.set_minor_locator(mpl.ticker.NullLocator())
    cx.set_xlabel('Best other policy (%)');cx.set_ylabel('REMIND (%)',labelpad=-1);cx.grid(color='#EEF0F3',lw=.5,zorder=0);cx.set_axisbelow(True);head(cx,'b','Error rates',-.30);cx.text(.97,.60*0+.045,'REMIND better',transform=cx.transAxes,ha='right',va='bottom',fontsize=BASE-.8,color=BRICK);cx.legend(handles=netkeys(),loc='upper left',ncols=1,fontsize=BASE-1.,handletextpad=-.15,labelspacing=.05,borderpad=.0,bbox_to_anchor=(-.03,1.01))
    dx=A(6.33,y0,.80,h);v=S['saved']
    for i,ds in enumerate(DS):
        a,b=v[ds]['aimd'],v[ds]['save'];dx.barh(i,a,height=.70,color=lighten(NAVY,.68),lw=0,zorder=2);dx.barh(i,b,height=.32,color=lighten(BRICK,.15),lw=0,zorder=3)
    dx.set_yticks(range(8));dx.set_yticklabels([SH[d] for d in DS],fontsize=BASE-.9);dx.tick_params(axis='y',length=0,pad=1.5);dx.set_ylim(7.6,-1.75);dx.set_xlim(-1.5,28);dx.set_xticks([0,10,20]);grid(dx,'x');dx.spines['left'].set_visible(False);dx.axvline(0,color=INK,lw=.7);dx.set_xlabel('Polls saved (%)')
    for y,c,t in ((-1.38,lighten(NAVY,.68),'against AIMD'),(-.86,lighten(BRICK,.15),'against best')): dx.add_patch(mpl.patches.Rectangle((.6,y-.17),2.4,.34,color=c,lw=0,zorder=5));dx.text(4.,y,t,va='center',ha='left',fontsize=BASE-1.2,zorder=5)
    head(dx,'c','Savings',-.52);save(fig,'fig3_comparison')
def fig4():
    q=S['fig4'];H=2.47;fig,A=canvas(H);y1,h1,y2,h2=1.55,.76,.34,.70;pl=dict(PRES='Pressure',DEWP='Dew point',TEMP='Temperature',CO='CO',**{'PM2.5':'PM2.5'},PM10='PM10',SO2='SO$_2$',NO2='NO$_2$',O3='O$_3$',WSPM='Wind');Z=1-np.array(q['recall']);ask=np.array(q['asked']);n,L=Z.shape
    ax=A(.70,y2,2.92,y1+h1-y2);cm=LinearSegmentedColormap.from_list('mem',['#FAF7EF','#E3ECEB','#BCD5E0','#86AECB','#4C7BA6','#26456B']);im=ax.imshow(Z,aspect='auto',cmap=cm,vmin=0,vmax=.65,interpolation='nearest',extent=(0,L,n,0));yy,xx=np.nonzero(ask)
    for c,w in (('white',1.9),(BRICK,1.15)): ax.add_collection(mpl.collections.LineCollection([[(x+.5,y+.1),(x+.5,y+.9)] for x,y in zip(xx,yy)],colors=c,linewidths=w,zorder=3 if w>1.5 else 4))
    c=0;tk=[]
    for m in q['count']:
        tk.append(c+m/2);c+=m
        if c<n: ax.axhline(c,color='white',lw=1.3,zorder=5)
    ax.set_yticks(tk);ax.set_yticklabels([pl[v] for v in q['vars']]);ax.tick_params(axis='y',length=0);ax.set_xticks(range(0,L+1,24));ax.set_xlabel('Hour (red ticks mark polled sensors)');[s.set_visible(False) for s in ax.spines.values()];head(ax,'a','Forecast chance of an error',-.68)
    ca=A(3.67,y2,.06,y1+h1-y2);cb=fig.colorbar(im,cax=ca);cb.outline.set_visible(False);cb.set_ticks([0,.2,.4,.6]);cb.set_ticklabels(['0','0.2','0.4','0.6']);ca.tick_params(length=1.4,pad=1.2)
    bx=A(4.32,y1,.98,h1);K=S['calibration']
    for k,v in K.items():
        a,b=k.split('|');r=a=='remind';u=b[0]=='u';bx.plot(v['x'],v['y'],color=(BRICK if u else BLUE) if r else lighten(GREY,.25),ls='-' if r else (0,(1,1)),marker=('o' if u else 's') if r else None,ms=1.9,mew=0,lw=.9 if r else .8,zorder=5 if r else 3)
    bx.plot([0,1],[0,1],color=INK,lw=.7,ls=(0,(3,2)),zorder=6);bx.set_xlim(0,1);bx.set_ylim(0,1.0);bx.set_xticks([0,.5,1]);bx.set_yticks([0,.5,1]);bx.set_xticklabels(['0','0.5','1']);bx.set_yticklabels(['0','0.5','1']);bx.set_xlabel('Forecast');bx.set_ylabel('Observed')
    for i,(t,c) in enumerate((('no reading',BRICK),('reading',BLUE),('twin alone',GREY))): bx.text(.03,.91-.15*i,t,ha='left',va='center',color=darken(c,.15),fontsize=BASE-.8,path_effects=halo(1.6),zorder=9)
    head(bx,'b','Calibration',-.33)
    cx=A(4.32,y2,.98,h2);R=S['curves']
    for v,c,m,t,(x,y),ha in (('TEMP',TEAL,'^','Temperature',(23.5,.52),'right'),('WSPM',PLUM,'D','Wind',(12.5,.045),'center')):
        f,o=np.array(R[v]['f']),np.array(R[v]['o']);k=np.arange(25);cx.plot(k,f,color=c,lw=1.5,zorder=4);cx.plot(k[1::2],o[1::2],ls='',marker=m,color=c,mfc='white',ms=2.7,mew=.7,zorder=5);cx.text(x,y,t,color=darken(c,.2),fontsize=BASE-.6,ha=ha,va='bottom',path_effects=halo(1.6),zorder=6)
    cx.set_xlim(0,24.5);cx.set_ylim(0,.64);cx.set_xticks([0,12,24]);cx.set_yticks([0,.25,.5]);cx.set_yticklabels(['0','25','50']);cx.set_xlabel('Hours after a poll');cx.set_ylabel('Error rate (%)');grid(cx);head(cx,'c','Forgetting',-.33)
    dx=A(5.86,y2+.02,1.20,1.36);im=dx.imshow(np.array(q['choice']['asked']),origin='lower',extent=(0,1,0,.6),aspect='auto',cmap=LinearSegmentedColormap.from_list('as',['#FBF8F0','#F6E3BD','#E9B98F','#D07A62','#A8382D']),norm=mpl.colors.PowerNorm(.6,0,np.percentile(q['choice']['asked'],99)),interpolation='nearest',zorder=2);dx.plot([0,.6],[0,.6],color=INK,lw=.7,ls=(0,(3,2)),zorder=3);dx.set_xticks([0,.5,1]);dx.set_xticklabels(['0','0.5','1']);dx.set_yticks([0,.2,.4,.6]);dx.set_yticklabels(['0','0.2','0.4','0.6']);dx.set_xlabel('Chance of an error now');dx.set_ylabel('One hour after a reading')
    da=A(5.86,y2+1.55,1.20,.06);dc=fig.colorbar(im,cax=da,orientation='horizontal');dc.outline.set_visible(False);dc.set_ticks([0,25,50,75]);da.xaxis.tick_top();da.tick_params(length=1.4,pad=1.);da.annotate('d',(0,1),xycoords='axes fraction',xytext=(-.38*72,14.5),textcoords='offset points',fontsize=BASE+1,fontweight='bold',color=NAVY,va='baseline',annotation_clip=False);da.annotate('Sensors polled (%)',(0,1),xycoords='axes fraction',xytext=(0,14.5),textcoords='offset points',fontsize=BASE+.3,va='baseline',annotation_clip=False);save(fig,'fig4_mechanism')
def fig5():
    H=2.42;fig,A=canvas(H);y0,h=.36,1.70
    ax=A(1.64,y0,1.66,h);P=S['path'];B_=S['abl']
    rows=[(P['fixed'],'Fixed curves (Whittle AoI)',0),(P['index difficulty'],'Forecast curves, difficulty',1),(P['index own'],'Forecast curves, memory model',2),(B_['no network'],'No memory model',4.0),(P['twin matched'],'No memory model, no difficulty',5.0),(B_['one-hour look-ahead'],'Value of the current hour only',6.0),(B_['no coupling'],'No benefit for correlated sensors',7.0),(B_['equal trust'],'No added variance',8.0)]
    for v,l,y in rows:
        c=BRICK if y>3 else NAVY;m=np.mean(list(v.values()));ax.barh(y,m,height=.66,color=lighten(c,.72),lw=0,zorder=2);ax.plot([m,m],[y-.33,y+.33],color=c,lw=1.5,zorder=3)
        for ds in DS: ax.scatter(v[ds],y,**spot(ds,12))
        ax.text(-5.6,y,l,ha='right',va='center',fontsize=BASE-1.,clip_on=False)
    tr=mpl.transforms.blended_transform_factory(ax.transAxes,ax.transData)
    for y,t,c in ((-1.0,'Whittle index policies',NAVY),(3.05,'REMIND with one change',BRICK)): ax.text(-.02,y,t,transform=tr,ha='right',va='center',fontsize=BASE-.8,fontweight='bold',color=c,clip_on=False)
    ax.axvline(0,color=INK,lw=.7,zorder=3);ax.set_yticks([]);ax.set_ylim(8.6,-1.5);ax.spines['left'].set_visible(False);ax.set_xlabel('Errors avoided by REMIND (%)');ax.set_xticks([0,20,40,60]);ax.set_xlim(-4.5,64);grid(ax,'x');head(ax,'a','Where the gain comes from',-1.62)
    bx=A(3.80,y0,1.30,h);X=[1,4,8,24,72];L=S['look'];V={ds:[L[f'look {k}'].get(ds,np.nan) for k in X] for ds in DS};m=np.nanmean([V[d] for d in DS],0)
    for ds in DS: bx.plot(range(5),V[ds],color=lighten(NC[ds],.35),lw=.8,zorder=2);bx.scatter(range(5),V[ds],**{**spot(ds,9),'zorder':3})
    bx.plot(range(5),m,color=INK,lw=1.9,zorder=5);bx.axhline(0,color=BRICK,lw=1.4,zorder=4);bx.set_ylim(-3,32);bx.set_yticks([0,10,20,30]);bx.set_xticks(range(5));bx.set_xticklabels(X);bx.set_xlim(-.3,4.3);bx.set_xlabel('Fixed look-ahead (hours)');bx.set_ylabel('Errors avoided by REMIND (%)',labelpad=0);grid(bx);head(bx,'b','Fixed look-ahead',-.36)
    cx=A(5.66,y0,1.44,h);q=S['gap'];R=S['synth'];rg=np.random.default_rng(1)
    G=[('100 sensors,\nindependent',[[100*(d[k]/d['bound']-1) for d in R if d['kind']=='c0.0'] for k in ('remind','onestep','rr')]),('4 sensors,\ncorrelated',[[100*(o[k]/o['opt']-1) for o in q if o['coupling']==.85] for k in ('Potential plan','Myopic','Round robin')])]
    for i,(t,vv) in enumerate(G):
        for j,(v,c) in enumerate(zip(vv,(BRICK,TEAL,GREY))): v=np.array(v);p=i+(j-1)*.28;cx.scatter(p+rg.uniform(-.085,.085,len(v)),v,s=2.6,color=lighten(c,.35),lw=0,zorder=2,alpha=.8);a,b,d=np.percentile(v,[25,50,75]);cx.plot([p,p],[a,max(d,a+.25)],color=lighten(c,.12),lw=4.2,zorder=3,solid_capstyle='butt');cx.scatter([p],[b],s=11,color='white',ec=darken(c,.25),lw=.9,zorder=4)
    cx.set_yscale('symlog',linthresh=10,linscale=1.);cx.set_ylim(-4,900);cx.set_yticks([0,5,10,30,100]);cx.set_yticklabels(['0','5','10','30','100']);cx.minorticks_off();cx.axhline(0,color=INK,lw=.7,zorder=1);grid(cx);cx.set_xticks([0,1]);cx.set_xticklabels([t for t,_ in G],fontsize=BASE-.5,linespacing=1.);cx.tick_params(axis='x',length=0);cx.set_xlim(-.5,1.5);cx.set_ylabel('Excess over the benchmark (%)',labelpad=0);head(cx,'c','Synthetic networks',-.38)
    for y,c,l in ((660,BRICK,'REMIND'),(385,TEAL,'One-step greedy'),(222,GREY,'Round robin')): cx.text(-.44,y,l,color=darken(c,.1),fontsize=BASE-.7,ha='left',va='center',path_effects=halo(1.4),zorder=8)
    fig.legend(handles=netkeys(),loc='center',ncols=8,bbox_to_anchor=(.40,1-.07/H),columnspacing=1.1,handletextpad=-.1,fontsize=BASE-.5);save(fig,'fig5_elements')
def fig6():
    H=2.14;fig,A=canvas(H);y,h=.345,1.45;ok=lambda k,p:k in S[p] and not np.isnan(S[p][k]).any();o5=('Round robin','Whittle AoI','AoII greedy','DQN','AIMD')
    # (a) change against AIMD for a twin from a few weeks of complete readings; the seven networks with more than a year of readings
    ax=A(.40,y,1.10,h);X=['4','8','16','32','60'];Q=S['start'];N7=[d for d in DS if d!='home'];r=lambda k:[float(np.mean([100*(Q[k][w][d]/Q['AIMD'][w][d]-1) for d in N7 if d in Q[k][w]])) for w in X];xp=range(5);Y={k:r(k) for k in ('Whittle AoI','Round robin','Plan only')};b=np.zeros(5)
    ax.set_xlim(-.25,4.25);lo=min(Y['Plan only']);hi=max(max(v) for v in Y.values());ax.set_ylim(lo-2.5,hi*1.1);gradfill(ax,xp,Y['Plan only'],b,BRICK)
    for k in ('Round robin','Whittle AoI'): ax.plot(xp,Y[k],**mk(k))
    ax.plot(xp,b,**mk('AIMD'));ax.plot(xp,Y['Plan only'],**{**mk('REMIND'),'mfc':'white','mec':BRICK,'mew':.9});ax.set_xticks(xp);ax.set_xticklabels(X);ax.set_xlabel('Weeks of complete readings');ax.set_ylabel('Change against AIMD (%)',labelpad=.8);grid(ax);ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5,integer=True));head(ax,'a','Start of polling',-.37)
    # (b) memory model learned from polls
    bx=A(2.01,y,2.39,h);O=S['own'];x=np.array([0,1,2,3,4,5,6,7.14,8.22])
    for q,(k,c) in enumerate((('own polls',BLUE),('full',BRICK))):
        v=[O[k].get(d,np.nan) for d in DS];v=v+[np.nanmean(v)];bx.bar(x+(q-.5)*.37,v,width=.35,color=[lighten(c,.35)]*8+[c],lw=0,zorder=3)
    bx.axhline(0,color=INK,lw=.8,zorder=4);bx.axvline(7.70,color=MIST,lw=.9);bx.set_xticks(x);bx.set_xticklabels([SH[d] for d in DS]+['Mean'],fontsize=BASE-2.6);bx.tick_params(axis='x',length=0,pad=1.5);bx.set_xlim(-.5,8.64);bx.set_ylim(-31,11.5);bx.set_ylabel('Change against AIMD (%)',labelpad=.8);grid(bx);bx.set_yticks([-30,-20,-10,0]);head(bx,'b','Memory model learned from',-.37)
    bx.legend(handles=[mpl.patches.Patch(color=lighten(c,.35),label=l) for l,c in (('polls',BLUE),('complete readings',BRICK))],loc='upper left',ncols=2,bbox_to_anchor=(.004,1.02),columnspacing=.9,handlelength=.8,handletextpad=.4,borderpad=.15,fontsize=BASE-1.)
    def lines(ax,Y,xp,ks):
        b=np.min([Y[k] for k in ks if k not in('REMIND','equal trust')],0);lo,hi=min(min(Y[k]) for k in ks),max(max(Y[k]) for k in ks);ax.set_ylim(max(0,lo-.08*(hi-lo)),hi+.06*(hi-lo));r=max(xp)-min(xp);ax.set_xlim(min(xp)-.045*r,max(xp)+.045*r);gradfill(ax,xp,np.minimum(Y['REMIND'],b),b,BRICK)
        for k in ks[::-1]: ax.plot(xp,Y[k],**mk(k))
        grid(ax);ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5,integer=True));ax.set_ylabel('Error rate (%)',labelpad=0)
    cx=A(4.80,y,.95,h);lines(cx,S['loss'],[0,10,20,30,40],[k for k in o5 if ok(k,'loss')]+['REMIND']);cx.set_xticks([0,20,40]);cx.set_xlabel('Lost polls (%)');head(cx,'c','Lost polls',-.36)
    dx=A(6.09,y,.95,h);lines(dx,S['fault'],[0,2,5,10,20],[k for k in o5 if ok(k,'fault')]+['equal trust','REMIND']);dx.set_xticks([0,5,10,20]);dx.set_xlabel('Broken sensors (%)');head(dx,'d','Broken sensors',-.33)
    hs=handles(['REMIND','AIMD']+(['DQN'] if ok('DQN','fault') or ok('DQN','loss') else [])+['Whittle AoI','AoII greedy','Round robin']);e=handles(['REMIND','equal trust']);e[0].set_markerfacecolor('white');e[0].set_markeredgecolor(BRICK);e[0].set_label('no memory model');e[1].set_label('no added variance');hs=[hs[0],e[0],e[1]]+hs[1:]
    fig.legend(handles=hs,loc='center',ncols=len(hs),bbox_to_anchor=(.5,1-.07/H),columnspacing=1.0,handlelength=1.7,handletextpad=.4,fontsize=BASE-.6,borderpad=.1);save(fig,'fig6_conditions')
if __name__=='__main__':
    for a in sys.argv[1:] or '23456': globals()['fig'+a]()
