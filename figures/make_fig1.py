"""Figure 1: overview of REMIND.  Signals, matrices and calendars are illustrations; the figure does not contain results."""
from figstyle import *
from matplotlib.patches import FancyBboxPatch,Polygon,Circle,Ellipse,Rectangle,PathPatch,Wedge,Arc
from matplotlib.path import Path
from matplotlib.collections import LineCollection
style(7.4);H=2.52;assert H<=W*9/21;T7,T8=7.,8.;rng=np.random.default_rng(4)
CM_NB=LinearSegmentedColormap.from_list('nb',['#F7F4EC','#DCE6EE','#9DBAD3','#5F8CB5','#34557F']);CM_DIV=LinearSegmentedColormap.from_list('dv',['#4A74A3','#A9C2D8','#F8F5EE','#E7B3A1','#C4604F'])
fig=plt.figure(figsize=(W,H));ax=fig.add_axes([0,0,1,1]);ax.axis('off')
def lim(): ax.set_xlim(0,W);ax.set_ylim(0,H);ax.set_aspect('auto')
lim()
def txt(x,y,s,fs=T7,c=INK,ha='center',va='center',w='normal',z=30,**k): return ax.text(x,y,s,fontsize=fs,color=c,ha=ha,va=va,fontweight=w,zorder=z,**k)
def rbox(x,y,w,h,fc,ec='none',lw=.7,r=.045,z=2): p=FancyBboxPatch((x+r,y+r),w-2*r,h-2*r,boxstyle=f'round,pad={r},rounding_size={r}',fc=fc,ec=ec,lw=lw,zorder=z);ax.add_patch(p);return p
def grad(p,x,y,w,h,c0,c1,z=2.1,horizontal=False): g=np.linspace(0,1,64);g=g[None] if horizontal else g[:,None];im=ax.imshow(g,extent=(x,x+w,y,y+h),origin='lower',aspect='auto',cmap=LinearSegmentedColormap.from_list('g',[c0,c1]),zorder=z,interpolation='bicubic');im.set_clip_path(p) if not isinstance(p,Path) else im.set_clip_path(p,ax.transData);lim()
def tip(p,q,c,ms=4.6,z=6): ax.annotate('',xy=q,xytext=p,arrowprops=dict(arrowstyle=f'-|>,head_width={ms*.032:.3f},head_length={ms*.058:.3f}',color=c,lw=.01,shrinkA=0,shrinkB=0,mutation_scale=10),zorder=z)
def wire(a,b,c,lw=.9,al=1.,z=5,bend=.5,ls='-'): d=(b[0]-a[0])*bend;t=np.linspace(0,1,40)[:,None];P=(1-t)**3*np.array(a)+3*(1-t)**2*t*np.array((a[0]+d,a[1]))+3*(1-t)*t**2*np.array((b[0]-d,b[1]))+t**3*np.array(b);ax.plot(P[:,0],P[:,1],color=c,lw=lw,alpha=al,zorder=z,ls=ls)
def path(pts,c,lw=1.1,z=8,r=.05,arrow=True,ls='-'):
    """orthogonal connector with rounded corners"""
    V,C=[pts[0]],[Path.MOVETO]
    for k in range(1,len(pts)-1): p,q,s=map(np.array,(pts[k-1],pts[k],pts[k+1]));u=(p-q)/np.linalg.norm(p-q);v=(s-q)/np.linalg.norm(s-q);rr=min(r,np.linalg.norm(p-q)/2,np.linalg.norm(s-q)/2);V+=[tuple(q+u*rr),tuple(q),tuple(q+v*rr)];C+=[Path.LINETO,Path.CURVE3,Path.CURVE3]
    e=np.array(pts[-1],float);d=e-np.array(pts[-2]);d/=np.linalg.norm(d);V.append(tuple(e-d*(.04 if arrow else 0)));C.append(Path.LINETO);ax.add_patch(PathPatch(Path(V,C),fc='none',ec=c,lw=lw,zorder=z,ls=ls))
    if arrow: tip(e-d*.1,e,c,z=z+.1)
Y0,Y1=.665,H-.02;yh=Y1-.10
ZN=dict(A=(.02,1.19,TEAL,'Sensor network'),B=(1.29,1.18,NAVY,'Digital twin'),C=(2.55,1.66,PLUM,'Memory model'),D=(4.29,1.20,OCHRE,'Forgetting curves'),E=(5.57,1.55,BRICK,'Value of a reading'))
for n,(x,w,c,t) in enumerate(ZN.values()): p=rbox(x,Y0,w,Y1-Y0,'white');grad(p,x,Y0,w,Y1-Y0,lighten(c,.86),lighten(c,.955));ax.add_patch(Circle((x+.115,yh),.064,fc='white',ec=c,lw=1.,zorder=12));txt(x+.115,yh-.003,str(n+1),T7,darken(c,.1),w='bold');txt(x+.21,yh-.003,t,T8,darken(c,.18),ha='left',w='bold')
# 1 sensor network
x0=ZN['A'][0];KC=[TEAL,BLUE,OCHRE,PLUM];iso=lambda u,v,z=0:(x0+.085+u*.80+v*.22,.795+.86*(v+z)+.03*u)
ax.add_patch(Polygon([iso(0,0),iso(1,0),iso(1,1),iso(0,1)],fc=lighten(TEAL,.90),ec='none',zorder=2.8));ax.add_patch(Polygon([iso(0,0),iso(1,0),(iso(1,0)[0],iso(1,0)[1]-.04),(iso(0,0)[0],iso(0,0)[1]-.04)],fc=lighten(TEAL,.66),ec='none',zorder=2.8))
for g in np.linspace(0,1,7): ax.plot(*zip(iso(g,0),iso(g,1)),color=lighten(TEAL,.74),lw=.5,zorder=3);ax.plot(*zip(iso(0,g),iso(1,g)),color=lighten(TEAL,.74),lw=.5,zorder=3)
UV=np.array([(.08,.12),(.30,.06),(.55,.14),(.82,.08),(.95,.32),(.16,.36),(.42,.34),(.68,.36),(.06,.62),(.31,.60),(.58,.60),(.90,.58),(.17,.88),(.45,.86),(.72,.84)]);P=np.array([iso(u,v,.10) for u,v in UV]);G=np.array([iso(u,v) for u,v in UV]);kd=[0,1,2,3,1,2,0,1,3,0,2,1,1,3,0];ask=[6,11,12]
for i in range(len(P)):
    d=np.linalg.norm(UV-UV[i],axis=1)
    for j in np.argsort(d)[1:5]:
        if i<j or d[j]>.3: s=max(1-d[j]/.45,0);ax.plot(*zip(P[i],P[j]),color=lighten(NAVY,.72-.45*s),lw=.4+1.3*s**1.5,zorder=4)
for i,(p,g) in enumerate(zip(P,G)):
    ax.add_patch(Ellipse(g,.075,.026,fc=INK,alpha=.12,zorder=3.6));ax.plot([g[0],p[0]],[g[1],p[1]],color=GREY,lw=.7,zorder=4.5);a=i in ask
    if a: [ax.add_patch(Circle(p,r,fc='none',ec=BRICK,lw=.8,alpha=.95-r*5,zorder=5)) for r in (.072,.102,.132)]
    ax.add_patch(Circle(p,.042,fc=BRICK if a else lighten(KC[kd[i]],.12),ec='white',lw=.7,zorder=6))
gx,gy=x0+1.02,Y1-.33;ax.plot([gx-.05,gx,gx+.05],[gy-.16,gy+.02,gy-.16],color=INK,lw=.9,zorder=6);ax.plot([gx-.034,gx+.034],[gy-.095]*2,color=INK,lw=.7,zorder=6);ax.plot([gx-.017,gx+.017],[gy-.04]*2,color=INK,lw=.7,zorder=6);ax.add_patch(Circle((gx,gy+.03),.017,fc=BRICK,ec='none',zorder=7))
for r in (.045,.077,.108): [ax.add_patch(Arc((gx,gy+.03),2*r,2*r,angle=s,theta1=-38,theta2=38,color=BRICK,lw=.9,alpha=1-r*4.5,zorder=6)) for s in (0,180)]
for i in ask: wire((gx,gy+.03),tuple(P[i]),BRICK,lw=.7,al=.55,z=4.8,bend=.2,ls=(0,(2,1.3)))
txt(x0+.075,Y1-.275,'$N$ sensors',ha='left');txt(x0+.075,Y1-.385,'$B$ polls per hour',c=BRICK,ha='left')
# 2 digital twin
x1=ZN['B'][0];TW=[]
for k,(c,yy) in enumerate(zip((TEAL,BLUE,OCHRE),(2.115,1.895,1.675))):
    u=np.linspace(0,1,90);X=x1+.10+.98*u;s=np.cumsum(np.random.default_rng(k+3).normal(size=90));s=s-np.linspace(s[0],s[-1],90);s=s/np.ptp(s)*.115;rv=[[.42],[.22,.70],[.55]][k];age=np.array([a-max([r for r in rv if r<=a],default=-.18) for a in u]);wd=.010+.075*np.sqrt(age)*(1.05-.2*k)
    pr=np.interp(u,[0]+rv+[1],[s[0]]+[s[int(r*89)] for r in rv]+[s[int(rv[-1]*89)]*.8]);ax.fill_between(X,yy+pr-wd,yy+pr+wd,color=lighten(c,.66),lw=0,zorder=4);ax.plot(X,yy+pr,color=c,lw=1.1,zorder=5);ax.plot(X,yy+s,color=INK,lw=.5,zorder=5,alpha=.8)
    for r in rv: q=x1+.10+.98*r;ax.plot([q]*2,[yy-.10,yy+.10],color=BRICK,lw=.6,ls=(0,(1.5,1)),zorder=4.4);ax.add_patch(Circle((q,yy+s[int(r*89)]),.019,fc=BRICK,ec='white',lw=.5,zorder=7))
    TW.append((x1+1.08,yy+pr[-1]))
cx,cy=x1+1.005,1.235;h_=np.arange(24);vol=.45*np.exp(-((h_-8)/2.6)**2)+.40*np.exp(-((h_-18)/3.)**2);ax.add_patch(Circle((cx,cy),.135,fc='white',ec='none',zorder=5))
for h in h_: ax.add_patch(Wedge((cx,cy),.21*vol[h]+.065,90-15*(h+1)+1,90-15*h-1,width=.21*vol[h]+.035,fc=CM_NB(.35+.65*vol[h]/.45),ec='none',zorder=6))
txt(x1+1.13,1.455,'hourly volatility',c=NAVY,ha='right')
n=9;L=rng.normal(size=(n,2));L/=np.linalg.norm(L,axis=1)[:,None];Cv=np.exp(-3.2*(1-(L@L.T)))*np.sign(L@L.T);Cv[np.arange(n),np.arange(n)]=1;Cp=Cv-.93*np.outer(Cv[3],Cv[3]);s=.050
def sheet(M,ox,oy,z):
    f=lambda a,b:(ox+s*(a*.96+b*.52),oy+s*(-a*.30+b*.50))
    for i in range(n):
        for j in range(n): ax.add_patch(Polygon([f(j,i),f(j+1,i),f(j+1,i+1),f(j,i+1)],fc=CM_DIV(.5+.5*np.clip(M[i,j],-1,1)),ec='white',lw=.25,zorder=z))
    return [f(0,0),f(n,0),f(n,n),f(0,n)]
lo=sheet(Cp,x1+.12,.965,6);up=sheet(Cv,x1+.12,1.185,9)
for a,b in zip(up,lo): ax.plot([a[0],b[0]],[a[1],b[1]],color=lighten(NAVY,.45),lw=.5,ls=(0,(1.5,1.2)),zorder=5)
txt(x1+.07,1.315,'$P^{-}$',T8,NAVY,ha='left');txt(x1+.07,.845,'$P$',T8,NAVY,ha='left');txt(x1+.61,.745,'shrinks with readings',c=NAVY)
# 3 memory model
x2=ZN['C'][0];CD=[];cards=[(TEAL,.35,(3,5,2,6),(.5,.9,.4,.6)),(BLUE,.62,(6,4,7,5),(.3,.4,.8,.3)),(OCHRE,.80,(2,3,2,2),(.9,1.,.6,1.)),(PLUM,.48,(8,7,6,9),(.3,.3,.5,.2))];cy0,cdy,hc,wc=1.945,.322,.295,.56
for q,(c,st,iv,sp) in enumerate(cards):
    ox,oy=x2+.085+.03*q,cy0-cdy*q;rbox(ox,oy,wc,hc,'white',c,lw=.7,r=.03,z=6+q);ax.add_patch(Rectangle((ox+.03,oy+hc-.068),wc-.06,.045,fc=lighten(c,.80),ec='none',zorder=6.2+q));ax.add_patch(Rectangle((ox+.03,oy+hc-.068),(wc-.06)*st,.045,fc=lighten(c,.2),ec='none',zorder=6.3+q))
    xx=ox+.05+np.cumsum(np.array(iv)/sum(iv))*(wc-.13);yb=oy+.092;ax.plot([ox+.04,ox+wc-.04],[yb]*2,color=lighten(GREY,.4),lw=.6,zorder=6.4+q)
    for a,b in zip(xx,sp): ax.plot([a,a],[yb,yb+.085*b],color=c,lw=.7,zorder=6.4+q);ax.add_patch(Circle((a,yb+.085*b),.016+.011*b,fc=c if b<.75 else BRICK,ec='white',lw=.4,zorder=6.5+q))
    for a0,a1 in zip(np.r_[ox+.05,xx[:-1]],xx): ax.plot([a0+.012,a1-.012],[yb-.045]*2,color=lighten(c,.3),lw=1.1,zorder=6.4+q)
    CD.append((ox+wc,oy+hc/2));ax.add_patch(Circle((ox,oy+hc/2),.015,fc=c,ec='white',lw=.4,zorder=9+q))
txt(x2+.83,.855,'difficulty, surprises, intervals',c=darken(PLUM,.12));txt(x2+.83,.745,'+ hour, correlated sensors, level',c=darken(PLUM,.12))
nx=[x2+.83,x2+.985,x2+1.14];cols=[np.linspace(.995,2.225,11),np.linspace(1.045,2.175,9),np.linspace(1.045,2.175,9)];fc=[TEAL,TEAL,BLUE,BLUE,OCHRE,OCHRE,PLUM,PLUM,GREY,GREY,NAVY];nr=np.random.default_rng(1);Sg,Cg=[],[]
for q,a in enumerate(CD): [wire(a,(nx[0]-.026,cols[0][m]),cards[q][0],lw=.65,al=.6,z=5.5) for m in ([0,1,8],[2,3,9],[4,5,10],[6,7,8])[q]]
for l in range(2):
    for a in cols[l]:
        for b in cols[l+1]: w_=nr.normal();Sg.append([(nx[l],a),(nx[l+1],b)]);Cg.append(to_rgba(BRICK if w_>0 else BLUE,min(.5,.08+.2*abs(w_))))
ax.add_collection(LineCollection(Sg,colors=Cg,linewidths=.4,zorder=6))
for m,b in enumerate(cols[0]): ax.add_patch(FancyBboxPatch((nx[0]-.018,b-.022),.036,.044,boxstyle='round,pad=.006,rounding_size=.01',fc=lighten(fc[m],.25),ec='white',lw=.4,zorder=8))
for l in (1,2): [ax.add_patch(Circle((nx[l],b),.032,fc=lighten(PLUM,.55 if l==1 else .35),ec='white',lw=.5,zorder=8)) for b in cols[l]]
OUT=[(x2+1.45,1.80,BRICK,'$m_i$'),(x2+1.45,1.335,OCHRE,'$κ_i$')]
for a,b,c,t in OUT: [ax.plot([nx[2],a-.07],[y,b],color=c,lw=.5,alpha=.45,zorder=6) for y in cols[2]];ax.add_patch(Circle((a,b),.088,fc=lighten(c,.80),ec=c,lw=1.,zorder=9));txt(a,b,t,T8,darken(c,.3),z=31)
txt(x2+1.445,2.055,'current',c=BRICK);txt(x2+1.445,1.95,'scale',c=BRICK);txt(x2+1.42,1.18,'future',c=darken(OCHRE,.3));txt(x2+1.42,1.075,'scale',c=darken(OCHRE,.3))
# 4 forgetting curves
x3=ZN['D'][0];ox,oy,wx,wy=x3+.12,1.075,1.0,.985;K=np.linspace(0,1,200);Fu=.42+.50*(1-np.exp(-2.6*K))/(1-np.exp(-2.6));Fr=.92*(1-np.exp(-3.1*K**1.25))/(1-np.exp(-3.1))*.93;gl=.56;X=ox+wx*K;ax.add_patch(Rectangle((ox,oy),wx,wy,fc='white',ec='none',zorder=3))
for a in np.linspace(.2,1,5): ax.plot([ox,ox+wx],[oy+wy*a*.98]*2,color=MIST,lw=.4,zorder=3.1)
grad(Path(np.r_[np.c_[X,oy+wy*Fu],np.c_[X,oy+wy*Fr][::-1]]),ox,oy,wx,wy,lighten(OCHRE,.45),lighten(OCHRE,.88),z=3.4,horizontal=True)
ax.plot(X,oy+wy*Fu,color=BRICK,lw=1.6,zorder=5);ax.plot(X,oy+wy*Fr,color=BLUE,lw=1.6,zorder=5,ls=(0,(6,1.2)));ax.plot([ox,ox+wx],[oy+wy*gl]*2,color=NAVY,lw=.9,ls=(0,(3,1.6)),zorder=4.8);it=np.argmin(np.abs(Fr-gl));ax.plot([X[it]]*2,[oy,oy+wy*gl],color=NAVY,lw=.7,ls=(0,(1.5,1.2)),zorder=4.8);ax.add_patch(Circle((X[it],oy+wy*gl),.026,fc='white',ec=NAVY,lw=1,zorder=6))
ax.add_patch(Circle((ox,oy+wy*Fu[0]),.026,fc=BRICK,ec='white',lw=.6,zorder=6));ax.add_patch(Circle((ox,oy),.026,fc=BLUE,ec='white',lw=.6,zorder=6));ax.plot([ox,ox],[oy,oy+wy*1.03],color=INK,lw=.7,zorder=5);ax.plot([ox,ox+wx*1.02],[oy,oy],color=INK,lw=.7,zorder=5)
txt(ox+.335*wx,oy+wy*.93,'if not polled',c=BRICK);txt(ox+.74*wx,oy+wy*.24,'if polled',c=BLUE);txt(ox+.147*wx,oy+wy*.388,'benefit',c=darken(OCHRE,.45),w='bold',rotation=46);txt(ox+wx-.005,oy+wy*gl-.065,'cost $J_i$',c=NAVY,ha='right');txt(X[it],oy-.07,'$τ_i$',c=NAVY);txt(ox+.11*wx,oy-.07,'now');txt(ox+.88*wx,oy-.07,'hours');txt(x3+.09,oy+wy+.095,'chance of an error',ha='left')
b_=np.linspace(-1,1,80)
for q,(sc,cc) in enumerate(((.16,BLUE),(.26,PLUM),(.42,BRICK))):
    c0=x3+.26+.345*q;yb=.705;d=(1+(b_/sc)**2/4)**-2.5;d=d/d.max()*(.205*(.16/sc)**.55);xx=c0+.150*b_;ax.plot([c0-.15,c0+.15],[yb]*2,color=INK,lw=.5,zorder=5);ax.fill_between(xx,yb,yb+d,where=np.abs(b_)<=.36,color=lighten(cc,.74),lw=0,zorder=4);ax.fill_between(xx,yb,yb+d,where=np.abs(b_)>=.34,color=cc,lw=0,zorder=4);ax.plot(xx,yb+d,color=cc,lw=.8,zorder=5)
    [ax.plot([c0+u*.150*.35]*2,[yb,yb+.11],color=INK,lw=.5,ls=(0,(1.5,1)),zorder=5.5) for u in (-1,1)]
    if q<2: tip((c0+.155,yb+.07),(c0+.195,yb+.07),GREY,3.6,6)
# 5 potential drop plan
x4=ZN['E'][0];cx,cy=x4+.60,1.675;NB=[(x4+.205,1.985),(x4+.20,1.40),(x4+.60,2.075),(x4+.60,1.265),(x4+1.0,1.955),(x4+1.0,1.375)];rr=[.86,.42,.60,.30,.72,.5];nc=[BLUE,OCHRE,PLUM,BLUE,TEAL,PLUM]
def well(x,y,c,r2,s=.145):
    f=lambda q:(x-s*.80+1.6*s*q,y+s*.62*(-.55+1.05*q**1.4)+.018);p=np.linspace(0,1,50);rbox(x-s,y-s*.72,2*s,1.44*s,'white',c,lw=.7,r=.03,z=8);X_,Y_=f(p);ax.plot(X_,Y_,color=c,lw=1.2,zorder=9);a,b=.93,.93*np.sqrt(1-r2);k=(p<=a)&(p>=b);ax.fill_between(X_[k],Y_[k].min()-.01,Y_[k],color=lighten(c,.6),lw=0,zorder=8.6);ax.add_patch(Circle(f(a),.018,fc='white',ec=c,lw=.8,zorder=10));ax.add_patch(Circle(f(b),.020,fc=c,ec='white',lw=.5,zorder=10))
for (a,b),r,c in zip(NB,rr,nc): ax.plot([cx,a],[cy,b],color=lighten(c,.45),lw=.4+3.2*r,zorder=6.5,solid_capstyle='butt');well(a,b,c,r)
[ax.add_patch(Circle((cx,cy),r,fc=lighten(BRICK,a),ec='none',zorder=7+.1*i)) for i,(r,a) in enumerate(((.175,.88),(.145,.78),(.118,.66)))];ax.add_patch(Circle((cx,cy),.092,fc=lighten(BRICK,.86),ec=BRICK,lw=1.2,zorder=9));txt(cx,cy,'$i$',T8+.8,darken(BRICK,.2));ax.text(x4+.885,1.595,'$r_{ij}^{2}$',fontsize=T7,ha='center',va='center',zorder=30)
bx0=x4+1.235;cc=[BRICK,BLUE,TEAL,OCHRE];y_=2.155
for q,v in enumerate([(.10,.055,.045,.035),(.085,.06,.02,.03),(.07,.03,.035,.02),(.06,.03,.02,.01),(.04,.03,.01,.01),(.03,.015,.012,0),(.02,.012,0,0)]):
    xx=bx0;yy=y_-.105*q
    for a,c in zip(v,cc): ax.add_patch(Rectangle((xx,yy-.034),a,.068,fc=lighten(c,.15 if q<3 else .65),ec='white',lw=.3,zorder=8));xx+=a
    if q<3: ax.add_patch(Circle((xx+.033,yy),.020,fc=BRICK,ec='white',lw=.4,zorder=9))
ax.plot([bx0-.02,bx0+.275],[y_-.105*2.5]*2,color=BRICK,lw=.8,ls=(0,(2,1.2)),zorder=9);ax.plot([bx0]*2,[y_-.105*6.5,y_+.055],color=INK,lw=.7,zorder=9);txt(bx0+.12,1.365,'top $B$',c=BRICK,w='bold')
txt(x4+.775,1.055,r'$Δ_i=\sum_j[H_j(φ_j)-H_j(φ_j(1-r_{ij}^2))]$')
rbox(x4+.05,.695,.875,.245,'white',NAVY,lw=.7,r=.035,z=6);txt(x4+.4875,.875,'price of a poll',c=NAVY);txt(x4+.4875,.762,'$λ←λ+β(Δ_{(B)}-λ)$',T7-.2,NAVY);rbox(x4+.96,.695,.54,.245,'white',BRICK,lw=.7,r=.035,z=6);txt(x4+1.23,.875,'pick $B$,',c=darken(BRICK,.15));txt(x4+1.23,.762,'update $P$',c=darken(BRICK,.15))
# review calendar, asking and relearning
yb,yt=.02,.465;xl,xr=1.29,5.49;rbox(xl,yb,xr-xl,yt-yb,'#F4F5F7');nr_,nt=7,78;gx0=xl+.72;cw=(xr-gx0-.10)/nt;ch=(yt-yb-.07)/nr_;per=[3,5,8,13,21,34,4];cl=[BRICK,OCHRE,TEAL,BLUE,NAVY,PLUM,OCHRE];rg=np.random.default_rng(6)
for r_ in range(nr_):
    y=yb+.035+ch*(nr_-1-r_);t=rg.integers(0,per[r_]);ev=[]
    while t<nt: ev.append(int(t));t+=max(1,int(round(per[r_]*rg.uniform(.6,1.45))))
    ages=np.array([c_-max([e for e in ev if e<=c_],default=-per[r_]//2) for c_ in range(nt)]);ax.imshow(np.exp(-ages/per[r_]*.95)[None],extent=(gx0,gx0+cw*nt,y+.004,y+ch-.004),aspect='auto',cmap=LinearSegmentedColormap.from_list('q',['#FFFFFF',lighten(cl[r_],.45)]),vmin=.1,vmax=1.15,zorder=4,interpolation='nearest')
    for e in ev: ax.add_patch(Rectangle((gx0+cw*e,y+.004),cw*.82,ch-.008,fc=lighten(cl[r_],.05),ec='none',zorder=5))
lim();txt(xl+.06,yt-.10,'Polls over',T8,ha='left',w='bold');txt(xl+.06,yt-.21,'time',T8,ha='left',w='bold');txt(xl+.06,yb+.085,'dark: polled',c=GREY,ha='left');q=gx0+cw*nt+.02;ax.plot([q]*2,[yb+.03,yt-.03],color=BRICK,lw=1.3,zorder=7)
rbox(5.63,yb,1.49,yt-yb,lighten(BRICK,.92));txt(6.375,yt-.09,'Poll the picked sensors',T8-.3,darken(BRICK,.1),w='bold');txt(6.375,yt-.215,'reading $y_i$ corrects $\\hat{x}_i$',T7-.1);txt(6.375,yt-.345,'surprise $z_i=|y_i-\\hat{x}_i|/\\sqrt{v_i}$',c=PLUM)
rbox(.02,yb,1.19,yt-yb,lighten(PLUM,.90));txt(.615,yt-.09,'Update',T8-.3,darken(PLUM,.1),w='bold');txt(.615,yt-.215,'$b_i←(1-ζ)b_i+ηu(z_i)$',c=darken(PLUM,.1));txt(.615,yt-.345,'correct $\\hat{x}$ and $P$',c=NAVY)
path([(6.80,Y0),(6.80,yt+.005)],BRICK,1.3,z=9);path([(5.63,.245),(5.50,.245)],BRICK,1.3,z=9);path([(1.29,.245),(1.215,.245)],BRICK,1.3,z=9);path([(.15,yt),(.15,Y0-.005)],BRICK,1.2,z=9);path([(.58,Y0),(.58,yt+.005)],TEAL,1.2,z=9);txt(.19,.565,'poll',c=BRICK,ha='left');txt(.62,.565,'reply',c=TEAL,ha='left')
path([(1.02,yt),(1.02,.605),(1.84,.605),(1.84,Y0-.005)],NAVY,1.1,z=9);path([(1.12,yt),(1.12,.56),(3.00,.56),(3.00,Y0-.005)],PLUM,1.1,z=9);path([(x4+.47,Y0),(x4+.47,.585),(4.88,.585),(4.88,Y0-.005)],NAVY,1.1,z=9,ls=(0,(3,1.4)))
for c,w in (('white',2.6),(TEAL,1.1)): path([(x1+1.03,Y0),(x1+1.03,.515),(x4+.20,.515),(x4+.20,Y0-.005)],c,w,z=9.2 if c=='white' else 9.3,arrow=c!='white')
for i,c,y in ((14,TEAL,2.115),(4,BLUE,1.895),(10,OCHRE,1.675)): wire((P[i][0]+.045,P[i][1]),(x1+.09,y),c,lw=1.,al=.9,z=5.6)
for q,c in enumerate((TEAL,BLUE,OCHRE)): wire(TW[q],(CD[q][0]-wc-.012,CD[q][1]),c,lw=1.,al=.9,z=10)
wire((x1+1.14,1.235),(CD[3][0]-wc-.012,CD[3][1]),PLUM,lw=1.,al=.9,z=10);wire((OUT[0][0]+.09,OUT[0][1]),(ox-.02,oy+wy*Fu[0]),BRICK,lw=1.2,z=10);wire((OUT[1][0]+.09,OUT[1][1]),(ox-.02,oy),OCHRE,lw=1.2,z=10)
wire((ox+wx+.01,oy+wy*Fu[-1]),(x4+.06,1.985),BRICK,lw=1.1,al=.9,z=10);wire((ox+wx+.01,oy+wy*Fr[-1]),(x4+.055,1.40),BLUE,lw=1.1,al=.9,z=10)
save(fig,'fig1_method')
