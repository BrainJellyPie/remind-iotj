"""Turns eight public sensor archives into hourly matrices: X (hours x sensors), M (True where a real reading exists), tod (hour of day, +24 on weekends), names.
usage: prep.py bj elec traffic snow soil home plant city final
The first three names write Air, Meters and Traffic.  The next five read the other archives once and keep them in an intermediate file, from which 'final' writes Snow, Soil, Homes, Buildings and Climate."""
import sys,os,io,zipfile,numpy as np,pandas as pd
from env import RAW,DATA as OUT
os.makedirs(OUT,exist_ok=True)
def save(ds,d,cap=300,cov=.9,maxT=None,min_uniq=30):
    """d: hourly DataFrame with a DatetimeIndex.  Keeps sensors with enough coverage and real variation, fills gaps linearly (gaps stay marked in M)."""
    if maxT: d=d.iloc[-maxT:]
    d=d.asfreq('h');M=d.notna();k=(M.mean()>=cov)&(d.nunique()>min_uniq)&(d.iloc[:len(d)*6//10].std()>1e-9);n1=int(.6*len(d));z=(d.iloc[:n1]-d.iloc[:n1].median()).abs()
    # a channel that is flat for most of the training span carries nothing to remember
    flat=(d.iloc[:n1].diff().abs()<1e-12).mean();k&=flat<.6;d,M=d.loc[:,k],M.loc[:,k]
    if d.shape[1]>cap: j=np.sort(np.random.default_rng(0).permutation(d.shape[1])[:cap]);d,M=d.iloc[:,j],M.iloc[:,j]
    # an archive can list one physical reading under several names: of the chosen series that agree in more than 95% of the hours they share, one is kept
    V=d.values;keep=[]
    for j in range(V.shape[1]):
        if all(np.nanmean(np.where(np.isnan(V[:,i])|np.isnan(V[:,j]),np.nan,V[:,i]==V[:,j]))<=.95 for i in keep): keep.append(j)
    if len(keep)<V.shape[1]: print(ds,'copies dropped',[d.columns[j] for j in range(V.shape[1]) if j not in keep])
    d,M=d.iloc[:,keep],M.iloc[:,keep]
    X=d.interpolate(limit_direction='both').values.astype('float32');tod=d.index.hour.values+24*(d.index.dayofweek.values>=5)
    np.savez_compressed(f'{OUT}/{ds}.npz',X=X,M=M.values,tod=tod.astype('int16'),names=np.array([str(c) for c in d.columns]),start=str(d.index[0]),end=str(d.index[-1]));print(ds,X.shape,'coverage %.3f'%M.values.mean(),d.index[0],d.index[-1],list(d.columns[:4]),flush=True)
def bj():
    z=zipfile.ZipFile(RAW+'/bj.zip');inner=zipfile.ZipFile(io.BytesIO(z.read([n for n in z.namelist() if n.endswith('.zip')][0])));L=[]
    for n in sorted(x for x in inner.namelist() if x.endswith('.csv')):
        d=pd.read_csv(inner.open(n));d.index=pd.to_datetime(d[['year','month','day','hour']]);st=d.station.iloc[0];L.append(d[['PM2.5','PM10','SO2','NO2','CO','O3','TEMP','PRES','DEWP','WSPM']].add_prefix(st+'|'))
    save('air',pd.concat(L,axis=1),maxT=24*365*2)
def elec():
    z=zipfile.ZipFile(RAW+'/elec.zip');n=[x for x in z.namelist() if x.endswith('.txt') and '__MACOSX' not in x][0]
    d=pd.read_csv(z.open(n),sep=';',decimal=',',index_col=0,parse_dates=True);h=(d.resample('h').mean()).iloc[-24*365*2-1:-1];h=h.loc[:,(h==0).mean()<.02];save('meter',h.where(h>0))
def traffic():
    z=zipfile.ZipFile(RAW+'/traffic_hourly.zip');n=[x for x in z.namelist() if x.endswith('.tsf')][0];S=[];on=False
    for l in io.TextIOWrapper(z.open(n),encoding='utf-8',errors='replace'):
        if on and l.strip(): p=l.strip().split(':');S.append((p[0],p[1],np.array([float(v) if v!='?' else np.nan for v in p[-1].split(',')])))
        if l.startswith('@data'): on=True
    st=pd.to_datetime(S[0][1],format='%Y-%m-%d %H-%M-%S').floor('h');d=pd.DataFrame({a:v for a,_,v in S},index=pd.date_range(st,periods=len(S[0][2]),freq='h'));save('road',d)
def city():
    z=zipfile.ZipFile(RAW+'/nsunet.zip');n='Datasets_and_general_stations_info/NSUNET_T_RH_10min_27stations_2014_2018.csv'
    raw=z.read(n).decode('latin1').splitlines();h=raw[0].split(',');st=None;cols=[]
    for c in h:
        if ':' in c: st,c=c.split(':',1);st=st.strip('`')
        cols.append(st+'|'+c)
    d=pd.read_csv(io.StringIO('\n'.join(raw[1:])),header=None,low_memory=False).iloc[:,:len(cols)];d.columns=cols[:d.shape[1]];d.index=pd.to_datetime(pd.to_numeric(d.iloc[:,0],errors='coerce'),unit='s');d=d[(d.index>='2014-01-01')&(d.index<'2018-03-01')]
    d=d[[c for c in d.columns if c.endswith('_EXT')]].apply(pd.to_numeric,errors='coerce').sort_index()
    for c in d.columns: d.loc[(d[c]<-40)|(d[c]>(60 if 'TEMP' in c else 101)),c]=np.nan
    return d.resample('h').mean()
def snow():                                                                                # quality-controlled level 1 readings, real gaps kept
    import re;z=zipfile.ZipFile(RAW+'/arho.zip');S={}
    for n in sorted(z.namelist()):
        m=re.search(r'/Level_1/(20\d\d)/([^/]+)/.*node_? ?_?(\d+)',n)
        if not m or not n.endswith('.csv') or m[1]=='2014': continue
        d=pd.read_csv(z.open(n),low_memory=False,encoding='latin1');i=[c for c in d.columns if 'time' in c.lower()];i=i[0] if i else d.columns[0];d.index=pd.to_datetime(d[i],errors='coerce');d=d[d.index.notna()];k=m[2].replace(' ','')+'-'+m[3]
        for a,b in (('temp_c1','T'),('rh','RH'),('vwc_30','VWC30'),('vwc_60','VWC60'),('soilt_30','ST30'),('soilt_60','ST60'),('snow_depth','SD'),('solar','SOL')):
            c=[c for c in d.columns if c.lower().replace(' ','').startswith(a)]
            if c: v=pd.to_numeric(d[c[0]],errors='coerce');v=v.where((v>-900)&np.isfinite(v)).resample('h').mean();S.setdefault(k+'|'+b,[]).append(v)
    d=pd.DataFrame({k:pd.concat(v).groupby(level=0).mean() for k,v in S.items()}).asfreq('h');return d[(d.index>='2014-10-01')&(d.index<'2017-10-01')]
def home():
    z=zipfile.ZipFile(RAW+'/smarthome.zip');L=[]
    for n in z.namelist():
        if any(m in n for m in ('2023_10','2023_11','2023_12','2024_01','2024_02','2024_03','2024_04')):
            for c in pd.read_csv(z.open(n),usecols=['datetime_utc','id','country','room','sensor','average_value'],dtype={'id':str},chunksize=2_000_000):
                c['h']=c.datetime_utc.str.slice(0,13);c['k']=c.country+c.id+'|'+c.room.astype(str)+'|'+c.sensor;g=c.groupby(['h','k']).average_value.agg(['sum','count']);L.append(g)
            print(n,flush=True)
    g=pd.concat(L).groupby(level=[0,1]).sum();d=(g['sum']/g['count']).unstack();d.index=pd.to_datetime(d.index);return d
def soil():
    S={}
    for f in sorted(os.listdir(RAW)):
        if f.startswith('gcef_2026'):
            p=f.split('_')[3];c0=[f'SM{a}{b}_raw' for a in (10,20,30,50,70,90) for b in 'ab']+[f'ST{a}{b}' for a in (10,20,30,50,70,90) for b in 'ab'];d=pd.read_csv(RAW+'/'+f,usecols=lambda c:c in c0 or c.startswith('Unnamed'),index_col=0,low_memory=False)
            d.index=pd.to_datetime(d.index,utc=True,errors='coerce');d=d[d.index.notna()].apply(pd.to_numeric,errors='coerce').resample('h').mean();print(p,d.index[0],d.index[-1],flush=True)
            for c in d: S[p+'|'+c]=d[c]
    d=pd.DataFrame(S);d.index=d.index.tz_localize(None);return d
def plant():
    z=zipfile.ZipFile(RAW+'/bdg2.zip');B='buds-lab-building-data-genome-project-2-3d0cbaf/data/meters/cleaned/';L=[]
    for k in ('chilledwater','steam','hotwater'): d=pd.read_csv(z.open(B+k+'_cleaned.csv'),index_col=0,parse_dates=True);L.append(d.add_suffix('|'+k))
    return pd.concat(L,axis=1)
def cache(k):
    p=f'{OUT}/_{k}.pkl'
    if not os.path.exists(p): globals()[k]().to_pickle(p)
    return pd.read_pickle(p)
if __name__=='__main__':
    for k in sys.argv[1:]:
        if k in ('bj','elec','traffic'): globals()[k]()
        elif k=='final':
            save('snow',cache('snow').loc['2015-10-01':'2017-09-30'],cov=.75);save('soil',cache('soil').loc['2022-07-01':'2024-06-30'],cov=.8);save('home',cache('home').loc['2023-11-01':],cov=.85);save('plant',cache('plant').where(lambda x:x>0),cov=.85);save('city',cache('city').loc['2015-01-01':'2017-12-31'],cov=.75)
        else: d=cache(k);print(k,d.shape,d.index[0],d.index[-1],'coverage quantiles',d.notna().mean().quantile([.1,.25,.5,.75,.9]).round(2).tolist(),flush=True)
