"""Downloads the eight public archives into data/raw (about 5 GB).  usage: download.py [name ...]"""
import os,sys,requests
from env import RAW
UCI='https://archive.ics.uci.edu/static/public/'
FILES={'bj':('bj.zip',UCI+'501/beijing+multi+site+air+quality+data.zip'),'elec':('elec.zip',UCI+'321/electricityloaddiagrams20112014.zip')}      # Air, Meters
ZENODO={'city':(8114905,'','nsunet.zip'),'snow':(4965459,'','arho.zip'),'home':(14243471,'periodic','smarthome.zip'),'traffic':(4656132,'','traffic_hourly.zip'),'plant':(3887306,'','bdg2.zip'),'soil':(24777775,'SoilMoisture_10min.csv',None)}      # record, part of the file name, local name
def get(name,url):
    p=f'{RAW}/{name}'
    if os.path.exists(p): return print('present',name)
    with requests.get(url,stream=True,timeout=120) as r:
        r.raise_for_status()
        with open(p+'.part','wb') as f:
            for c in r.iter_content(1<<20): f.write(c)
    os.rename(p+'.part',p);print('saved',name,flush=True)
if __name__=='__main__':
    os.makedirs(RAW,exist_ok=True)
    for k in sys.argv[1:] or [*FILES,*ZENODO]:
        if k in FILES: get(*FILES[k]);continue
        rec,part,name=ZENODO[k];q=requests.get(f'https://zenodo.org/api/records/{rec}',timeout=60);q.raise_for_status();L=[(f['key'],f['links']['self']) for f in q.json()['files'] if part in f['key']]
        if name: get(name,L[0][1])
        else: [get('gcef_'+a,u) for a,u in L]
