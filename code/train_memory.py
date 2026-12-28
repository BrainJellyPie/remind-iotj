"""Trains the memory model of REMIND for each network and random subset of sensors on the archive of complete readings.  usage: train_memory.py <seed> <dataset ...>"""
import sys,os,time,torch,numpy as np
from env import *;from policies import *
os.makedirs(MD,exist_ok=True);DS=('air','meter','road','city','snow','soil','home','plant')
def mixB(net): b=[max(1,round(x*net.N)) for x in (.05,.1,.2)];return [b[1],b[0],b[2],b[0],b[2],b[1]]
def save(m,p): torch.save(dict(sd=m.state_dict(),N=m.e.num_embeddings,d=m.m.numel(),h=m.f[0].out_features,no=m.f[-1].out_features,kind=m.kind,emb=m.emb),p)
def load(p): z=torch.load(p,weights_only=True);m=Enc(z['N'],z['d'],z['no'],z['kind'],h=z['h'],emb=z['emb']);m.load_state_dict(z['sd']);return m.eval()
if __name__=='__main__':
    for a in sys.argv[2:]:
        ds,seed=a,int(sys.argv[1]);f=f'{MD}/mem_{ds}_{seed}.pt'
        if os.path.exists(f): continue
        net=Net(ds,seed);save(train_memory(net,mixB(net),seed),f);print('memory model',ds,seed,flush=True)
