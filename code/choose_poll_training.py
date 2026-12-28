"""Choice of the training procedure for the examples from the polls of the gateway in the validation period.  usage: choose_poll_training.py [dataset ...]
Compares the replies to random polls with all replies, each with a fixed number of steps and with the most recent 15% of the examples held out."""
from run_more import *
if __name__=='__main__':
    for ds in sys.argv[1:] or ('city','air'):
        net=Net(ds,0);B=max(1,round(.1*net.N));O,h,rnd=polled_log(net,60,net.nv,B,5);tv=net.nv;nv=min(1000,net.n1-net.nv-1);sub={k:v[rnd] for k,v in O.items()};ev=lambda m:round(100*run(net,Memory(m),B,tv,nv)['miss'],2)
        print(ds,{'no memory model':ev(None),'random polls':ev(fit_memory(sub,0,3000)),'all polls':ev(fit_memory(O,0,3000)),'random polls, held out':ev(fit_held_out(sub,h[rnd],0)),'all polls, held out':ev(fit_held_out(O,h,0))},flush=True)
