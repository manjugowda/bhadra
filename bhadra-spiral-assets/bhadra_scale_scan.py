import numpy as np
from scipy.optimize import root
import mpmath as mp

def instrument(center,N):
    b=N//2*2
    turns=max(1,round(center*np.log(2)/(2*np.pi)))
    a=2*round(b*np.exp(-2*np.pi*turns/center)/2)
    n=np.arange(1,b+1,dtype=float); l=np.log(n); sign=np.ones(b); sign[1::2]=-1
    def endpoint(s,t):
        v=sign*np.exp((-s-1j*t)*l)
        A=np.sum(v[:a]); B=np.sum(v)
        q=np.exp((-s-1j*t)*np.log(b/a))
        return (B-q*A)/(1-q)
    return endpoint,a,b,turns

def solve(ep,x):
    def f(v):
        s,t=v
        if not 0.02<s<0.98: return [10+s,10+s]
        c=ep(s,t); return [c.real,c.imag]
    r=root(f,x,tol=1e-10)
    return r.x,np.linalg.norm(f(r.x))

results=[]
for center in (100,1000,100000):
    ep,a,b,k=instrument(center,65536 if center<100000 else 131072)
    ts=np.linspace(center-2,center+2,81); ss=np.arange(.2,.81,.2)
    V=np.array([[abs(ep(s,t)) for t in ts] for s in ss]); candidates=[]
    for i in range(len(ss)):
        for j in range(1,len(ts)-1):
            if V[i,j]<=V[max(0,i-1):i+2,j-1:j+2].min():
                x,r=solve(ep,[ss[i],ts[j]])
                if r<1e-6 and abs(x[1]-center)<=2 and all(np.linalg.norm(x-y)>1e-4 for y in candidates): candidates.append(x)
    if not candidates: print('No candidates',center,flush=True);continue
    x=min(candidates,key=lambda x:abs(x[1]-center));print('coarse',center,x,flush=True)
    for N in ([262144,1048576] if center<100000 else [1048576,4194304]):
        ep,a,b,k=instrument(center,N); x,r=solve(ep,x);print('refined',center,N,a,k,repr(x[0]),repr(x[1]),r,flush=True)
    results.append((center,*x,r,N,a,k))
# Only after all candidates located, compare using zeta.
mp.mp.dps=35
for center,s,t,r,N,a,k in results:
    if center >= 100000:
        with mp.workdps(20):
            h=mp.findroot(mp.siegelz,(mp.mpf(t),mp.mpf(t)+mp.mpf('.00001')),tol=mp.mpf('1e-18'))
        z=mp.mpc(mp.mpf('.5'),h)
    else:
        z=mp.findroot(mp.zeta,(mp.mpc(s,t),mp.mpc(s,t+.001)),tol=mp.mpf('1e-30'))
    print('RESULT',center,format(s,'.12f'),format(t,'.12f'),format(r,'.3g'),mp.nstr(z.imag,18),mp.nstr(z.real,15),format(abs(t-float(z.imag)),'.3g'),N,a,k,flush=True)
