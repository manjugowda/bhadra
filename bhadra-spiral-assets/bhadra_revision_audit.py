import numpy as np
import mpmath as mp
from scipy.optimize import root
mp.mp.dps=32
points=[(.499999984566,14.134725733521),(.500000162848,21.022039953438),(.499999754550,25.010857911578),(.500000003831,30.424876589424),(.500000034194,32.935061971528),(.500000577196,37.586178412713),(.499999990883,98.831194212192),(.499999996443,999.791571639464),(.500000163185,99999.700948384880)]
for a,b in points:
 s=mp.mpc(str(a),str(b)); print('eta',b,mp.nstr(abs(mp.altzeta(s)),8),flush=True)
k=(mp.sqrt(10-2*mp.sqrt(5))-2)/(mp.sqrt(5)-1)
def dh(s): return 5**(-s)*sum(w*mp.zeta(s,mp.mpf(j)/5) for j,w in enumerate([1,k,-k,-1],1))
for a in [.19,.81]:
 z=mp.findroot(dh,mp.mpc(a,85.7)); print('DH',mp.nstr(z,25),mp.nstr(abs(dh(z)),5),flush=True)
N=65536; n=np.arange(1,N+1); l=np.log(n); sign=np.where(n%2,1.,-1.)
for i in range(1,7):
 s0=complex(mp.zetazero(i)); t=s0.imag
 v=sign*np.exp(-s0*l); p=np.cumsum(v)
 def end(a,b,s):
  q=np.exp(-s*np.log(b/a)); return (p[b-1]-q*p[a-1])/(1-q)
 b=2*round(np.exp(2*np.pi*int(t*np.log(N)/(2*np.pi))/t)/2)
 a=2*round(b*np.exp(-2*np.pi/t)/2); h=2*round(b*np.exp(-np.pi/t)/2)
 e=end(a,b,s0); e2=end(h,b,s0)
 cor=s0/4*(np.exp(-s0*np.log(b))/b-np.exp(-s0*np.log(b/a))*np.exp(-s0*np.log(a))/a)/(1-np.exp(-s0*np.log(b/a)))
 print('error',i,a,b,abs(e),abs(e2),abs(e-cor),flush=True)

# High-height solver: recenter the rotational coordinate.
center=100000; b=4194304; turns=round(center*np.log(2)/(2*np.pi)); a=2*round(b*np.exp(-2*np.pi*turns/center)/2)
n=np.arange(1,b+1,dtype=float); l=np.log(n); sign=np.ones(b);sign[1::2]=-1

def ep(s,t):
 v=sign*np.exp((-s-1j*t)*l); A=np.sum(v[:a]); B=np.sum(v); q=np.exp((-s-1j*t)*np.log(b/a)); return (B-q*A)/(1-q)
def f(v):
 c=ep(v[0],center+v[1]);return [c.real,c.imag]
x=[.500000163185,99999.70094838488-center];print('before',x,abs(ep(x[0],center+x[1])),flush=True)
r=root(f,x,tol=1e-11);s=r.x[0];t=center+r.x[1]; print('after',r.success,r.nfev,format(s,'.15g'),format(t,'.17g'),abs(ep(s,t)),flush=True);mp.mp.dps=30;print('eta',mp.nstr(abs(mp.altzeta(mp.mpc(str(s),str(t)))),10),flush=True)
