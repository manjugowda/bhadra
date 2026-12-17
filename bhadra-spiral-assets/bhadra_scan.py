import numpy as np
from scipy.optimize import root
import mpmath as mp
# Direct vectors; two complete-phase samples at even integer boundaries.
N=65536
n=np.arange(1,N+1,dtype=float); l=np.log(n); sign=np.where(n%2==1,1.,-1.)
def endpoint(sigma,t):
    # Last two full turns of the underlying logarithmic rotation.
    k=int(t*np.log(N)/(2*np.pi)); k=max(k,1)
    b=min(N,2*round(np.exp(2*np.pi*k/t)/2)); a=max(2,2*round(np.exp(2*np.pi*(k-1)/t)/2))
    if a>=b: a=b//2//2*2
    v=sign[:b]*np.exp((-sigma-1j*t)*l[:b]); A=np.sum(v[:a]); B=np.sum(v)
    q=np.exp((-sigma-1j*t)*np.log(b/a)); return (B-q*A)/(1-q)
def f(x):
    s,t=x
    if not (0.01<s<0.99 and 1<t<42): return [10+s,10+t]
    z=endpoint(s,t);return [z.real,z.imag]
# coarse scan; candidates by local minima in 2D, then refine both variables
ss=np.arange(.1,1,.1); ts=np.arange(10,40.001,.1)
V=np.array([[abs(endpoint(s,t)) for t in ts] for s in ss]); candidates=[]
for i in range(1,len(ss)-1):
 for j in range(1,len(ts)-1):
  if V[i,j]<=V[i-1:i+2,j-1:j+2].min():
   r=root(f,[ss[i],ts[j]],tol=1e-10)
   if np.linalg.norm(f(r.x))<1e-6 and all(np.linalg.norm(r.x-x)>1e-4 for x in candidates):candidates.append(r.x)
mp.mp.dps=35
for i,(s,t) in enumerate(sorted(candidates,key=lambda x:x[1]),1):
 z=mp.zetazero(i); print(i,format(s,'.12f'),format(t,'.12f'),format(abs(endpoint(s,t)),'.3g'),mp.nstr(z.imag,16),format(abs(t-float(z.imag)),'.3g'))
