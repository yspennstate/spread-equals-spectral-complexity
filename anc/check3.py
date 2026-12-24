import numpy as np
from scipy.special import roots_genlaguerre
def lanczos(E,w):
    N=len(E); Q=np.zeros((N,N)); Q[:,0]=np.sqrt(w); a=np.zeros(N); b=np.zeros(N)
    for n in range(N):
        v=E*Q[:,n]; a[n]=Q[:,n]@v; v-=a[n]*Q[:,n]
        if n: v-=b[n]*Q[:,n-1]
        for _ in range(2): v-=Q[:,:n+1]@(Q[:,:n+1].T@v)
        if n<N-1: b[n+1]=np.linalg.norm(v); Q[:,n+1]=v/b[n+1]
    return a,b,Q
def K(E,w,Q,t):
    phi=Q.T@(np.sqrt(w)[:,None]*np.exp(-1j*np.outer(E,t)))
    return (np.arange(len(E))[:,None]*np.abs(phi)**2).sum(0)
def S(E,w,t):
    D=E[:,None]-E[None,:]; np.fill_diagonal(D,np.inf)
    return np.array([np.sum(np.outer(w,w)*np.where(np.isinf(D),0,4*np.sin(np.where(np.isinf(D),0,D)*s/2)**2/D**2)) for s in t])
print('Laguerre zeros, weights x/sum x, c = N(N+g)')
for N in (2,3,5,8,14):
    for g in (-0.7,0.0,0.5,3.0,20.0):
        x=roots_genlaguerre(N,g)[0]; w=x/x.sum()
        a,b,Q=lanczos(x,w)
        n=np.arange(N)
        ea=np.abs(a-(2*(N-1-n)+g+1)).max(); eb=np.abs(b[1:]**2-(N-n[1:])*(N+g-n[1:])).max() if N>1 else 0
        t=np.linspace(0.01,30,300)/np.sqrt(N*(N+g))
        k=K(x,w,Q,t); s=N*(N+g)*S(x,w,t)
        print(N,g,'sum x err %.0e  w err: a %.1e b2 %.1e  max|K-cS| %.1e (max K %.2f)'%(abs(x.sum()-N*(N+g)),ea,eb,np.abs(k-s).max(),k.max()))
# smallest separation of differences (non-resonance)
for N in (4,8):
    x=roots_genlaguerre(N,0.5)[0]; d=np.sort([x[j]-x[i] for i in range(N) for j in range(i+1,N)])
    print('N=%d g=0.5 min gap between differences %.3g'%(N,np.diff(d).min()))
# controls: other weights on the same levels, and thermal weights
x=roots_genlaguerre(5,0.5)[0]; t=np.linspace(0.01,3,100)
for name,w in (('uniform',np.ones(5)/5),('x^2',x**2/np.sum(x**2)),('thermal',np.exp(-0.3*x)/np.exp(-0.3*x).sum())):
    a,b,Q=lanczos(x,w); k=K(x,w,Q,t); s=S(x,w,t); r=k/s
    print('control',name,'K/S ranges over %.4f .. %.4f'%(r.min(),r.max()))
