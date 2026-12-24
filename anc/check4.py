import numpy as np
def lanczos(E,w):
    N=len(E); Q=np.zeros((N,N)); Q[:,0]=np.sqrt(w)
    a=np.zeros(N); b=np.zeros(N)
    for n in range(N):
        v=E*Q[:,n]; a[n]=Q[:,n]@v; v-=a[n]*Q[:,n]
        if n: v-=b[n]*Q[:,n-1]
        for _ in range(2): v-=Q[:,:n+1]@(Q[:,:n+1].T@v)
        if n<N-1: b[n+1]=np.linalg.norm(v); Q[:,n+1]=v/b[n+1]
    return a,b,Q
E=np.array([-1.,0,1])
def resid(w):
    a,b,Q=lanczos(E,w); nm=Q@np.diag(np.arange(3.))@Q.T     # <p|n|q>
    c=-nm[0,2]*4/(2*np.sqrt(w[0]*w[2]))
    B=lambda p,q: np.sqrt(w[p]*w[q])*nm[p,q]+2*c*w[p]*w[q]/(E[p]-E[q])**2
    return B(0,1)+B(1,2), c
from scipy.optimize import brentq
for w1 in (0.15,0.25,0.3,1/3,0.38,0.45):
    g=np.linspace(0.01,1-w1-0.01,400); r=[resid(np.array([w1,1-w1-x,x]))[0] for x in g]
    for i in range(len(g)-1):
        if r[i]*r[i+1]<0:
            x=brentq(lambda x:resid(np.array([w1,1-w1-x,x]))[0],g[i],g[i+1],xtol=1e-14)
            w=np.array([w1,1-w1-x,x]); c=resid(w)[1]
            a,b,Q=lanczos(E,w); t=np.linspace(0.1,7,50)
            phi=Q.T@(np.sqrt(w)[:,None]*np.exp(-1j*np.outer(E,t))); k=(np.arange(3)[:,None]*abs(phi)**2).sum(0)
            s=sum(w[p]*w[q]*4*np.sin((E[p]-E[q])*t/2)**2/(E[p]-E[q])**2 for p in range(3) for q in range(3) if p!=q)
            print('w=',np.round(w,6),'c=%.6f max|K-cS|=%.1e'%(c,np.abs(k-c*s).max()))
    if not any(r[i]*r[i+1]<0 for i in range(len(g)-1)): print('w1=%.3f no sign change'%w1, 'range', min(r), max(r))
