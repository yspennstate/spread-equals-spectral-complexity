import numpy as np
from numpy.polynomial.hermite import hermgauss
rng=np.random.default_rng(3)
def F(x):
    D=x[:,None]-x[None,:]; np.fill_diagonal(D,np.inf); return (1/D).sum(1)
for N in (3,4,5,8,20,40):
    xs=np.sort(hermgauss(N)[0])            # zeros of physicists' H_N, a=1
    D=xs[:,None]-xs[None,:]; np.fill_diagonal(D,np.inf)
    L=-1/D**2; L[np.diag_indices(N)]=(1/D**2).sum(1)
    H=np.eye(N)+L
    w,V=np.linalg.eigh(H)
    e1=np.abs(w-np.arange(1,N+1)).max()
    norm=np.abs(xs@xs-N*(N-1)/2)
    v=V[:,2]; vals=[]
    for eps in (1e-2,1e-3,1e-4):
        x=xs+eps*v; x*=np.linalg.norm(xs)/np.linalg.norm(x)
        q=(x@x)/(F(x)@F(x)); R=(x@F(x))**2/(x@x)/(F(x)@F(x))
        vals.append(np.sum((x-xs)**2)/(x@x)/((1-R)/R))
    print(N,'eig err %.1e  |x*|^2 err %.1e  F(x*)-x* %.1e  ratio along v3:'%(e1,norm,np.abs(F(xs)-xs).max()),['%.6f'%t for t in vals])
print('1/9 = %.6f'%(1/9))
