import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
here=os.path.dirname(os.path.abspath(__file__)); num=here
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':10,'axes.linewidth':0.7})

def load(N): return np.genfromtxt(os.path.join(num,'hermite%d.csv'%N),delimiter=',',skip_header=1)

# figure 1: K(tau N)/N and the limit curve
fig,ax=plt.subplots(figsize=(6.0,3.0))
d21,d101=load(21),load(101)
ax.plot(d101[:,0],d101[:,2],color='black',lw=1.4,label=r'$f(\tau)$')
ax.plot(d21[:,0],d21[:,1],'o',ms=2.6,color='#c44e52',label=r'$N=21$')
ax.plot(d101[::2,0],d101[::2,1],'s',ms=2.2,mfc='none',mew=0.7,color='#4c72b0',label=r'$N=101$')
ax.axhline(0.5,color='0.6',lw=0.7,ls='--')
ax.set_xlabel(r'$\tau=t/N$'); ax.set_ylabel(r'$K(\tau N)/N$')
ax.set_xlim(0,8); ax.set_ylim(0,0.8)
ax.legend(frameon=False,loc='lower right',ncol=3)
fig.tight_layout(); fig.savefig(os.path.join(here,'..','fig','curve.pdf')); plt.close(fig)

# figure 2: stability
rng=np.random.default_rng(11)
def F(x):
    D=x[:,None]-x[None,:]; np.fill_diagonal(D,np.inf); return (1/D).sum(1)
def point(x):
    x=np.sort(x); x=x-x.mean(); N=len(x)
    a=N*(N-1)/2/(x@x); x=x*np.sqrt(a)                      # now |x|^2 = N(N-1)/2
    xs=np.sort(np.polynomial.hermite.hermgauss(N)[0])
    q=np.sum((F(x)-x)**2)/(x@x); d=np.sum((x-xs)**2)/(x@x)
    return q,d
fig,ax=plt.subplots(figsize=(6.0,3.4))
cols={4:'#4c72b0',8:'#c44e52',16:'#55a868'}
for N,c in cols.items():
    xs=np.sort(np.polynomial.hermite.hermgauss(N)[0]); pts=[]
    for _ in range(700):
        eps=10**rng.uniform(-3,0)
        h=rng.standard_normal(N)
        x=xs+eps*h*np.min(np.diff(xs))
        if np.min(np.diff(np.sort(x)))<1e-9: continue
        pts.append(point(x))
    for _ in range(150):
        pts.append(point(rng.uniform(-1,1,N)))
    p=np.array(pts); p=p[p[:,0]>1e-7]
    ax.loglog(p[:,0],p[:,1],'.',ms=2.5,color=c,label=r'$N=%d$'%N,alpha=0.8)
q=np.logspace(-7,3,50)
ax.loglog(q,q,color='black',lw=1.0,label=r'$\delta=q$')
ax.loglog(q,q/9,color='black',lw=1.0,ls='--',label=r'$\delta=q/9$')
ax.set_xlim(1e-6,1e2); ax.set_ylim(1e-8,5)
ax.set_xlabel(r'$q=(1-R)/R$'); ax.set_ylabel(r'$\delta$')
ax.legend(frameon=False,loc='lower right',ncol=2,markerscale=2.5)
fig.tight_layout(); fig.savefig(os.path.join(here,'..','fig','stability.pdf')); plt.close(fig)
