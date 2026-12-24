"""Numerical checks of the statements of the paper.
Tiny sizes only; run: python -X utf8 check.py > check.out"""
import numpy as np
from numpy.polynomial import hermite_e
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.optimize import minimize

rng = np.random.default_rng(2412)


def hermite_points(N):
    """zeros of He_N(sqrt(N) x)"""
    off = np.sqrt(np.arange(1, N) / N)
    return eigh_tridiagonal(np.zeros(N), off, eigvals_only=True)


def lanczos(E):
    """full reorthogonalisation on diag(E) from the uniform vector"""
    N = len(E)
    V = np.zeros((N, N))
    V[0] = 1 / np.sqrt(N)
    a, b = np.zeros(N), np.zeros(N - 1)
    for n in range(N):
        w = E * V[n]
        a[n] = w @ V[n]
        for _ in range(2):
            w -= V[: n + 1].T @ (V[: n + 1] @ w)
        if n < N - 1:
            b[n] = np.linalg.norm(w)
            V[n + 1] = w / b[n]
    return a, b, V


def K_of(E, V, t):
    N = len(E)
    amp = V @ (np.exp(-1j * np.outer(E, t)) / np.sqrt(N))
    return np.arange(N) @ (np.abs(amp) ** 2)


def S_of(E, t):
    N = len(E)
    D = E[:, None] - E[None, :]
    D = D[~np.eye(N, dtype=bool)]
    return np.array([np.sum(4 * np.sin(s * D / 2) ** 2 / D ** 2) for s in np.atleast_1d(t)]) / N ** 2


def force(x):
    d = x[:, None] - x[None, :]
    np.fill_diagonal(d, np.inf)
    return np.sum(1 / d, axis=1)


def invsq(x):
    d = x[:, None] - x[None, :]
    return np.sum(np.triu(1 / (d + np.eye(len(x))) ** 2, 1))


def R_and_dist(E):
    """R from the four numbers, cos^2 of the angle, and |x-x*|^2/|x|^2"""
    E = np.sort(E)
    N = len(E)
    x = E - E.mean()
    F = force(x)
    a, b, V = lanczos(x)
    K2 = 2 * b[0] ** 2
    S2 = 2 * (N - 1) / N
    Kbar = np.arange(N) @ (V ** 2).sum(axis=1) / N
    Sbar = 4 * invsq(x) / N ** 2
    R = (Kbar / Sbar) / (K2 / S2)
    cos2 = (x @ F) ** 2 / (x @ x) / (F @ F)
    xs = np.sqrt(x @ x / (N - 1)) * hermite_points(N)
    dist = np.sum((x - xs) ** 2) / (x @ x)
    return R, cos2, dist


print("== identity: Lanczos data and K = S at Hermite points")
for N in [2, 3, 5, 12, 40, 80]:
    E = hermite_points(N)
    a, b, V = lanczos(E)
    t = np.array([0.3, 1.7, float(N), 2.5 * N, 7.3 * N])
    ref = np.sqrt(1 - np.arange(1, N) / N)
    print(N, "max|a| %.1e  max|b-ref| %.1e  max|K-S|/N %.1e  invsq/(N^2(N-1)/8)-1 %.1e  sum x^2/(N-1)-1 %.1e" % (
        np.abs(a).max(), np.abs(b - ref).max(), np.abs(K_of(E, V, t) - S_of(E, t)).max() / N,
        invsq(E) / (N * N * (N - 1) / 8) - 1, E @ E / (N - 1) - 1))

print("== long-time average of K is (N-1)/2 (direct time average, N=5)")
E = np.sort(rng.normal(size=5))
a, b, V = lanczos(E)
t = rng.uniform(0, 1e7, 400000)
print("time average %.4f  (N-1)/2 = 2" % K_of(E, V, t).mean())

print("== ratio identity R = cos^2 and stability bound dist <= (1-R)/R")
worst_id, worst_ratio, n_viol, count = 0.0, 0.0, 0, 0
for N in [2, 3, 4, 5, 6, 8, 10, 14]:
    H = hermite_points(N)
    for k in range(600):
        if k % 3 == 0:
            E = rng.normal(size=N)
        elif k % 3 == 1:
            E = np.cumsum(rng.exponential(size=N) ** rng.uniform(0.3, 3))
        else:
            E = H + 10 ** rng.uniform(-3, -0.3) * rng.normal(size=N)
        E = np.sort(E)
        if np.diff(E).min() < 1e-3 * np.ptp(E):
            continue
        R, cos2, dist = R_and_dist(E)
        worst_id = max(worst_id, abs(R - cos2))
        bound = (1 - R) / R
        if N >= 3 and bound > 1e-9:
            count += 1
            worst_ratio = max(worst_ratio, dist / bound)
            n_viol += dist > bound * (1 + 1e-7)
print("spectra %d  max|R-cos^2| %.1e  max dist/((1-R)/R) %.4f  violations %d" % (count, worst_id, worst_ratio, n_viol))

print("== largest dist/((1-R)/R) found by optimisation")
for N in [3, 4, 5, 6, 8]:
    best = 0
    for trial in range(12):
        g0 = np.log(rng.exponential(size=N - 1) + 0.05)

        def neg(g):
            E = np.concatenate([[0], np.cumsum(np.exp(np.clip(g, -6, 6)))])
            x = E - E.mean()
            F = force(x)
            R = (x @ F) ** 2 / (x @ x) / (F @ F)
            xs = np.sqrt(x @ x / (N - 1)) * hermite_points(N)
            dist = np.sum((x - xs) ** 2) / (x @ x)
            if 1 - R < 1e-7:
                return 0.0
            return -dist / ((1 - R) / R)

        res = minimize(neg, g0, method="Nelder-Mead", options={"maxiter": 3000, "xatol": 1e-8, "fatol": 1e-10})
        best = max(best, -res.fun)
    print(N, "sup found %.5f   (1/9 = %.5f)" % (best, 1 / 9))

print("== K/S for spectra away from the Hermite points")
for E in [[0, 1, 2, 3], [0, 1, 3, 4], [0, 1, 2, 5], [0, 1, 2, 3, 7]]:
    E = np.array(E, float)
    a, b, V = lanczos(E)
    t = np.array([0.01, 1.0, 3.0])
    print(E.astype(int).tolist(), "K/S at .01,1,3:", np.round(K_of(E, V, t) / S_of(E, t), 4), " R=%.5f" % R_and_dist(E)[0])

print("== limit curve f")
M = 400000
th = (np.arange(M) + 0.5) * np.pi / M
Tq = 2 * np.sin(th)
mu = (2 / np.pi) * np.sin(th) ** 2 * np.pi / M
f = lambda tau: float(np.sum(mu * np.mod(tau, Tq) * (Tq - np.mod(tau, Tq))))
print("mass %.10f" % mu.sum())
for tau in [0.1, 0.2, 0.4, 0.8]:
    print("tau %.1f  (f - 16tau/3pi + tau^2)/tau^5 = %.5f" % (tau, (f(tau) - 16 * tau / (3 * np.pi) + tau ** 2) / tau ** 5))
m = np.arange(1, 4001)
for tau in [10, 30.5, 101, 300.5]:
    asym = 0.5 - 8 * np.sqrt(2) / np.pi ** 3 / np.sqrt(tau) * np.sum(np.cos(np.pi * m * tau + np.pi / 4) / m ** 2.5)
    print("tau %g  f %.6f  asym %.6f  (f-asym)*tau^1.5 %.3f" % (tau, f(tau), asym, (f(tau) - asym) * tau ** 1.5))
for lo, hi, pick in [(0.7, 1.1, max), (1.7, 2.2, min)]:
    v = pick((f(s), s) for s in np.arange(lo, hi, 0.001))
    print("extremum tau %.3f  f %.4f" % (v[1], v[0]))

print("== finite N against f, tau = 0..8 step 0.05")
taus = np.arange(0, 8.0001, 0.05)
fv = np.array([f(s) for s in taus])
for N in [21, 101, 1000]:
    E = hermite_points(N)
    off = np.sqrt(1 - np.arange(1, N) / N)
    w, V = eigh_tridiagonal(np.zeros(N), off)
    c = V[0]
    phi = V @ (c[:, None] * np.exp(-1j * np.outer(w, taus * N)))
    K = np.arange(N) @ (np.abs(phi) ** 2) / N
    print(N, "max|K/N-f| %.4f" % np.abs(K - fv).max())
    np.savetxt("hermite%d.csv" % N, np.c_[taus, K, fv], delimiter=",", header="tau,K_over_N,f", comments="")

print("== linear regime: K(t)/t at t=sqrt(N), 16/(3pi) = %.5f" % (16 / (3 * np.pi)))
for N in [250, 1000, 4000]:
    w, V = eigh_tridiagonal(np.zeros(N), np.sqrt(1 - np.arange(1, N) / N))
    t = np.sqrt(N)
    phi = V @ (V[0] * np.exp(-1j * w * t))
    K = np.arange(N) @ np.abs(phi) ** 2
    print(N, "K/t %.5f  difference %.5f" % (K / t, 16 / (3 * np.pi) - K / t))

print("== chain with N=21 sites, J=1")
N = 21
w, V = eigh_tridiagonal(np.zeros(N), np.sqrt(1 - np.arange(1, N) / N))
ts = np.arange(0, 40, 0.01)
phi = V @ (V[0][:, None] * np.exp(-1j * np.outer(w, ts)))
n = np.arange(N) @ np.abs(phi) ** 2
i = np.argmax((np.diff(n) < 0))
print("first maximum at t %.2f height %.2f" % (ts[i], n[i]))
h = 1e-3
def nbar(t):
    return np.arange(N) @ np.abs(V @ (V[0] * np.exp(-1j * w * t))) ** 2
for t in [3.0, 11.0]:
    p0 = abs(V[0] @ (V[0] * np.exp(-1j * w * t))) ** 2
    print("t %g  second difference %.6f  2(P0-1/N) %.6f" % (t, (nbar(t + h) - 2 * nbar(t) + nbar(t - h)) / h ** 2, 2 * (p0 - 1 / N)))
