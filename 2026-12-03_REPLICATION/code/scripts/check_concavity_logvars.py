"""Numerical check: the internal multiplicative habit problem of Carroll, Overland and Weil (2000) is concave
in the variables x = ln h (state), g = dx/dt (control), K = (rho k + h)/(rho + B) (state), for sigma > 1.

Utility (c / h^gamma)^(1-sigma)/(1-sigma), k' = B k - c, h' = rho (c - h).
With c = e^x (1 + g/rho): utility F(x,g) = exp((1-gamma)(1-sigma) x) (1+g/rho)^(1-sigma)/(1-sigma),
x' = g, K' = B K - e^x, and k >= 0 iff (rho+B) K - e^x >= 0.

Checks: (1) the Hessian of F in (x,g) is negative semidefinite at random points, for sigma > 1 and gamma in [0,1.5];
(2) the same Hessian in the original variables (c,h) is NOT negative semidefinite for gamma < sigma/(sigma-1);
(3) for sigma < 1 the Hessian in (x,g) is not negative semidefinite in general;
(4) path check: for two feasible paths x1, x2 (k >= 0 throughout), the mixture theta x1 + (1-theta) x2 is feasible
    and its value is at least the mixture of the values.
Prints the results; no number from this script is used in the paper.
"""
import numpy as np
rng = np.random.default_rng(0)
rho, B, beta = 0.2, 0.05, 0.02

def hess_xg(x, g, sigma, gamma):
    a = (1 - gamma) * (1 - sigma); m = 1 + g / rho
    F = np.exp(a * x) * m ** (1 - sigma) / (1 - sigma)
    Fxx = a * a * F
    Fxg = a * np.exp(a * x) * m ** (-sigma) / rho
    Fgg = -sigma * np.exp(a * x) * m ** (-sigma - 1) / rho ** 2
    return np.array([[Fxx, Fxg], [Fxg, Fgg]])

def hess_ch(c, h, sigma, gamma):
    p, q = 1 - sigma, -gamma * (1 - sigma)
    U = c ** p * h ** q / (1 - sigma)
    return np.array([[p * (p - 1) * U / c ** 2, p * q * U / (c * h)], [p * q * U / (c * h), q * (q - 1) * U / h ** 2]])

def max_eig(H): return np.linalg.eigvalsh(H).max()

worst = -np.inf; n_bad_ch = 0; n = 0
for _ in range(200000):
    sigma = rng.uniform(1.01, 8); gamma = rng.uniform(0, 1.5)
    x = rng.uniform(-3, 3); g = rng.uniform(-rho * 0.99, 2.0)
    H = hess_xg(x, g, sigma, gamma); scale = np.abs(H).max()
    worst = max(worst, max_eig(H) / scale)
    c, h = np.exp(x) * (1 + g / rho), np.exp(x)
    if gamma < sigma / (sigma - 1):
        n += 1
        if max_eig(hess_ch(c, h, sigma, gamma)) > 1e-12 * np.abs(hess_ch(c, h, sigma, gamma)).max(): n_bad_ch += 1
print("(1) sigma>1: largest eigenvalue of the Hessian in (x,g), relative to its largest entry: %.2e (<= 0 up to rounding means concave)" % worst)
print("(2) sigma>1, gamma < sigma/(sigma-1): share of points where the Hessian in (c,h) has a positive eigenvalue: %.3f" % (n_bad_ch / n))
bad = 0
for _ in range(20000):
    sigma = rng.uniform(0.1, 0.95); gamma = rng.uniform(0, 0.95)
    x = rng.uniform(-3, 3); g = rng.uniform(-rho * 0.99, 2.0)
    H = hess_xg(x, g, sigma, gamma)
    if max_eig(H) > 1e-12 * np.abs(H).max(): bad += 1
print("(3) sigma<1, gamma<1: share of points where the Hessian in (x,g) has a positive eigenvalue: %.3f" % (bad / 20000))

# (4) path check on a grid
T, N = 400.0, 40000; t = np.linspace(0, T, N + 1); dt = t[1] - t[0]
def value_and_feasible(x, K0, sigma, gamma):
    g = np.gradient(x, dt)
    a = (1 - gamma) * (1 - sigma)
    F = np.exp(a * x) * (1 + g / rho) ** (1 - sigma) / (1 - sigma)
    W = np.trapezoid(np.exp(-beta * t) * F, t)
    cum = np.concatenate([[0], np.cumsum(0.5 * (np.exp(-B * t[1:]) * np.exp(x[1:]) + np.exp(-B * t[:-1]) * np.exp(x[:-1])) * dt)])
    K = np.exp(B * t) * (K0 - cum)
    k = ((rho + B) * K - np.exp(x)) / rho
    return W, k.min(), (g > -rho).all()
viol = 0; trials = 0
for _ in range(300):
    sigma = rng.uniform(1.2, 6); gamma = rng.uniform(0, 0.95); x0 = 0.0; K0 = 60.0
    def rand_path():
        gbar = rng.uniform(-0.05, 0.028); amp = rng.uniform(0, 0.04); om = rng.uniform(0.01, 0.2); ph = rng.uniform(0, 6.28)
        g = gbar + amp * np.sin(om * t + ph) * np.exp(-0.01 * t)
        return x0 + np.concatenate([[0], np.cumsum(0.5 * (g[1:] + g[:-1]) * dt)])
    x1, x2 = rand_path(), rand_path()
    W1, k1, ok1 = value_and_feasible(x1, K0, sigma, gamma); W2, k2, ok2 = value_and_feasible(x2, K0, sigma, gamma)
    if k1 < 0 or k2 < 0 or not ok1 or not ok2: continue
    th = rng.uniform(0.1, 0.9); xm = th * x1 + (1 - th) * x2
    Wm, km, okm = value_and_feasible(xm, K0, sigma, gamma); trials += 1
    if km < -1e-9 or not okm or Wm < th * W1 + (1 - th) * W2 - 1e-9 * abs(Wm): viol += 1
print("(4) mixtures of feasible paths: %d trials, %d violations of feasibility or of concavity of the value" % (trials, viol))
