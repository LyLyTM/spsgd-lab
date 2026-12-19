"""Toy simulation of SP-SGD (arXiv:2612.28818).

SP-SGD keeps a constant step size eta = (1-gamma)/L and instead shrinks the
gradient-estimate variance: the tolerance tau_{k+1} of the next oracle call is
fixed *before* its samples are drawn, from the previous estimate only,

    tau_{k+1} = gamma/(1+gamma) * (||G_k||^2 + tau_k),
    B_k       = ceil(sigma2_hat / tau_k)          (mini-batch realization)

so every estimate is conditionally unbiased given the past.  The contrast
class is in-step adaptive batching, which enlarges the sample at the current
iterate until a test on the sample itself passes; Proposition 1 of the paper
shows such a rule cannot guarantee the relative variance bound
E||G-mu||^2 <= gamma||mu||^2 and that its bias is -Cov(N, G_N)/E[N].

Everything here is pure Python with exact ground truth:

* diagonal quadratics (exact gradient / suboptimality, PL constant mu,
  smoothness L, condition number kappa = L/mu);
* a controlled oracle G = grad + Gaussian noise with total variance
  sigma2/B (the exact distribution of a mini-batch mean under Gaussian
  per-sample noise; B is counted, not drawn sample by sample);
* scalar mean estimation with per-sample draws, for the in-step bias and
  variance-floor experiments;
* finite-sum logistic / interpolation regression with the exact per-sample
  gradient covariance (Cholesky), so the true variance sigma2(x) is known
  at every iterate and can decay (interpolation) or stay large (logistic).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


# --------------------------------------------------------------------------
# small vector helpers
# --------------------------------------------------------------------------

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm2(a):
    return sum(x * x for x in a)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


# --------------------------------------------------------------------------
# diagonal quadratic  f(x) = 1/2 sum_i lam_i x_i^2   (optimum at 0)
# --------------------------------------------------------------------------

class Quadratic:
    def __init__(self, d=20, kappa=50.0, L=1.0):
        self.d = d
        self.L = L
        self.mu = L / kappa
        self.kappa = kappa
        if d == 1:
            self.lam = [L]
        else:
            lo, hi = math.log(self.mu), math.log(L)
            self.lam = [math.exp(lo + (hi - lo) * i / (d - 1)) for i in range(d)]

    def grad(self, x):
        return [l * xi for l, xi in zip(self.lam, x)]

    def subopt(self, x):
        return 0.5 * sum(l * xi * xi for l, xi in zip(self.lam, x))

    def x0(self):
        # scale so the initial suboptimality is ~1 regardless of kappa/d
        x = [1.0] * self.d
        s = math.sqrt(1.0 / self.subopt(x))
        return [s * xi for xi in x]


@dataclass
class Run:
    method: str
    subopt: float = float("inf")
    grad2: float = float("inf")
    updates: int = 0
    samples: int = 0
    tau: float = float("nan")
    reached: bool = False          # subopt <= target (if a target was given)
    history: list = field(default_factory=list)  # (updates, samples, subopt)


def _noise(rng, d, total_var, heavy_df=None):
    """Gaussian vector with E||noise||^2 = total_var (isotropic).

    With heavy_df set, a multivariate-t style scale mixture with the same
    total variance (df>2): one shared chi-square scale per batch.
    """
    if total_var <= 0.0:
        return [0.0] * d
    sd = math.sqrt(total_var / d)
    if heavy_df is not None:
        # Var(t_df) = df/(df-2); rescale to keep total variance fixed
        chi2 = 2.0 * rng.gammavariate(heavy_df / 2.0, 1.0)
        scale = math.sqrt((heavy_df - 2.0) / max(chi2, 1e-12))
        sd *= scale
    return [rng.gauss(0.0, sd) for _ in range(d)]


# --------------------------------------------------------------------------
# optimizers on the quadratic
# --------------------------------------------------------------------------

def run_sp_sgd(prob, rng, gamma=0.1, sigma2=1.0, sigma2_hat=None,
               tau0=None, step_mult=1.0, sample_budget=2_000_000,
               target=None, batch_cap=None, heavy_df=None,
               stop_eps=None, stop_rule="T", max_updates=200_000,
               sigma2_fn=None, adaptive_sigma=False, momentum=0.0,
               record=False):
    """SP-SGD exactly as Algorithm 3.1 of the paper.

    sigma2_fn(x) -> true per-sample variance at x (default constant sigma2).
    adaptive_sigma: re-estimate sigma2_hat from the previous batch's exact
    variance sigma2_fn(x_{k-1}) (the Appendix D.5 idea, idealized); the
    batch size is still fixed before the samples are drawn.
    stop_eps: stop when tau_{k+1} <= eps (rule "T") or <= eps/(k+1)^2
    (rule "Tbar"), the two rules of Theorem 10.
    """
    if sigma2_hat is None:
        sigma2_hat = sigma2
    x = prob.x0()
    g = prob.grad(x)
    tau = norm2(g) if tau0 is None else tau0
    eta = step_mult * (1.0 - gamma) / prob.L
    vel = [0.0] * prob.d
    run = Run("sp_sgd")
    prev_sigma2 = sigma2_hat
    while run.samples < sample_budget and run.updates < max_updates:
        s2_hat = prev_sigma2 if adaptive_sigma else sigma2_hat
        B = max(1, math.ceil(s2_hat / max(tau, 1e-300))) if s2_hat > 0 else 1
        if batch_cap is not None:
            B = min(B, batch_cap)
        if run.samples + B > sample_budget and run.updates > 0:
            break
        true_s2 = sigma2_fn(x) if sigma2_fn is not None else sigma2
        noise = _noise(rng, prob.d, true_s2 / B, heavy_df)
        G = [gi + ni for gi, ni in zip(g, noise)]
        if momentum:
            vel = [momentum * v + gi for v, gi in zip(vel, G)]
            step_vec = vel
        else:
            step_vec = G
        x = [xi - eta * si for xi, si in zip(x, step_vec)]
        run.updates += 1
        run.samples += B
        prev_sigma2 = true_s2
        tau_next = gamma / (1.0 + gamma) * (norm2(G) + tau)
        g = prob.grad(x)
        if record:
            run.history.append((run.updates, run.samples, prob.subopt(x)))
        if target is not None and prob.subopt(x) <= target:
            tau = tau_next
            run.reached = True
            break
        if norm2(g) <= 1e-18:
            tau = tau_next
            run.reached = True
            break
        if stop_eps is not None:
            thr = stop_eps if stop_rule == "T" else stop_eps / (run.updates ** 2)
            if tau_next <= thr:
                tau = tau_next
                run.reached = True
                break
        tau = tau_next
    run.subopt = prob.subopt(x)
    run.grad2 = norm2(g)
    run.tau = tau
    return run


def run_sgd(prob, rng, sigma2=1.0, batch=1, step=None, schedule="fixed",
            sample_budget=2_000_000, target=None, heavy_df=None,
            max_updates=2_000_000, sigma2_fn=None, record=False):
    """Plain SGD baselines.

    schedule="fixed":    constant step (default 1/L), constant batch.
    schedule="diminish": eta_k = 1/(mu*(k+kappa)) -- tuned with knowledge
                         of the PL constant mu (an oracle advantage SP-SGD
                         does not use), batch fixed.
    schedule="sqrt":     eta_k = (1/L)/sqrt(1+k/kappa).
    """
    x = prob.x0()
    run = Run(f"sgd_{schedule}")
    k = 0
    while run.samples < sample_budget and k < max_updates:
        if run.samples + batch > sample_budget and k > 0:
            break
        if schedule == "fixed":
            eta = step if step is not None else 1.0 / prob.L
        elif schedule == "diminish":
            eta = 1.0 / (prob.mu * (k + prob.kappa))
        elif schedule == "sqrt":
            eta = (1.0 / prob.L) / math.sqrt(1.0 + k / prob.kappa)
        else:
            raise ValueError(schedule)
        g = prob.grad(x)
        true_s2 = sigma2_fn(x) if sigma2_fn is not None else sigma2
        noise = _noise(rng, prob.d, true_s2 / batch, heavy_df)
        x = [xi - eta * (gi + ni) for xi, gi, ni in zip(x, g, noise)]
        k += 1
        run.updates += 1
        run.samples += batch
        if record:
            run.history.append((run.updates, run.samples, prob.subopt(x)))
        if target is not None and prob.subopt(x) <= target:
            run.reached = True
            break
    run.subopt = prob.subopt(x)
    run.grad2 = norm2(prob.grad(x))
    return run


def run_scheduled_batch(prob, rng, sigma2=1.0, gamma=0.1, growth=None,
                        sample_budget=2_000_000, target=None,
                        max_updates=200_000, record=False):
    """Prescribed geometrically growing batch, constant step (1-gamma)/L.

    growth = per-update batch multiplier.  The matched rate tracks the
    deterministic gradient decay: ||g||^2 shrinks roughly like
    (1-(1-gamma)/kappa)^{2k}, so B must grow like its inverse.  A schedule
    fixed in advance cannot know kappa -- that mismatch is the point.
    """
    if growth is None:
        growth = 1.0 / (1.0 - (1.0 - gamma) / prob.kappa) ** 2
    x = prob.x0()
    g0 = norm2(prob.grad(x))
    B0 = max(1.0, sigma2 / (gamma / (1.0 - gamma) * g0))
    eta = (1.0 - gamma) / prob.L
    run = Run("scheduled_batch")
    k = 0
    while run.samples < sample_budget and k < max_updates:
        B = max(1, math.ceil(B0 * growth ** k))
        if run.samples + B > sample_budget and k > 0:
            break
        g = prob.grad(x)
        noise = _noise(rng, prob.d, sigma2 / B)
        x = [xi - eta * (gi + ni) for xi, gi, ni in zip(x, g, noise)]
        k += 1
        run.updates += 1
        run.samples += B
        if record:
            run.history.append((run.updates, run.samples, prob.subopt(x)))
        if target is not None and prob.subopt(x) <= target:
            run.reached = True
            break
    run.subopt = prob.subopt(x)
    run.grad2 = norm2(prob.grad(x))
    return run


def run_oracle_relative(prob, rng, sigma2=1.0, gamma=0.1,
                        sample_budget=2_000_000, target=None,
                        max_updates=200_000):
    """The unimplementable exact relative-variance test (1):
    B = ceil(sigma2 / (gamma ||grad||^2)) using the TRUE gradient.
    This is what in-step analyses assume and Proposition 1 rules out."""
    x = prob.x0()
    eta = (1.0 - gamma) / prob.L
    run = Run("oracle_relative")
    while run.samples < sample_budget and run.updates < max_updates:
        g = prob.grad(x)
        B = max(1, math.ceil(sigma2 / (gamma * max(norm2(g), 1e-300))))
        if run.samples + B > sample_budget and run.updates > 0:
            break
        noise = _noise(rng, prob.d, sigma2 / B)
        x = [xi - eta * (gi + ni) for xi, gi, ni in zip(x, g, noise)]
        run.updates += 1
        run.samples += B
        if target is not None and prob.subopt(x) <= target:
            run.reached = True
            break
    run.subopt = prob.subopt(x)
    run.grad2 = norm2(prob.grad(x))
    return run


def run_instep(prob, rng, sigma2=1.0, gamma=0.1, step=None,
               sample_budget=2_000_000, target=None, max_updates=200_000,
               start_batch=4, batch_cap=10_000_000):
    """In-step norm test: at the current iterate, double the batch (reusing
    samples) until sigma2/B <= gamma ||G||^2 with the *observed* G.
    The stopping time depends on the sample itself -> selection bias and a
    variance floor near stationarity (Proposition 1)."""
    x = prob.x0()
    eta = step if step is not None else (1.0 - gamma) / prob.L
    run = Run("instep_norm_test")
    while run.samples < sample_budget and run.updates < max_updates:
        g = prob.grad(x)
        B = 0
        noise_sum = [0.0] * prob.d   # sum of per-sample noises
        add = start_batch
        while True:
            # add `add` fresh samples: sum-noise variance sigma2*add
            inc = _noise(rng, prob.d, sigma2 * add)
            noise_sum = [s + i for s, i in zip(noise_sum, inc)]
            B += add
            G = [gi + s / B for gi, s in zip(g, noise_sum)]
            if sigma2 / B <= gamma * norm2(G) or B >= batch_cap:
                break
            add = B  # double
        if run.samples + B > sample_budget and run.updates > 0:
            break
        x = [xi - eta * gi for xi, gi in zip(x, G)]
        run.updates += 1
        run.samples += B
        if target is not None and prob.subopt(x) <= target:
            run.reached = True
            break
    run.subopt = prob.subopt(x)
    run.grad2 = norm2(prob.grad(x))
    return run


# --------------------------------------------------------------------------
# scalar mean estimation: the in-step bias / variance floor in isolation
# --------------------------------------------------------------------------

def estimate_mean_instep(rng, mu, sigma=1.0, gamma=0.1, start=4,
                         cap=1_000_000, known_sigma=True):
    """Double the sample until the norm test passes on the sample itself.

    known_sigma=True:  stop when sigma^2/N <= gamma * mean^2.
    known_sigma=False: stop when s^2/N <= gamma * mean^2 (empirical var).
    Returns (estimate, N)."""
    n = 0
    s = 0.0
    s2 = 0.0
    add = start
    while True:
        if known_sigma:
            # exact distribution of the block sum; no per-sample loop
            s += rng.gauss(add * mu, sigma * math.sqrt(add))
            n += add
        else:
            for _ in range(add):
                y = rng.gauss(mu, sigma)
                s += y
                s2 += y * y
                n += 1
        m = s / n
        if known_sigma:
            var_mean = sigma * sigma / n
        else:
            var_mean = max(s2 / n - m * m, 0.0) / max(n - 1, 1)
        if var_mean <= gamma * m * m or n >= cap:
            return m, n
        add = n


def estimate_mean_fixed(rng, mu, n, sigma=1.0):
    return rng.gauss(mu, sigma / math.sqrt(n)), n


def scalar_bias_experiment(mu, trials=4000, gamma=0.1, seed=0,
                           known_sigma=True, cap=65536):
    """Bias, sd, E[N], and the Proposition 1 identity check
    bias = -Cov(N, G_N)/E[N] for the in-step rule, plus a fixed-N rule
    matched to the same E[N] (rounded) for contrast.  `cap` is the sample
    ceiling every practical implementation has; near mu=0 the uncapped
    rule has a heavy-tailed N, which is itself the variance-floor story."""
    rng = random.Random(seed)
    ests, ns = [], []
    for _ in range(trials):
        m, n = estimate_mean_instep(rng, mu, gamma=gamma, cap=cap,
                                    known_sigma=known_sigma)
        ests.append(m)
        ns.append(n)
    e_n = mean(ns)
    e_g = mean(ests)
    cov = mean([n * g for n, g in zip(ns, ests)]) - e_n * e_g
    sd = math.sqrt(mean([(g - e_g) ** 2 for g in ests]))
    n_fixed = max(1, round(e_n))
    rng2 = random.Random(seed + 1)
    fixed = [estimate_mean_fixed(rng2, mu, n_fixed)[0] for _ in range(trials)]
    return {
        "mu": mu, "bias": e_g - mu, "sd": sd, "e_n": e_n,
        "identity_bias": -cov / e_n,
        "rel_var": mean([(g - mu) ** 2 for g in ests]) / (mu * mu) if mu else float("inf"),
        "fixed_bias": mean(fixed) - mu,
        "fixed_sd": math.sqrt(mean([(g - mean(fixed)) ** 2 for g in fixed])),
        "n_fixed": n_fixed,
        "cap_hit": mean([1.0 if n >= cap else 0.0 for n in ns]),
        "median_n": median(ns),
    }


# --------------------------------------------------------------------------
# tolerance at a fixed state (Proposition 19)
# --------------------------------------------------------------------------

def tau_fixed_point(gamma, grad2, alpha=1.0):
    """E[tau] fixed point when oracle variance = alpha*tau:
    tau* = gamma*||grad||^2 / (1 - alpha*gamma), needs alpha*gamma < 1."""
    if alpha * gamma >= 1.0:
        return float("inf")
    return gamma * grad2 / (1.0 - alpha * gamma)


def tau_expected_path(gamma, grad2, tau0, steps, alpha=1.0):
    """Exact E[tau_k] recursion: E[tau'] = gamma/(1+gamma) *
    (grad2 + alpha*tau + tau)."""
    out = [tau0]
    tau = tau0
    for _ in range(steps):
        tau = gamma / (1.0 + gamma) * (grad2 + (1.0 + alpha) * tau)
        out.append(tau)
    return out


def tau_simulated_path(rng, gamma, grad2, tau0, steps, alpha=1.0, d=20):
    """One simulated path: G = grad + noise, ||grad||^2 = grad2,
    noise total variance alpha*tau (batch rounding ignored)."""
    tau = tau0
    out = [tau]
    gnorm = math.sqrt(grad2)
    for _ in range(steps):
        noise = _noise(rng, d, alpha * tau)
        g2 = (gnorm + noise[0]) ** 2 + sum(v * v for v in noise[1:])
        tau = gamma / (1.0 + gamma) * (g2 + tau)
        out.append(tau)
    return out


# --------------------------------------------------------------------------
# finite-sum problems with exact per-sample gradient covariance
# --------------------------------------------------------------------------

def _cholesky(A):
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = A[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                L[i][j] = math.sqrt(max(s, 0.0))
            else:
                L[i][j] = s / L[j][j] if L[j][j] > 0 else 0.0
    return L


class FiniteSum:
    """Regularized logistic regression or least-squares interpolation.

    Per-sample gradients are exact; the batch-mean noise is drawn as a
    Gaussian with the exact covariance Cov/B (second moment exact).
    sigma2(x) = trace(Cov) is the true per-sample variance.
    """

    def __init__(self, kind="logistic", n=200, d=10, ridge=0.01, seed=7,
                 label_noise=0.1):
        rng = random.Random(seed)
        self.kind = kind
        self.n, self.d, self.ridge = n, d, ridge
        self.X = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
        w_star = [rng.gauss(0, 1) for _ in range(d)]
        if kind == "logistic":
            self.y = []
            for row in self.X:
                p = 1.0 / (1.0 + math.exp(-dot(row, w_star)))
                y = 1.0 if rng.random() < p else -1.0
                if rng.random() < label_noise:
                    y = -y
                self.y.append(y)
        elif kind == "interpolation":
            self.y = [dot(row, w_star) for row in self.X]  # noiseless
            self.ridge = 0.0
        else:
            raise ValueError(kind)
        # smoothness bound: logistic 0.25*lambda_max(X^T X/n)+ridge;
        # least squares lambda_max(X^T X/n).  Power iteration.
        self.L = self._smoothness()

    def _smoothness(self):
        rng = random.Random(0)
        v = [rng.gauss(0, 1) for _ in range(self.d)]
        for _ in range(200):
            Xv = [dot(row, v) for row in self.X]
            w = [sum(self.X[i][j] * Xv[i] for i in range(self.n)) / self.n
                 for j in range(self.d)]
            nrm = math.sqrt(norm2(w)) or 1.0
            v = [wi / nrm for wi in w]
        Xv = [dot(row, v) for row in self.X]
        lam = sum(t * t for t in Xv) / self.n
        if self.kind == "logistic":
            return 0.25 * lam + self.ridge
        return lam

    def sample_grads(self, x):
        grads = []
        for row, y in zip(self.X, self.y):
            if self.kind == "logistic":
                z = y * dot(row, x)
                c = -y / (1.0 + math.exp(z)) if z > -30 else -y
            else:
                c = dot(row, x) - y
            grads.append([c * rj + self.ridge * xj
                          for rj, xj in zip(row, x)])
        return grads

    def grad(self, x):
        gs = self.sample_grads(x)
        return [sum(g[j] for g in gs) / self.n for j in range(self.d)]

    def sigma2(self, x):
        gs = self.sample_grads(x)
        g = [sum(gr[j] for gr in gs) / self.n for j in range(self.d)]
        return mean([norm2([a - b for a, b in zip(gr, g)]) for gr in gs])

    @property
    def _xstar(self):
        if not hasattr(self, "_xstar_cache"):
            self.subopt(self.x0())
        return self._xstar_cache

    def subopt(self, x):
        # objective minus a long deterministic GD reference (cached)
        if not hasattr(self, "_fstar"):
            xx = [0.0] * self.d
            for _ in range(1500):
                g = self.grad(xx)
                xx = [a - b / self.L for a, b in zip(xx, g)]
            self._fstar = self._obj(xx)
            self._xstar_cache = xx
        return self._obj(x) - self._fstar

    def _obj(self, x):
        tot = 0.0
        for row, y in zip(self.X, self.y):
            if self.kind == "logistic":
                z = y * dot(row, x)
                tot += math.log1p(math.exp(-z)) if z > -30 else -z
            else:
                tot += 0.5 * (dot(row, x) - y) ** 2
        return tot / self.n + 0.5 * self.ridge * norm2(x)

    def x0(self):
        return [0.0] * self.d


def run_sp_sgd_finite(prob, rng, gamma=0.1, sample_budget=2_000_000,
                      target=None, adaptive_sigma=False, max_updates=100_000):
    """SP-SGD on a FiniteSum with sigma2_hat = sigma2(x0) (the a9a recipe:
    variance measured at the starting point), optionally re-estimated from
    the previous iterate (adaptive_sigma)."""
    x = prob.x0()
    sigma2_hat = prob.sigma2(x)
    g = prob.grad(x)
    tau = norm2(g)
    eta = (1.0 - gamma) / prob.L
    run = Run("sp_sgd_finite")
    prev_sigma2 = sigma2_hat
    while run.samples < sample_budget and run.updates < max_updates:
        s2_hat = prev_sigma2 if adaptive_sigma else sigma2_hat
        B = max(1, math.ceil(s2_hat / max(tau, 1e-300))) if s2_hat > 0 else 1
        if run.samples + B > sample_budget and run.updates > 0:
            break
        # exact covariance of per-sample gradients at x
        gs = prob.sample_grads(x)
        g = [sum(gr[j] for gr in gs) / prob.n for j in range(prob.d)]
        cov = [[0.0] * prob.d for _ in range(prob.d)]
        for gr in gs:
            dev = [a - b for a, b in zip(gr, g)]
            for i in range(prob.d):
                di = dev[i]
                row = cov[i]
                for j in range(prob.d):
                    row[j] += di * dev[j] / prob.n
        true_s2 = sum(cov[i][i] for i in range(prob.d))
        chol = _cholesky([[c / B for c in row] for row in cov])
        z = [rng.gauss(0, 1) for _ in range(prob.d)]
        noise = [sum(chol[i][k] * z[k] for k in range(i + 1))
                 for i in range(prob.d)]
        G = [gi + ni for gi, ni in zip(g, noise)]
        x = [xi - eta * gi for xi, gi in zip(x, G)]
        run.updates += 1
        run.samples += B
        prev_sigma2 = true_s2
        tau = gamma / (1.0 + gamma) * (norm2(G) + tau)
        if norm2(prob.grad(x)) <= 1e-18:
            run.reached = True
            break
        if target is not None and prob.subopt(x) <= target:
            run.reached = True
            break
    run.subopt = prob.subopt(x)
    run.grad2 = norm2(prob.grad(x))
    run.tau = tau
    return run


def run_sgd_finite(prob, rng, batch=1, schedule="sqrt",
                   sample_budget=2_000_000, target=None,
                   max_updates=2_000_000):
    x = prob.x0()
    run = Run(f"sgd_finite_{schedule}")
    k = 0
    while run.samples < sample_budget and k < max_updates:
        if schedule == "sqrt":
            eta = (1.0 / prob.L) / math.sqrt(1.0 + k / 50.0)
        elif schedule == "fixed":
            eta = 1.0 / prob.L
        else:
            raise ValueError(schedule)
        # actual mini-batch draws (cheap for the many-update baseline)
        G = [0.0] * prob.d
        for _ in range(batch):
            i = rng.randrange(prob.n)
            row, y = prob.X[i], prob.y[i]
            if prob.kind == "logistic":
                z = y * dot(row, x)
                c = -y / (1.0 + math.exp(z)) if z > -30 else -y
            else:
                c = dot(row, x) - y
            for j in range(prob.d):
                G[j] += (c * row[j] + prob.ridge * x[j]) / batch
        x = [xi - eta * gi for xi, gi in zip(x, G)]
        k += 1
        run.updates += 1
        run.samples += batch
        if target is not None and prob.subopt(x) <= target:
            run.reached = True
            break
    run.subopt = prob.subopt(x)
    run.grad2 = norm2(prob.grad(x))
    return run
