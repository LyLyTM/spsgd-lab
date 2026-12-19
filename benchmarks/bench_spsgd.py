"""Benchmark tables for spsgd-lab (pure Python, ~1-2 minutes).

Every number is a median over seeds unless stated.  Quadratic tables use
d=20, L=1, sigma2=1 (total per-sample gradient variance), initial
suboptimality 1, target suboptimality 1e-3 unless stated.
"""

import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spsgd_lab.core import (  # noqa: E402
    FiniteSum, Quadratic, mean, median, norm2, run_instep,
    run_oracle_relative, run_scheduled_batch, run_sgd, run_sgd_finite,
    run_sp_sgd, run_sp_sgd_finite, scalar_bias_experiment,
    tau_expected_path, tau_fixed_point, tau_simulated_path,
)

SEEDS = range(12)


def med_runs(fn, seeds=SEEDS):
    runs = [fn(random.Random(s)) for s in seeds]
    return (median([r.updates for r in runs]),
            median([r.samples for r in runs]),
            median([r.subopt for r in runs]),
            sum(r.reached for r in runs), len(runs))


def show(label, fn, seeds=SEEDS):
    upd, samp, sub, reach, n = med_runs(fn, seeds)
    print(f"  {label:<28s} upd {upd:>9.0f}  samp {samp:>11.0f}  "
          f"sub {sub:.3g}  reach {reach}/{n}")
    return upd, samp, sub


def main():
    t0 = time.time()
    prob50 = Quadratic(kappa=50)

    print("== 1. Scalar in-step norm test: bias and variance floor "
          "(gamma=0.1, sigma=1, cap 65536, 6000 trials) ==")
    for mu in [0.0, 0.05, 0.1, 0.5, 1.0]:
        r = scalar_bias_experiment(mu, trials=6000)
        print(f"  mu {mu:<5} bias {r['bias']:+.4f} (identity "
              f"{r['identity_bias']:+.4f}) sd {r['sd']:.4f} "
              f"E[N] {r['e_n']:.0f} medN {r['median_n']:.0f} "
              f"relvar {r['rel_var']:.3f} caphit {r['cap_hit']:.3f} | "
              f"fixed-N bias {r['fixed_bias']:+.4f} sd {r['fixed_sd']:.4f}")

    print("== 2. Same test with empirical variance (s^2/N <= gamma*mean^2) ==")
    for mu in [0.05, 0.1, 0.5]:
        r = scalar_bias_experiment(mu, trials=3000, known_sigma=False)
        print(f"  mu {mu:<5} bias {r['bias']:+.4f} sd {r['sd']:.4f} "
              f"E[N] {r['e_n']:.0f} relvar {r['rel_var']:.3f}")

    print("== 3. Tolerance at a fixed state vs Proposition 19 fixed point ==")
    for gamma in [0.1, 0.5, 0.9]:
        for grad2 in [0.0, 0.01, 1.0]:
            paths = [tau_simulated_path(random.Random(s), gamma, grad2,
                                        1.0, 300) for s in range(200)]
            print(f"  gamma {gamma} grad2 {grad2:<5} E[tau_300] sim "
                  f"{mean([p[-1] for p in paths]):.4g}  exact recursion "
                  f"{tau_expected_path(gamma, grad2, 1.0, 300)[-1]:.4g}  "
                  f"fixed point {tau_fixed_point(gamma, grad2):.4g}")

    print("== 4. Gamma tradeoff (kappa=50, target 1e-3) ==")
    for gamma in [0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95]:
        show(f"sp gamma={gamma}",
             lambda r, g=gamma: run_sp_sgd(prob50, r, gamma=g, target=1e-3,
                                           sample_budget=20_000_000))

    print("== 5. Conditioning sweep: samples/updates to subopt 1e-3 ==")
    for kappa in [1, 5, 20, 50, 200]:
        p = Quadratic(kappa=kappa)
        print(f"  kappa {kappa}")
        show("  sp gamma=0.5",
             lambda r, p=p: run_sp_sgd(p, r, gamma=0.5, target=1e-3,
                                       sample_budget=50_000_000),
             seeds=range(10))
        show("  sp gamma=0.9",
             lambda r, p=p: run_sp_sgd(p, r, gamma=0.9, target=1e-3,
                                       sample_budget=50_000_000),
             seeds=range(10))
        show("  scheduled batch (matched)",
             lambda r, p=p: run_scheduled_batch(p, r, gamma=0.5,
                                                target=1e-3),
             seeds=range(10))
        show("  sgd diminishing (mu known)",
             lambda r, p=p: run_sgd(p, r, schedule="diminish",
                                    target=1e-3),
             seeds=range(10))

    print("== 6. Method comparison at kappa=50, gamma=0.5, target 1e-3 ==")
    show("sp_sgd", lambda r: run_sp_sgd(prob50, r, gamma=0.5, target=1e-3,
                                        sample_budget=20_000_000))
    show("oracle exact test (1)",
         lambda r: run_oracle_relative(prob50, r, gamma=0.5, target=1e-3,
                                       sample_budget=20_000_000))
    show("in-step norm test",
         lambda r: run_instep(prob50, r, gamma=0.5, target=1e-3,
                              sample_budget=20_000_000))
    show("scheduled batch",
         lambda r: run_scheduled_batch(prob50, r, gamma=0.5, target=1e-3))
    show("sgd diminishing (mu known)",
         lambda r: run_sgd(prob50, r, schedule="diminish", target=1e-3))
    show("sgd fixed step, budget 200k",
         lambda r: run_sgd(prob50, r, schedule="fixed",
                           sample_budget=200_000))

    print("== 7. Misspecified variance bound: alpha = sigma2/sigma2_hat "
          "(gamma=0.5, threshold alpha*gamma=1) ==")
    for alpha in [0.25, 0.5, 1.0, 1.5, 1.9, 2.5, 4.0]:
        show(f"alpha={alpha}",
             lambda r, a=alpha: run_sp_sgd(
                 prob50, r, gamma=0.5, sigma2_hat=1.0 / a, target=1e-3,
                 sample_budget=20_000_000, max_updates=5000),
             seeds=range(10))

    print("== 8. Initial tolerance misspecification (gamma=0.5) ==")
    g02 = norm2(prob50.grad(prob50.x0()))
    for tau0 in [1e-4, 0.01, g02, 100.0, 1e4]:
        show(f"tau0={tau0:.3g}",
             lambda r, t=tau0: run_sp_sgd(prob50, r, gamma=0.5, tau0=t,
                                          target=1e-3,
                                          sample_budget=20_000_000),
             seeds=range(10))

    print("== 9. Practical batch cap at a fixed sample budget 300k ==")
    for cap in [10, 100, 1000, 10000, None]:
        runs = [run_sp_sgd(prob50, random.Random(s), gamma=0.5,
                           batch_cap=cap, sample_budget=300_000)
                for s in SEEDS]
        print(f"  cap {str(cap):<6s} upd {median([r.updates for r in runs]):>8.0f} "
              f"sub {median([r.subopt for r in runs]):.3g} "
              f"tau {median([r.tau for r in runs]):.3g}")

    print("== 10. Stopping rules T(eps) vs Tbar(eps) (gamma=0.5) ==")
    for rule in ["T", "Tbar"]:
        for eps in [1e-2, 1e-3, 1e-4]:
            runs = [run_sp_sgd(prob50, random.Random(s), gamma=0.5,
                               stop_eps=eps, stop_rule=rule,
                               sample_budget=30_000_000, max_updates=5000)
                    for s in range(10)]
            print(f"  {rule} eps {eps:g}: upd "
                  f"{median([r.updates for r in runs]):.0f} samp "
                  f"{median([r.samples for r in runs]):.0f} grad2 "
                  f"{median([r.grad2 for r in runs]):.3g} sub "
                  f"{median([r.subopt for r in runs]):.3g} stopped "
                  f"{sum(r.reached for r in runs)}/10")

    print("== 11. Step multiplier and momentum extensions (gamma=0.5) ==")
    for mult in [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 3.9]:
        show(f"step x{mult}",
             lambda r, m=mult: run_sp_sgd(prob50, r, gamma=0.5,
                                          step_mult=m, target=1e-3,
                                          sample_budget=20_000_000,
                                          max_updates=5000),
             seeds=range(10))
    for mom in [0.5, 0.8, 0.9]:
        show(f"momentum {mom}",
             lambda r, m=mom: run_sp_sgd(prob50, r, gamma=0.5, momentum=m,
                                         target=1e-3,
                                         sample_budget=20_000_000,
                                         max_updates=5000),
             seeds=range(10))

    print("== 12. Heavy-tailed batch noise (same total variance) ==")
    for df in [None, 10, 5, 3]:
        runs = [run_sp_sgd(prob50, random.Random(s), gamma=0.5,
                           heavy_df=df, target=1e-3,
                           sample_budget=20_000_000) for s in SEEDS]
        print(f"  df {str(df):<5s} upd {median([r.updates for r in runs]):.0f} "
              f"samp {median([r.samples for r in runs]):.0f} "
              f"worst samp {max(r.samples for r in runs)} "
              f"reach {sum(r.reached for r in runs)}/12")

    print("== 13. Prescribed schedule mismatch (growth exponent scaled) ==")
    base = 1.0 / (1.0 - 0.5 / 50) ** 2
    for power in [0.5, 0.8, 1.0, 1.25, 2.0]:
        show(f"growth^{power}",
             lambda r, pw=power: run_scheduled_batch(
                 prob50, r, gamma=0.5, growth=base ** pw, target=1e-3,
                 sample_budget=20_000_000, max_updates=20000),
             seeds=range(10))

    print("== 14. Finite-sum logistic (n=120, d=8, budget 60k samples) ==")
    prob = FiniteSum(kind="logistic", n=120, d=8)
    print(f"  L {prob.L:.3f} sigma2(x0) {prob.sigma2(prob.x0()):.3f} "
          f"sigma2(x*) {prob.sigma2(prob._xstar):.3f} "
          f"sub0 {prob.subopt(prob.x0()):.3f}")
    show("sp gamma=0.5",
         lambda r: run_sp_sgd_finite(prob, r, gamma=0.5,
                                     sample_budget=60_000, max_updates=3000),
         seeds=range(6))
    show("sp gamma=0.5 adaptive sigma2",
         lambda r: run_sp_sgd_finite(prob, r, gamma=0.5,
                                     sample_budget=60_000, max_updates=3000,
                                     adaptive_sigma=True),
         seeds=range(6))
    show("sp gamma=0.9",
         lambda r: run_sp_sgd_finite(prob, r, gamma=0.9,
                                     sample_budget=60_000, max_updates=3000),
         seeds=range(6))
    show("sgd sqrt batch=8",
         lambda r: run_sgd_finite(prob, r, batch=8, schedule="sqrt",
                                  sample_budget=60_000),
         seeds=range(6))

    print("== 15. Finite-sum interpolation: sigma2(x) -> 0 at optimum ==")
    prob = FiniteSum(kind="interpolation", n=120, d=8)
    print(f"  L {prob.L:.3f} sigma2(x0) {prob.sigma2(prob.x0()):.3f} "
          f"sigma2(x*) {prob.sigma2(prob._xstar):.4f} "
          f"sub0 {prob.subopt(prob.x0()):.3f}")
    show("sp gamma=0.5 fixed sigma2_hat",
         lambda r: run_sp_sgd_finite(prob, r, gamma=0.5,
                                     sample_budget=60_000, max_updates=3000),
         seeds=range(6))
    show("sp gamma=0.5 adaptive sigma2",
         lambda r: run_sp_sgd_finite(prob, r, gamma=0.5,
                                     sample_budget=60_000, max_updates=3000,
                                     adaptive_sigma=True),
         seeds=range(6))
    show("sgd sqrt batch=8",
         lambda r: run_sgd_finite(prob, r, batch=8, schedule="sqrt",
                                  sample_budget=60_000),
         seeds=range(6))

    print("== 16. Parallel wall-clock model: time = sum ceil(B/W) ==")
    for label, fn in [
            ("sp gamma=0.5",
             lambda r: run_sp_sgd(prob50, r, gamma=0.5, target=1e-3,
                                  sample_budget=20_000_000, record=True)),
            ("scheduled batch",
             lambda r: run_scheduled_batch(prob50, r, gamma=0.5,
                                           target=1e-3, record=True)),
            ("sgd diminishing",
             lambda r: run_sgd(prob50, r, schedule="diminish",
                               target=1e-3, record=True))]:
        runs = [fn(random.Random(s)) for s in range(8)]
        line = f"  {label:<18s} samp {median([r.samples for r in runs]):>9.0f}"
        for W in [1, 16, 256, 4096]:
            times = []
            for r in runs:
                prev, tot = 0, 0
                for _, samp, _ in r.history:
                    tot += math.ceil((samp - prev) / W)
                    prev = samp
                times.append(tot)
            line += f"  W={W}: {median(times):.0f}"
        print(line)

    print(f"\nTotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
