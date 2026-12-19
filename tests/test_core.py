import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spsgd_lab.core import (  # noqa: E402
    FiniteSum, Quadratic, mean, median, norm2, run_instep,
    run_oracle_relative, run_scheduled_batch, run_sgd, run_sp_sgd,
    run_sp_sgd_finite, scalar_bias_experiment, tau_expected_path,
    tau_fixed_point, tau_simulated_path,
)


class TestScalarInStep(unittest.TestCase):
    def test_bias_positive_and_identity(self):
        r = scalar_bias_experiment(0.5, trials=6000, seed=3)
        self.assertGreater(r["bias"], 0.05)
        self.assertAlmostEqual(r["bias"], r["identity_bias"], delta=0.02)

    def test_fixed_n_unbiased(self):
        r = scalar_bias_experiment(0.5, trials=6000, seed=3)
        self.assertAlmostEqual(r["fixed_bias"], 0.0, delta=0.02)
        self.assertLess(r["fixed_sd"], r["sd"])

    def test_relative_variance_bound_violated(self):
        # gamma=0.1 promised, delivered relvar is far above it near 0
        r = scalar_bias_experiment(0.1, trials=4000, seed=1)
        self.assertGreater(r["rel_var"], 0.5)

    def test_variance_floor_at_zero(self):
        r = scalar_bias_experiment(0.0, trials=2000, seed=1)
        self.assertGreater(r["sd"], 0.03)       # does not vanish
        self.assertGreater(r["cap_hit"], 0.9)   # N runs to the ceiling

    def test_empirical_variance_worse(self):
        known = scalar_bias_experiment(0.1, trials=3000, seed=2)
        emp = scalar_bias_experiment(0.1, trials=3000, seed=2,
                                     known_sigma=False)
        self.assertGreater(emp["rel_var"], known["rel_var"])


class TestTolerance(unittest.TestCase):
    def test_fixed_point_formula(self):
        self.assertAlmostEqual(tau_fixed_point(0.5, 2.0), 2.0)
        self.assertAlmostEqual(tau_fixed_point(0.1, 1.0), 0.1 / 0.9)
        self.assertEqual(tau_fixed_point(0.5, 1.0, alpha=2.0), math.inf)

    def test_expected_path_converges_to_fixed_point(self):
        for gamma, grad2 in [(0.1, 1.0), (0.5, 0.01), (0.9, 1.0)]:
            path = tau_expected_path(gamma, grad2, 5.0, 2000)
            self.assertAlmostEqual(path[-1],
                                   tau_fixed_point(gamma, grad2), places=6)

    def test_expected_path_from_below(self):
        path = tau_expected_path(0.5, 1.0, 0.0, 2000)
        self.assertAlmostEqual(path[-1], 1.0, places=6)

    def test_alpha_gamma_above_one_no_contraction(self):
        path = tau_expected_path(0.5, 0.0, 1.0, 50, alpha=2.5)
        self.assertGreater(path[-1], 1.0)

    def test_simulated_mean_matches_recursion(self):
        paths = [tau_simulated_path(random.Random(s), 0.5, 1.0, 0.1, 200)
                 for s in range(300)]
        self.assertAlmostEqual(mean([p[-1] for p in paths]), 1.0, delta=0.15)

    def test_tau_vanishes_at_stationary_point(self):
        paths = [tau_simulated_path(random.Random(s), 0.5, 0.0, 1.0, 200)
                 for s in range(50)]
        self.assertLess(median([p[-1] for p in paths]), 1e-6)


class TestQuadratic(unittest.TestCase):
    def setUp(self):
        self.prob = Quadratic(kappa=50)

    def test_quadratic_ground_truth(self):
        x0 = self.prob.x0()
        self.assertAlmostEqual(self.prob.subopt(x0), 1.0, places=9)
        self.assertAlmostEqual(self.prob.mu, 0.02)
        self.assertAlmostEqual(max(self.prob.lam), 1.0)

    def test_sp_reaches_target_few_updates_many_samples(self):
        runs = [run_sp_sgd(self.prob, random.Random(s), gamma=0.5,
                           target=1e-3, sample_budget=20_000_000)
                for s in range(8)]
        self.assertTrue(all(r.reached for r in runs))
        self.assertLess(median([r.updates for r in runs]), 300)
        self.assertGreater(median([r.samples for r in runs]), 100_000)

    def test_smaller_gamma_fewer_updates_more_samples(self):
        lo = [run_sp_sgd(self.prob, random.Random(s), gamma=0.1,
                         target=1e-3, sample_budget=50_000_000)
              for s in range(6)]
        hi = [run_sp_sgd(self.prob, random.Random(s), gamma=0.9,
                         target=1e-3, sample_budget=50_000_000)
              for s in range(6)]
        self.assertLess(median([r.updates for r in lo]),
                        median([r.updates for r in hi]))
        self.assertGreater(median([r.samples for r in lo]),
                           median([r.samples for r in hi]))

    def test_alpha_threshold_stalls(self):
        ok = [run_sp_sgd(self.prob, random.Random(s), gamma=0.5,
                         sigma2_hat=1 / 1.9, target=1e-3,
                         sample_budget=20_000_000, max_updates=5000)
              for s in range(6)]
        bad = [run_sp_sgd(self.prob, random.Random(s), gamma=0.5,
                          sigma2_hat=1 / 2.5, target=1e-3,
                          sample_budget=20_000_000, max_updates=5000)
               for s in range(6)]
        self.assertTrue(all(r.reached for r in ok))
        self.assertFalse(any(r.reached for r in bad))

    def test_underestimating_sigma2_saves_samples(self):
        exact = [run_sp_sgd(self.prob, random.Random(s), gamma=0.5,
                            target=1e-3, sample_budget=20_000_000)
                 for s in range(6)]
        under = [run_sp_sgd(self.prob, random.Random(s), gamma=0.5,
                            sigma2_hat=1 / 1.9, target=1e-3,
                            sample_budget=20_000_000, max_updates=5000)
                 for s in range(6)]
        self.assertLess(median([r.samples for r in under]),
                        median([r.samples for r in exact]) / 5)

    def test_batch_cap_beats_uncapped_at_fixed_budget(self):
        capped = [run_sp_sgd(self.prob, random.Random(s), gamma=0.5,
                             batch_cap=1000, sample_budget=300_000)
                  for s in range(8)]
        uncapped = [run_sp_sgd(self.prob, random.Random(s), gamma=0.5,
                               sample_budget=300_000)
                    for s in range(8)]
        self.assertLess(median([r.subopt for r in capped]),
                        median([r.subopt for r in uncapped]))

    def test_stopping_rule_T(self):
        runs = [run_sp_sgd(self.prob, random.Random(s), gamma=0.5,
                           stop_eps=1e-3, stop_rule="T",
                           sample_budget=30_000_000)
                for s in range(8)]
        self.assertTrue(all(r.reached for r in runs))
        self.assertLess(median([r.grad2 for r in runs]), 5e-3)

    def test_oracle_and_instep_reach(self):
        for fn in (run_oracle_relative, run_instep):
            runs = [fn(self.prob, random.Random(s), gamma=0.5,
                       target=1e-3, sample_budget=20_000_000)
                    for s in range(6)]
            self.assertTrue(all(r.reached for r in runs))

    def test_scheduled_and_sgd_reach_with_far_fewer_samples(self):
        sp = [run_sp_sgd(self.prob, random.Random(s), gamma=0.5,
                         target=1e-3, sample_budget=20_000_000)
              for s in range(6)]
        sched = [run_scheduled_batch(self.prob, random.Random(s),
                                     gamma=0.5, target=1e-3)
                 for s in range(6)]
        sgd = [run_sgd(self.prob, random.Random(s), schedule="diminish",
                       target=1e-3) for s in range(6)]
        self.assertTrue(all(r.reached for r in sched + sgd))
        self.assertLess(median([r.samples for r in sched]),
                        median([r.samples for r in sp]) / 10)
        self.assertGreater(median([r.updates for r in sgd]),
                           median([r.updates for r in sp]) * 10)

    def test_momentum_saves_samples(self):
        plain = [run_sp_sgd(self.prob, random.Random(s), gamma=0.5,
                            target=1e-3, sample_budget=20_000_000)
                 for s in range(6)]
        mom = [run_sp_sgd(self.prob, random.Random(s), gamma=0.5,
                          momentum=0.8, target=1e-3,
                          sample_budget=20_000_000, max_updates=5000)
               for s in range(6)]
        self.assertTrue(all(r.reached for r in mom))
        self.assertLess(median([r.samples for r in mom]),
                        median([r.samples for r in plain]) / 5)

    def test_heavy_tail_still_reaches(self):
        runs = [run_sp_sgd(self.prob, random.Random(s), gamma=0.5,
                           heavy_df=3, target=1e-3,
                           sample_budget=20_000_000)
                for s in range(8)]
        self.assertTrue(all(r.reached for r in runs))


class TestFiniteSum(unittest.TestCase):
    def test_logistic_variance_stays_large(self):
        prob = FiniteSum(kind="logistic", n=120, d=8)
        self.assertGreater(prob.sigma2(prob._xstar), 0.5)
        self.assertGreater(prob.subopt(prob.x0()), 0.05)

    def test_interpolation_variance_vanishes(self):
        prob = FiniteSum(kind="interpolation", n=120, d=8)
        self.assertLess(prob.sigma2(prob._xstar), 1e-6)
        self.assertGreater(prob.sigma2(prob.x0()), 1.0)

    def test_adaptive_sigma_wins_on_interpolation(self):
        prob = FiniteSum(kind="interpolation", n=120, d=8)
        fixed = [run_sp_sgd_finite(prob, random.Random(s), gamma=0.5,
                                   sample_budget=60_000, max_updates=3000)
                 for s in range(4)]
        adapt = [run_sp_sgd_finite(prob, random.Random(s), gamma=0.5,
                                   sample_budget=60_000, max_updates=3000,
                                   adaptive_sigma=True)
                 for s in range(4)]
        self.assertLess(median([r.samples for r in adapt]),
                        median([r.samples for r in fixed]) / 10)
        self.assertLess(median([r.subopt for r in adapt]),
                        median([r.subopt for r in fixed]))


if __name__ == "__main__":
    unittest.main()
