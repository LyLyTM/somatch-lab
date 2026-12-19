import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from somatch_lab.core import (
    ALPHA_BIPARTITE,
    ALPHA_MAXENT_GENERAL,
    alpha_proportional,
    alpha_single_law_c4,
    c4_rare_diagonals,
    c_bound,
    complete,
    complete_bipartite,
    cycle,
    entropy,
    extremal_c4,
    extremal_triangle,
    feasible_weights,
    fit_weights,
    greedy_rates_exact,
    insertion_max_ratio,
    joint_vacancy,
    lp_optimal_alpha,
    marginals,
    matchings,
    merge_bundles,
    mixture_best_alpha,
    path,
    petersen,
    product_probs,
    rates,
    simulate_stationary,
    tv_distance,
    uniform_x,
    vertex_cover,
    vertex_sums,
)


class TestMatchings(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(matchings(path(5))), 8)       # Fib
        self.assertEqual(len(matchings(cycle(6))), 18)
        self.assertEqual(len(matchings(complete(4))), 10)
        self.assertEqual(len(matchings(petersen())), 332)

    def test_product_probs_sum_to_one(self):
        edges = cycle(5)
        _, mu = product_probs(edges, [0.7] * 5)
        self.assertAlmostEqual(sum(mu), 1.0, places=12)

    def test_p_equals_w_times_q(self):
        # Eq. (2): p_e = w_e q_uv
        edges, x = c4_rare_diagonals(0.05)
        w = [0.4, 0.3, 0.5, 0.2, 0.04, 0.03]
        ms, mu = product_probs(edges, w)
        p = marginals(edges, ms, mu)
        for i, (u, v) in enumerate(edges):
            q = joint_vacancy(edges, ms, mu, u, v)
            self.assertAlmostEqual(p[i], w[i] * q, places=10)


class TestWeightFitting(unittest.TestCase):
    def test_fit_proportional_marginals(self):
        edges, x = c4_rare_diagonals(0.01)
        w, err, _ = fit_weights(edges, [0.35 * xi for xi in x])
        self.assertLess(err, 1e-9)
        ms, mu = product_probs(edges, w)
        r = rates(marginals(edges, ms, mu), x)
        for ri in r:
            self.assertAlmostEqual(ri, 0.35, places=7)

    def test_fit_rejects_infeasible_target_gracefully(self):
        edges = complete(3)
        _, err, _ = fit_weights(edges, [0.9, 0.9, 0.9], iters=60)
        self.assertGreater(err, 0.1)


class TestGuarantees(unittest.TestCase):
    def test_c4_rare_diagonal_limit(self):
        edges, x = c4_rare_diagonals(0.0001)
        a = alpha_proportional(edges, x)
        self.assertAlmostEqual(a, ALPHA_MAXENT_GENERAL, delta=2e-4)

    def test_c4_single_law_any_weights_limit(self):
        best, _, _, _ = alpha_single_law_c4(0.001)
        self.assertAlmostEqual(best, ALPHA_MAXENT_GENERAL, delta=5e-4)
        self.assertLess(best, 0.3718)

    def test_c4_mixture_two_laws_reaches_lp(self):
        eps = 0.01
        edges, x = c4_rare_diagonals(eps)
        ms = matchings(edges)
        a_max = x[0] / (1 - x[0])
        b_max = x[4] / (1 - x[4])
        law_diag = rates(marginals(edges, ms,
                                   product_probs(edges, [0] * 4 + [b_max] * 2, ms)[1]), x)
        law_side = rates(marginals(edges, ms,
                                   product_probs(edges, [a_max] * 4 + [b_max] * 2, ms)[1]), x)
        mix, weights = mixture_best_alpha([law_diag, law_side])
        lp, _ = lp_optimal_alpha(edges, x, ms)
        self.assertAlmostEqual(mix, lp, delta=1e-6)
        self.assertGreater(mix, 0.3718)
        self.assertAlmostEqual(sum(weights), 1.0, places=9)

    def test_lp_dominates_proportional(self):
        rng = random.Random(7)
        for edges, n in [(cycle(5), 5), (complete(4), 4),
                         (complete_bipartite(3, 3), 6), (path(6), 6)]:
            for _ in range(5):
                from somatch_lab.core import random_x
                x = random_x(edges, n, rng)
                self.assertLessEqual(alpha_proportional(edges, x, iters=26),
                                     lp_optimal_alpha(edges, x)[0] + 1e-9)

    def test_bipartite_uniform_above_bipartite_mark(self):
        for edges, n in [(cycle(6), 6), (complete_bipartite(3, 3), 6),
                         (path(6), 6)]:
            x = uniform_x(edges, n)
            self.assertGreater(alpha_proportional(edges, x), ALPHA_BIPARTITE)

    def test_triangle_uniform_half(self):
        edges = complete(3)
        x = uniform_x(edges, 3)
        self.assertAlmostEqual(alpha_proportional(edges, x), 0.5, delta=1e-6)
        self.assertAlmostEqual(lp_optimal_alpha(edges, x)[0], 0.5, delta=1e-9)


class TestJointVacancy(unittest.TestCase):
    def test_c_bound_fixed_point_is_maxent_mark(self):
        # c(alpha) = alpha  <=>  alpha = (sqrt(3)-1)/2 on the C4 branch
        self.assertAlmostEqual(c_bound(ALPHA_MAXENT_GENERAL),
                               ALPHA_MAXENT_GENERAL, places=12)
        self.assertAlmostEqual(c_bound(1 / 3), math.sqrt(5) / 3 - 1 / 3,
                               places=12)
        self.assertGreater(c_bound(1 / 3), 1 / 3)  # beats union bound

    def test_extremal_curves_meet_c_bound(self):
        for t in [0.1, 0.3, 0.577, 1.0]:
            q, d = extremal_c4(t)
            if d <= 4 / 7:
                self.assertAlmostEqual(q, c_bound(d), places=9)
        for t in [0.8, 1.5, 3.0]:
            q, d = extremal_triangle(t)
            if 4 / 7 < d < 2 / 3:
                self.assertAlmostEqual(q, c_bound(d), places=9)

    def test_extremal_switch_at_four_sevenths(self):
        # both extremal graphs attain q = 1/7 at d = 4/7
        self.assertAlmostEqual(c_bound(4 / 7), 1 / 7, places=12)

    def test_random_laws_respect_c_bound(self):
        rng = random.Random(3)
        for edges, n in [(cycle(5), 5), (complete(4), 4),
                         (complete_bipartite(2, 3), 5)]:
            ms = matchings(edges)
            for _ in range(30):
                w = [rng.random() * 2 for _ in edges]
                _, mu = product_probs(edges, w, ms)
                d = max(vertex_cover(edges, ms, mu, n))
                for u in range(n):
                    for v in range(u + 1, n):
                        q = joint_vacancy(edges, ms, mu, u, v)
                        self.assertGreaterEqual(q + 1e-9, c_bound(d))


class TestStationarity(unittest.TestCase):
    def test_feasible_product_law_insertion_ratio(self):
        edges, x = c4_rare_diagonals(0.05)
        w, _, _ = fit_weights(edges, [0.36 * xi for xi in x])
        self.assertTrue(feasible_weights(x, w))
        ms, mu = product_probs(edges, w)
        self.assertLessEqual(insertion_max_ratio(edges, x, ms, mu), 1.0 + 1e-9)

    def test_infeasible_weights_violate_insertion(self):
        edges, x = c4_rare_diagonals(0.05)
        w = [5.0] * 4 + [0.01] * 2
        self.assertFalse(feasible_weights(x, w))
        ms, mu = product_probs(edges, w)
        self.assertGreater(insertion_max_ratio(edges, x, ms, mu), 1.0)

    def test_simulation_matches_mu_both_orders(self):
        edges, x = c4_rare_diagonals(0.05)
        w, _, _ = fit_weights(edges, [0.36 * xi for xi in x])
        ms, mu = product_probs(edges, w)
        for order in [list(range(6)), list(reversed(range(6)))]:
            freq = simulate_stationary(edges, x, ms, mu, order, 40000,
                                       random.Random(11))
            self.assertLess(tv_distance(ms, mu, freq), 0.02)

    def test_greedy_order_dependence(self):
        edges, x = c4_rare_diagonals(0.01)
        diag_last = greedy_rates_exact(edges, x, [0, 1, 2, 3, 4, 5])
        diag_first = greedy_rates_exact(edges, x, [4, 5, 0, 1, 2, 3])
        # diagonal rate collapses when diagonals arrive last
        self.assertLess(diag_last[4], 0.30)
        self.assertGreater(diag_first[4], 0.99)
        self.assertLess(min(diag_last), ALPHA_MAXENT_GENERAL)


class TestBundlesAndEntropy(unittest.TestCase):
    def test_bundle_merge_preserves_vertex_cover(self):
        edges = [(0, 1), (0, 1), (1, 2), (2, 0)]
        x = [0.3, 0.2, 0.4, 0.4]
        w = [0.25, 0.15, 0.35, 0.3]
        ms, mu = product_probs(edges, w)
        cov = vertex_cover(edges, ms, mu, 3)
        me, mx, mw, groups = merge_bundles(edges, x, w)
        mms, mmu = product_probs(me, mw)
        mcov = vertex_cover(me, mms, mmu, 3)
        for a, b in zip(cov, mcov):
            self.assertAlmostEqual(a, b, places=12)
        self.assertEqual(mx[0], 0.5)
        self.assertEqual(groups[0], [0, 1])

    def test_product_law_maximises_entropy_for_marginals(self):
        edges, x = c4_rare_diagonals(0.05)
        lp_alpha, mu_lp = lp_optimal_alpha(edges, x)
        ms = matchings(edges)
        p_lp = marginals(edges, ms, mu_lp)
        w, err, _ = fit_weights(edges, p_lp, ms=ms)
        self.assertLess(err, 1e-8)
        _, mu_prod = product_probs(edges, w, ms)
        self.assertGreaterEqual(entropy(mu_prod) + 1e-9, entropy(mu_lp))

    def test_vertex_sums_c4(self):
        edges, x = c4_rare_diagonals(0.01)
        for s in vertex_sums(edges, x, 4):
            self.assertAlmostEqual(s, 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
