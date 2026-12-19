"""Benchmark tables for somatch-lab (stationary online matching).

Run:  python3 benchmarks/bench_somatch.py
All numbers are exact enumeration / LP unless a table says Monte Carlo.
"""

import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from somatch_lab.core import (
    ALPHA_BIPARTITE,
    ALPHA_MAXENT_GENERAL,
    ALPHA_TWO_LAWS,
    ALPHA_UPPER_SIMPLE,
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
    random_x,
    rates,
    simulate_stationary,
    star,
    tv_distance,
    uniform_x,
    vertex_cover,
)


def mix2_c4(eps):
    edges, x = c4_rare_diagonals(eps)
    ms = matchings(edges)
    a_max = x[0] / (1 - x[0])
    b_max = x[4] / (1 - x[4])
    laws = []
    for w in ([0.0] * 4 + [b_max] * 2, [a_max] * 4 + [b_max] * 2):
        _, mu = product_probs(edges, w, ms)
        laws.append(rates(marginals(edges, ms, mu), x))
    return mixture_best_alpha(laws)


def main():
    t0 = time.time()
    print("== 1. Rare-diagonal four-cycle: guarantee vs eps ==")
    print("eps      prop     prop(w<=x)  single-law*  mix-2    LP-opt")
    for eps in [0.2, 0.1, 0.05, 0.01, 0.001, 0.0001]:
        edges, x = c4_rare_diagonals(eps)
        print(f"{eps:<8} {alpha_proportional(edges, x):.6f} "
              f"{alpha_proportional(edges, x, strong=True):.6f}    "
              f"{alpha_single_law_c4(eps)[0]:.6f}    "
              f"{mix2_c4(eps)[0]:.6f} {lp_optimal_alpha(edges, x)[0]:.6f}")
    print(f"marks: max-ent general {ALPHA_MAXENT_GENERAL:.6f}, "
          f"two laws (paper) {ALPHA_TWO_LAWS:.6f}, "
          f"upper simple {ALPHA_UPPER_SIMPLE:.6f}, "
          f"bipartite {ALPHA_BIPARTITE:.6f}")

    print("\n== 2. Where the constants come from (fixed points) ==")
    for name, f in [("union bound 1-2a=a", lambda a: 1 - 2 * a),
                    ("joint vacancy c(a)=a", c_bound),
                    ("bipartite (1-a)^2=a", lambda a: (1 - a) ** 2)]:
        lo, hi = 0.0, 0.9
        for _ in range(60):
            mid = (lo + hi) / 2
            if f(mid) >= mid:
                lo = mid
            else:
                hi = mid
        print(f"{name:<24} alpha = {lo:.6f}")

    print("\n== 3. Uniform activation x=1/maxdeg: proportional vs LP ==")
    for name, edges, n in [("triangle", complete(3), 3), ("C5", cycle(5), 5),
                           ("C6", cycle(6), 6), ("K2,3", complete_bipartite(2, 3), 5),
                           ("K3,3", complete_bipartite(3, 3), 6),
                           ("path6", path(6), 6), ("star6", star(6), 6),
                           ("K4", complete(4), 4)]:
        x = uniform_x(edges, n)
        print(f"{name:<9} matchings={len(matchings(edges)):<4} "
              f"prop={alpha_proportional(edges, x):.6f} "
              f"LP={lp_optimal_alpha(edges, x)[0]:.6f}")

    print("\n== 4. Random activation (vertex sums<=1), worst of 100 ==")
    rng = random.Random(0)
    for name, edges, n in [("path6", path(6), 6), ("C6", cycle(6), 6),
                           ("K3,3", complete_bipartite(3, 3), 6),
                           ("C5", cycle(5), 5), ("K4", complete(4), 4),
                           ("C4+diag", c4_rare_diagonals(0.5)[0], 4)]:
        worst_p, worst_l, gaps = 9.0, 9.0, []
        for _ in range(100):
            x = random_x(edges, n, rng)
            ap = alpha_proportional(edges, x, iters=26)
            al = lp_optimal_alpha(edges, x)[0]
            worst_p = min(worst_p, ap)
            worst_l = min(worst_l, al)
            gaps.append(al - ap)
        print(f"{name:<9} worst prop={worst_p:.4f} worst LP={worst_l:.4f} "
              f"mean LP-prop gap={sum(gaps)/len(gaps):.4f} "
              f"max gap={max(gaps):.4f}")

    print("\n== 5. Joint vacancy bound c(d): random laws, min slack ==")
    rng = random.Random(3)
    for name, edges, n in [("C5", cycle(5), 5), ("K4", complete(4), 4),
                           ("K2,3", complete_bipartite(2, 3), 5),
                           ("C6", cycle(6), 6)]:
        ms = matchings(edges)
        slack = math.inf
        for _ in range(200):
            w = [rng.random() * 2 for _ in edges]
            _, mu = product_probs(edges, w, ms)
            d = max(vertex_cover(edges, ms, mu, n))
            for u in range(n):
                for v in range(u + 1, n):
                    slack = min(slack, joint_vacancy(edges, ms, mu, u, v)
                                - c_bound(d))
        print(f"{name:<6} min q-c(d) over 200 laws = {slack:.4f}")
    for t in [0.2, 0.4, 0.577, 0.8, 1.2]:
        q4, d4 = extremal_c4(t)
        qt, dt = extremal_triangle(t)
        print(f"t={t:<6} C4 q={q4:.4f} d={d4:.4f} c(d)={c_bound(d4):.4f} | "
              f"triangle q={qt:.4f} d={dt:.4f} c(d)={c_bound(dt):.4f}")

    print("\n== 6. Correlation sign: q vs (1-d)^2 under proportional law ==")
    for name, edges, x, pair in [
            ("C6 bipartite", cycle(6), uniform_x(cycle(6), 6), (0, 1)),
            ("K3,3 bipartite", complete_bipartite(3, 3),
             uniform_x(complete_bipartite(3, 3), 6), (0, 3)),
            ("C4 rare diag", *c4_rare_diagonals(0.01), (0, 2)),
            ("triangle", complete(3), uniform_x(complete(3), 3), (0, 1))]:
        a = alpha_proportional(edges, x)
        w, _, _ = fit_weights(edges, [a * xi for xi in x])
        ms, mu = product_probs(edges, w)
        n = max(max(e) for e in edges) + 1
        d = max(vertex_cover(edges, ms, mu, n))
        q = joint_vacancy(edges, ms, mu, *pair)
        print(f"{name:<16} alpha={a:.4f} d={d:.4f} q={q:.4f} "
              f"(1-d)^2={(1-d)**2:.4f} q-(1-d)^2={q-(1-d)**2:+.4f}")

    print("\n== 7. Greedy online (exact) vs stationary, C4 eps=0.01 ==")
    edges, x = c4_rare_diagonals(0.01)
    for name, order in [("diagonals last", [0, 1, 2, 3, 4, 5]),
                        ("diagonals first", [4, 5, 0, 1, 2, 3]),
                        ("mixed", [0, 4, 1, 5, 2, 3])]:
        r = greedy_rates_exact(edges, x, order)
        print(f"{name:<16} side={r[0]:.4f} diag={r[4]:.4f} min={min(r):.4f}")
    print(f"{'stationary prop':<16} min={alpha_proportional(edges, x):.4f}   "
          f"stationary LP min={lp_optimal_alpha(edges, x)[0]:.4f}")

    print("\n== 8. Stationary implementation simulation (Monte Carlo) ==")
    edges, x = c4_rare_diagonals(0.05)
    w, _, _ = fit_weights(edges, [0.36 * xi for xi in x])
    ms, mu = product_probs(edges, w)
    for name, order in [("sides first", list(range(6))),
                        ("diagonals first", [4, 5, 0, 1, 2, 3])]:
        freq = simulate_stationary(edges, x, ms, mu, order, 60000,
                                   random.Random(11))
        print(f"{name:<16} TV(empirical, mu) = {tv_distance(ms, mu, freq):.4f}")

    print("\n== 9. Insertion inequality ratios ==")
    edges, x = c4_rare_diagonals(0.05)
    ms = matchings(edges)
    w, _, _ = fit_weights(edges, [0.36 * xi for xi in x])
    _, mu = product_probs(edges, w, ms)
    print(f"feasible proportional law   max ratio = "
          f"{insertion_max_ratio(edges, x, ms, mu):.4f}")
    _, mu2 = product_probs(edges, [5.0] * 4 + [0.01] * 2, ms)
    print(f"overweight sides w=5        max ratio = "
          f"{insertion_max_ratio(edges, x, ms, mu2):.4f}")
    maximal = [mask for mask in ms
               if all((mask >> i & 1) or
                      any(mask >> j & 1 for j, (u, v) in enumerate(edges)
                          if u in edges[i] or v in edges[i])
                      for i in range(len(edges)))]
    mu3 = [1.0 / len(maximal) if mask in maximal else 0.0 for mask in ms]
    print(f"uniform over maximal match. max ratio = "
          f"{insertion_max_ratio(edges, x, ms, mu3):.4f} "
          f"({len(maximal)} maximal matchings)")

    print("\n== 10. Mixing k random feasible laws vs LP optimum ==")
    rng = random.Random(5)
    instances = []
    e1, x1 = c4_rare_diagonals(0.01)
    instances.append(("C4 eps=0.01", e1, x1))
    e2 = complete(4)
    instances.append(("K4 random x", e2, random_x(e2, 4, random.Random(9))))
    e3 = path(6)
    instances.append(("path6 random x", e3, random_x(e3, 6, random.Random(9))))
    for name, edges, x in instances:
        ms = matchings(edges)
        lp = lp_optimal_alpha(edges, x, ms)[0]
        pool = []
        for _ in range(64):
            w = [rng.random() * xi / (1 - xi) for xi in x]
            _, mu = product_probs(edges, w, ms)
            pool.append(rates(marginals(edges, ms, mu), x))
        line = f"{name:<15} LP={lp:.4f}  "
        for k in [1, 2, 4, 8, 16, 32, 64]:
            line += f"k={k}:{mixture_best_alpha(pool[:k])[0]:.4f}  "
        print(line)

    print("\n== 11. Slack: scale activation by s (vertex sums = s) ==")
    edges, x = c4_rare_diagonals(0.01)
    for s in [0.5, 0.7, 0.85, 1.0]:
        xs = [s * xi for xi in x]
        print(f"C4 eps=0.01 s={s:<5} prop={alpha_proportional(edges, xs):.4f} "
              f"LP={lp_optimal_alpha(edges, xs)[0]:.4f}")
    edges = cycle(6)
    x = uniform_x(edges, 6)
    for s in [0.5, 0.7, 0.85, 1.0]:
        xs = [s * xi for xi in x]
        print(f"C6 uniform  s={s:<5} prop={alpha_proportional(edges, xs):.4f} "
              f"LP={lp_optimal_alpha(edges, xs)[0]:.4f}")

    print("\n== 12. Parallel-edge bundle merging ==")
    edges = [(0, 1), (0, 1), (0, 1), (1, 2), (2, 0), (2, 3)]
    x = [0.2, 0.15, 0.1, 0.4, 0.4, 0.5]
    w = [0.18, 0.12, 0.08, 0.35, 0.3, 0.45]
    ms, mu = product_probs(edges, w)
    cov = vertex_cover(edges, ms, mu, 4)
    me, mx, mw, groups = merge_bundles(edges, x, w)
    mms, mmu = product_probs(me, mw)
    mcov = vertex_cover(me, mms, mmu, 4)
    print(f"vertex cover original = {[round(c, 6) for c in cov]}")
    print(f"vertex cover merged   = {[round(c, 6) for c in mcov]}")
    print(f"bundle x={mx[0]:.2f} w={mw[0]:.2f} group={groups[0]}")

    print("\n== 13. Entropy: LP optimum vs product law, same marginals ==")
    for name, edges, x in instances:
        ms = matchings(edges)
        _, mu_lp = lp_optimal_alpha(edges, x, ms)
        p_lp = marginals(edges, ms, mu_lp)
        w, err, _ = fit_weights(edges, p_lp, ms=ms)
        _, mu_prod = product_probs(edges, w, ms)
        print(f"{name:<15} H(LP mu)={entropy(mu_lp):.4f} "
              f"H(product, same marginals)={entropy(mu_prod):.4f} "
              f"fit err={err:.2e}")

    print("\n== 14. Side-weight curve, C4 eps=0.0001 (paper Fig. 1b) ==")
    edges, x = c4_rare_diagonals(0.0001)
    ms = matchings(edges)
    b_max = x[4] / (1 - x[4])
    for a in [0.0, 0.2, 0.366, 0.5, 0.7, 0.9, 0.9998]:
        _, mu = product_probs(edges, [a] * 4 + [b_max] * 2, ms)
        r = rates(marginals(edges, ms, mu), x)
        print(f"side weight a={a:<7} side rate={r[0]:.4f} "
              f"diag rate={r[4]:.4f} min={min(r):.4f}")
    mix, weights = mix2_c4(0.0001)
    print(f"mix of a=0 and a=max laws: min rate={mix:.6f}, "
          f"weight on diag-only law={weights[0]:.4f}")

    print("\n== 15. Enumeration size and weight-fit cost ==")
    for name, edges, n in [("path8", path(8), 8), ("cycle8", cycle(8), 8),
                           ("K4", complete(4), 4),
                           ("K3,3", complete_bipartite(3, 3), 6),
                           ("petersen", petersen(), 10)]:
        x = uniform_x(edges, n)
        t1 = time.time()
        w, err, iters = fit_weights(edges, [0.35 * xi for xi in x])
        print(f"{name:<9} edges={len(edges):<3} matchings={len(matchings(edges)):<5} "
              f"fit iters={iters:<3} err={err:.2e} "
              f"time={time.time()-t1:.3f}s")

    print(f"\ntotal benchmark time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
