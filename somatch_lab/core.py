"""Toy simulation of stationary online matching (arXiv:2612.28287).

Model (from the paper): a graph G=(V,E); each edge e is active
independently with known probability x_e, with sum of x_e over edges at
any vertex at most 1.  Edges arrive in an adversarial order; the
algorithm accepts/rejects on arrival and accepted edges must form a
matching of active edges.  A scheme is alpha-selectable if every edge
is accepted with probability at least alpha conditional on being
active, i.e. p_e / x_e >= alpha where p_e = Pr[e selected].  It is
stationary if the distribution mu over matchings is the same in every
arrival order.

Paper facts used here (Ru, Cao, Zhang, Zhao, 17 Dec 2026):
  * mu is stationarily realisable iff the insertion inequality
        (1 - x_e) mu(S+e) <= x_e mu(S)
    holds for every matching S and edge e with both endpoints free
    in S (Eq. 1).
  * A product law mu(M) proportional to prod_{e in M} w_e maximises
    entropy for its marginals; it is individually feasible iff
    (1 - x_e) w_e <= x_e for every e.  With q_uv = Pr[u, v both free]
    (joint vacancy), p_e = w_e q_uv (Eq. 2).
  * Proportional marginals p_e = alpha x_e: optimal guarantee
    (3 - sqrt(5))/2 = 0.38197 on bipartite graphs, exactly
    (sqrt(3) - 1)/2 = 0.36603 on general graphs (conjecture of
    Aminian-Niazadeh-Nuti, proved in the paper).  The extremal
    instance is a four-cycle with rarely active diagonals; no single
    product law (any weights) beats 0.36603 there.
  * Mixing two product laws (chosen before the first arrival) gives
    0.3718001 on general graphs; no stationary algorithm guarantees
    0.374181670 on simple graphs (0.374170324 with parallel edges).
  * Sharp joint-vacancy bound (Theorem 3.1): if a product law covers
    each vertex with probability at most d, then q_uv >= c(d) with
        c(d) = sqrt(d^2 + (1-d)^2) - d   for d <= 4/7   (four-cycle)
        c(d) = 1 - 3d/2                  for 4/7 < d < 2/3 (triangle)
        c(d) = 0                         for d >= 2/3.

Everything here is exact enumeration over matchings of small graphs
plus a small self-contained simplex LP solver used as the oracle for
the best stationary guarantee of a given instance.  Monte Carlo is
used only to simulate the paper's online implementation rule.
"""

from __future__ import annotations

import math
import random

# ---------------------------------------------------------------- graphs

def cycle(n):
    return [(i, (i + 1) % n) for i in range(n)]


def path(n):
    return [(i, i + 1) for i in range(n - 1)]


def complete(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def complete_bipartite(a, b):
    return [(i, a + j) for i in range(a) for j in range(b)]


def star(n):
    return [(0, i) for i in range(1, n)]


def petersen():
    outer = [(i, (i + 1) % 5) for i in range(5)]
    inner = [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
    spokes = [(i, 5 + i) for i in range(5)]
    return outer + inner + spokes


def c4_rare_diagonals(eps):
    """Four-cycle, sides active w.p. (1-eps)/2, diagonals w.p. eps."""
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)]
    x = [(1.0 - eps) / 2.0] * 4 + [eps] * 2
    return edges, x


def uniform_x(edges, n):
    deg = [0] * n
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    d = max(deg)
    return [1.0 / d] * len(edges)


def random_x(edges, n, rng, power=0.5):
    """Random activation probabilities, vertex sums scaled to max 1."""
    x = [rng.random() ** power for _ in edges]
    s = [0.0] * n
    for (u, v), xi in zip(edges, x):
        s[u] += xi
        s[v] += xi
    mx = max(s)
    return [xi / mx for xi in x]


def vertex_sums(edges, x, n):
    s = [0.0] * n
    for (u, v), xi in zip(edges, x):
        s[u] += xi
        s[v] += xi
    return s


# ------------------------------------------------------------- matchings

def matchings(edges):
    """All matchings as bitmasks over edge indices (exact enumeration)."""
    m = len(edges)
    out = []
    for mask in range(1 << m):
        used = 0
        ok = True
        for i, (u, v) in enumerate(edges):
            if mask >> i & 1:
                bits = (1 << u) | (1 << v)
                if used & bits:
                    ok = False
                    break
                used |= bits
        if ok:
            out.append(mask)
    return out


def covered_vertices(edges, mask):
    used = 0
    for i, (u, v) in enumerate(edges):
        if mask >> i & 1:
            used |= (1 << u) | (1 << v)
    return used


# ------------------------------------------------------------ product law

def product_probs(edges, w, ms=None):
    """mu(M) proportional to prod w_e over the matchings of the graph."""
    if ms is None:
        ms = matchings(edges)
    logw = [math.log(wi) if wi > 0 else -math.inf for wi in w]
    logs = []
    for mask in ms:
        s = 0.0
        for i in range(len(edges)):
            if mask >> i & 1:
                s += logw[i]
        logs.append(s)
    mx = max(logs)
    vals = [math.exp(s - mx) if s > -math.inf else 0.0 for s in logs]
    z = sum(vals)
    return ms, [v / z for v in vals]


def marginals(edges, ms, mu):
    p = [0.0] * len(edges)
    for mask, prob in zip(ms, mu):
        if prob == 0.0:
            continue
        for i in range(len(edges)):
            if mask >> i & 1:
                p[i] += prob
    return p


def vertex_cover(edges, ms, mu, n):
    cov = [0.0] * n
    for mask, prob in zip(ms, mu):
        used = covered_vertices(edges, mask)
        for v in range(n):
            if used >> v & 1:
                cov[v] += prob
    return cov


def joint_vacancy(edges, ms, mu, u, v):
    q = 0.0
    for mask, prob in zip(ms, mu):
        used = covered_vertices(edges, mask)
        if not (used >> u & 1) and not (used >> v & 1):
            q += prob
    return q


def rates(p, x):
    return [pi / xi if xi > 0 else math.inf for pi, xi in zip(p, x)]


def entropy(mu):
    return -sum(prob * math.log(prob) for prob in mu if prob > 0)


def feasible_weights(x, w, strong=False):
    """Individually feasible iff (1-x_e) w_e <= x_e (paper uses w_e<=x_e
    as a stronger sufficient bound in its constructions)."""
    if strong:
        return all(wi <= xi + 1e-12 for wi, xi in zip(w, x))
    return all((1.0 - xi) * wi <= xi + 1e-12 for wi, xi in zip(w, x))


# --------------------------------------------------------- weight fitting

def _solve_linear(a, b):
    """Gaussian elimination with partial pivoting (small dense systems)."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-14:
            m[piv][col] = 1e-14
        m[col], m[piv] = m[piv], m[col]
        for r in range(n):
            if r != col and m[r][col] != 0.0:
                f = m[r][col] / m[col][col]
                for c in range(col, n + 1):
                    m[r][c] -= f * m[col][c]
    return [m[i][n] / m[i][i] for i in range(n)]


def fit_weights(edges, target, ms=None, iters=200, tol=1e-12):
    """Fit product-law weights to target marginals by Newton iteration
    on log w (Jacobian = covariance of edge indicators).  Returns
    (w, max marginal error, iterations used)."""
    m = len(edges)
    if ms is None:
        ms = matchings(edges)
    ind = [[1.0 if mask >> i & 1 else 0.0 for i in range(m)] for mask in ms]
    lw = [0.0] * m

    def probs_of(lw_):
        logs = [sum(a * b for a, b in zip(row, lw_)) for row in ind]
        mx = max(logs)
        vals = [math.exp(s - mx) for s in logs]
        z = sum(vals)
        return [v / z for v in vals]

    def marg_of(mu):
        return [sum(mu[k] * ind[k][i] for k in range(len(ms)))
                for i in range(m)]

    err = math.inf
    for it in range(1, iters + 1):
        mu = probs_of(lw)
        p = marg_of(mu)
        err = max(abs(p[i] - target[i]) for i in range(m))
        if err < tol:
            return [math.exp(v) for v in lw], err, it
        cov = [[sum(mu[k] * ind[k][i] * ind[k][j] for k in range(len(ms)))
                - p[i] * p[j] for j in range(m)] for i in range(m)]
        for i in range(m):
            cov[i][i] += 1e-10
        step = _solve_linear(cov, [p[i] - target[i] for i in range(m)])
        t = 1.0
        for _ in range(40):
            lw2 = [lw[i] - t * step[i] for i in range(m)]
            if max(abs(v) for v in lw2) > 60:
                t /= 2
                continue
            p2 = marg_of(probs_of(lw2))
            if max(abs(p2[i] - target[i]) for i in range(m)) < err:
                break
            t /= 2
        lw = [lw[i] - t * step[i] for i in range(m)]
    mu = probs_of(lw)
    p = marg_of(mu)
    err = max(abs(p[i] - target[i]) for i in range(m))
    return [math.exp(v) for v in lw], err, iters


def alpha_proportional(edges, x, strong=False, ms=None, iters=34):
    """Largest alpha such that the product law with proportional
    marginals p_e = alpha x_e is individually feasible (bisection)."""
    if ms is None:
        ms = matchings(edges)
    lo, hi = 0.0, 0.95
    for _ in range(iters):
        a = 0.5 * (lo + hi)
        w, err, _ = fit_weights(edges, [a * xi for xi in x], ms=ms)
        if err < 1e-8 and feasible_weights(x, w, strong=strong):
            lo = a
        else:
            hi = a
    return lo


def alpha_single_law_c4(eps, grid=801):
    """Best min-rate of one symmetric product law (side weight a,
    diagonal weight at its feasibility max) on the rare-diagonal
    four-cycle, by fine grid over a."""
    edges, x = c4_rare_diagonals(eps)
    ms = matchings(edges)
    a_max = x[0] / (1.0 - x[0])
    b_max = x[4] / (1.0 - x[4])
    best = (0.0, 0.0, 0.0, 0.0)
    for k in range(grid):
        a = a_max * k / (grid - 1)
        w = [a] * 4 + [b_max] * 2
        _, mu = product_probs(edges, w, ms)
        r = rates(marginals(edges, ms, mu), x)
        v = min(r)
        if v > best[0]:
            best = (v, a, r[0], r[4])
    return best  # (min rate, side weight, side rate, diagonal rate)


# ------------------------------------------------------------------- LP

def _simplex_max(c, a_ub, b_ub, a_eq, b_eq):
    """Maximise c.x subject to a_ub x <= b_ub, a_eq x = b_eq, x >= 0.
    Two-phase tableau simplex with Bland-style smallest-index pivoting
    (small problems only).  Returns (objective, x)."""
    n = len(c)
    rows = []
    basis = []
    # inequality rows get slack variables; equality rows get artificials
    n_slack = len(a_ub)
    n_art = len(a_eq)
    total = n + n_slack + n_art
    for i, (row, b) in enumerate(zip(a_ub, b_ub)):
        r = [0.0] * (total + 1)
        for j, v in enumerate(row):
            r[j] = v
        r[n + i] = 1.0
        r[-1] = b
        if b < 0:  # flip to >= form with artificial instead of slack
            r = [-v for v in r]
            r[n + i] = -1.0
            # reuse an artificial slot appended below
            rows.append(r)
            basis.append(-1)
        else:
            rows.append(r)
            basis.append(n + i)
    art_start = n + n_slack
    art_used = 0
    for i, (row, b) in enumerate(zip(a_eq, b_eq)):
        r = [0.0] * (total + 1)
        sgn = 1.0 if b >= 0 else -1.0
        for j, v in enumerate(row):
            r[j] = sgn * v
        r[art_start + art_used] = 1.0
        r[-1] = sgn * b
        rows.append(r)
        basis.append(art_start + art_used)
        art_used += 1
    # rows flagged -1 (flipped inequalities) also need artificials
    extra = sum(1 for b in basis if b == -1)
    if extra:
        for r in rows:
            r[art_start:art_start] = [0.0] * extra
        # rebuild: simpler to extend width
        total += extra
        k = 0
        for i, b in enumerate(basis):
            if b == -1:
                rows[i][art_start + k] = 1.0
                basis[i] = art_start + k
                k += 1
        art_used += extra
    artificials = set(range(art_start, art_start + art_used))

    def pivot(rows, basis, obj):
        while True:
            # entering: smallest index with negative reduced cost
            enter = -1
            for j in range(total):
                if obj[j] < -1e-11:
                    enter = j
                    break
            if enter < 0:
                return obj
            leave, best_ratio = -1, math.inf
            for i, r in enumerate(rows):
                if r[enter] > 1e-11:
                    ratio = r[-1] / r[enter]
                    if ratio < best_ratio - 1e-12 or (
                            abs(ratio - best_ratio) <= 1e-12
                            and basis[i] < basis[leave]):
                        leave, best_ratio = i, ratio
            if leave < 0:
                raise ValueError("LP unbounded")
            piv = rows[leave][enter]
            rows[leave] = [v / piv for v in rows[leave]]
            for i, r in enumerate(rows):
                if i != leave and r[enter] != 0.0:
                    f = r[enter]
                    rows[i] = [v - f * w for v, w in zip(r, rows[leave])]
            if obj[enter] != 0.0:
                f = obj[enter]
                obj = [v - f * w for v, w in zip(obj, rows[leave])]
            basis[leave] = enter

    if artificials:
        obj = [0.0] * (total + 1)
        for j in artificials:
            obj[j] = 1.0  # maximise -sum artificials -> minimise sum
        for i, r in enumerate(rows):
            if basis[i] in artificials:
                obj = [v - w for v, w in zip(obj, r)]
        obj = pivot(rows, basis, obj)
        if obj[-1] < -1e-7:
            raise ValueError("LP infeasible")
        # drive artificials out of the basis
        for i, r in enumerate(rows):
            if basis[i] in artificials:
                for j in range(total):
                    if j not in artificials and abs(r[j]) > 1e-9:
                        piv = r[j]
                        rows[i] = [v / piv for v in r]
                        for k2, r2 in enumerate(rows):
                            if k2 != i and r2[j] != 0.0:
                                f = r2[j]
                                rows[k2] = [v - f * w
                                            for v, w in zip(r2, rows[i])]
                        basis[i] = j
                        break
    obj = [0.0] * (total + 1)
    for j in range(n):
        obj[j] = -c[j]
    for i, r in enumerate(rows):
        bcol = basis[i]
        if bcol < n and c[bcol] != 0.0:
            f = -c[bcol]
            obj = [v - f * w for v, w in zip(obj, r)]
    # forbid artificials re-entering
    for j in artificials:
        obj[j] = 1e6
    obj = pivot(rows, basis, obj)
    x = [0.0] * n
    for i, r in enumerate(rows):
        if basis[i] < n:
            x[basis[i]] = r[-1]
    return obj[-1], x


def lp_optimal_alpha(edges, x, ms=None):
    """Exact best stationary guarantee for this instance: maximise
    alpha over distributions mu on matchings subject to the insertion
    inequalities (1) and rate constraints p_e >= alpha x_e.
    Returns (alpha, mu)."""
    if ms is None:
        ms = matchings(edges)
    s = len(ms)
    idx = {mask: k for k, mask in enumerate(ms)}
    a_ub, b_ub = [], []
    for mask in ms:
        used = covered_vertices(edges, mask)
        for i, (u, v) in enumerate(edges):
            if not (mask >> i & 1) and not (used >> u & 1) \
                    and not (used >> v & 1):
                row = [0.0] * (s + 1)
                row[idx[mask | (1 << i)]] = 1.0 - x[i]
                row[idx[mask]] = -x[i]
                a_ub.append(row)
                b_ub.append(0.0)
    for i in range(len(edges)):
        row = [0.0] * (s + 1)
        for k, mask in enumerate(ms):
            if mask >> i & 1:
                row[k] = -1.0
        row[s] = x[i]
        a_ub.append(row)
        b_ub.append(0.0)
    c = [0.0] * s + [1.0]
    a_eq = [[1.0] * s + [0.0]]
    obj, sol = _simplex_max(c, a_ub, b_ub, a_eq, [1.0])
    return obj, sol[:s]


def mixture_best_alpha(rate_vectors):
    """Best min-rate achievable by mixing the given laws (each given
    by its per-edge rate vector): LP over mixing weights."""
    k = len(rate_vectors)
    m = len(rate_vectors[0])
    a_ub, b_ub = [], []
    for i in range(m):
        row = [-rate_vectors[j][i] for j in range(k)] + [1.0]
        a_ub.append(row)
        b_ub.append(0.0)
    c = [0.0] * k + [1.0]
    a_eq = [[1.0] * k + [0.0]]
    obj, sol = _simplex_max(c, a_ub, b_ub, a_eq, [1.0])
    return obj, sol[:k]


def insertion_max_ratio(edges, x, ms, mu):
    """Max over (S, e) of (1-x_e) mu(S+e) / (x_e mu(S)); stationary
    realisable iff <= 1."""
    idx = {mask: k for k, mask in enumerate(ms)}
    worst = 0.0
    for mask in ms:
        used = covered_vertices(edges, mask)
        for i, (u, v) in enumerate(edges):
            if not (mask >> i & 1) and not (used >> u & 1) \
                    and not (used >> v & 1):
                num = (1.0 - x[i]) * mu[idx[mask | (1 << i)]]
                den = x[i] * mu[idx[mask]]
                if den > 0:
                    worst = max(worst, num / den)
                elif num > 0:
                    return math.inf
    return worst


# ------------------------------------------------------- joint vacancy

def c_bound(d):
    """Theorem 3.1 sharp lower bound on joint vacancy."""
    if d <= 4.0 / 7.0:
        return math.sqrt(d * d + (1.0 - d) ** 2) - d
    if d < 2.0 / 3.0:
        return 1.0 - 1.5 * d
    return 0.0


def extremal_c4(t):
    """Equal-weight four-cycle: (joint vacancy of opposite vertices,
    vertex cover probability)."""
    z = 1.0 + 4 * t + 2 * t * t
    return 1.0 / z, (2 * t + 2 * t * t) / z


def extremal_triangle(t):
    z = 1.0 + 3 * t
    return 1.0 / z, 2 * t / z


# ------------------------------------------------------------- online sim

def greedy_rates_exact(edges, x, order):
    """Exact per-edge acceptance rates of the greedy online algorithm
    (accept iff active and both endpoints free) under a fixed arrival
    order, by enumerating all activation patterns."""
    m = len(edges)
    sel = [0.0] * m
    act = [0.0] * m
    for bits in range(1 << m):
        prob = 1.0
        for i in range(m):
            prob *= x[i] if bits >> i & 1 else (1.0 - x[i])
        used = 0
        for i in order:
            if bits >> i & 1:
                act[i] += prob
                u, v = edges[i]
                if not (used >> u & 1) and not (used >> v & 1):
                    sel[i] += prob
                    used |= (1 << u) | (1 << v)
    return [sel[i] / act[i] if act[i] > 0 else math.inf for i in range(m)]


def simulate_stationary(edges, x, ms, mu, order, trials, rng):
    """Paper's implementation: draw a tentative matching from mu;
    when e arrives, remove it if present leaving S; if e is active
    and both endpoints free in S, accept with probability
    mu(S+e) / (x_e (mu(S) + mu(S+e))).  Returns empirical frequencies
    over matchings (dict mask -> freq)."""
    idx = {mask: k for k, mask in enumerate(ms)}
    cum = []
    s = 0.0
    for prob in mu:
        s += prob
        cum.append(s)
    counts = {}
    for _ in range(trials):
        r = rng.random() * s
        k = next(i for i, c in enumerate(cum) if r <= c)
        cur = ms[k]
        for i in order:
            cur &= ~(1 << i)
            u, v = edges[i]
            used = covered_vertices(edges, cur)
            if rng.random() < x[i] and not (used >> u & 1) \
                    and not (used >> v & 1):
                mu_s = mu[idx[cur]]
                mu_se = mu[idx[cur | (1 << i)]]
                denom = x[i] * (mu_s + mu_se)
                if denom > 0 and rng.random() < mu_se / denom:
                    cur |= 1 << i
        counts[cur] = counts.get(cur, 0) + 1
    return {mask: c / trials for mask, c in counts.items()}


def tv_distance(ms, mu, freq):
    return 0.5 * sum(abs(mu[k] - freq.get(mask, 0.0))
                     for k, mask in enumerate(ms))


# ---------------------------------------------------------------- bundles

def merge_bundles(edges, x, w):
    """Merge parallel edges: bundle weight = sum of weights, bundle
    activation = sum of activations (paper, Sect. 2).  Returns
    (merged_edges, merged_x, merged_w, groups)."""
    groups = {}
    order = []
    for i, e in enumerate(edges):
        key = (min(e), max(e))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(i)
    merged_edges = order
    merged_x = [sum(x[i] for i in groups[k]) for k in order]
    merged_w = [sum(w[i] for i in groups[k]) for k in order]
    return merged_edges, merged_x, merged_w, [groups[k] for k in order]


# ------------------------------------------------------------------ marks

ALPHA_MAXENT_GENERAL = (math.sqrt(3.0) - 1.0) / 2.0     # 0.36603
ALPHA_BIPARTITE = (3.0 - math.sqrt(5.0)) / 2.0          # 0.38197
ALPHA_TWO_LAWS = 0.3718001                              # paper Thm 4.1
ALPHA_UPPER_SIMPLE = 0.374181670                        # paper Thm 5.1
ALPHA_UPPER_PARALLEL = 0.374170324
