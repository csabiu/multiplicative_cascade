"""Regression tests for the exact genus evaluators (2D and 3D).

The recursion is compared with direct calculations that share no code with it:
  depth 1: every permutation of the weights on the 2^d grid, counted cell by cell;
  depth 2: every pair, plaquette and block of the 4^d grid, averaged over the root
           permutation, with the cells inside one parent drawn without replacement.
Both are done in rational arithmetic, and the evaluator run with exact=True must
agree with them exactly. The weight sets include near-degenerate ones, whose atoms
differ by 1e-12 in relative terms, with thresholds placed between those atoms.

Run `python test_cascade_genus.py` (or pytest) from this directory.
"""
import itertools
import math
from fractions import Fraction

from cascade_genus import GenusTheory, rational_weights
from cascade_genus_3d import GenusTheory3D

# two weights that differ by 1e-13; the first set is the one of the referee report
NEAR_2D = ['0.1', '0.1000000000001', '0.3', '0.4999999999999']
NEAR_3D = ['0.02', '0.05', '0.0500000000001', '0.10', '0.12', '0.15', '0.21', '0.2999999999999']
SETS_2D = [NEAR_2D, ['0.42', '0.30', '0.20', '0.08'], ['0.40', '0.28', '0.19', '0.13'],
           ['0.56', '0.28', '0.14', '0.02'], [1, 1, 1, 0]]
SETS_3D = [NEAR_3D, ['0.02', '0.05', '0.07', '0.10', '0.12', '0.15', '0.21', '0.28'], [3, 2, 2, 1, 1, 1, 0, 0]]
FLOAT_TOL = 1e-13


def _floats(w):
    return [float(Fraction(x)) for x in w]


def _configurations(side, d):
    """Cells, axis-adjacent pairs, 2x2 plaquettes (and 2x2x2 blocks) of the open grid."""
    out = []
    for size in range(d + 1):
        cfgs = []
        for axes in itertools.combinations(range(d), size):
            for corner in itertools.product(*[range(side - (1 if a in axes else 0)) for a in range(d)]):
                cells = []
                for shift in itertools.product((0, 1), repeat=size):
                    c = list(corner)
                    for a, s in zip(axes, shift):
                        c[a] += s
                    cells.append(tuple(c))
                cfgs.append(cells)
        out.append(cfgs)
    return out


def _chi(p):
    return sum((-1) ** k * math.comb(len(p) - 1, k) * pk for k, pk in enumerate(p))


def direct_depth1(weights, nu, d):
    """Average over all n! permutations of the weights on the 2^d grid."""
    p = rational_weights(weights)
    n = len(p)
    cells = list(itertools.product((0, 1), repeat=d))
    cfgs = _configurations(2, d)
    tot = [0] * (d + 1)
    for perm in itertools.permutations(range(n)):
        on = {c: n * p[i] > nu for c, i in zip(cells, perm)}
        for k, cf in enumerate(cfgs):
            tot[k] += sum(all(on[c] for c in cells_) for cells_ in cf)
    return tuple(Fraction(t, math.factorial(n) * len(cf)) for t, cf in zip(tot, cfgs))


def direct_depth2(weights, nu, d):
    """Average over the 4^d grid. A configuration with m_k cells in its k-th parent is fully ON
    with probability mean over distinct root weights (i_1, i_2, ...) of prod_k h(i_k, m_k),
    h(i, m) being the chance that m distinct children of a parent of weight p_i are all ON."""
    p = rational_weights(weights)
    n = len(p)
    ff = lambda a, m: math.prod(range(a - m + 1, a + 1))          # falling factorial
    n_on = [sum(n * n * pi * pl > nu for pl in p) for pi in p]
    h = lambda i, m: Fraction(ff(n_on[i], m), ff(n, m))
    cache = {}

    def prob(pattern):
        if pattern not in cache:
            s = len(pattern)
            tot = sum(math.prod(h(i, m) for i, m in zip(idx, pattern))
                      for idx in itertools.permutations(range(n), s))
            cache[pattern] = tot / ff(n, s)
        return cache[pattern]

    out = []
    for cf in _configurations(4, d):
        tot = 0
        for cells in cf:
            parents = {}
            for c in cells:
                key = tuple(x // 2 for x in c)
                parents[key] = parents.get(key, 0) + 1
            tot += prob(tuple(sorted(parents.values())))
        out.append(tot / len(cf))
    return tuple(out)


def _thresholds(th):
    """One rational density threshold in every gap between distinct atoms, and one below all."""
    r = sorted(set(th._rho))
    return [r[0] / 2] + [(a + b) / 2 for a, b in zip(r[:-1], r[1:])]


def _compare(weights, J, d):
    Theory = GenusTheory if d == 2 else GenusTheory3D
    direct = direct_depth1 if J == 1 else direct_depth2
    ex, fl = Theory(weights, J, exact=True), Theory(_floats(weights), J)
    worst = 0.0
    thr = _thresholds(ex)
    for nu in thr:
        ref = direct(weights, nu, d)
        ref = ref + (_chi(ref),)
        got = ex.at_density(nu)
        assert tuple(got) == ref, (weights, J, nu, got, ref)          # exact, in rationals
        got = fl(math.log(nu) if nu > 0 else -math.inf)               # double precision
        worst = max(worst, max(abs(g - float(r)) for g, r in zip(got, ref)))
    assert worst < FLOAT_TOL, (weights, J, worst)
    return len(thr), worst


def test_referee_counterexample():
    """Depth 1, threshold between the two nearly equal atoms: pE = 1/2, chi = -1/4."""
    w = _floats(NEAR_2D)
    t = 0.5 * (math.log(4 * w[0]) + math.log(4 * w[1]))
    assert GenusTheory(w, 1)(t) == (0.75, 0.5, 0.0, -0.25)
    nu = (Fraction(4) * Fraction(NEAR_2D[0]) + Fraction(4) * Fraction(NEAR_2D[1])) / 2
    assert GenusTheory(NEAR_2D, 1, exact=True).at_density(nu) == (Fraction(3, 4), Fraction(1, 2), 0, Fraction(-1, 4))


def test_near_degenerate_3d_depth1():
    """Same construction in 3D: seven of eight voxels ON."""
    w = _floats(NEAR_3D)
    t = 0.5 * (math.log(8 * w[1]) + math.log(8 * w[2]))
    p1, pE, pF, pC, chi = GenusTheory3D(w, 1)(t)
    # two voxels OFF (0.02 and 0.05): pairs C(6,2)/C(8,2), plaquettes C(6,4)/C(8,4), block 0
    assert (p1, pC) == (0.75, 0.0)
    assert abs(pE - 15 / 28) < 1e-15 and abs(pF - 15 / 70) < 1e-15
    assert abs(chi - (0.75 - 45 / 28 + 45 / 70)) < 1e-15


def test_2d_depth1():
    return [_compare(w, 1, 2) for w in SETS_2D]


def test_2d_depth2():
    return [_compare(w, 2, 2) for w in SETS_2D]


def test_3d_depth1():
    return [_compare(w, 1, 3) for w in SETS_3D]


def test_3d_depth2():
    return [_compare(w, 2, 3) for w in SETS_3D]


def test_gap_thresholds_resolve_near_degenerate_atoms():
    """min_gap=0 returns the gap between the two nearly equal atoms; the default skips it."""
    th = GenusTheory(_floats(NEAR_2D), 1)
    assert len(th.gap_thresholds(min_gap=0)) == 3 and len(th.gap_thresholds()) == 2
    assert th(th.gap_thresholds(min_gap=0)[0])[1] == 0.5


if __name__ == '__main__':
    import time
    t0 = time.time()
    test_referee_counterexample()
    print('referee counterexample (2D, depth 1, threshold between atoms 1e-12 apart): pE = 0.5, chi = -0.25  ok')
    test_near_degenerate_3d_depth1()
    print('near-degenerate 3D set, depth 1, threshold between the two close atoms  ok')
    test_gap_thresholds_resolve_near_degenerate_atoms()
    for name, fn, sets in (('2D depth 1', test_2d_depth1, SETS_2D), ('2D depth 2', test_2d_depth2, SETS_2D),
                           ('3D depth 1', test_3d_depth1, SETS_3D), ('3D depth 2', test_3d_depth2, SETS_3D)):
        for w, (nthr, worst) in zip(sets, fn()):
            print(f'{name}, weights {[str(x) for x in w]}: {nthr} thresholds, '
                  f'rational mode equal to the direct calculation, double precision within {worst:.1e}')
    print(f'all tests passed [{time.time() - t0:.0f}s]')
