"""Exact digital genus of the 2D conservative (random-permutation) cascade.

Implements Result 1 of Sabiu, "Exact topology of conservative multiplicative
cascades" (J. Phys. A, JPhysA-125505): the ensemble-mean bulk digital Euler
density of the level-j excursion set {rho > nu} under the (4,8) adjacency
convention (4-connected foreground, 8-connected background),

    chi_j / A = p1 - pEh - pEv + pF ,

as an exact finite recursion over the multinomial atoms of the log-density
(no grid, no interpolation, no simulation), together with the matching
measurement on simulated fields and the finite-grid conversion.

    >>> from cascade_genus import genus_theory, genus_measured
    >>> th = genus_theory([0.42, 0.30, 0.20, 0.08], J=8, thresholds=[0.0, 1.0])
    >>> th['chi']

Conventions: J = depth = total number of multiplication steps (the field has
2^J cells per side); `multifrac(..., levels=J-1)` generates the same field.

Precision. A state of the recursion is an integer count vector (how many times
each weight was dealt along the path), never a floating-point log-density, so
no two atoms can be confused, however close. What remains in floating point:
  * the test rho > nu, made once per count vector on its double-precision
    log-density (sum of counts times ln(4 p_i)): a threshold is resolved unless
    it lies within the rounding error of that sum (below 1e-13 at J = 12) of
    an atom;
  * the probabilities, which are accumulated in double precision.
With `exact=True` the weights are read as rationals, the test rho > nu is made
in rational arithmetic (`at_density`) and the probabilities are Fractions, so
that no floating point enters at all (slow; meant for checks at small depth).
"""
import itertools
from fractions import Fraction
from math import factorial, fsum
import numpy as np

N = 4                     # b=2, d=2 children per parent


def log_increments(weights):
    w = np.asarray(weights, float)
    w = w / w.sum()
    with np.errstate(divide='ignore'):
        return np.log(N * w)   # c_i = ln(b^d p_i); -inf for a zero weight (rho = 0 cells)


def rational_weights(weights):
    """Normalized weights as exact rationals. An int, Fraction or string is taken as given;
    a float is read as its shortest decimal representation (0.1 means 1/10)."""
    w = [Fraction(x) if isinstance(x, (int, Fraction, str)) else Fraction(repr(float(x))) for x in weights]
    s = sum(w)
    return [x / s for x in w]


def count_vectors(m, n=N):
    """All vectors of n non-negative integers summing to m."""
    if n == 1:
        return [(m,)]
    return [(a,) + rest for a in range(m + 1) for rest in count_vectors(m - a, n - 1)]


def _log_density(k, C):
    # zero-count terms are skipped so that a zero weight (c_i = -inf) only enters when it
    # is actually dealt (0 * -inf would be nan)
    return fsum(ki * ci for ki, ci in zip(k, C) if ki > 0)


def _multinomial(k):
    p = factorial(sum(k))
    for ki in k:
        p //= factorial(ki)
    return p


def atoms(C, m):
    """Exact (position, probability) atoms of the m-level log-density, one per count vector."""
    ks = count_vectors(m, len(C))
    n = len(C)
    return (np.array([_log_density(k, C) for k in ks]),
            np.array([_multinomial(k) / n ** m for k in ks]))


def _gap_midpoints(pos, lo, hi, n_max, min_gap):
    """Midpoints of the gaps wider than min_gap between sorted atom positions."""
    u = np.unique(np.asarray(pos, float))
    wide = np.diff(u) > min_gap                 # (-inf, x) counts as a gap: its "midpoint" is -inf
    mids = 0.5 * (u[:-1] + u[1:])[wide]
    mids = mids[(mids >= lo) & (mids <= hi)]
    if n_max is not None and len(mids) > n_max:
        mids = mids[np.linspace(0, len(mids) - 1, n_max).round().astype(int)]
    return mids


class GenusTheory:
    """Exact evaluator of p1, pE (=pEh=pEv), pF and chi/A at depth J."""

    def __init__(self, weights, J, exact=False):
        self.J, self.exact = J, exact
        self.C = tuple(log_increments(weights))
        # float atoms of every level (kept for plotting and for callers of earlier versions)
        self.ac = {m: atoms(self.C, m) for m in range(J + 1)}
        # count vectors are packed into one integer, radix J+1 (no carry: counts sum to <= J)
        self._child = tuple((J + 1) ** i for i in range(N))
        code = lambda k: sum(ki * b for ki, b in zip(k, self._child))
        q = Fraction if exact else (lambda a, b: a / b)
        self._q = q
        self._atoms = {m: [(code(k), q(_multinomial(k), N ** m)) for k in count_vectors(m)]
                       for m in range(J + 1)}
        ks = count_vectors(J)
        self._codes = [code(k) for k in ks]
        self._logrho = [_log_density(k, self.C) for k in ks]
        if exact:
            g = [N * p for p in rational_weights(weights)]
            self._rho = []
            for k in ks:
                r = Fraction(1)
                for ki, gi in zip(k, g):
                    r *= gi ** ki
                self._rho.append(r)

    def __call__(self, t):
        """Evaluate at log-density threshold t (= ln nu, unit-mean density)."""
        return self._evaluate({c: x > t for c, x in zip(self._codes, self._logrho)})

    def at_density(self, nu):
        """Evaluate at density threshold nu (unit-mean density) in rational arithmetic.
        Needs exact=True; nu is anything Fraction accepts. Returns Fractions."""
        if not self.exact:
            raise ValueError('at_density needs GenusTheory(..., exact=True)')
        nu = Fraction(nu)
        return self._evaluate({c: r > nu for c, r in zip(self._codes, self._rho)})

    def _evaluate(self, on):
        """p1, pE, pF, chi for the excursion set given as {count-vector code: bool}."""
        child, at, J, q = self._child, self._atoms, self.J, self._q
        one, zero = q(1, 1), q(0, 1)
        memo = {}

        def ev(f, x):                       # f: functional tree, x: count-vector code
            key = (f, x)
            if key in memo:
                return memo[key]
            op = f[0]
            if op == 'psi':
                v = one if on[x] else zero
            elif op == 'S':                 # m-level descendant average
                g = f[2]
                v = sum(p * ev(g, x + a) for a, p in at[f[1]])
            elif op == 'P1':                # one child, Psi_1
                v = sum(ev(f[1], x + c) for c in child) / N
            elif op == 'P2':                # sibling pair without replacement, Psi_2
                s = [ev(f[1], x + c) for c in child]
                S = sum(s)
                v = (S * S - sum(u * u for u in s)) / (N * (N - 1))
            elif op == 'F4':                # all four children, Phi_4
                v = one
                for c in child:
                    v *= ev(f[1], x + c)
            memo[key] = v
            return v

        def inner(k, g):
            return sum(p * ev(g, a) for a, p in at[k])

        def G(j, g):                        # adjacent pair, eq. (7)
            dn = 2 ** j - 1
            return sum(q(2 ** k, dn) * inner(k, ('P2', ('S', j - 1 - k, g) if j - 1 - k > 0 else g))
                       for k in range(j))

        def F(j, g):                        # 2x2 plaquette, eq. (9)
            if j == 1:
                return ev(('F4', g), 0)
            L = 2 ** j
            pe = q(L // 2, L - 1)
            po = q(L // 2 - 1, L - 1)
            return pe * pe * inner(j - 1, ('F4', g)) + 2 * pe * po * G(j - 1, ('P2', g)) + po * po * F(j - 1, ('P1', g))

        p1 = sum(p for a, p in at[J] if on[a])
        if not self.exact:
            p1 = float(p1)
        pE = G(J, ('psi',))
        pF = F(J, ('psi',))
        return p1, pE, pF, p1 - 2 * pE + pF

    def gap_thresholds(self, lo=-np.inf, hi=np.inf, n_max=None, min_gap=1e-9):
        """Midpoints (in ln nu) of the gaps between consecutive atoms of the level-J law.

        Only gaps wider than min_gap are used. This selects thresholds; it merges nothing
        in the evaluation. For weights with exact multiplicative relations (a geometric
        ladder, say) coincident atoms differ by rounding noise in floating point, and the
        default skips those spurious gaps; pass min_gap=0 to obtain every gap."""
        return _gap_midpoints(self._logrho, lo, hi, n_max, min_gap)


def genus_theory(weights, J, thresholds):
    """Exact p1, pE, pF, chi (bulk densities) at the given ln(nu) thresholds."""
    th = GenusTheory(weights, J)
    out = np.array([th(t) for t in np.atleast_1d(thresholds)])
    return dict(p1=out[:, 0], pE=out[:, 1], pF=out[:, 2], chi=out[:, 3])


def finite_grid_chi(p1, pE, pF, Nside):
    """E[chi_{NxN}]/N^2 from the bulk densities, eq. (5): boundary factors do not cancel."""
    f = 1 - Fraction(1, Nside) if isinstance(pE, Fraction) else 1.0 - 1.0 / Nside
    return p1 - 2 * f * pE + f * f * pF


def euler_counts(on):
    """(V, E, F) counts of a boolean 2D array under the (4,8) convention."""
    V = int(on.sum())
    E = int((on[:, :-1] & on[:, 1:]).sum() + (on[:-1, :] & on[1:, :]).sum())
    F = int((on[:-1, :-1] & on[:-1, 1:] & on[1:, :-1] & on[1:, 1:]).sum())
    return V, E, F


def euler_characteristic(on):
    """Digital Euler characteristic, (4,8) convention: two diagonal pixels give 2."""
    V, E, F = euler_counts(on)
    return V - E + F


def bulk_densities(on):
    """Per-configuration (bulk) p1, pEh, pEv, pF of a boolean array."""
    p1 = on.mean()
    pEh = (on[:, :-1] & on[:, 1:]).mean()
    pEv = (on[:-1, :] & on[1:, :]).mean()
    pF = (on[:-1, :-1] & on[:-1, 1:] & on[1:, :-1] & on[1:, 1:]).mean()
    return p1, pEh, pEv, pF


def genus_measured(weights, J, thresholds, nreal=120, seed0=1, generator=None):
    """Bulk p1, pE, pF, chi (mean and standard error over nreal cascade realizations)."""
    if generator is None:
        import os, sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
        from multifrac import multifrac
        def generator(seed):
            f, _ = multifrac(weights, dim=2, size=2, levels=J - 1, verbose=False, seed=seed)
            return f
    thresholds = np.atleast_1d(thresholds)
    acc = np.empty((nreal, len(thresholds), 4))
    for r in range(nreal):
        f = generator(seed0 + r)
        lr = np.log(f / f.mean())
        for i, t in enumerate(thresholds):
            p1, pEh, pEv, pF = bulk_densities(lr > t)
            acc[r, i] = (p1, 0.5 * (pEh + pEv), pF, p1 - pEh - pEv + pF)
    mean = acc.mean(0)
    se = acc.std(0, ddof=1) / np.sqrt(nreal) if nreal > 1 else np.zeros_like(mean)
    keys = ('p1', 'pE', 'pF', 'chi')
    out = {k: mean[:, i] for i, k in enumerate(keys)}
    out.update({k + 'e': se[:, i] for i, k in enumerate(keys)})
    return out


def enumerate_depth2(weights, thresholds):
    """Exhaustive ensemble mean at J=2 over all 24^5 permutation configurations."""
    w = np.asarray(weights, float)
    w = w / w.sum()
    perms = np.array(list(itertools.permutations(range(4))))
    P = perms.shape[0]
    idx = np.array(list(itertools.product(range(P), repeat=4)))
    res = np.zeros((len(thresholds), 4))
    for a in range(P):
        rootw = w[perms[a]]
        field = np.empty((len(idx), 4, 4))
        for k in range(4):
            cw = w[perms[idx[:, k]]]
            r0, c0 = 2 * (k // 2), 2 * (k % 2)
            field[:, r0:r0 + 2, c0:c0 + 2] = (rootw[k] * cw).reshape(-1, 2, 2)
        with np.errstate(divide='ignore'):
            lr = np.log(field * 16.0)
        for i, t in enumerate(thresholds):
            on = lr > t
            p1 = on.mean(axis=(1, 2))
            pEh = (on[:, :, :-1] & on[:, :, 1:]).mean(axis=(1, 2))
            pEv = (on[:, :-1, :] & on[:, 1:, :]).mean(axis=(1, 2))
            pF = (on[:, :-1, :-1] & on[:, :-1, 1:] & on[:, 1:, :-1] & on[:, 1:, 1:]).mean(axis=(1, 2))
            res[i] += (p1.sum(), 0.5 * (pEh + pEv).sum(), pF.sum(), (p1 - pEh - pEv + pF).sum())
    res /= P ** 5
    return dict(p1=res[:, 0], pE=res[:, 1], pF=res[:, 2], chi=res[:, 3])


if __name__ == '__main__':
    import time
    w = [0.42, 0.30, 0.20, 0.08]
    # convention check
    d = np.zeros((3, 3), bool); d[0, 0] = d[1, 1] = True
    print('two diagonal pixels: chi =', euler_characteristic(d), '(4,8 convention gives 2)')
    th = GenusTheory(w, 2)
    thr = th.gap_thresholds()
    t0 = time.time()
    ex = genus_theory(w, 2, thr)
    en = enumerate_depth2(w, thr)
    for k in ('p1', 'pE', 'pF', 'chi'):
        print(f'J=2 exhaustive enumeration vs exact recursion, {k}: max|diff| = {np.abs(ex[k]-en[k]).max():.1e}')
    print(f'[{time.time()-t0:.0f}s]')
