"""Exact 3D digital genus of the conservative octree cascade, (6,26) convention.

chi_j / V = p1 - 3 pE + 3 pF - pC, each term an exact finite recursion over the
multinomial atoms (8 categories). Companion of cascade_genus.py (2D); see the
appendix of the J. Phys. A paper.

Precision: as in cascade_genus.py. States are integer count vectors, so no two
atoms can be confused; the test rho > nu is made once per count vector on its
double-precision log-density, and the probabilities are accumulated in double
precision. `exact=True` runs everything in rational arithmetic (`at_density`).
"""
from fractions import Fraction
from math import comb
import numpy as np
from cascade_genus import rational_weights, count_vectors, _log_density, _multinomial, _gap_midpoints

N = 8


def log_increments(weights):
    w = np.asarray(weights, float)
    w = w / w.sum()
    with np.errstate(divide='ignore'):
        return np.log(N * w)


def atoms(C, m):
    """Exact (position, probability) atoms of the m-level log-density, one per count vector."""
    ks = count_vectors(m, N)
    return (np.array([_log_density(k, C) for k in ks]),      # zero weight: -inf only if dealt
            np.array([_multinomial(k) / N ** m for k in ks]))


def _e4(s):
    """Fourth elementary symmetric polynomial of the values s (Newton's identities)."""
    p = [sum(v ** k for v in s) for k in range(1, 5)]
    e1 = p[0]
    e2 = (e1 * p[0] - p[1]) / 2
    e3 = (e2 * p[0] - e1 * p[1] + p[2]) / 3
    e4 = (e3 * p[0] - e2 * p[1] + e1 * p[2] - p[3]) / 4
    return e4


class GenusTheory3D:
    """Exact evaluator of p1, pE, pF, pC and chi/V at depth J."""

    def __init__(self, weights, J, exact=False):
        self.J, self.exact = J, exact
        self.C = tuple(log_increments(weights))
        self.ac = {m: atoms(self.C, m) for m in range(J + 1)}
        # count vectors are packed into one integer, radix J+1 (no carry: counts sum to <= J)
        self._child = tuple((J + 1) ** i for i in range(N))
        code = lambda k: sum(ki * b for ki, b in zip(k, self._child))
        q = Fraction if exact else (lambda a, b: a / b)
        self._q = q
        self._atoms = {m: [(code(k), q(_multinomial(k), N ** m)) for k in count_vectors(m, N)]
                       for m in range(J + 1)}
        ks = count_vectors(J, N)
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

    def gap_thresholds(self, lo=-np.inf, hi=np.inf, n_max=None, min_gap=1e-9):
        """Midpoints (in ln nu) of the gaps wider than min_gap between consecutive atoms of
        the level-J law; see GenusTheory.gap_thresholds. For the weights of the paper's
        appendix, where 0.05 x 0.21 = 0.07 x 0.15, the default skips the rounding-noise
        gaps between coincident atoms."""
        return _gap_midpoints(self._logrho, lo, hi, n_max, min_gap)

    def __call__(self, t):
        """Evaluate at log-density threshold t (= ln nu, unit-mean density)."""
        return self._evaluate({c: x > t for c, x in zip(self._codes, self._logrho)})

    def at_density(self, nu):
        """Evaluate at density threshold nu in rational arithmetic (needs exact=True)."""
        if not self.exact:
            raise ValueError('at_density needs GenusTheory3D(..., exact=True)')
        nu = Fraction(nu)
        return self._evaluate({c: r > nu for c, r in zip(self._codes, self._rho)})

    def _evaluate(self, on):
        """p1, pE, pF, pC, chi for the excursion set given as {count-vector code: bool}."""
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
            elif op == 'S':
                g = f[2]
                v = sum(p * ev(g, x + a) for a, p in at[f[1]])
            elif op == 'P1':
                v = sum(ev(f[1], x + c) for c in child) / N
            elif op == 'P2':
                s = [ev(f[1], x + c) for c in child]
                S = sum(s)
                v = (S * S - sum(u * u for u in s)) / (N * (N - 1))
            elif op == 'P4':
                v = _e4([ev(f[1], x + c) for c in child]) / comb(N, 4)
            elif op == 'F8':
                v = one
                for c in child:
                    v *= ev(f[1], x + c)
            memo[key] = v
            return v

        def inner(k, g):
            return sum(p * ev(g, a) for a, p in at[k])

        def wrapS(m, g):
            return ('S', m, g) if m > 0 else g

        def G(j, g):
            dn = 2 ** j - 1
            return sum(q(2 ** k, dn) * inner(k, ('P2', wrapS(j - 1 - k, g))) for k in range(j))

        def pe_po(j):
            L = 2 ** j
            return q(L // 2, L - 1), q(L // 2 - 1, L - 1)

        def F(j, g):
            if j == 1:
                return ev(('P4', g), 0)
            pe, po = pe_po(j)
            return pe * pe * inner(j - 1, ('P4', g)) + 2 * pe * po * G(j - 1, ('P2', g)) + po * po * F(j - 1, ('P1', g))

        def Cb(j, g):
            if j == 1:
                return ev(('F8', g), 0)
            pe, po = pe_po(j)
            return (pe ** 3 * inner(j - 1, ('F8', g)) + 3 * pe * pe * po * G(j - 1, ('P4', g))
                    + 3 * pe * po * po * F(j - 1, ('P2', g)) + po ** 3 * Cb(j - 1, ('P1', g)))

        psi = ('psi',)
        p1 = sum(p for a, p in at[J] if on[a])
        if not self.exact:
            p1 = float(p1)
        pE, pF, pC = G(J, psi), F(J, psi), Cb(J, psi)
        return p1, pE, pF, pC, p1 - 3 * pE + 3 * pF - pC


def chi626(on):
    """(6,26) digital Euler characteristic of a boolean 3D array."""
    n1 = on.sum()
    n2 = (on[:-1] & on[1:]).sum() + (on[:, :-1] & on[:, 1:]).sum() + (on[:, :, :-1] & on[:, :, 1:]).sum()
    n4 = ((on[:-1, :-1] & on[1:, :-1] & on[:-1, 1:] & on[1:, 1:]).sum()
          + (on[:-1, :, :-1] & on[1:, :, :-1] & on[:-1, :, 1:] & on[1:, :, 1:]).sum()
          + (on[:, :-1, :-1] & on[:, 1:, :-1] & on[:, :-1, 1:] & on[:, 1:, 1:]).sum())
    n8 = (on[:-1, :-1, :-1] & on[1:, :-1, :-1] & on[:-1, 1:, :-1] & on[:-1, :-1, 1:]
          & on[1:, 1:, :-1] & on[1:, :-1, 1:] & on[:-1, 1:, 1:] & on[1:, 1:, 1:]).sum()
    return int(n1 - n2 + n4 - n8)
