#!/usr/bin/env python3
"""
geocat_verify.py
================

Computer verification of the normal-form transformations in Appendix A of

    M. R. Jeffrey and P. C. C. R. Pereira,
    "A catastrophe theory of vector fields".

What is verified
----------------
Every check starts from a general planar vector field written as in (4.2),

    f(x,y) = ( a10 x + a01 y + a20 x^2/2 + a11 xy + a02 y^2/2 + ... ,
               b10 x + b01 y + b20 x^2/2 + b11 xy + b02 y^2/2 + ... ),

with a_ij, b_ij independent symbols (a_ij is the (i,j)-th partial derivative of the first
component at 0), restricted only by the conditions that define the branch in question (for
example tr Df(0,0) = 0 in the O branch).  It then takes the coordinate change Phi and time
rescaling psi printed in the appendix and confirms, in exact rational-function arithmetic,
that the transformation law (4.1),

    f~(Phi(u)) = psi(u) DPhi(u) f(u),

holds up to the stated jet, with f~ equal to the germ stated in the paper and with its
coefficients (q1, l1, m1, n1, L1, L2, K1, K2, K3) given by the paper's own formulas.  Checking
the law in this form needs no series inversion, so each PASS is a symbolic proof of the
statement.  The O-branch transformation (A.8)-(A.10) is applied stage by stage, exactly as
the appendix describes it.

Absolute values, square roots and signs are handled by splitting into sign cases (both are
checked) and by introducing positive symbols for square roots (e.g. delta = r^2).

A second group of checks (M1-M7) applies a completely general M, with nonlinear Phi and
non-constant psi, to each normal form and computes the exact factor by which each invariant is
multiplied.  This shows which quantities are invariant outright (delta, L1, L2), which have an
invariant sign (sign T, l1, m1 n1, q_r for even r, det S, K1) and which are invariant only in
their vanishing (q1, m1, n1, K2).

Checks marked FAIL show where the paper and the algebra disagree; a * marks a statement that
holds but needs a caveat.  Both are explained at the end of the report.

How to read a check
-------------------
Each check is a short function registered by the line  @check(id, title, refs)  above it; refs
gives the equations it tests, with their LaTeX labels in brackets.  The function returns True (PASS)
or False (FAIL).  Check A2.1 is annotated line by line; in outline, a transformation check reads

    J = Jets(names)                  the free symbols: every coefficient not fixed by the branch
    f = J.field(m, {...})            the general field (4.2) to order m; the dict imposes the branch
                                     conditions (in A2.1, a10 = eta a01 and b10 = eta b01: det Df = 0)
    Phi, psi = ...                   the coordinate change and time rescaling, typed in from the appendix
    g = [...]                        the normal form claimed, with its coefficient from the paper's formula
    is_zero(J.law_residual(g, f, Phi, psi, m))
                                     the m-jet of g(Phi(u)) - psi(u) DPhi(u) f(u) is identically zero,
                                     i.e. the law (4.1) holds and M takes f to g up to order m
    for s in (1, -1): ...            an absolute value |X| is handled by checking |X| = s X for both s

Comparisons are made with same(a, b) (for a == b), nonzero(a) and is_zero(R).  When one fails it
records the line of the check, the loop case (e.g. s = -1) and what did not cancel (the difference
a - b, factored where that is cheap, or the lowest-order terms of the residual), and the runner
prints this under the FAIL.  For example, the first equality of (4.11) once read
q1 = 1/2 a01^2 T B_{2,1}, without its factor 1/b01, and check A2.8 then reported

    A2.8    FAIL    0.42s  q1 in terms of the catastrophe functions: ...
                           (4.11) [q1andB], first equality
                           failed at line ...:  return same(q1_formula(P), HALF * a01**2 * T * B21)
                             lhs - rhs = a01**2*(b01 - 1)*(a01*eta + b01)*(...)/2

where the factor (b01 - 1) shows that the two sides differ by a factor of b01.  To add a check of
your own, copy the template beside the check registry.

Usage
-----
    python geocat_verify.py            run every check
    python geocat_verify.py -k A5      only checks whose id starts with A5 (or whose title contains it)
    python geocat_verify.py -v         also print the germs and invariants obtained
    python geocat_verify.py --list     list the checks without running them
    python geocat_verify.py --quick    skip the one slow check (M5, about a minute)

Requires Python 3.8+ and SymPy (tested with SymPy 1.14).  A full run takes a little over a
minute, almost all of it in M5; with --quick it takes a few seconds.
Equation numbers refer to the SIADS version of the paper; the LaTeX label is given with each.
"""

import argparse
import inspect
import linecache
import sys
import textwrap
import time
from math import factorial

from sympy import factor as sp_factor
from sympy.polys.domains import QQ
from sympy.polys.fields import field as frac_field
from sympy.polys.rings import PolyElement
from sympy.polys.rings import ring as poly_ring

HALF = QQ(1, 2)


# =============================================================================================
#  Jet engine: truncated series in (x, y) with coefficients in a field of rational functions
# =============================================================================================

class Jets:
    """Polynomials in x, y over Q(p1, ..., pk), truncated by total degree.

    The parameters p1..pk are the symbols of the problem (field coefficients, transformation
    coefficients, signs, ...).  Arithmetic is exact and canonical, so a residual is zero
    exactly when it simplifies to zero."""

    def __init__(self, names):
        self.K, *gens = frac_field(','.join(names), QQ)
        self.p = dict(zip(names, gens))
        self.R, self.x, self.y = poly_ring('x,y', self.K)
        self.zero, self.one = self.R.zero, self.R.one

    def __getitem__(self, name):
        return self.p[name]

    def syms(self, names):
        return [self.p[n] for n in names.split()]

    # --- basic jet operations ------------------------------------------------------------
    def jet(self, p, m):
        """m-jet: drop all terms of total degree > m."""
        return self.R.from_dict({e: c for e, c in p.terms() if sum(e) <= m}) if p else p

    def compose(self, p, U, m):
        """m-jet of p(U0(x,y), U1(x,y)), for jets U with U(0) = 0."""
        powers = []
        for k in (0, 1):
            pw = [self.one]
            for _ in range(m):
                pw.append(self.jet(pw[-1] * U[k], m))
            powers.append(pw)
        out = self.zero
        for (i, j), c in p.terms():
            if i + j <= m:
                out += c * self.jet(powers[0][i] * powers[1][j], m)
        return self.jet(out, m)

    def jacobian(self, F):
        return [[F[k].diff(self.x), F[k].diff(self.y)] for k in (0, 1)]

    def linear_part(self, F):
        return [[F[k].coeff(self.x), F[k].coeff(self.y)] for k in (0, 1)]

    def swap(self, p):
        """p(y, x)."""
        return self.R.from_dict({(j, i): c for (i, j), c in p.terms()}) if p else p

    # --- the transformation law (4.1) ----------------------------------------------------
    def law_residual(self, g, f, Phi, psi, m):
        """m-jet of  g(Phi(u)) - psi(u) DPhi(u) f(u),  which vanishes iff  M f = g  up to the m-jet."""
        J = self.jacobian(Phi)
        return [self.jet(self.compose(g[k], Phi, m)
                         - psi * (J[k][0] * f[0] + J[k][1] * f[1]), m) for k in (0, 1)]

    def inverse(self, Phi, m):
        """m-jet of Phi^{-1}, by fixed-point iteration u = A^{-1}(x - N(u))."""
        (a, b), (c, d) = self.linear_part(Phi)
        det = a * d - b * c
        Ai = [[d / det, -b / det], [-c / det, a / det]]
        N = [self.jet(Phi[k], m) - (self.linear_part(Phi)[k][0] * self.x
                                    + self.linear_part(Phi)[k][1] * self.y) for k in (0, 1)]
        X = [self.x, self.y]
        U = [Ai[k][0] * X[0] + Ai[k][1] * X[1] for k in (0, 1)]
        for _ in range(m - 1):
            NU = [self.compose(N[k], U, m) for k in (0, 1)]
            V = [X[k] - NU[k] for k in (0, 1)]
            U = [self.jet(Ai[k][0] * V[0] + Ai[k][1] * V[1], m) for k in (0, 1)]
        return U

    def apply(self, f, Phi, psi, m):
        """m-jet of  M f = (psi DPhi f) o Phi^{-1}."""
        J = self.jacobian(Phi)
        G = [self.jet(psi * (J[k][0] * f[0] + J[k][1] * f[1]), m) for k in (0, 1)]
        U = self.inverse(Phi, m)
        return [self.compose(G[k], U, m) for k in (0, 1)]

    # --- fields written as in (4.2) ------------------------------------------------------
    def field(self, m, values=None, A='a', B='b', start=1):
        """f = sum a_ij x^i y^j/(i! j!) etc. for start <= i+j <= m.  `values` fixes some
        coefficients (e.g. {'b01': -a10}); all others are the symbols a_ij, b_ij."""
        values = values or {}
        f = [self.zero, self.zero]
        for n in range(start, m + 1):
            for i in range(n, -1, -1):
                j = n - i
                for k, L in enumerate((A, B)):
                    name = f'{L}{i}{j}'
                    c = values[name] if name in values else self.p[name]
                    f[k] += c * self.x**i * self.y**j * QQ(1, factorial(i) * factorial(j))
        return f

    def coeffs(self, F):
        """Coefficients of a jet in the convention of (4.2): a_ij = (i! j!) [x^i y^j] F_1."""
        out = {}
        for k, L in enumerate('ab'):
            for (i, j), c in F[k].terms():
                out[f'{L}{i}{j}'] = c * factorial(i) * factorial(j)
        return lambda n: out.get(n, self.K.zero)


# =============================================================================================
#  Comparisons that explain themselves
# =============================================================================================
#
#  Every comparison inside a check is made with same(a, b), nonzero(a) or is_zero(R).  Each returns a
#  bool, exactly like a == b, a != 0 and "every component of R vanishes", but when the answer is not
#  the one the paper claims it also records the line of the check, the loop case (e.g. s = -1) and
#  what failed to cancel: the difference a - b, factored when that is cheap, or the lowest-order
#  terms of a residual.  The runner prints these records under any check that FAILs.

DIAG = []                                             # records for the check currently running
_LOOP_VARS = ('s', 'sg', 's4', 's6', 'sD', 'r', 'n', 'zero', 'case')
_HELPERS = {'_where', '_record', 'same', 'nonzero', 'is_zero'}


def _where():
    """Line number, source text and loop case of the check that called a comparison helper."""
    fr = inspect.currentframe()
    while fr is not None and fr.f_code.co_name in _HELPERS:
        fr = fr.f_back
    if fr is None:                                    # pragma: no cover
        return 0, '', {}
    code = linecache.getline(fr.f_code.co_filename, fr.f_lineno).strip()
    case = {k: fr.f_locals[k] for k in _LOOP_VARS
            if isinstance(fr.f_locals.get(k), (int, str)) and not isinstance(fr.f_locals.get(k), bool)}
    return fr.f_lineno, code, case


def _record(lines):
    line, code, case = _where()
    DIAG.append(dict(line=line, code=code, case=case, what=lines))
    return False


def _short(s, n=300):
    s = str(s)
    return s if len(s) <= n else s[:n] + f' ...  [{len(s)} characters in all]'


def _expr(c):
    """A coefficient as readable text: factored when it is small enough for that to be quick."""
    e = c.as_expr() if hasattr(c, 'as_expr') else c
    s = str(e)
    if len(s) < 1500:
        try:
            s = str(sp_factor(e))
        except Exception:                             # pragma: no cover
            pass
    return _short(s)


def _jet_terms(p, k=3):
    """The k lowest-order terms of a jet, as '[x^i y^j] coefficient'."""
    terms = sorted(p.terms(), key=lambda t: (sum(t[0]), -t[0][0]))
    out = [f'[x^{i} y^{j}]  {_expr(c)}' for (i, j), c in terms[:k]]
    if len(terms) > k:
        out.append(f'... and {len(terms) - k} more nonzero terms')
    return out


def _describe(d, label):
    if isinstance(d, PolyElement):
        return [f'{label} does not vanish; lowest-order terms:'] + ['    ' + t for t in _jet_terms(d)]
    return [f'{label} = {_expr(d)}']


def same(a, b):
    """a == b.  Lists and tuples are compared entry by entry.  On failure, records a - b."""
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return _record([f'lengths differ: {len(a)} and {len(b)}'])
        bad = []
        for i, (u, v) in enumerate(zip(a, b)):
            if u - v != 0:
                bad += _describe(u - v, f'entry {i + 1}: lhs - rhs')
        return not bad or _record(bad)
    d = a - b
    return d == 0 or _record(_describe(d, 'lhs - rhs'))


def nonzero(a):
    """a != 0.  On failure, records that a vanishes identically."""
    return a != 0 or _record(['expected a nonzero quantity, but it vanishes identically'])


def is_zero(R):
    """Every component of R vanishes; R is usually a residual from law_residual.  On failure,
    records the lowest-order terms that survive in each component."""
    bad = []
    for k, r in enumerate(R):
        if r != 0:
            bad += _describe(r, f'component {k + 1} of the residual')
    return not bad or _record(bad)


def show(J, F):
    return '( ' + str(F[0].as_expr()) + ' ,  ' + str(F[1].as_expr()) + ' )'


# =============================================================================================
#  Check registry and report
# =============================================================================================

#  Adding a check
#  --------------
#  Copy this template into the relevant section below, give it a new id, and run it on its own with
#  python geocat_verify.py -k <id>   (add -v to see anything printed with Out.info).
#
#  @check('A9.1', 'one line saying what the paper claims', '(equation numbers) [LaTeX labels]',
#         note=None)                    # a note marks the title with * and is printed at the end
#  def _():
#      J = Jets('a10 a01 a20 b02'.split())             # every free symbol, by name
#      x, y = J.x, J.y
#      a10, a01, a20, b02 = J.syms('a10 a01 a20 b02')
#      f = J.field(2, {'b01': -a10})                   # (4.2) to order 2; the dict imposes the branch
#                                                      # conditions, every other a_ij, b_ij is a symbol
#      Phi = [x + ..., a10 * x + a01 * y + ...]        # the paper's coordinate change
#      psi = J.one + ... * x                           # its time rescaling (J.one if there is none)
#      g = [y + ..., ...]                              # the normal form it claims
#      ok = is_zero(J.law_residual(g, f, Phi, psi, 2))   # the law (4.1), up to the 2-jet
#      ok &= same(my_formula(...), expected)           # any further identity
#      return ok
#
#  Practicalities.  A square root becomes a positive symbol: write delta = r**2 and use r.  An
#  absolute value becomes a loop,  for s in (1, -1):  with |X| = s*X.  Arithmetic is exact in the
#  rational functions of the symbols, so a check stops with ERROR if it divides by something that
#  vanishes identically; leave that symbol out instead (as A2.2 does).  Compare with same(), nonzero()
#  and is_zero() rather than == and != so that a FAIL explains itself.  When the normal form is not
#  known in advance, J.apply(f, Phi, psi, m) computes M f itself, and J.coeffs(F) reads off its
#  a_ij, b_ij in the convention of (4.2) (see the M checks).

CHECKS = []


def check(cid, title, refs, note=None, slow=False):
    """Register the function below it as check `cid`; `refs` names the equations it tests."""
    def deco(fn):
        CHECKS.append(dict(id=cid, title=title, refs=refs, fn=fn, note=note, slow=slow))
        return fn
    return deco


class Out:
    verbose = False

    @staticmethod
    def info(*a):
        if Out.verbose:
            print('          ', *a)


# =============================================================================================
#  A.1  G and I 1-jets
# =============================================================================================

@check('A1.1', 'G-branch 1-jet from a general f',
       '(A.2)->(4.5) [G0trans->Gjet]; det DPhi(0) = (A.3) [G0transcon]')
def _():
    J = Jets('a10 a01 b10 b01 c10 c01'.split())
    x, y = J.x, J.y
    a10, a01, b10, b01, c10, c01 = J.syms('a10 a01 b10 b01 c10 c01')
    f = J.field(1)
    T, D = a10 + b01, a10 * b01 - a01 * b10
    Phi = [c10 * x + c01 * y, (a10 * x + a01 * y) * c10 + (b10 * x + b01 * y) * c01]
    ok = is_zero(J.law_residual([y, -D * x + T * y], f, Phi, J.one, 1))
    (p, q), (r, s) = J.linear_part(Phi)
    ok &= same(p * s - q * r, a01 * c10**2 + (b01 - a10) * c10 * c01 - b10 * c01**2)
    return ok


@check('A1.2', 'rescaling (x,y,t)->(x/|T|,y,t/|T|) gives the G0 1-jet, both signs of T',
       '(4.5)->(4.7) [Gjet->G0jet], delta = D/T^2')
def _():
    J = Jets('T D'.split())
    x, y = J.x, J.y
    T, D = J.syms('T D')
    ok = True
    for s in (1, -1):                              # |T| = s T
        g = [y, -D / T**2 * x + s * y]
        ok &= is_zero(J.law_residual(g, [y, -D * x + T * y], [s * T * x, y], 1 / (s * T), 1))
    return ok


@check('A1.3', 'I+ : Df = alpha*Id, time rescaling psi = 1/|alpha| gives +-(x,y)',
       '(4.8) [Ijet], proof of Prop 4.6')
def _():
    J = Jets(['al'])
    x, y = J.x, J.y
    al = J['al']
    ok = True
    for s in (1, -1):
        ok &= is_zero(J.law_residual([s * x, s * y], [al * x, al * y], [x, y], 1 / (s * al), 1))
    return ok


@check('A1.4', 'I- : (A.4) gives (y, x) when tr Df = 0, [Df]^2 = alpha^2 Id, a01 != 0',
       '(A.4)->(4.8) [Itrans->Ijet]; det DPhi(0) = |alpha| a01')
def _():
    J = Jets('a10 a01 al'.split())        # al = |alpha| > 0, with alpha^2 = a10^2 + a01 b10
    x, y = J.x, J.y
    a10, a01, al = J.syms('a10 a01 al')
    f = J.field(1, {'b01': -a10, 'b10': (al**2 - a10**2) / a01})
    ok = is_zero(J.law_residual([y, x], f, [al * x, a10 * x + a01 * y], 1 / al, 1))
    (p, q), (r, s) = J.linear_part([al * x, a10 * x + a01 * y])
    ok &= same(p * s - q * r, al * a01)
    return ok


@check('A1.5', 'I- with a01 = 0 != b10: (A.4) after the exchange (A.1)',
       '(A.4)+(A.1) [Itrans, swap]')
def _():
    J = Jets('a10 b10'.split())
    x, y = J.x, J.y
    a10, b10 = J.syms('a10 b10')
    ok = True
    for s in (1, -1):                       # alpha^2 = a10^2, |alpha| = s a10
        al = s * a10
        f = J.field(1, {'a01': 0, 'b01': -a10, 'b10': b10})
        # swapped field f' = S f o S has a'10 = b01, a'01 = b10, b'10 = a01, b'01 = a10
        Phi_p = [al * x, -a10 * x + b10 * y]       # (A.4) built from the swapped coefficients
        Phi = [J.swap(P) for P in Phi_p]          # Phi = Phi' o S
        ok &= is_zero(J.law_residual([y, x], f, Phi, 1 / al, 1))
    return ok


@check('A1.6', 'I- with a01 = b10 = 0, alpha = a10 = -b01: (A.5) gives (y, x), both signs of alpha',
       '(A.5)->(4.8) [Itrans00->Ijet]')
def _():
    J = Jets(['p'])                          # |alpha| = p > 0
    x, y = J.x, J.y
    p = J['p']
    ok = True
    for s in (1, -1):
        al = s * p
        f = [al * x, -al * y]
        ok &= is_zero(J.law_residual([y, x], f, [p * (x + y), al * (x - y)], 1 / p, 1))
    return ok


# =============================================================================================
#  A.2  G 2-jet (fold)
# =============================================================================================
#
#  (4.10):  q1 = -1/2 a01^3 T Q(-chi, eta),  chi = b01/a01,  eta = a10/a01,  T = a10 + b01,
#           Q(u, v) = (a20 u + b20) - (eta + v)(a11 u + b11) - (eta^2 chi/u)(a02 u + b02).
#  Q is only ever evaluated at u = eta or u = -chi, where eta^2 chi/u equals eta chi or -eta^2
#  (the note after (4.10)).  In code this cancellation MUST be done, by expanding in the a_ij, b_ij,
#  before any values are substituted: evaluated literally, eta^2 chi/u is 0/0 at u = eta when
#  a10 = 0, and at u = -chi when b01 = 0, and both are legitimate G-cases.  Q_paper below is the
#  literal definition, kept only so that check A2.1 can confirm it agrees with the expanded forms;
#  Q_at_eta and Q_at_mchi are those expanded forms, and are what every other check uses.

def Q_paper(P, u, v):
    a01, b01, eta, a20, a11, a02, b20, b11, b02 = P
    chi = b01 / a01
    return (a20 * u + b20) - (eta + v) * (a11 * u + b11) - eta**2 * chi / u * (a02 * u + b02)


def Q_at_eta(P, v):
    """Q(eta, v), with eta^2 chi/eta written as eta chi (the old Q(lambda) of the appendix)."""
    a01, b01, eta, a20, a11, a02, b20, b11, b02 = P
    chi = b01 / a01
    return (eta * a20 + b20) - (eta + v) * (eta * a11 + b11) - eta * chi * (eta * a02 + b02)


def Q_at_mchi(P):
    """Q(-chi, eta), with eta^2 chi/(-chi) written as -eta^2."""
    a01, b01, eta, a20, a11, a02, b20, b11, b02 = P
    chi = b01 / a01
    return (b20 - a20 * chi) - 2 * eta * (b11 - a11 * chi) + eta**2 * (b02 - a02 * chi)


def q1_formula(P):
    """(4.10): q1 = -1/2 a01^3 T Q(-chi, eta)."""
    a01, b01, eta = P[:3]
    return -HALF * a01**3 * (eta * a01 + b01) * Q_at_mchi(P)


def gtrans1(J, P, s):
    """(A.6), with Q(u,v), chi, eta from (4.10); |T| = s T."""
    a01, b01, eta, a20, a11, a02, b20, b11, b02 = P
    x, y = J.x, J.y
    T = eta * a01 + b01
    aT = s * T
    chi = b01 / a01
    pre = 1 / (a01**2 * aT**3)
    Phi = [(x + HALF * (a01 * Q_at_eta(P, -chi) / T**2 + (a02 * chi - 2 * a11 - b02) / (2 * a01)) * x**2
            - a02 / (2 * a01) * x * y) * pre,
           (eta * a01 * x + a01 * y + a01 * Q_at_eta(P, eta) / (2 * T) * x**2
            - (a02 * eta + b02) / 2 * x * y) * pre / aT]
    psi = 1 / aT - a01 * Q_at_eta(P, -chi) / aT**3 * x
    return Phi, psi


G_NAMES = 'a01 b01 eta a20 a11 a02 b20 b11 b02'.split()


@check('A2.1', 'fold 2-jet (y + q1 x^2, +-y) from a general f with det Df = 0 != tr Df, a01 != 0',
       '(A.6)->(4.9) with q1 from (4.10) [Gtrans1->G1, Gq1]')
def _():
    # This check is annotated line by line, as a guide to reading the others.
    #
    # (1) The symbols.  Jets(names) makes each name an independent symbol, so everything below holds
    #     for all values of them at once.  On the G-branch det Df(0,0) = 0, so the first column of Df
    #     is eta times the second: a10 = eta a01 and b10 = eta b01.  The free symbols are then the
    #     nine in G_NAMES.
    J = Jets(G_NAMES)
    x, y = J.x, J.y
    P = tuple(J.syms(' '.join(G_NAMES)))              # (a01, b01, eta, a20, a11, a02, b20, b11, b02)
    a01, b01, eta = P[:3]
    chi = b01 / a01                                   # chi and eta as defined with (4.10)
    # (2) Q(u, v) of (4.10), typed in literally, agrees with the expanded forms the code uses.
    ok = same(Q_paper(P, -chi, eta), Q_at_mchi(P))
    ok &= same(Q_paper(P, eta, -chi), Q_at_eta(P, -chi))
    ok &= same(Q_paper(P, eta, eta), Q_at_eta(P, eta))
    ok &= same(q1_formula(P), -HALF * a01**3 * (eta * a01 + b01) * Q_paper(P, -chi, eta))
    # (3) The general field (4.2) to second order, with the branch condition imposed: the dict fixes
    #     a10 and b10, and every other a_ij, b_ij is the symbol of that name.
    f = J.field(2, {'a10': eta * a01, 'b10': eta * b01})
    # (4) The coefficient the paper claims, from its own formula (4.10).
    q1 = q1_formula(P)
    # (5) |T| appears in (A.6), so both signs of T = tr Df(0,0) = eta a01 + b01 are checked: |T| = s T.
    for s in (1, -1):
        Phi, psi = gtrans1(J, P, s)                   # (A.6), typed in from the appendix
        g = [y + q1 * x**2, s * y]                    # the normal form (4.9); its +-y is sign(T) y
        # (6) The proof: the 2-jet of g(Phi(u)) - psi(u) DPhi(u) f(u) vanishes identically, so the
        #     law (4.1) holds and M = (Phi, psi) takes f to g up to second order.  Were it not so,
        #     the runner would print the terms of this residual that survive.
        ok &= is_zero(J.law_residual(g, f, Phi, psi, 2))
    Out.info('q1 =', q1.as_expr())                     # printed with -v
    return ok


@check('A2.2', '(A.6) and (4.10) also hold when b01 = 0 or a10 = 0, with eta^2 chi/u expanded as noted after (4.10)',
       '(A.6)->(4.9), (4.10) and the note after it [Gtrans1, Gq1]')
def _():
    # Df = [[a10, a01], [0, 0]] (b01 = 0) and [[0, a01], [0, b01]] (a10 = 0).  Q_at_eta and Q_at_mchi
    # are the expanded forms, so substituting the zero is safe; Q_paper would divide by zero here.
    ok = True
    for zero in ('b01', 'eta'):
        names = [n for n in G_NAMES if n != zero]
        J = Jets(names)
        x, y = J.x, J.y
        vals = {n: (J.K.zero if n == zero else J[n]) for n in G_NAMES}
        P = tuple(vals[n] for n in G_NAMES)
        a01, b01, eta = P[:3]
        f = J.field(2, {'a10': eta * a01, 'b10': eta * b01, 'b01': b01})
        q1 = q1_formula(P)
        for s in (1, -1):
            Phi, psi = gtrans1(J, P, s)
            ok &= is_zero(J.law_residual([y + q1 * x**2, s * y], f, Phi, psi, 2))
    return ok


@check('A2.3', 'a01 = 0 != b10: (A.6) after the exchange (A.1), both sub-cases',
       '(A.6)+(A.1) [Gtrans1, swap]; the swap a_ij <-> b_ji after (4.10)')
def _():
    names = 'a10 b10 b01 a20 a11 a02 b20 b11 b02'.split()
    ok = True
    for case in ('a10=0', 'b01=0'):          # rank one with a01 = 0 forces a10 b01 = 0
        J = Jets(names)
        x, y = J.x, J.y
        a10, b10, b01, a20, a11, a02, b20, b11, b02 = J.syms(' '.join(names))
        if case == 'a10=0':
            a10 = J.K.zero
        else:
            b01 = J.K.zero
        f = J.field(2, {'a01': 0, 'a10': a10, 'b01': b01, 'b10': b10})
        # swapped coefficients  a'_ij = b_ji,  b'_ij = a_ji :  (a'01, b'01, eta', a'20, a'11, a'02, b'20, b'11, b'02)
        Pp = (b10, a10, b01 / b10, b02, b11, b20, a02, a11, a20)
        q1 = q1_formula(Pp)
        for s in (1, -1):
            Phi_p, psi_p = gtrans1(J, Pp, s)
            Phi = [J.swap(P) for P in Phi_p]
            psi = J.swap(psi_p)
            ok &= is_zero(J.law_residual([y + q1 * x**2, s * y], f, Phi, psi, 2))
    return ok


def a7(J, b01, a20, a11, a02, b20, b11, b02, s):
    """(A.7), with s = sign(b01); returns Phi, psi and q1 = a20/(2|b01|)."""
    x, y = J.x, J.y
    ab = s * b01
    Phi = [x + y + (1 / b01) * ((a20 - a11) * x * y + QQ(1, 4) * (a20 - a02 - 2 * b02) * y**2),
           (1 / ab) * (b01 * y + HALF * b20 * x**2 - HALF * b02 * y**2)]
    psi = (1 / ab) * (1 - b11 / b01 * x)
    return Phi, psi, a20 / (2 * ab)


@check('A2.4', 'a01 = b10 = 0, b01 != 0: (A.7) gives (4.9) with q1 = a20/(2|b01|)',
       '(A.7)->(4.9) [unlabelled, after Gtrans1]')
def _():
    names = 'b01 a20 a11 a02 b20 b11 b02'.split()
    J = Jets(names)
    x, y = J.x, J.y
    b01, a20, a11, a02, b20, b11, b02 = J.syms(' '.join(names))
    f = J.field(2, {'a10': 0, 'a01': 0, 'b10': 0})
    ok = True
    for s in (1, -1):
        Phi, psi, q1 = a7(J, b01, a20, a11, a02, b20, b11, b02, s)
        ok &= is_zero(J.law_residual([y + q1 * x**2, s * y], f, Phi, psi, 2))
        (p, q), (r, t) = J.linear_part(Phi)
        ok &= nonzero(p * t - q * r)
    return ok


@check('A2.5', 'a01 = b10 = 0 = b01, a10 != 0: (A.7) after the exchange (A.1), q1 = b02/(2|a10|)',
       '(A.7)+(A.1) [swap]; the case b01 = 0 != a10 after (4.10)')
def _():
    names = 'a10 a20 a11 a02 b20 b11 b02'.split()
    J = Jets(names)
    x, y = J.x, J.y
    a10, a20, a11, a02, b20, b11, b02 = J.syms(' '.join(names))
    f = J.field(2, {'a01': 0, 'b10': 0, 'b01': 0})
    ok = True
    for s in (1, -1):
        # swapped: b'01 = a10, a'20 = b02, a'11 = b11, a'02 = b20, b'20 = a02, b'11 = a11, b'02 = a20
        Phi_p, psi_p, q1 = a7(J, a10, b02, b11, b20, a02, a11, a20, s)
        ok &= same(q1, b02 / (2 * s * a10))
        Phi, psi = [J.swap(P) for P in Phi_p], J.swap(psi_p)
        ok &= is_zero(J.law_residual([y + q1 * x**2, s * y], f, Phi, psi, 2))
    return ok


@check('A2.6', 'q1 is reproduced on the normal form (invariance under repeated M)',
       '(4.10) applied to (4.9) [Gq1, G1]')
def _():
    J = Jets(['q'])
    x, y = J.x, J.y
    q = J['q']
    ok = True
    for s in (1, -1):
        c = J.coeffs([y + q * x**2, s * y])
        a01 = c('a01')
        P = (a01, c('b01'), c('a10') / a01, c('a20'), c('a11'), c('a02'), c('b20'), c('b11'), c('b02'))
        ok &= same(q1_formula(P), q)
    return ok


def B2(J, f):
    """B_{2,1} and B_{2,2} of (6.2) at the origin."""
    x, y = J.x, J.y
    fx = [F.diff(x) for F in f]
    fy = [F.diff(y) for F in f]
    B1 = fx[0] * fy[1] - fy[0] * fx[1]
    at0 = lambda e: dict(e.terms()).get((0, 0), J.K.zero)      # value at the origin
    B21 = B1.diff(x) * fy[1] - B1.diff(y) * fx[1]
    B22 = fx[0] * B1.diff(y) - fy[0] * B1.diff(x)
    return at0(B21), at0(B22)


@check('A2.7', 'q1 in terms of the catastrophe functions: q1 = -1/2 a01 T B_{2,2}',
       '(4.11) [q1andB], second equality; B from (6.2) [Bcorank1]')
def _():
    J = Jets(G_NAMES)
    P = tuple(J.syms(' '.join(G_NAMES)))
    a01, b01, eta = P[:3]
    f = J.field(2, {'a10': eta * a01, 'b10': eta * b01})
    B21, B22 = B2(J, f)
    return same(q1_formula(P), -HALF * a01 * (eta * a01 + b01) * B22)


@check('A2.8', 'q1 in terms of the catastrophe functions: q1 = a01^2 T B_{2,1}/(2 b01), and B_{2,1} = -chi B_{2,2}',
       '(4.11) [q1andB], first equality; B from (6.2) [Bcorank1]')
def _():
    J = Jets(G_NAMES)
    P = tuple(J.syms(' '.join(G_NAMES)))
    a01, b01, eta = P[:3]
    T = eta * a01 + b01
    f = J.field(2, {'a10': eta * a01, 'b10': eta * b01})
    B21, B22 = B2(J, f)
    ok = same(q1_formula(P), a01**2 * T * B21 / (2 * b01))   # (4.11), first equality (needs b01 != 0)
    ok &= same(B21, -(b01 / a01) * B22)                        # so it agrees with the second (check A2.7)
    return ok


# =============================================================================================
#  A.3  O 3-jet (Hopf), staged transformation
# =============================================================================================

def lyapunov_l1(a, d, r):
    """(4.20): l1 = (Q3 - Q2/delta)/(6 a01 sqrt(delta)), with sqrt(delta) = r."""
    a10, a01, b10, b01 = a('a10'), a('a01'), a('b10'), a('b01')
    Q3 = a01 * (a('a30') + a('b21')) - b10 * (a('a12') + a('b03')) + 2 * b01 * (a('a21') + a('b12'))
    alpha, beta = (a10, a01), (b10, b01)
    B = [[a('a20'), a('a11'), a('a02')], [a('b20'), a('b11'), a('b02')]]
    A = [-a01, a10, b10]
    vBA = lambda v: sum(v[i] * B[i][k] * A[k] for i in range(2) for k in range(3))
    cross = lambda u, v: u[0] * v[1] - u[1] * v[0]
    Q2 = ((a('a11') + a('b02')) * (vBA(beta) + b01 * cross((a('a20'), a('a11')), beta))
          + (a('a20') + a('b11')) * (vBA(alpha) + a10 * cross((a('b11'), a('b02')), alpha)))
    return (Q3 - Q2 / d) / (6 * a01 * r)


_O_CACHE = {}


def o_chain():
    """Apply (A.8), (A.9), (A.10) in turn to a general 3-jet with tr Df = 0 < det Df."""
    if _O_CACHE:
        return _O_CACHE
    names = 'a10 a01 r a20 a11 a02 b20 b11 b02 a30 a21 a12 a03 b30 b21 b12 b03'.split()
    J = Jets(names)
    x, y = J.x, J.y
    a10, a01, r = J.syms('a10 a01 r')
    d = r**2                                              # delta = det Df(0,0) = r^2 > 0
    vals = {'b01': -a10, 'b10': -(d + a10**2) / a01}      # tr Df = 0, det Df = delta
    f = J.field(3, vals)
    b01 = vals['b01']
    # stage 1, (A.8)
    f1 = J.apply(f, [x, -b01 * x + a01 * y], J.one, 3)
    A = J.coeffs(f1)
    # stage 2, (A.9), in terms of the stage-1 coefficients  \bar a_ij, \bar b_ij
    phi2 = [x - (A('b20') + 2 * (A('a11') + A('b02')) * d) / (6 * d) * x**2
              + (A('a20') + A('b11') - A('a02') * d) / (3 * d) * x * y
              - (2 * A('b20') - (2 * A('a11') - A('b02')) * d) / (6 * d**2) * y**2,
            y + (A('a20') - 2 * A('b11') + 2 * A('a02') * d) / 6 * x**2
              + (A('b20') - (A('a11') + A('b02')) * d) / (3 * d) * x * y
              + (2 * A('a20') + 2 * A('b11') + A('a02') * d) / (6 * d) * y**2]
    f2 = J.apply(f1, phi2, J.one, 3)
    B = J.coeffs(f2)
    # stage 3, (A.10), in terms of the stage-2 coefficients  \bar\bar a_ij, \bar\bar b_ij
    phi3 = [x - (B('b21') + (B('a12') + B('b03')) * d) / (6 * d) * x**2 * y
              - (B('b30') - 3 * B('a21') * d) / (12 * d**2) * x * y**2
              - (2 * B('b21') + (B('b03') - B('a12')) * d) / (12 * d**2) * y**3,
            y / r + B('b30') / (6 * d * r) * x**2 * y
              + (2 * B('b21') - (B('a12') + B('b03')) * d) / (12 * d * r) * x * y**2
              + (B('b30') + 3 * (B('a21') + B('b12')) * d + B('a03') * d**2) / (24 * d**2 * r) * y**3]
    psi3 = 1 / r + (B('b30') + (B('b12') - B('a21')) * d - B('a03') * d**2) / (8 * d**2 * r) * y**2
    f3 = J.apply(f2, phi3, psi3, 3)
    a = lambda n: vals[n] if n in vals else J[n]
    _O_CACHE.update(J=J, f1=f1, f2=f2, f3=f3, l1=lyapunov_l1(a, d, r), d=d)
    return _O_CACHE


@check('A3.1', 'stage (A.8) gives the Jacobian [[0,1],[-delta,0]]', '(A.8) [Otrans1]')
def _():
    C = o_chain()
    J, f1, d = C['J'], C['f1'], C['d']
    A = J.coeffs(f1)
    return same((A('a10'), A('a01'), A('b10'), A('b01')), (0, 1, -d, 0))


@check('A3.2', 'stage (A.9) removes every quadratic term', '(A.9) [Otrans2]')
def _():
    C = o_chain()
    J, f2 = C['J'], C['f2']
    B = J.coeffs(f2)
    return all([same(B(n), 0) for n in 'a20 a11 a02 b20 b11 b02'.split()])


@check('A3.3', 'stage (A.10) gives (y + l1 x^3, -x) with l1 equal to (4.20)',
       '(A.8)-(A.10)->(4.14), l1 from (4.20) [Otrans3->O3, lyapab]')
def _():
    C = o_chain()
    J, f3, l1 = C['J'], C['f3'], C['l1']
    x, y = J.x, J.y
    Out.info('3-jet of Mf =', show(J, f3))
    return same(f3, [y + l1 * x**3, -x])


@check('A3.4', 'the derivative form (A.11)-(A.12) of l1 equals (4.20)', '(A.11)-(A.12) [lyap] vs (4.20) [lyapab]')
def _():
    names = 'Fx Fy Gx Gy Fxx Fxy Fyy Gxx Gxy Gyy Fxxx Fxxy Fxyy Fyyy Gxxx Gxxy Gxyy Gyyy r'.split()
    J = Jets(names)
    g = J.p
    r = g['r']
    d = r**2
    # (A.11)-(A.12), derivatives at 0, divergence div = Fx + Gy, with delta = Fx Gy - Fy Gx
    # here we impose tr = 0 and delta = r^2 through Gy = -Fx, Gx = -(r^2 + Fx^2)/Fy
    Fx, Fy = g['Fx'], g['Fy']
    Gy, Gx = -Fx, -(d + Fx**2) / Fy
    Q3 = Fy * (g['Fxxx'] + g['Gxxy']) - Gx * (g['Fxyy'] + g['Gyyy']) + 2 * Gy * (g['Fxxy'] + g['Gxyy'])
    B = [[g['Fxx'], g['Fxy'], g['Fyy']], [g['Gxx'], g['Gxy'], g['Gyy']]]
    A = [-Fy, Fx, Gx]
    vBA = lambda v: sum(v[i] * B[i][k] * A[k] for i in range(2) for k in range(3))
    cross = lambda u, v: u[0] * v[1] - u[1] * v[0]
    div_y, div_x = g['Fxy'] + g['Gyy'], g['Fxx'] + g['Gxy']
    Q2 = (div_y * (vBA((Gx, Gy)) + Gy * cross((g['Fxx'], g['Fxy']), (Gx, Gy)))
          + div_x * (vBA((Fx, Fy)) + Fx * cross((g['Gxy'], g['Gyy']), (Fx, Fy))))
    l_A11 = (Q3 - Q2 / d) / (6 * r * Fy)
    tr = {'a10': Fx, 'a01': Fy, 'b10': Gx, 'b01': Gy, 'a20': g['Fxx'], 'a11': g['Fxy'], 'a02': g['Fyy'],
          'b20': g['Gxx'], 'b11': g['Gxy'], 'b02': g['Gyy'], 'a30': g['Fxxx'], 'a21': g['Fxxy'],
          'a12': g['Fxyy'], 'a03': g['Fyyy'], 'b30': g['Gxxx'], 'b21': g['Gxxy'], 'b12': g['Gxyy'],
          'b03': g['Gyyy']}
    return same(l_A11, lyapunov_l1(lambda n: tr[n], d, r))


@check('A3.5', 'l1 is reproduced on the normal form (invariance under repeated M)', '(4.20) applied to (4.14)')
def _():
    J = Jets(['l'])
    x, y = J.x, J.y
    c = J.coeffs([y + J['l'] * x**3, -x])
    return same(lyapunov_l1(c, J.K.one, J.K.one), J['l'])


# =============================================================================================
#  A.4  N 2-jet (nilpotent)
# =============================================================================================

def m1n1(a):
    a10, a01, b01 = a('a10'), a('a01'), a('b01')
    m1 = HALF * (a('a20') * a10 * a01**2 - 2 * a('a11') * a10**2 * a01 + a('a02') * a10**3
                 + a('b20') * a01**3 - 2 * a('b11') * a10 * a01**2 + a('b02') * a10**2 * a01) / a01**2
    n1 = (a01 * (a('a20') + a('b11')) - a10 * (a('a11') + a('b02'))) / a01
    return m1, n1


@check('A4.1', 'nilpotent 2-jet (y, m1 x^2 + n1 xy) from a general f with tr = det = 0 != Df',
       '(A.13)->(4.23), m1 n1 from (A.14) [N1trans->Nr2]')
def _():
    names = 'a10 a01 a20 a11 a02 b20 b11 b02'.split()
    J = Jets(names)
    x, y = J.x, J.y
    a10, a01, a20, a11, a02, b20, b11, b02 = J.syms(' '.join(names))
    vals = {'b01': -a10, 'b10': -a10**2 / a01}
    f = J.field(2, vals)
    Phi = [x - (a10 * a02 + a01 * (2 * a11 + b02)) / (4 * a01**2) * x**2 - a02 / (2 * a01) * x * y,
           a10 * x + a01 * y + (a01 * a20 - a10 * (2 * a11 + b02)) / (2 * a01) * x**2
           - (a10 * a02 + a01 * b02) / (2 * a01) * x * y]
    m1, n1 = m1n1(lambda n: vals[n] if n in vals else J[n])
    Out.info('m1 =', m1.as_expr(), '   n1 =', n1.as_expr())
    return is_zero(J.law_residual([y, m1 * x**2 + n1 * x * y], f, Phi, J.one, 2))


@check('A4.2', 'second form of m1 in (A.14): m1 = 1/2 a01 Q(eta, eta), with Q from (4.10)',
       '(A.14), (4.10) [Gq1]')
def _():
    names = 'a10 a01 a20 a11 a02 b20 b11 b02'.split()
    J = Jets(names)
    a10, a01, a20, a11, a02, b20, b11, b02 = J.syms(' '.join(names))
    vals = {'b01': -a10, 'b10': -a10**2 / a01}
    a = lambda n: vals[n] if n in vals else J[n]
    P = (a01, a('b01'), a10 / a01, a20, a11, a02, b20, b11, b02)
    ok = same(m1n1(a)[0], HALF * a01 * Q_at_eta(P, a10 / a01))
    ok &= same(Q_paper(P, a10 / a01, a10 / a01), Q_at_eta(P, a10 / a01))   # literal (4.10) form, a10 != 0
    # also with a10 = 0, where the literal form would read 0/0
    J0 = Jets([n for n in names if n != 'a10'])
    a01, a20, a11, a02, b20, b11, b02 = J0.syms('a01 a20 a11 a02 b20 b11 b02')
    Z = J0.K.zero
    vals0 = {'a10': Z, 'b01': Z, 'b10': Z}
    a0 = lambda n: vals0[n] if n in vals0 else J0[n]
    ok &= same(m1n1(a0)[0], HALF * a01 * Q_at_eta((a01, Z, Z, a20, a11, a02, b20, b11, b02), Z))
    return ok


@check('A4.3', 'a01 = 0 (Df = [[0,0],[b10,0]]): (A.13) after the exchange (A.1)', '(A.13)+(A.1) [N1trans, swap]')
def _():
    names = 'b10 a20 a11 a02 b20 b11 b02'.split()
    J = Jets(names)
    x, y = J.x, J.y
    b10, a20, a11, a02, b20, b11, b02 = J.syms(' '.join(names))
    f = J.field(2, {'a10': 0, 'a01': 0, 'b01': 0})
    # swapped coefficients a'_ij = b_ji, b'_ij = a_ji
    sw = {'a10': J.K.zero, 'a01': b10, 'b10': J.K.zero, 'b01': J.K.zero,
          'a20': b02, 'a11': b11, 'a02': b20, 'b20': a02, 'b11': a11, 'b02': a20}
    A = lambda n: sw[n]
    A10, A01 = A('a10'), A('a01')
    Phi_p = [x - (A10 * A('a02') + A01 * (2 * A('a11') + A('b02'))) / (4 * A01**2) * x**2
             - A('a02') / (2 * A01) * x * y,
             A10 * x + A01 * y + (A01 * A('a20') - A10 * (2 * A('a11') + A('b02'))) / (2 * A01) * x**2
             - (A10 * A('a02') + A01 * A('b02')) / (2 * A01) * x * y]
    m1, n1 = m1n1(A)
    Phi = [J.swap(P) for P in Phi_p]
    return is_zero(J.law_residual([y, m1 * x**2 + n1 * x * y], f, Phi, J.one, 2))


@check('A4.4', 'm1, n1 are reproduced on the normal form', '(A.14) applied to (4.23)')
def _():
    J = Jets('m n'.split())
    x, y = J.x, J.y
    m, n = J.syms('m n')
    return same(m1n1(J.coeffs([y, m * x**2 + n * x * y])), (m, n))


# =============================================================================================
#  A.5  Z 2-jets (umbilics)
# =============================================================================================

def W_of(lam, rho, a, b):
    """(4.34): W = [[I, lam I], [rho I, I]] diag(V, V) (a, b)."""
    V = [[1, -2 * rho, rho**2], [lam, -1 - lam * rho, rho], [lam**2, -2 * lam, 1]]
    Va = [sum(V[i][k] * a[k] for k in range(3)) for i in range(3)]
    Vb = [sum(V[i][k] * b[k] for k in range(3)) for i in range(3)]
    return [Va[i] + lam * Vb[i] for i in range(3)] + [rho * Va[i] + Vb[i] for i in range(3)]


def lam_rho(a, b):
    """(A.17)."""
    a20, a11, a02 = a
    b20, b11, b02 = b
    rho = (a20 + b11) / (a11 + b02)
    lam = -(a20 - 2 * a11 * rho + a02 * rho**2) / (b20 - 2 * b11 * rho + b02 * rho**2)
    return lam, rho


def coeffs_from_W(K, lam, rho, W):
    """Invert (4.34): the quadratic coefficients (a, b) of the field with given lam, rho, W."""
    # [[I, lam I],[rho I, I]]^{-1} = [[I, -lam I],[-rho I, I]]/(1 - lam rho)
    u = [(W[i] - lam * W[i + 3]) / (1 - lam * rho) for i in range(3)]
    v = [(W[i + 3] - rho * W[i]) / (1 - lam * rho) for i in range(3)]
    V = [[K.one, -2 * rho, rho**2], [lam, -1 - lam * rho, rho], [lam**2, -2 * lam, K.one]]
    det = (V[0][0] * (V[1][1] * V[2][2] - V[1][2] * V[2][1]) - V[0][1] * (V[1][0] * V[2][2] - V[1][2] * V[2][0])
           + V[0][2] * (V[1][0] * V[2][1] - V[1][1] * V[2][0]))
    cof = [[(V[(j + 1) % 3][(i + 1) % 3] * V[(j + 2) % 3][(i + 2) % 3]
             - V[(j + 1) % 3][(i + 2) % 3] * V[(j + 2) % 3][(i + 1) % 3]) for j in range(3)] for i in range(3)]
    Vinv = [[cof[i][j] / det for j in range(3)] for i in range(3)]
    a = [sum(Vinv[i][k] * u[k] for k in range(3)) for i in range(3)]
    b = [sum(Vinv[i][k] * v[k] for k in range(3)) for i in range(3)]
    return a, b, det


def z_field(J, a, b):
    return J.field(2, {'a10': 0, 'a01': 0, 'b10': 0, 'b01': 0,
                       'a20': a[0], 'a11': a[1], 'a02': a[2], 'b20': b[0], 'b11': b[1], 'b02': b[2]})


def z_Phi(J, lam, rho, c10, d01):
    """(A.15), linear part (the only part that affects the 2-jet when Df(0,0) = 0)."""
    x, y = J.x, J.y
    return [(x + lam * y) * c10, (rho * x + y) * d01]


@check('A5.1', '2-jet of Mf in terms of W_i, for arbitrary lam, rho, c10, d01, psi0',
       '(A.15)->(A.16) [Ztrans->ZWfull]; det DPhi(0), det V')
def _():
    names = 'a20 a11 a02 b20 b11 b02 lam rho c10 d01 psi0'.split()
    J = Jets(names)
    x, y = J.x, J.y
    a20, a11, a02, b20, b11, b02, lam, rho, c10, d01, psi0 = J.syms(' '.join(names))
    f = z_field(J, (a20, a11, a02), (b20, b11, b02))
    W1, W2, W3, W4, W5, W6 = W_of(lam, rho, (a20, a11, a02), (b20, b11, b02))
    k = psi0 / (1 - lam * rho)**2
    g = [k * (W1 / (2 * c10) * x**2 - W2 / d01 * x * y + c10 * W3 / (2 * d01**2) * y**2),
         k * (d01 * W4 / (2 * c10**2) * x**2 - W5 / c10 * x * y + W6 / (2 * d01) * y**2)]
    ok = is_zero(J.law_residual(g, f, z_Phi(J, lam, rho, c10, d01), psi0, 2))
    (p, q), (r, s) = J.linear_part(z_Phi(J, lam, rho, c10, d01))
    ok &= same(p * s - q * r, c10 * d01 * (1 - lam * rho))
    _, _, detV = coeffs_from_W(J.K, lam, rho, [J.K.zero] * 6)
    ok &= same(detV, (lam * rho - 1)**3)
    return ok


@check('A5.2', '(A.17) solves W1 = W5 = 0 for a general f; W1 - W5 = h(rho)(1 - lam rho)',
       '(A.17) [Wdg], (4.35) [Wdgroots]')
def _():
    names = 'a20 a11 a02 b20 b11 b02 lam rho'.split()
    J = Jets(names)
    a20, a11, a02, b20, b11, b02, lam, rho = J.syms(' '.join(names))
    a, b = (a20, a11, a02), (b20, b11, b02)
    W = W_of(lam, rho, a, b)
    ok = same(W[0] - W[4], (a20 + b11 - (a11 + b02) * rho) * (1 - lam * rho))
    L, R = lam_rho(a, b)
    W = W_of(L, R, a, b)
    ok &= same(W[0], 0) & same(W[4], 0)
    return ok


def z_generic_family(extra=()):
    """A field parametrised by (lam, rho, W2, W3, W4, W6) with W1 = W5 = 0: by (4.34) and (A.17)
    this is every quadratic field with lam rho != 1 and h(rho) = 0."""
    names = 'lam rho W2 W3 W4 W6 psi0'.split() + list(extra)
    J = Jets(names)
    lam, rho = J['lam'], J['rho']
    return J, lam, rho


@check('A5.3', 'generic umbilic (xy + y^2/2, L1 x^2/2 + L2 y^2/2), end to end',
       '(A.15),(A.17),(A.18)->(4.31), L1 L2 from (4.33) [Zcoeffs01->Z1generic, L1L2W]')
def _():
    J, lam, rho = z_generic_family()
    x, y = J.x, J.y
    W2, W3, W4, W6, psi0 = J.syms('W2 W3 W4 W6 psi0')
    W = [J.K.zero, W2, W3, W4, J.K.zero, W6]
    a, b, _ = coeffs_from_W(J.K, lam, rho, W)
    ok = same(lam_rho(a, b), (lam, rho))                 # (A.17) recovers the parameters
    ok &= same(W_of(lam, rho, a, b), W)
    f = z_field(J, a, b)
    k = psi0 / (1 - lam * rho)**2
    c10, d01 = k * W2**2 / W3, -k * W2                   # (A.18)
    L1, L2 = -W4 * W3**2 / W2**3, -W6 / W2               # (4.33)
    g = [x * y + HALF * y**2, HALF * L1 * x**2 + HALF * L2 * y**2]
    ok &= is_zero(J.law_residual(g, f, z_Phi(J, lam, rho, c10, d01), psi0, 2))
    return ok


@check('A5.4', 'K1-hilltop (K1 xy, x^2/2 +- y^2/2) when W3 = 0 != W2, all sign cases',
       '(A.19)->(4.32), K1 from (A.20) [Zcoeffshill1->Z1hilltops, K1K2W]')
def _():
    J, lam, rho = z_generic_family(['p', 'q'])          # |W4| = p^2, |W6| = q^2
    x, y = J.x, J.y
    W2, p, q, psi0 = J.syms('W2 p q psi0')
    ok = True
    for s4 in (1, -1):
        for s6 in (1, -1):
            W4, W6, sw = s4 * p**2, s6 * q**2, s4 * s6      # sw = sigma_w
            W = [J.K.zero, W2, J.K.zero, W4, J.K.zero, W6]
            a, b, _ = coeffs_from_W(J.K, lam, rho, W)
            f = z_field(J, a, b)
            k = psi0 / (1 - lam * rho)**2
            c10, d01 = k * p * q, k * sw * W6            # (A.19), |W4 W6|^(1/2) = p q, sigma_w = sw
            K1 = -W2 / W6 * sw                           # (A.20)
            g = [K1 * x * y, HALF * x**2 + HALF * sw * y**2]
            ok &= is_zero(J.law_residual(g, f, z_Phi(J, lam, rho, c10, d01), psi0, 2))
    return ok


@check('A5.5', 'K2-hilltop (K2 y^2/2, x^2/2 +- y^2/2) when W2 = 0 != W3, all sign cases',
       '(A.19)->(4.32), K2 from (A.20) [Zcoeffshill1->Z1hilltops, K1K2W]')
def _():
    J, lam, rho = z_generic_family(['p', 'q'])
    x, y = J.x, J.y
    W3, p, q, psi0 = J.syms('W3 p q psi0')
    ok = True
    for s4 in (1, -1):
        for s6 in (1, -1):
            W4, W6, sw = s4 * p**2, s6 * q**2, s4 * s6      # sw = sigma_w
            W = [J.K.zero, J.K.zero, W3, W4, J.K.zero, W6]
            a, b, _ = coeffs_from_W(J.K, lam, rho, W)
            f = z_field(J, a, b)
            k = psi0 / (1 - lam * rho)**2
            c10, d01 = k * p * q, k * sw * W6
            K2 = W3 * p / q**3                           # (A.20): W3 |W4|^(1/2) / |W6|^(3/2)
            g = [HALF * K2 * y**2, HALF * x**2 + HALF * sw * y**2]
            ok &= is_zero(J.law_residual(g, f, z_Phi(J, lam, rho, c10, d01), psi0, 2))
    return ok


@check('A5.6', 'lam rho = 1 exactly when the zero-divergence line is invariant under j^2 f',
       'Prop 4.10, Sec. 4.6, A.5 [thm:Z]: j^2[f.grad(div f)] on Xi vanishes iff lam rho = 1')
def _():
    names = 'a20 a11 a02 b20 b11 b02 t'.split()
    J = Jets(names)
    a20, a11, a02, b20, b11, b02, t = J.syms(' '.join(names))
    lam, rho = lam_rho((a20, a11, a02), (b20, b11, b02))
    # div j^2 f = (a20 + b11) x + (a11 + b02) y = (a11 + b02)(rho x + y): Xi is {(t, -rho t)}
    X, Y = t, -rho * t
    f1 = HALF * a20 * X**2 + a11 * X * Y + HALF * a02 * Y**2
    f2 = HALF * b20 * X**2 + b11 * X * Y + HALF * b02 * Y**2
    flow = f1 * (a20 + b11) + f2 * (a11 + b02)            # f . grad(div f) on Xi
    A = a20 - 2 * a11 * rho + a02 * rho**2
    B = b20 - 2 * b11 * rho + b02 * rho**2
    ok = same(flow, HALF * (a11 + b02) * t**2 * (rho * A + B))
    ok &= same(lam * rho - 1, -(rho * A + B) / B)
    return ok


@check('A5.7', 'K3-hilltop (x^2/2 + K3 y^2/2, -xy + y^2/2) when lam rho = 1',
       '(A.21),(A.22)->(4.36), K3 from (A.23) [divlambda, Zcoeffsbad->Z1bad, K3W]')
def _():
    names = 'rho a20 a11 a02 b02 psi0'.split()
    J = Jets(names)
    x, y = J.x, J.y
    rho, a20, a11, a02, b02, psi0 = J.syms(' '.join(names))
    b11 = rho * (a11 + b02) - a20                         # h(rho) = 0, i.e. rho as in (A.17)
    A = a20 - 2 * a11 * rho + a02 * rho**2
    b20 = -rho * A + 2 * b11 * rho - b02 * rho**2         # lam rho = 1 for lam from (A.17)
    a, b = (a20, a11, a02), (b20, b11, b02)
    ok = same(lam_rho(a, b)[1], rho) & same(lam_rho(a, b)[0] * rho, 1)
    lamp = rho * (a02 * rho - a11) / (b20 - b11 * rho)    # (A.21)
    W1, W2, W3, W4, W5, W6 = W_of(lamp, rho, a, b)
    ok &= same(W2, 0) & same(W4, 0) & same(W1, W5)
    f = z_field(J, a, b)
    k = psi0 / (1 - lamp * rho)**2
    c10, d01 = k * W1, k * W6                             # (A.22)
    K3 = W1 * W3 / W6**2                                  # (A.23)
    g = [HALF * x**2 + HALF * K3 * y**2, -x * y + HALF * y**2]
    ok &= is_zero(J.law_residual(g, f, z_Phi(J, lamp, rho, c10, d01), psi0, 2))
    return ok


@check('A5.8', 'divergence-free 2-jets: W1-W5 = W2-W6 = 0, L2 = -1, L1 = Y3^2/Y2^3, '
               'L1 - 4 = -det S Y1^2/Y2^3, disc Y2 = -det S, W3 ~ (1 - lam rho) Y3',
       'A.5, divergence-free paragraph; (4.30) [ZS]')
def _():
    names = 'a20 a02 b20 b02 rho lam'.split()
    J = Jets(names)
    a20, a02, b20, b02, rho, lam_free = J.syms(' '.join(names))
    a11, b11 = -b02, -a20                                  # div j^2 f = 0
    a, b = (a20, a11, a02), (b20, b11, b02)
    Wf = W_of(lam_free, rho, a, b)                         # any lam, rho
    ok = same(Wf[0], Wf[4]) & same(Wf[1], Wf[5])
    lam = -(a20 - 2 * a11 * rho + a02 * rho**2) / (b20 - 2 * b11 * rho + b02 * rho**2)   # (A.17), rho free
    W1, W2, W3, W4, W5, W6 = W_of(lam, rho, a, b)
    detS = -(a20 * b02 - a02 * b20)**2 + 4 * (a20 * b11 - a11 * b20) * (a11 * b02 - a02 * b11)
    Y1 = a02 * rho**3 + 3 * b02 * rho**2 + 3 * a20 * rho + b20
    Y2 = a20**2 - b02 * b20 - a02 * b20 * rho + b02**2 * rho**2 + a20 * rho * (b02 - a02 * rho)
    Y3 = ((a02**2 * b20 - 3 * a02 * a20 * b02 + 2 * b02**3) * rho**3
          + (3 * a02 * b02 * b20 - 6 * a02 * a20**2 + 3 * a20 * b02**2) * rho**2
          + (6 * b02**2 * b20 - 3 * a02 * a20 * b20 - 3 * a20**2 * b02) * rho
          + (3 * a20 * b02 * b20 - a02 * b20**2 - 2 * a20**3))
    Delta = b20 - 2 * b11 * rho + b02 * rho**2
    # factorised forms of the W's along the family; L1 and L2 then follow from (4.33):
    #   L2 = -W6/W2 = -1,  L1 = -W4 W3^2/W2^3 = Y3^2/Y2^3
    ok &= same(W4, Y1) & same(W2, -Y1 * Y2 / Delta**2) & same(W3, -Y1 * Y3 / Delta**3) & same(W6, W2)
    ok &= same(1 - lam * rho, Y1 / Delta)                 # so W3 is proportional to (1 - lam rho) Y3
    ok &= same(-W6 / W2, -1)
    # with these forms, (4.33) gives L1 = Y3^2/Y2^3 (a one-line identity, checked in its own variables)
    Js = Jets('Y1 Y2 Y3 D'.split())
    y1, y2, y3, dd = Js.syms('Y1 Y2 Y3 D')
    w2, w3, w4 = -y1 * y2 / dd**2, -y1 * y3 / dd**3, y1
    ok &= same(-w4 * w3**2 / w2**3, y3**2 / y2**3)
    ok &= same(Y3**2 - 4 * Y2**3, -detS * Y1**2)         # i.e.  L1 - 4 = -det S Y1^2 / Y2^3
    c2, c1, c0 = b02**2 - a20 * a02, a20 * b02 - a02 * b20, a20**2 - b02 * b20
    ok &= same(Y2, c2 * rho**2 + c1 * rho + c0) & same(c1**2 - 4 * c2 * c0, -detS)   # disc Y2 = -det S
    return ok


@check('A5.9', 'det S: value -L1(K2^2 L1 + 4 K1^2 L2) on (4.29); transforms by psi0^4/(det A)^2 '
               'under any linear M (so its sign is invariant)',
       '(4.30) [ZS], (4.29) [Z1]')
def _():
    def detS(c):
        a20, a11, a02, b20, b11, b02 = [c(n) for n in 'a20 a11 a02 b20 b11 b02'.split()]
        return -(a20 * b02 - a02 * b20)**2 + 4 * (a20 * b11 - a11 * b20) * (a11 * b02 - a02 * b11)
    J = Jets('K1 K2 L1 L2'.split())
    x, y = J.x, J.y
    K1, K2, L1, L2 = J.syms('K1 K2 L1 L2')
    ok = same(detS(J.coeffs([K1 * x * y + HALF * K2 * y**2, HALF * L1 * x**2 + HALF * L2 * y**2])),
              -L1 * (K2**2 * L1 + 4 * K1**2 * L2))
    names = 'a20 a11 a02 b20 b11 b02 p q r s psi0'.split()
    J = Jets(names)
    x, y = J.x, J.y
    p, q, r, s, psi0 = J.syms('p q r s psi0')
    f = J.field(2, {'a10': 0, 'a01': 0, 'b10': 0, 'b01': 0})
    Mf = J.apply(f, [p * x + q * y, r * x + s * y], psi0, 2)
    ok &= same(detS(J.coeffs(Mf)), psi0**4 / (p * s - q * r)**2 * detS(J.coeffs(f)))
    return ok


@check('A5.10', 'coupled saddle-node example of Sec. 8: Phi from (A.24) and L1, L2',
       '(A.24) and the L1, L2 that follow it')
def _():
    J = Jets('e1 e2'.split())
    x, y = J.x, J.y
    e1, e2 = J.syms('e1 e2')
    a, b = (J.K(2), J.K.zero, 2 * e1), (J.K(2), J.K.zero, 2 * e2)     # f = (x^2 + e1 y^2, x^2 + e2 y^2)
    lam, rho = lam_rho(a, b)
    W1, W2, W3, W4, W5, W6 = W_of(lam, rho, a, b)
    k = 1 / (1 - lam * rho)**2                                         # psi0 = 1
    c10, d01 = k * W2**2 / W3, -k * W2
    Phi = z_Phi(J, lam, rho, c10, d01)
    pre = 2 * e2 * (e2 - e1) / (e1 + 2 * e2**2 + e2**3)
    Phi_paper = [pre * ((1 + e2) * e2 * x - (e2**2 + e1) * y) * e2 / (e1 - e2**3), pre * (x + e2 * y)]
    ok = same(Phi, Phi_paper)
    ok &= same(-W4 * W3**2 / W2**3, (e1 - e2**3)**2 / (e2**3 * (e2 - e1)))
    ok &= same(-W6 / W2, (1 + e2) * (e1 + e2**2) / (e2 * (e2 - e1)))
    return ok


@check('A5.11', 'L1, L2, K1, K2, K3 are reproduced on their own normal forms (K3 with lam\' = 0, as noted after (A.21))',
       '(4.33), (A.20), (A.23) applied to (4.31), (4.32), (4.36)')
def _():
    J = Jets('L1 L2 K s'.split())
    x, y = J.x, J.y
    L1, L2, K, s = J.syms('L1 L2 K s')

    def W_at(F, lam=None, rho=None):
        c = J.coeffs(F)
        a = [c(n) for n in 'a20 a11 a02'.split()]
        b = [c(n) for n in 'b20 b11 b02'.split()]
        if lam is None:
            lam, rho = lam_rho(a, b)
        return W_of(lam, rho, a, b)
    ok = True
    W = W_at([x * y + HALF * y**2, HALF * L1 * x**2 + HALF * L2 * y**2])
    ok &= same(W[0], 0) & same(W[4], 0) & same(-W[3] * W[2]**2 / W[1]**3, L1) & same(-W[5] / W[1], L2)
    for sg in (1, -1):
        W = W_at([K * x * y, HALF * x**2 + HALF * sg * y**2])                 # K1-hilltop
        sw = sg                                                                # sigma_w = sign(W4 W6)
        ok &= same(W[2], 0) & same(-W[1] / W[5] * sw, K)
        W = W_at([HALF * K * y**2, HALF * x**2 + HALF * sg * y**2])           # K2-hilltop
        ok &= same(W[1], 0) & same(W[3], 1) & same(W[5], sg)                  # |W4| = |W6| = 1
        ok &= same(W[2], K)                                                     # K2 = W3 |W4|^(1/2)/|W6|^(3/2)
    W = W_at([HALF * x**2 + HALF * K * y**2, -x * y + HALF * y**2], lam=J.K.zero, rho=J.K.zero)
    ok &= same(W[1], 0) & same(W[3], 0) & same(W[0], W[4]) & same(W[0] * W[2] / W[5]**2, K)
    return ok


@check('A6.1', 'the exchange (A.1) is valid in general: if (Phi\', psi\') normalises f\' = S f(S u), '
               'then (Phi\' o S, psi\' o S) normalises f',
       '(A.1) [swap]')
def _():
    names = []
    for L in 'abcdgh':
        names += [f'{L}{i}{n - i}' for n in (1, 2) for i in range(n, -1, -1)]
    names += 'p00 p10 p01'.split()
    J = Jets(names)
    x, y = J.x, J.y
    f = J.field(2)
    Phi_p = J.field(2, A='c', B='d')
    g = J.field(2, A='g', B='h')
    psi_p = J['p00'] + J['p10'] * x + J['p01'] * y
    f_sw = [J.swap(f[1]), J.swap(f[0])]                    # f'(u) = S f(S u)
    R_p = J.law_residual(g, f_sw, Phi_p, psi_p, 2)
    R = J.law_residual(g, f, [J.swap(P) for P in Phi_p], J.swap(psi_p), 2)
    return same(R, [J.swap(r) for r in R_p])


# =============================================================================================
#  M  How the invariants transform under an arbitrary M
# =============================================================================================
#
#  The A-checks show that each formula returns its coefficient when applied to its own normal
#  form.  The M-checks apply a completely general M = (Phi, psi) to each normal form, with
#      DPhi(0,0) = [[p, q], [r, s]],  psi(0,0) = psi0 > 0,
#  and all higher-order coefficients of Phi and psi left symbolic, and compute the exact factor by
#  which each quantity is multiplied.  Higher-order terms of Phi and psi drop out in every case.
#  A quantity's sign is invariant under all M exactly when its factor is positive.

def general_M(J, order_phi, order_psi):
    x, y = J.x, J.y
    Phi = [J['p'] * x + J['q'] * y, J['r'] * x + J['s'] * y]
    for n in range(2, order_phi + 1):
        for i in range(n, -1, -1):
            Phi[0] += J[f'c{i}{n - i}'] * x**i * y**(n - i)
            Phi[1] += J[f'd{i}{n - i}'] * x**i * y**(n - i)
    psi = J['psi0'] * J.one
    for n in range(1, order_psi + 1):
        for i in range(n, -1, -1):
            psi += J[f'e{i}{n - i}'] * x**i * y**(n - i)
    return Phi, psi


def general_M_names(order_phi, order_psi, extra):
    nm = 'p q r s psi0'.split() + list(extra)
    nm += [f'{L}{i}{n - i}' for n in range(2, order_phi + 1) for i in range(n, -1, -1) for L in 'cd']
    nm += [f'e{i}{n - i}' for n in range(1, order_psi + 1) for i in range(n, -1, -1)]
    return nm


@check('M1', 'G0: under any M, T -> psi0 T and D -> psi0^2 D, so delta = D/T^2 and sign T are invariant',
       '(4.1) [trans] with general M; (4.7) [G0jet]')
def _():
    J = Jets(general_M_names(2, 1, 'a10 a01 b10 b01'.split()))
    Phi, psi = general_M(J, 2, 1)
    f = J.field(1)
    c, cM = J.coeffs(f), J.coeffs(J.apply(f, Phi, psi, 1))
    T, D = c('a10') + c('b01'), c('a10') * c('b01') - c('a01') * c('b10')
    TM, DM = cM('a10') + cM('b01'), cM('a10') * cM('b01') - cM('a01') * cM('b10')
    psi0 = J['psi0']
    return same(TM, psi0 * T) & same(DM, psi0**2 * D) & same(DM / TM**2, D / T**2)


@check('M2', 'fold: under any M, q1 -> psi0^5 p (p +- q)^2/(det DPhi(0))^2 q1, so the sign of q1 is NOT invariant',
       '(4.10) [Gq1] with general M; e.g. Phi = -id maps (y + q x^2, +-y) to (y - q x^2, +-y)')
def _():
    J = Jets(general_M_names(2, 1, ['Q']))
    x, y = J.x, J.y
    Phi, psi = general_M(J, 2, 1)
    p, q, r, s, psi0, Q = J.syms('p q r s psi0 Q')
    ok = True
    for sg in (1, -1):
        c = J.coeffs(J.apply([y + Q * x**2, sg * y], Phi, psi, 2))
        a01 = c('a01')
        P = (a01, c('b01'), c('a10') / a01, c('a20'), c('a11'), c('a02'), c('b20'), c('b11'), c('b02'))
        ok &= same(q1_formula(P), psi0**5 * p * (p + sg * q)**2 / (p * s - q * r)**2 * Q)
    J1 = Jets(['Q'])
    x, y = J1.x, J1.y
    for sg in (1, -1):        # the explicit sign flip
        ok &= is_zero(J1.law_residual([y - J1['Q'] * x**2, sg * y], [y + J1['Q'] * x**2, sg * y], [-x, -y], J1.one, 2))
    return ok


@check('M3', 'G_r and O_r: the residual scaling Phi = k id gives q_r -> q_r/k^r and l_r -> l_r/k^(2r), '
             'so sign q_r is invariant only for even r, and sign l_r always',
       '(4.9) [G1], (4.14) [O3] and their higher-r forms')
def _():
    J = Jets('k Q L'.split())
    x, y = J.x, J.y
    k, Q, L = J.syms('k Q L')
    ok = True
    for r in (1, 2, 3, 4):
        for sg in (1, -1):
            ok &= is_zero(J.law_residual([y + Q / k**r * x**(r + 1), sg * y], [y + Q * x**(r + 1), sg * y],
                                         [k * x, k * y], J.one, r + 1))
    for r in (1, 2):
        ok &= is_zero(J.law_residual([y + L / k**(2 * r) * x**(2 * r + 1), -x], [y + L * x**(2 * r + 1), -x],
                                     [k * x, k * y], J.one, 2 * r + 1))
    return ok


@check('M4', 'nilpotent: under any M, m1 -> psi0^2 m1/p and n1 -> psi0 n1/p, so only sign(m1 n1) is invariant',
       '(A.14) with general M; (4.23) [Nr2]')
def _():
    J = Jets(general_M_names(2, 1, ['m', 'n']))
    x, y = J.x, J.y
    Phi, psi = general_M(J, 2, 1)
    p, psi0, m, n = J.syms('p psi0 m n')
    m1, n1 = m1n1(J.coeffs(J.apply([y, m * x**2 + n * x * y], Phi, psi, 2)))
    return same(m1, psi0**2 / p * m) & same(n1, psi0 / p * n) & same(m1 * n1, psi0**3 / p**2 * m * n)


@check('M5', 'Hopf: under any M (cubic Phi, quadratic psi), l1 -> l1/(p^2 + q^2), so the sign of l1 is invariant',
       '(4.20) [lyapab] with general M; (4.14) [O3]', slow=True)
def _():
    J = Jets(general_M_names(3, 2, ['l']))
    x, y = J.x, J.y
    Phi, psi = general_M(J, 3, 2)
    p, q, psi0, l = J.syms('p q psi0 l')
    c = J.coeffs(J.apply([y + l * x**3, -x], Phi, psi, 3))
    ok = same(c('a10') + c('b01'), 0)
    ok &= same(c('a10') * c('b01') - c('a01') * c('b10'), psi0**2)          # so sqrt(delta) = psi0
    return ok and same(lyapunov_l1(c, psi0**2, psi0), l / (p**2 + q**2))


@check('M6', 'umbilic: under any M, L1 and L2 are unchanged (true moduli)',
       '(4.33) [L1L2W] with general M; (4.31) [Z1generic]')
def _():
    J = Jets(general_M_names(2, 1, ['L1', 'L2']))
    x, y = J.x, J.y
    Phi, psi = general_M(J, 2, 1)
    L1, L2 = J.syms('L1 L2')
    c = J.coeffs(J.apply([x * y + HALF * y**2, HALF * L1 * x**2 + HALF * L2 * y**2], Phi, psi, 2))
    a = [c(n) for n in 'a20 a11 a02'.split()]
    b = [c(n) for n in 'b20 b11 b02'.split()]
    lam, rho = lam_rho(a, b)
    W = W_of(lam, rho, a, b)
    return same(-W[3] * W[2]**2 / W[1]**3, L1) & same(-W[5] / W[1], L2)


@check('M7', 'hilltops: under any M, K1 and K3 are unchanged and K2 -> sign(s det DPhi(0)) K2, so only |K2| is '
             'invariant; e.g. Phi = (-x, y) maps K2 -> -K2',
       '(A.20) [K1K2W], (A.21) [divlambda], (A.23) [K3W] with general M; (4.32) [Z1hilltops], (4.36) [Z1bad]')
def _():
    J = Jets(general_M_names(2, 1, ['K']))
    x, y = J.x, J.y
    Phi, psi = general_M(J, 2, 1)
    p, q, r, s, psi0, K = J.syms('p q r s psi0 K')
    D = p * s - q * r                                      # det DPhi(0,0)

    def W_after_M(F, lam_prime=False):
        """W1..W6 of (4.34) for M F, with lam, rho from (A.17), or lam' from (A.21) in place of lam."""
        c = J.coeffs(J.apply(F, Phi, psi, 2))
        a = [c(n) for n in 'a20 a11 a02'.split()]
        b = [c(n) for n in 'b20 b11 b02'.split()]
        lam, rho = lam_rho(a, b)
        if lam_prime:
            lam = rho * (a[2] * rho - a[1]) / (b[0] - b[1] * rho)
        return lam, rho, W_of(lam, rho, a, b)

    ok = True
    for sg in (1, -1):
        # K1-hilltop (K xy, x^2/2 +- y^2/2).  M f is again a K1-hilltop (W1 = W3 = W5 = 0), and
        # W4 W6 = sg (psi0 D/(p^2 s))^2, so sigma_w = sign(W4 W6) = sg is unchanged.  Then (A.20) gives
        # K1 = -(W2/W6) sigma_w = K: the value of K1 is invariant.
        _, _, W = W_after_M([K * x * y, HALF * x**2 + HALF * sg * y**2])
        ok &= same(W[0], 0) & same(W[2], 0) & same(W[4], 0)
        ok &= same(W[3] * W[5], sg * (psi0 * D / (p**2 * s))**2)
        ok &= same(-W[1] / W[5] * sg, K)
        # K2-hilltop (K y^2/2, x^2/2 +- y^2/2).  M f is again a K2-hilltop (W1 = W2 = W5 = 0), with
        #     W3 = K psi0 D/s^3,   W4 = psi0 D/p^3,   W6 = sg psi0 D/(p s^2),
        # so sigma_w = sg is unchanged and |W4|^(1/2)/|W6|^(3/2) = |s|^3/(psi0 |D|).  Then (A.20) gives
        # K2 = W3 |W4|^(1/2)/|W6|^(3/2) = K D |s|^3/(|D| s^3) = sign(s D) K.  The absolute values
        # become a loop over sD = sign(s D), with |s|^3/|D| = sD s^3/D.
        _, _, W = W_after_M([HALF * K * y**2, HALF * x**2 + HALF * sg * y**2])
        ok &= same(W[0], 0) & same(W[1], 0) & same(W[4], 0)
        ok &= same(W[2], K * psi0 * D / s**3) & same(W[3], psi0 * D / p**3) & same(W[5], sg * psi0 * D / (p * s**2))
        for sD in (1, -1):
            ok &= same(W[2] * sD * s**3 / (psi0 * D), sD * K)
    # K3-hilltop (x^2/2 + K y^2/2, -xy + y^2/2).  M f again has lam rho = 1 by (A.17); (A.21) gives
    # lam' = -q/s (no longer 0/0, as it is on the normal form itself, cf. A5.11), with W2 = W4 = 0 and
    # W1 = W5, and (A.23) gives K3 = W1 W3/W6^2 = K: the value of K3 is invariant.
    F3 = [HALF * x**2 + HALF * K * y**2, -x * y + HALF * y**2]
    lam, rho, _ = W_after_M(F3)
    ok &= same(lam * rho, 1)
    lam, rho, W = W_after_M(F3, lam_prime=True)
    ok &= same(lam, -q / s) & same(rho, -r / p)
    ok &= same(W[1], 0) & same(W[3], 0) & same(W[0], W[4])
    ok &= same(W[0] * W[2] / W[5]**2, K)
    # The explicit example: the reflection Phi = (-x, y) (p = -1, s = 1, D = -1) fixes K1 and flips K2.
    J1 = Jets(['K'])
    x, y = J1.x, J1.y
    K = J1['K']
    for sg in (1, -1):
        h1 = [K * x * y, HALF * x**2 + HALF * sg * y**2]
        h2 = [HALF * K * y**2, HALF * x**2 + HALF * sg * y**2]
        h2m = [-HALF * K * y**2, HALF * x**2 + HALF * sg * y**2]
        ok &= is_zero(J1.law_residual(h1, h1, [-x, y], J1.one, 2))
        ok &= is_zero(J1.law_residual(h2m, h2, [-x, y], J1.one, 2))
    return ok


# =============================================================================================
#  Runner
# =============================================================================================

def print_diagnostics(limit=3):
    """Under a FAIL: each comparison that failed, its line in this file, and what did not cancel."""
    pad = ' ' * 22
    if not DIAG:
        print(pad + '(no comparison was recorded: the check returned False without using same/is_zero)')
    for d in DIAG[:limit]:
        case = ', '.join(f'{k} = {v}' for k, v in d['case'].items())
        print(f"{pad}failed at line {d['line']}{'  (' + case + ')' if case else ''}:  {_short(d['code'], 120)}")
        for w in d['what']:
            print(textwrap.fill(w, width=110, initial_indent=pad + '  ', subsequent_indent=pad + '      '))
    if len(DIAG) > limit:
        print(f'{pad}... and {len(DIAG) - limit} more failed comparisons')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('-k', default='', help='only run checks whose id starts with this text, or whose title contains it')
    ap.add_argument('-v', action='store_true', help='print the germs and invariants obtained')
    ap.add_argument('--list', action='store_true', help='list the checks and exit')
    ap.add_argument('--quick', action='store_true', help='skip the slow check M5 (about a minute)')
    args = ap.parse_args(argv)
    Out.verbose = args.v
    todo = [c for c in CHECKS if (c['id'].lower().startswith(args.k.lower()) or args.k in c['title'])
            and not (args.quick and c['slow'])]
    if args.list:
        for c in todo:
            print(f"{c['id']:7s} {c['title']}\n        {c['refs']}")
        return 0
    print('Verification of Appendix A of "A catastrophe theory of vector fields" (Jeffrey & Pereira)')
    print('Each check is exact symbolic algebra on a general field written as in (4.2).\n')
    counts = {'PASS': 0, 'FAIL': 0, 'ERROR': 0}
    notes = []
    t_all = time.time()
    for c in todo:
        t = time.time()
        DIAG.clear()
        err = None
        try:
            ok = bool(c['fn']())
            status = 'PASS' if ok else 'FAIL'
        except Exception as e:                                  # pragma: no cover
            status, ok, err = 'ERROR', False, e
        dt = time.time() - t
        counts[status] += 1
        flag = ' *' if c['note'] else ''
        print(f"{c['id']:7s} {status:5s} {dt:6.2f}s  {c['title']}{flag}")
        print(f"{'':22s}{c['refs']}")
        if status == 'FAIL':
            print_diagnostics()
        elif status == 'ERROR':
            print(f"{'':22s}{type(err).__name__}: {_short(err)}")
        if c['note']:
            notes.append((c['id'], c['note']))
    print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['ERROR']} errors "
          f"({time.time() - t_all:.1f} s)")
    if notes:
        print('\nNotes (*):')
        for cid, n in notes:
            print(textwrap.fill(n, width=96, initial_indent=f'  {cid:6s} ', subsequent_indent=' ' * 9))
    return 0 if counts['FAIL'] == counts['ERROR'] == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
