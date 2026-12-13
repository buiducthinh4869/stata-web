"""dsge and dsgenl: linear and first-order (log-)linearized nonlinear DSGE models.

Model solution: Klein (2000) generalized Schur (QZ) method on  A E_t s(t+1) = B s(t),  s = (states, controls),
giving controls  y(t) = G x(t)  and states  x(t+1) = H x(t) + M e(t+1)  (M = shock standard deviations).
Estimation: maximum likelihood with the Kalman filter on the demeaned observed controls, the state vector
started at its stationary distribution, as in Stata. Standard errors: OIM (numerical Hessian); postestimation
quantities (policy, transition, steady state, covariances, IRFs) use the delta method.
dsgenl: steady state by Newton's method, log-linear approximation (or linear with linearapprox), derivatives
by complex-step differentiation."""
import math
import re

import numpy as np
from scipy import linalg as sla
from scipy import optimize as sopt
from scipy import stats as sps

from .design import right_lines
from .errors import StataError
from .expr import Matrix
from .fmt import g_fmt, comma_int, fmt_any
from .interp import command
from .syntax import parse_command, parse_numlist, split_top
from .tsuni import need_ts
from . import tsml

FUNCS = {'exp': 'np.exp', 'ln': 'np.log', 'log': 'np.log', 'sqrt': 'np.sqrt', 'log10': 'np.log10'}
_TOK = re.compile(r'\s*(?:'
                  r'(?P<par>\{[^{}]*\})'
                  r'|(?P<exp>E\s*\(\s*F1?\s*\.\s*(?P<ev>[A-Za-z_]\w*)\s*\))'
                  r'|(?P<ts>(?P<op>[A-Za-z]+\d*)\.(?P<tv>[A-Za-z_]\w*))'
                  r'|(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)'
                  r'|(?P<id>[A-Za-z_]\w*)'
                  r'|(?P<pow>\^)'
                  r'|(?P<op1>[-+*/(),]))')


class Unsolvable(Exception):
    pass


# ================================================================ constraints
def _cstore(ip):
    st = getattr(ip, '_constraints', None)
    if st is None:
        st = {}
        ip._constraints = st
    return st


def _numlist(s):
    s = s.strip()
    out = []
    for tok in split_top(s):
        m = re.match(r'^(\d+)\s*[-/]\s*(\d+)$', tok)
        if m:
            out += list(range(int(m.group(1)), int(m.group(2)) + 1))
        else:
            out += [int(round(v)) for v in parse_numlist(tok)]
    return out


@command('constraint')
def cmd_constraint(ip, cmd, rest, by):
    st = _cstore(ip)
    s = rest.strip()
    m = re.match(r'^(\w+)\s*(.*)$', s, re.S)
    if not m:
        raise StataError('invalid syntax', 198)
    sub, tail = m.group(1), m.group(2).strip()
    if sub.isdigit():
        n, txt = int(sub), tail
        if not txt:
            raise StataError('constraint expression required', 198)
        if not 1 <= n <= 1999:
            raise StataError('constraint numbers must be between 1 and 1,999', 198)
        st[n] = txt
        return
    if 'define'.startswith(sub) and len(sub) >= 3:
        m2 = re.match(r'^(\d+)\s+(.+)$', tail, re.S)
        if not m2:
            raise StataError('invalid syntax', 198)
        st[int(m2.group(1))] = m2.group(2).strip()
        return
    if sub == 'drop':
        if tail == '_all':
            st.clear()
            return
        for k in _numlist(tail):
            st.pop(k, None)
        return
    if sub in ('l', 'li', 'lis', 'list', 'dir'):
        keys = sorted(st) if not tail or tail == '_all' else [k for k in _numlist(tail) if k in st]
        for k in keys:
            ip.txt(f'{k:>6}:  {st[k]}\n')
        return
    if sub == 'free':
        k = 1
        while k in st:
            k += 1
        ip.set_r(scalars={'free': k})
        return
    if sub == 'get':
        k = int(tail)
        ip.set_r(scalars={'defined': 1 if k in st else 0}, macros={'contents': st.get(k, '')})
        return
    raise StataError(f'constraint {sub}: unknown subcommand', 198)


def _fixed_from_constraints(ip, spec, pnames):
    """constraint(numlist) -> {param: value}; only constraints fixing a parameter at a constant."""
    st = _cstore(ip)
    out, order = {}, []
    for k in _numlist(spec):
        if k not in st:
            raise StataError(f'constraint ({k}) not found', 111)
        txt = st[k]
        lhs, _, rhs = txt.partition('=')
        nm = lhs.strip()
        nm = re.sub(r'^_b\s*\[\s*(.*?)\s*\]$', r'\1', nm)
        nm = re.sub(r'^\[\s*/?\s*\w*\s*\]\s*', '', nm)
        nm = re.sub(r'^/?structural\s*:\s*', '', nm).strip()
        nm = re.sub(r'^_b\s*\[\s*(.*?)\s*\]$', r'\1', nm)
        val = rhs.strip()
        if not rhs or not re.match(r'^[\d.eE+\-*/() ]+$', val) or not re.match(r'^[A-Za-z_]\w*$', nm):
            raise StataError(f'constraint ({k}): Stata Web supports constraints that fix one parameter at a '
                             f'constant, such as  _b[beta] = 0.96', 198)
        if nm not in pnames:
            raise StataError(f'constraint ({k}) refers to {nm}, which is not a parameter of the model', 111)
        out[nm] = float(eval(val, {'__builtins__': {}}))  # noqa: S307 - digits and operators only
        order.append((k, nm, out[nm]))
    return out, order


# ================================================================ parsing
def _split_eqs(body):
    """'(eq) (eq) ...' -> list of strings inside the top-level parentheses."""
    out, i, n = [], 0, len(body)
    while i < n:
        c = body[i]
        if c.isspace():
            i += 1
            continue
        if c != '(':
            raise StataError('equations must be bound in parentheses', 198)
        depth, j = 0, i
        while j < n:
            if body[j] == '(':
                depth += 1
            elif body[j] == ')':
                depth -= 1
                if depth == 0:
                    break
            elif body[j] == '{':
                k = body.find('}', j)
                j = k if k > 0 else j
            j += 1
        if depth != 0:
            raise StataError('unbalanced parentheses', 198)
        out.append(body[i + 1:j])
        i = j + 1
    return out


def _top_split(s, ch):
    depth, br = 0, 0
    for i, c in enumerate(s):
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
        elif c == '{':
            br += 1
        elif c == '}':
            br -= 1
        elif c == ch and depth == 0 and br == 0:
            return s[:i], s[i + 1:]
    return s, None


def _tokens(s):
    """Tokenize an equation side: list of (kind, value)."""
    out, pos = [], 0
    s = s.rstrip()
    while pos < len(s):
        m = _TOK.match(s, pos)
        if not m or m.end() == pos:
            raise StataError(f'invalid expression: {s[pos:].strip()[:30]}', 198)
        pos = m.end()
        if m.group('par'):
            inner = m.group('par')[1:-1].strip()
            nm, _, iv = inner.partition('=')
            nm = nm.strip()
            if not re.match(r'^[A-Za-z_]\w*$', nm):
                raise StataError(f'invalid parameter {{{inner}}}', 198)
            out.append(('par', nm, float(iv) if iv.strip() else None))
        elif m.group('exp'):
            out.append(('fut', m.group('ev')))
        elif m.group('ts'):
            op = m.group('op')
            if op.upper() in ('F', 'F1'):
                out.append(('fut', m.group('tv')))
            elif op == 'E':
                raise StataError('E() must contain a lead: E(F.varname)', 198)
            else:
                raise StataError(f'{op}.{m.group("tv")}: only the lead operator F. is allowed in DSGE equations; '
                                 f'model lags by adding a state variable', 198)
        elif m.group('num'):
            out.append(('num', m.group('num')))
        elif m.group('id'):
            nm = m.group('id')
            rest_ = s[pos:].lstrip()
            if rest_.startswith('('):
                if nm not in FUNCS:
                    raise StataError(f'unknown function {nm}()', 133)
                out.append(('fn', nm))
            else:
                out.append(('var', nm))
        elif m.group('pow'):
            out.append(('op', '**'))
        else:
            out.append(('op', m.group('op1')))
    return out


def _code(toks, pidx, vidx):
    parts = []
    for t in toks:
        k = t[0]
        if k == 'par':
            parts.append(f'P[{pidx[t[1]]}]')
        elif k == 'fut':
            parts.append(f'Y[{vidx[t[1]]}]')
        elif k == 'var':
            parts.append(f'X[{vidx[t[1]]}]')
        elif k == 'num':
            parts.append(repr(float(t[1])))
        elif k == 'fn':
            parts.append(FUNCS[t[1]])
        else:
            parts.append(t[1])
    return ' '.join(parts)


class Model:
    """Variables ordered states then controls; residual functions f_k(P, X, Y) (X = s(t), Y = E s(t+1))."""

    def __init__(self, kind):
        self.kind = kind            # 'dsge' or 'dsgenl'
        self.pnames, self.pinit = [], {}
        self.states, self.controls, self.observed = [], [], []
        self.shock = []             # per state
        self.eq_text = []
        self.funcs = []
        self.loglin = None

    @property
    def vars(self):
        return self.states + self.controls

    def add_params(self, toks):
        for t in toks:
            if t[0] == 'par' and t[1] not in self.pnames:
                self.pnames.append(t[1])
                if t[2] is not None:
                    self.pinit[t[1]] = t[2]
            elif t[0] == 'par' and t[2] is not None:
                self.pinit[t[1]] = t[2]

    def compile(self, sides):
        pidx = {p: i for i, p in enumerate(self.pnames)}
        vidx = {v: i for i, v in enumerate(self.vars)}
        for lt, rt in sides:
            for t in lt + rt:
                if t[0] in ('var', 'fut') and t[1] not in vidx:
                    raise StataError(f'{t[1]} is used in the model but is not a model variable', 198)
            code = f'({_code(lt, pidx, vidx)}) - ({_code(rt, pidx, vidx)})'
            self.funcs.append(eval(f'lambda P, X, Y: {code}', {'np': np}))  # noqa: S307 - generated code

    def resid(self, P, X, Y):
        return np.array([f(P, X, Y) for f in self.funcs])

    def jac(self, P, X0, Y0):
        """Complex-step Jacobians d f / d X and d f / d Y at (X0, Y0)."""
        n = len(self.vars)
        h = 1e-30
        JX = np.zeros((n, n))
        JY = np.zeros((n, n))
        Xc = X0.astype(complex)
        Yc = Y0.astype(complex)
        for j in range(n):
            Xc[j] += 1j * h
            JX[:, j] = np.imag([complex(f(P, Xc, Yc)) for f in self.funcs]) / h
            Xc[j] = X0[j]
            Yc[j] += 1j * h
            JY[:, j] = np.imag([complex(f(P, Xc, Yc)) for f in self.funcs]) / h
            Yc[j] = Y0[j]
        return JX, JY


def _parse_dsge(body):
    eqs = _split_eqs(body)
    if not eqs:
        raise StataError('equations required', 198)
    M = Model('dsge')
    ctrl, unobs, states, noshock, sides = [], set(), [], set(), []
    for e in eqs:
        main, opt = _top_split(e, ',')
        opts = (opt or '').split()
        for o in opts:
            if o not in ('unobserved', 'state', 'noshock'):
                if 'unobserved'.startswith(o) and len(o) >= 5:
                    continue
                raise StataError(f'option {o} not allowed in an equation', 198)
        isstate = 'state' in opts
        lhs, rhs = _top_split(main, '=')
        if rhs is None:
            raise StataError(f'equation ({e.strip()}) has no "="', 198)
        lt, rt = _tokens(lhs), _tokens(rhs)
        if isstate:
            if len(lt) != 1 or lt[0][0] != 'fut':
                raise StataError(f'state equation ({main.strip()}) must have F.varname on the left-hand side', 198)
            v = lt[0][1]
            if v in states or v in ctrl:
                raise StataError(f'{v} appears on the left-hand side of more than one equation', 198)
            states.append(v)
            if 'noshock' in opts:
                noshock.add(v)
        else:
            if len(lt) != 1 or lt[0][0] != 'var':
                raise StataError(f'the left-hand side of ({main.strip()}) must be a single variable', 198)
            v = lt[0][1]
            if v in states or v in ctrl:
                raise StataError(f'{v} appears on the left-hand side of more than one equation', 198)
            ctrl.append(v)
            if any(o.startswith('unob') for o in opts):
                unobs.add(v)
            if 'noshock' in opts:
                raise StataError('noshock may only be specified with state equations', 198)
        M.add_params(lt + rt)
        sides.append((lt, rt, v, main.strip()))
    if not states:
        raise StataError('no state variables found', 498)
    M.states, M.controls = states, ctrl
    M.shock = [s not in noshock for s in states]
    M.observed = [c for c in ctrl if c not in unobs]
    # equations ordered like the variables (states, then controls)
    by_var = {v: (lt, rt) for lt, rt, v, _ in sides}
    M.compile([by_var[v] for v in M.vars])
    M.eq_text = [next(t for _, _, vv, t in sides if vv == v) for v in M.vars]
    return M


def _parse_dsgenl(body, p):
    eqs = _split_eqs(body)
    if not eqs:
        raise StataError('equations required', 198)
    M = Model('dsgenl')

    def lst(nm, ab):
        return (p.opts.get(nm, ab) or '').split()
    obs, unobs = lst('observed', 3), lst('unobserved', 5)
    exo, endo = lst('exostate', 4), lst('endostate', 5)
    if not exo:
        raise StataError('exostate() required: list the state variables that are subject to shocks', 198)
    M.states = endo + exo
    M.controls = unobs + obs
    M.observed = list(obs)
    M.shock = [False] * len(endo) + [True] * len(exo)
    allv = M.vars
    if len(set(allv)) != len(allv):
        raise StataError('each variable may appear in only one of observed(), unobserved(), exostate(), and '
                         'endostate()', 198)
    sides = []
    for e in eqs:
        main, opt = _top_split(e, ',')
        if opt is not None and opt.strip():
            raise StataError('equation options are not allowed with dsgenl; use observed(), unobserved(), '
                             'exostate(), and endostate()', 198)
        lhs, rhs = _top_split(main, '=')
        if rhs is None:
            raise StataError(f'equation ({e.strip()}) has no "="', 198)
        lt, rt = _tokens(lhs), _tokens(rhs)
        M.add_params(lt + rt)
        sides.append((lt, rt))
        M.eq_text.append(main.strip())
        for t in lt + rt:
            if t[0] in ('var', 'fut') and t[1] not in allv:
                raise StataError(f'{t[1]} is not listed in observed(), unobserved(), exostate(), or endostate()',
                                 198)
    if len(eqs) != len(allv):
        raise StataError(f'the model has {len(eqs)} equations but {len(allv)} variables; the numbers must match',
                         498)
    M.compile(sides)
    return M


# ================================================================ solution
def klein(A, B, nx):
    """A E s(t+1) = B s(t) with the first nx variables predetermined. Returns G, H, eigenvalue list."""
    with np.errstate(all='ignore'):
        AA, BB, al, be, Q, Z = sla.ordqz(A, B, sort=lambda a, b: np.abs(b) < np.abs(a) * (1 - 1e-12),
                                         output='complex')
    absa, absb = np.abs(al), np.abs(be)
    with np.errstate(divide='ignore', invalid='ignore'):
        lam = np.where(absa > 1e-13 * max(1.0, absb.max()), be / np.where(absa == 0, 1, al), np.inf)
    nst = int(np.sum(np.abs(lam) < 1 - 1e-12))
    if nst != nx:
        raise Unsolvable(('bk', nst, nx, lam))
    Z11, Z21 = Z[:nx, :nx], Z[nx:, :nx]
    S11, T11 = AA[:nx, :nx], BB[:nx, :nx]
    if nx and np.linalg.cond(Z11) > 1e12:
        raise Unsolvable(('z11', nst, nx, lam))
    Z11i = np.linalg.inv(Z11) if nx else np.zeros((0, 0))
    H = (Z11 @ np.linalg.solve(S11, T11) @ Z11i).real
    G = (Z21 @ Z11i).real
    return G, H, lam


class Solution:
    pass


def _steady(M, P, init=None):
    n = len(M.vars)
    x0 = np.ones(n) if init is None else np.asarray(init, float)

    def F(s):
        return M.resid(P, s, s)

    def J(s):
        JX, JY = M.jac(P, s, s)
        return JX + JY
    best = None
    # the previous steady state often still solves the model (parameters that only affect dynamics changed)
    if init is not None:
        with np.errstate(all='ignore'):
            r0 = F(x0)
        if np.all(np.isfinite(r0)) and np.max(np.abs(r0)) < 1e-11:
            return x0
    # log transform keeps the steady state positive; fall back to levels
    if np.all(x0 > 0):
        try:
            with np.errstate(all='ignore'):
                r = sopt.root(lambda u: F(np.exp(u)), np.log(x0), jac=lambda u: J(np.exp(u)) * np.exp(u),
                              method='hybr', options={'xtol': 1e-13})
            s = np.exp(r.x)
            if np.all(np.isfinite(s)) and np.max(np.abs(F(s))) < 1e-9:
                best = s
        except (ValueError, FloatingPointError, OverflowError, ZeroDivisionError):
            pass
    if best is None:
        try:
            with np.errstate(all='ignore'):
                r = sopt.root(F, x0, jac=J, method='hybr', options={'xtol': 1e-13})
            s = r.x
            if np.all(np.isfinite(s)) and np.max(np.abs(F(s))) < 1e-9:
                best = s
        except (ValueError, FloatingPointError, OverflowError, ZeroDivisionError):
            pass
    if best is None:
        raise Unsolvable(('steady',))
    return best


def solve(M, P, sd, ss_init=None):
    """Full solution at structural parameters P and shock sds (G, H and the steady state are cached on the
    structural parameters, so changing only the shock sds is cheap)."""
    nx = len(M.states)
    key = np.asarray(P, float).tobytes()
    hit = getattr(M, '_last', None)
    if hit is not None and hit[0] == key:
        S = Solution()
        S.G, S.H, S.lam, S.ss = hit[1]
        sh = [i for i in range(nx) if M.shock[i]]
        Mm = np.zeros((nx, len(sh)))
        for k, i in enumerate(sh):
            Mm[i, k] = sd[k]
        S.M = Mm
        return S
    S = Solution()
    if M.kind == 'dsge':
        z = np.zeros(len(M.vars))
        with np.errstate(all='ignore'):
            f0 = M.resid(P, z, z)
        if not np.all(np.isfinite(f0)):
            raise Unsolvable(('nan',))
        JX, JY = M.jac(P, z, z)
        S.ss = None
    else:
        ss = _steady(M, P, ss_init)
        JX, JY = M.jac(P, ss, ss)
        scale = np.ones(len(ss))
        if M.loglin is not None:
            scale = np.where(M.loglin & (ss > 0), ss, 1.0)
        JX = JX * scale
        JY = JY * scale
        S.ss = ss
    if not (np.all(np.isfinite(JX)) and np.all(np.isfinite(JY))):
        raise Unsolvable(('nan',))
    G, H, lam = klein(JY, -JX, nx)
    S.G, S.H, S.lam = G, H, lam
    M._last = (key, (G, H, lam, S.ss))
    sh = [i for i in range(nx) if M.shock[i]]
    Mm = np.zeros((nx, len(sh)))
    for k, i in enumerate(sh):
        Mm[i, k] = sd[k]
    S.M = Mm
    return S


# ================================================================ likelihood
def _steady_phase(A, B, D, x0, Ys):
    """States x_s, s=0..n-1, of x_{s+1} = A x_s + B y_s from x_0, by diagonalizing A and running each
    eigen-component through scipy.signal.lfilter (C loop). Returns None when A is not diagonalizable."""
    from scipy.signal import lfilter
    n = Ys.shape[0]
    lam, V = np.linalg.eig(A)
    if np.linalg.cond(V) > 1e8:
        return None
    Vi = np.linalg.inv(V)
    U = Ys @ (Vi @ B).T                    # n x nx (complex)
    z0 = Vi @ x0
    Z = np.empty((n, lam.size), complex)
    pw = np.arange(n)
    for i, l in enumerate(lam):
        w = lfilter([1.0], [1.0, -l], U[:, i])
        Z[:, i] = l ** pw * z0[i]
        Z[1:, i] += w[:-1]
    return (Z @ V.T).real


def _kalman_small(H, D, Qm, P0, Y):
    """Exact Kalman log likelihood in plain Python floats for small systems (<= 4 states, <= 2 observed,
    no missing values): numpy's per-call overhead dominates at these sizes. Switches to the vectorized
    steady-state phase once the covariance recursion has converged. Returns per-observation contributions."""
    nx, k = H.shape[0], D.shape[0]
    Hl, Dl, Ql, P = H.tolist(), D.tolist(), Qm.tolist(), P0.tolist()
    T = Y.shape[0]
    Yl = Y.tolist()
    llt = [0.0] * T
    x = [0.0] * nx
    c = k * math.log(2 * math.pi)
    rx, rk = range(nx), range(k)
    t = 0
    while t < T:
        PDt = [[sum(P[i][l] * Dl[j][l] for l in rx) for j in rk] for i in rx]
        F = [[sum(Dl[i][l] * PDt[l][j] for l in rx) for j in rk] for i in rk]
        if k == 1:
            f = F[0][0]
            if not f > 0:
                return None
            logdet = math.log(f)
            Fi = [[1.0 / f]]
        else:
            det = F[0][0] * F[1][1] - F[0][1] * F[1][0]
            if not (det > 0 and F[0][0] > 0):
                return None
            logdet = math.log(det)
            Fi = [[F[1][1] / det, -F[0][1] / det], [-F[1][0] / det, F[0][0] / det]]
        K = [[sum(PDt[i][m] * Fi[m][j] for m in rk) for j in rk] for i in rx]
        Pt = [[P[i][j] - sum(K[i][m] * PDt[j][m] for m in rk) for j in rx] for i in rx]
        HP = [[sum(Hl[i][l] * Pt[l][j] for l in rx) for j in rx] for i in rx]
        Pn = [[sum(HP[i][l] * Hl[j][l] for l in rx) + Ql[i][j] for j in rx] for i in rx]
        diff = max(abs(Pn[i][j] - P[i][j]) for i in rx for j in rx)
        scale = 1 + max(abs(P[i][j]) for i in rx for j in rx)
        y = Yl[t]
        v = [y[i] - sum(Dl[i][l] * x[l] for l in rx) for i in rk]
        q = sum(v[i] * Fi[i][j] * v[j] for i in rk for j in rk)
        llt[t] = -0.5 * (c + logdet + q)
        xu = [x[i] + sum(K[i][m] * v[m] for m in rk) for i in rx]
        x = [sum(Hl[i][l] * xu[l] for l in rx) for i in rx]
        P = [[0.5 * (Pn[i][j] + Pn[j][i]) for j in rx] for i in rx]
        t += 1
        if diff < 1e-11 * scale and T - t > 8:
            Kn = np.array(K)
            A = H - H @ Kn @ D
            Xs = _steady_phase(A, H @ Kn, D, np.array(x), Y[t:])
            if Xs is None:
                continue
            Fin = np.array(Fi)
            Vv = Y[t:] - Xs @ D.T
            out = np.array(llt)
            out[t:] = -0.5 * (c + logdet + np.einsum('ti,ij,tj->t', Vv, Fin, Vv))
            return out
    return np.array(llt)


def kalman(S, M, Yobs, want=False, vec=False):
    """Log likelihood of Yobs (T x k, demeaned; NaN = missing) given solution S.
    want: also return one-step (xp) and filtered (xf) states, the observation matrix D, and the one-step
    MSEs (Pp: T x nx x nx); vec: return the per-observation contributions instead of their sum."""
    H, Mm = S.H, S.M
    D = S.G[[M.controls.index(v) for v in M.observed], :]
    Qm = Mm @ Mm.T
    nx = H.shape[0]
    try:
        P = sla.solve_discrete_lyapunov(H, Qm)
    except (np.linalg.LinAlgError, ValueError):
        return -np.inf, None
    if not np.all(np.isfinite(P)):
        return -np.inf, None
    T, k = Yobs.shape
    if not want and nx <= 4 and k <= 2 and not np.isnan(Yobs).any():
        llt = _kalman_small(H, D, Qm, P, Yobs)
        if llt is None:
            return -np.inf, None
        if vec:
            return llt, None
        ll = float(llt.sum())
        return (ll if np.isfinite(ll) else -np.inf), None
    x = np.zeros(nx)
    llt = np.zeros(T)
    c = k * math.log(2 * math.pi)
    conv = False
    K = Fi = logdet = None
    nanrow = np.isnan(Yobs).any(axis=1)
    Pf_cur = P
    if want:
        xp, xf, Pp, Pf = np.zeros((T, nx)), np.zeros((T, nx)), np.zeros((T, nx, nx)), np.zeros((T, nx, nx))
    t = 0
    while t < T:
        y = Yobs[t]
        if want:
            xp[t] = x
            Pp[t] = P
        if nanrow[t]:
            ok = ~np.isnan(y)
            if ok.any():
                Dk = D[ok]
                Fk = Dk @ P @ Dk.T
                try:
                    L = np.linalg.cholesky(Fk)
                except np.linalg.LinAlgError:
                    return -np.inf, None
                v = y[ok] - Dk @ x
                w = np.linalg.solve(L, v)
                llt[t] = -0.5 * (ok.sum() * math.log(2 * math.pi) + 2 * np.log(np.diag(L)).sum() + w @ w)
                Kk = P @ Dk.T @ np.linalg.inv(Fk)
                x = x + Kk @ v
                P = P - Kk @ Dk @ P
            if want:
                xf[t] = x
                Pf[t] = P
            x = H @ x
            P = H @ P @ H.T + Qm
            P = 0.5 * (P + P.T)
            conv = False
            t += 1
            continue
        if not conv:
            F = D @ P @ D.T
            if k == 1:
                f = F[0, 0]
                if not f > 0:
                    return -np.inf, None
                logdet = math.log(f)
                Fi = np.array([[1.0 / f]])
            else:
                sgn, logdet = np.linalg.slogdet(F)
                if sgn <= 0 or np.min(np.diag(F)) <= 0:
                    return -np.inf, None
                Fi = np.linalg.inv(F)
            K = P @ D.T @ Fi
            Pf_cur = P - K @ D @ P
            Pn = H @ Pf_cur @ H.T + Qm
            Pn = 0.5 * (Pn + Pn.T)
            if np.max(np.abs(Pn - P)) < 1e-11 * (1 + np.max(np.abs(P))):
                conv = True
            P = Pn
            if conv and not want and not nanrow[t:].any() and T - t > 8:
                # steady state reached: the rest of the filter is a time-invariant linear recursion
                A = H - H @ K @ D
                Xs = _steady_phase(A, H @ K, D, x, Yobs[t:])
                if Xs is not None:
                    Vv = Yobs[t:] - Xs @ D.T
                    llt[t:] = -0.5 * (c + logdet + np.einsum('ti,ij,tj->t', Vv, Fi, Vv))
                    break
        v = y - D @ x
        llt[t] = -0.5 * (c + logdet + v @ Fi @ v)
        x = x + K @ v
        if want:
            xf[t] = x
            Pf[t] = Pf_cur
        x = H @ x
        t += 1
    if vec:
        return llt, None
    ll = float(llt.sum())
    if not np.isfinite(ll):
        return -np.inf, None
    return ll, ((xp, xf, D, Pp, Pf) if want else None)


# ================================================================ helpers
def _num_jac(fn, th, base=None):
    base = fn(th) if base is None else base
    J = np.zeros((base.size, th.size))
    for j in range(th.size):
        h = 1e-6 * max(1.0, abs(th[j]))
        tp, tm = th.copy(), th.copy()
        tp[j] += h
        tm[j] -= h
        J[:, j] = (fn(tp) - fn(tm)) / (2 * h)
    return base, J


def _fmt_cell(v, w=11):
    return f'{g_fmt(v, 9):>{w}}'


def _table(ip, title, groups, vtype='Delta-method', depvar='', note=None):
    """groups: list of (group title or None, rows); row = (label, value, se, flag) with flag in
    (None, 'omitted', 'constrained', 'missing', 'noz')."""
    crit = sps.norm.ppf(0.975)
    if title:
        ip.txt(f'\n{title}\n\n')
    ip.txt('-' * 78 + '\n')
    if vtype:
        ip.txt(f'{"":>12} |{vtype:>21}\n' if len(vtype) < 12 else f'{"":>12} |{"":12}{vtype}\n')
    hd = 'Coefficient  std. err.' if vtype else 'Coefficient  Std. err.'
    ip.txt(f'{depvar[:12]:>12} | {hd}      z    P>|z|     [95% conf. interval]\n')
    for gi, (gt, rows) in enumerate(groups):
        ip.txt('-' * 13 + '+' + '-' * 64 + '\n')
        if gt:
            ip.res(f'{gt[:12]:<12}')
            ip.txt(' |\n')
        for lab, v, se, flag in rows:
            ip.txt(f'{lab[:12]:>12} |')
            if flag == 'omitted':
                ip.res(f'{"0":>11}')
                ip.txt('  (omitted)\n')
            elif flag == 'constrained':
                ip.res(_fmt_cell(v))
                ip.txt('  (constrained)\n')
            elif flag == 'missing' or se is None or not np.isfinite(se) or se <= 0:
                ip.res(_fmt_cell(v))
                if flag == 'noz':
                    ip.res(f'{".":>11}{"":17}{".":>13}{".":>12}\n')
                else:
                    ip.res(f'{".":>11}{".":>9}{".":>8}{".":>13}{".":>12}\n')
            elif flag == 'noz':
                ip.res(f'{_fmt_cell(v)}{_fmt_cell(se)}{"":17}{g_fmt(v - crit * se, 9):>13}'
                       f'{g_fmt(v + crit * se, 9):>12}\n')
            else:
                z = v / se if se > 0 else np.nan
                pz = 2 * sps.norm.sf(abs(z))
                ip.res(f'{_fmt_cell(v)}{_fmt_cell(se)}{z:9.2f}{pz:8.3f}{g_fmt(v - crit * se, 9):>13}'
                       f'{g_fmt(v + crit * se, 9):>12}\n')
    ip.txt('-' * 78 + '\n')
    if note:
        ip.txt(note + '\n')


# ================================================================ estimation
def _from_spec(ip, spec, names):
    """from(): matrix name or 'name=value ...' -> dict."""
    out = {}
    spec = spec.strip()
    if re.match(r'^[A-Za-z_][\w()]*$', spec) and '=' not in spec:
        Mx = ip.get_matrix(spec)
        vals = np.asarray(Mx.a, float).ravel()
        cn = list(Mx.colnames)
        if all(c.split(':')[-1] in names for c in cn):
            for c, v in zip(cn, vals):
                out[c.split(':')[-1]] = float(v)
        else:
            if vals.size != len(names):
                raise StataError('from(): matrix has the wrong number of columns', 503)
            out = {n: float(v) for n, v in zip(names, vals)}
        return out
    for nm, v in re.findall(r'([A-Za-z_][\w().]*)\s*=?\s*(-?[\d.]+(?:[eE][+-]?\d+)?)', spec):
        nm = re.sub(r'^/?structural:', '', nm)
        if nm not in names:
            raise StataError(f'from(): {nm} is not a parameter of the model', 111)
        out[nm] = float(v)
    return out


def _sample(ip, p, M):
    d = ip.data
    need_ts(d)
    tvar = d.ts['time']
    if d.ts.get('panel'):
        raise StataError('dsge does not allow panel data; tsset a single time series', 459)
    keys = [tvar]
    if d.sortedby[:1] != keys:
        d.sort(keys)
    for v in M.observed:
        if v not in d.cols:
            try:
                d.resolve(v)
            except StataError:
                raise StataError(f'observed control variable {v} not found in the data; mark it unobserved or '
                                 f'add it to the data', 111) from None
    obs = [d.resolve(v) for v in M.observed]
    if not obs:
        raise StataError('the model has no observed control variables', 498)
    mask = ip.mark(p) & ~np.isnan(d.cols[tvar].astype(float))
    Y = np.column_stack([d.cols[v].astype(float) for v in obs])
    anyok = mask & ~np.isnan(Y).all(axis=1)
    idx = np.where(anyok)[0]
    if idx.size == 0:
        raise StataError('no observations', 2000)
    i0, i1 = idx[0], idx[-1]
    rows = np.arange(i0, i1 + 1)
    rows = rows[mask[rows]]
    tv = d.cols[tvar].astype(float)[rows]
    delta = d.ts.get('delta', 1) or 1
    if np.any(np.abs(np.diff(tv) - delta) > 1e-9):
        raise StataError('gaps in the time series are not allowed by dsge', 498)
    Yr = Y[rows]
    return rows, Yr, tvar, tv


def _prep(ip, p, M):
    """Shared setup of dsge/dsgenl estimation (ML and Bayesian): parameter names, constraints, initial
    values, sample, and the likelihood."""
    d = ip.data
    nsh = sum(M.shock)
    if len(M.observed) > nsh:
        raise StataError(f'the model has {len(M.observed)} observed control variables but only {nsh} '
                         f'shock{"s" if nsh != 1 else ""}; observed controls cannot outnumber shocks', 498)
    shnames = [f'sd(e.{s})' for s, k in zip(M.states, M.shock) if k]
    allnames = M.pnames + shnames
    fixed, corder = ({}, [])
    cs = p.opts.get('constraints', 2)
    if cs is None:
        cs = p.opts.get('constraint', 2)
    if cs:
        fixed, corder = _fixed_from_constraints(ip, cs, allnames)
    init = {n: M.pinit.get(n, 0.5) for n in M.pnames}
    init.update({n: 1.0 for n in shnames})
    user_set = set(M.pinit)
    fr = p.opts.get('from', 4)
    if fr:
        fv = _from_spec(ip, fr, allnames)
        init.update(fv)
        user_set |= set(fv)
    for n, v in fixed.items():
        init[n] = v
    user_set |= set(fixed)
    if M.kind == 'dsgenl':
        M.loglin = np.full(len(M.vars), not p.opts.has('linearapprox', 4))
    ssinit = None
    si = p.opts.get('steadyinit', 6)
    if si:
        sv = _from_spec_vars(ip, si, M.vars)
        ssinit = np.array([sv.get(v, 1.0) for v in M.vars])
    rows, Yraw, tvar, tv = _sample(ip, p, M)
    demean = not p.opts.has('nodemean', 6)
    means = np.nanmean(Yraw, axis=0) if demean else np.zeros(Yraw.shape[1])
    Y = Yraw - means
    N = int(np.sum(~np.isnan(Yraw).all(axis=1)))
    free = [n for n in allnames if n not in fixed]
    npar = len(M.pnames)
    cache = {'ss': ssinit}

    def unpack(th):
        full = dict(init)
        full.update(dict(zip(free, th)))
        P = np.array([full[n] for n in M.pnames], float)
        sd = np.array([full[n] for n in shnames], float)
        return P, sd

    def sol(th):
        P, sd = unpack(th)
        S = solve(M, P, sd, cache['ss'])
        if S.ss is not None:
            cache['ss'] = S.ss
        return S

    def ll(th):
        try:
            _, sd = unpack(th)
            if np.any(sd <= 0):
                return -np.inf
            return kalman(sol(th), M, Y)[0]
        except (Unsolvable, np.linalg.LinAlgError, ValueError, FloatingPointError, ZeroDivisionError,
                OverflowError):
            return -np.inf

    def llvec(th):
        try:
            _, sd = unpack(th)
            if np.any(sd <= 0):
                return np.full(Y.shape[0], np.nan)
            return kalman(sol(th), M, Y, vec=True)[0]
        except (Unsolvable, np.linalg.LinAlgError, ValueError, FloatingPointError, ZeroDivisionError,
                OverflowError):
            return np.full(Y.shape[0], np.nan)
    return dict(nsh=nsh, shnames=shnames, allnames=allnames, fixed=fixed, corder=corder, init=init,
                user_set=user_set, rows=rows, tvar=tvar, tv=tv, Y=Y, means=means, N=N, free=free, cache=cache,
                unpack=unpack, sol=sol, ll=ll, llvec=llvec)


def _estimate(ip, p, M, cmdname, body):
    d = ip.data
    vce = (p.opts.get('vce', 3) or 'oim').strip().lower()
    if vce in ('oim', 'o', 'oi'):
        vce = 'oim'
    elif vce in ('robust', 'r', 'ro', 'rob', 'robu', 'robus'):
        vce = 'robust'
    else:
        raise StataError(f'vce({vce}) not allowed; {cmdname} allows vce(oim) and vce(robust)', 198)
    C = _prep(ip, p, M)
    nsh, shnames, allnames, fixed, corder, init, user_set = (C[k] for k in (
        'nsh', 'shnames', 'allnames', 'fixed', 'corder', 'init', 'user_set'))
    rows, tvar, tv, Y, means, N, free, cache, unpack, sol, ll = (C[k] for k in (
        'rows', 'tvar', 'tv', 'Y', 'means', 'N', 'free', 'cache', 'unpack', 'sol', 'll'))
    quiet = p.opts.has('nolog', 4) or ip.quiet
    solve_only = p.opts.has('solve', 3)
    if not quiet:
        ip.txt('Solving at initial parameter vector ...\n')
    th0 = np.array([init[n] for n in free], float)
    idcheck = not (p.opts.has('noidencheck', 6) or solve_only)
    first_err = None
    try:
        sol(th0)
        bad = _idcheck(M, free, th0, sol) if idcheck else None
    except Unsolvable as ex:
        first_err, bad = ex, None
    if first_err is not None or bad is not None:
        # the default starting values (0.5) cannot be solved or are a point where the parameters are not
        # identified (e.g. equal persistence parameters): try other values for the parameters the user did
        # not set before giving up
        auto = [i for i, n in enumerate(free) if n in M.pnames and n not in user_set]
        found = None
        if auto and not solve_only:
            rng = np.random.default_rng(12345)
            cands = [np.full(len(auto), v) for v in (0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.1, 0.9)]
            cands += [rng.uniform(0.05, 0.95, len(auto)) for _ in range(40)]
            for c in cands:
                t = th0.copy()
                t[auto] = c
                if not np.isfinite(ll(t)):
                    continue
                if idcheck and _idcheck(M, free, t, sol) is not None:
                    continue
                found = t
                break
        if found is None:
            if first_err is not None:
                _unsolvable_error(first_err)
            raise StataError('identification failure at starting values'
                             + (f'; check the parameters {", ".join(bad)}' if bad else '')
                             + '. Specify constraints, different initial values with from(), or noidencheck', 498)
        th0 = found
        for i in auto:
            init[free[i]] = th0[i]
    if idcheck and not quiet:
        ip.txt('Checking identification ...\n')
    ll0 = ll(th0)
    if not np.isfinite(ll0):
        raise StataError('the likelihood cannot be evaluated at the initial parameter values; specify different '
                         'initial values with from()', 498)
    itlog = []
    if solve_only or not free:
        th, llv = th0, ll0
        V = np.zeros((len(free), len(free)))
        conv = 1
    else:
        itmax = p.opts.get('iterate', 4)
        itmax = int(float(itmax)) if itmax not in (None, '') else 300
        th, llv, itlog, conv = _maximize(ll, th0, free, shnames, itmax)
        Hs = tsml.hessian(ll, th)
        V = tsml.safe_inv(-Hs)
        if vce == 'robust':
            # sandwich: inverse Hessian x outer product of the per-observation scores x inverse Hessian
            Sc = tsml.scores(C['llvec'], th)
            Sc = np.where(np.isfinite(Sc), Sc, 0.0)
            V = V @ (Sc.T @ Sc) @ V
        if not np.all(np.isfinite(V)):
            V = np.full_like(Hs, np.nan)
    S = sol(th)
    logged = not quiet and bool(itlog)
    if logged:
        tsml.print_log(ip, itlog)
    # full b, V
    k = len(allnames)
    P_, sd_ = unpack(th)
    b = np.concatenate([P_, sd_])
    Vf = np.zeros((k, k))
    fi = [allnames.index(n) for n in free]
    if not solve_only:
        Vf[np.ix_(fi, fi)] = V
    tf = d.formats.get(tvar, '%9.0g')
    est = {'names': allnames, 'b': b, 'V': Vf, 'colinfo': None, 'df_r': None, 'cmd': cmdname,
           'depvar': ' '.join(M.observed), 'sample': np.isin(np.arange(d.n), rows), 'stat': 'z',
           'nomargins': True,
           'scalars': {'N': N, 'll': llv, 'k': k, 'k_stat': len(M.states), 'k_control': len(M.controls),
                       'k_shock': nsh, 'k_observed': len(M.observed), 'converged': conv,
                       'tmin': float(tv[0]), 'tmax': float(tv[-1])},
           'macros': {'cmd': cmdname, 'title': 'DSGE model' if cmdname == 'dsge' else 'First-order DSGE model',
                      'observed': ' '.join(M.observed),
                      'unobserved': ' '.join(c for c in M.controls if c not in M.observed),
                      'state': ' '.join(M.states), 'vce': vce if not solve_only else '',
                      'vcetype': ('OIM' if vce == 'oim' else 'Robust') if not solve_only else '',
                      'tmins': fmt_any(float(tv[0]), tf).strip(), 'tmaxs': fmt_any(float(tv[-1]), tf).strip(),
                      'cmdline': f'{cmdname} {body}'.strip()}}
    if cmdname == 'dsgenl':
        est['macros']['exostate'] = ' '.join(s for s, kk in zip(M.states, M.shock) if kk)
        est['macros']['endostate'] = ' '.join(s for s, kk in zip(M.states, M.shock) if not kk)
    model = {'M': M, 'S': S, 'free': free, 'fixed': fixed, 'corder': corder, 'init': init, 'th': th, 'V': V,
             'shnames': shnames, 'solve_only': solve_only, 'Y': Y, 'means': means, 'rows': rows,
             'unpack': unpack, 'sol': sol, 'cache': cache, 'idcheck': idcheck, 'conv': conv}
    est['dsge'] = model
    mats = {'policy': Matrix(S.G, M.controls, M.states),
            'transition': Matrix(S.H, [f'F.{s}' for s in M.states], M.states)}
    if S.ss is not None:
        mats['steady'] = Matrix(S.ss.reshape(1, -1), ['steady'], M.vars)
    est['matrices'] = mats
    est['estat'] = _estat
    est['predict_multi'] = _predict
    est['replay'] = _replay
    ip.set_estimation(est)
    _replay(ip, lead=not logged)


def _from_spec_vars(ip, spec, names):
    spec = spec.strip()
    if re.match(r'^[A-Za-z_]\w*$', spec):
        Mx = ip.get_matrix(spec)
        vals = np.asarray(Mx.a, float).ravel()
        return {c: float(v) for c, v in zip(Mx.colnames, vals)}
    return {nm: float(v) for nm, v in re.findall(r'([A-Za-z_]\w*)\s*=?\s*(-?[\d.]+(?:[eE][+-]?\d+)?)', spec)
            if nm in names}


def _unsolvable_error(ex):
    info = ex.args[0] if ex.args else ('?',)
    if info[0] == 'bk':
        _, nst, nx, _ = info
        raise StataError(f'the model cannot be solved at the initial parameter values: it is not saddle-path '
                         f'stable ({nst} stable eigenvalue{"s" if nst != 1 else ""} for {nx} state '
                         f'variable{"s" if nx != 1 else ""}); specify different initial values with from()', 498)
    if info[0] == 'steady':
        raise StataError('the steady state cannot be found at the initial parameter values; specify '
                         'steadyinit() or different initial values with from()', 498)
    raise StataError('the model cannot be solved at the initial parameter values; specify different initial '
                     'values with from()', 498)


def _idcheck(M, free, th0, sol):
    """Local identification (Iskrev 2010): rank of the Jacobian of the model-implied autocovariances of the
    observed variables (lags 0-20) with respect to the free parameters."""
    if not free:
        return

    def g(th):
        S = sol(th)
        D = S.G[[M.controls.index(v) for v in M.observed], :]
        P = sla.solve_discrete_lyapunov(S.H, S.M @ S.M.T)
        out, A = [], np.eye(S.H.shape[0])
        for _ in range(21):
            out.append((D @ A @ P @ D.T).ravel())
            A = S.H @ A
        return np.concatenate(out)
    try:
        _, J = _num_jac(g, th0)
    except (Unsolvable, np.linalg.LinAlgError, ValueError):
        return
    if not np.all(np.isfinite(J)):
        return
    Jn = J / np.maximum(np.linalg.norm(J, axis=0), 1e-300)
    sv = np.linalg.svd(Jn, compute_uv=False)
    if np.any(np.linalg.norm(J, axis=0) < 1e-12) or sv.size < len(free) or sv[-1] <= 1e-7 * sv[0]:
        u, s, vt = np.linalg.svd(Jn)
        return [free[i] for i in np.argsort(-np.abs(vt[-1]))[:2] if abs(vt[-1][i]) > 0.1]
    return None


def _maximize(ll, th0, free, shnames, itmax):
    """BFGS on a transformed vector (log of shock sds), then Newton polishing in the natural parameters."""
    issd = np.array([n in shnames for n in free])

    def to_phi(th):
        ph = th.copy()
        ph[issd] = np.log(th[issd])
        return ph

    def to_th(ph):
        th = ph.copy()
        th[issd] = np.exp(np.clip(ph[issd], -700, 700))
        return th
    log = []
    BIG = 1e12

    def nf(ph):
        v = ll(to_th(ph))
        return -v if np.isfinite(v) else BIG

    def ngrad(ph):
        f0 = nf(ph)
        g = np.zeros_like(ph)
        for j in range(ph.size):
            h = 1e-6 * max(1.0, abs(ph[j]))
            e = np.zeros_like(ph)
            e[j] = h
            fp, fm = nf(ph + e), nf(ph - e)
            if fp < BIG and fm < BIG:
                g[j] = (fp - fm) / (2 * h)
            elif fp < BIG:
                g[j] = (fp - f0) / h
            elif fm < BIG:
                g[j] = (f0 - fm) / h
        return g
    ph = to_phi(th0)
    log.append((0, -nf(ph)))
    it = [0]

    def cb(xk):
        it[0] += 1
        log.append((it[0], -nf(xk)))
    with np.errstate(all='ignore'):
        r = sopt.minimize(nf, ph, jac=ngrad, method='BFGS', callback=cb,
                          options={'maxiter': max(1, itmax), 'gtol': 1e-3})
    ph = r.x if nf(r.x) <= nf(ph) else ph
    th = to_th(ph)
    cur = ll(th)
    # Newton polish on the natural parameters
    conv = 0
    for _ in range(25):
        if it[0] >= itmax:
            break
        H = tsml.hessian(ll, th)
        g = np.zeros_like(th)
        for j in range(th.size):
            h = 1e-6 * max(1.0, abs(th[j]))
            e = np.zeros_like(th)
            e[j] = h
            g[j] = (ll(th + e) - ll(th - e)) / (2 * h)
        if not np.all(np.isfinite(H)) or not np.all(np.isfinite(g)):
            break
        try:
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        if g @ step < 0:            # not concave: gradient step
            step = g * 1e-3
        lam, moved = 1.0, False
        for _h in range(30):
            cand = th + lam * step
            v = ll(cand)
            if np.isfinite(v) and v >= cur - 1e-12:
                moved = True
                break
            lam /= 2
        if not moved:
            break
        nrtol = float(g @ step) if g @ step > 0 else np.inf
        th, cur = cand, v
        it[0] += 1
        log.append((it[0], cur))
        if nrtol < 1e-5 and lam == 1.0:
            conv = 1
            break
    else:
        conv = 0
    return th, cur, log, conv


def _replay(ip, lead=True):
    e = ip.est
    md = e['dsge']
    M = md['M']
    ttl = e['macros']['title']
    ip.txt(('\n' if lead else '') + f'{ttl}\n\n')
    right_lines(ip, [f"Sample: {e['macros']['tmins']} thru {e['macros']['tmaxs']}",
                     f"Log likelihood = {g_fmt(e['scalars']['ll'], 10).strip()}"],
                [('Number of obs', comma_int(int(e['scalars']['N'])))])
    for k, nm, v in md['corder']:
        ip.txt(f' ({k:>2})  [/structural]{nm} = {g_fmt(v, 9).strip()}\n')
    names, b = e['names'], e['b']
    se = np.sqrt(np.maximum(np.diag(e['V']), 0))
    rows_s, rows_sd = [], []
    for i, n in enumerate(names):
        if n in md['fixed'] and not md['solve_only']:
            row = (n, b[i], None, 'constrained')
        elif md['solve_only']:
            row = (n, b[i], None, 'noz' if n.startswith('sd(') else 'missing')
        elif not np.isfinite(se[i]) or se[i] <= 0:
            row = (n, b[i], None, 'noz' if n.startswith('sd(') else 'missing')
        else:
            row = (n, b[i], se[i], 'noz' if n.startswith('sd(') else None)
        (rows_sd if n.startswith('sd(') else rows_s).append(row)
    groups = []
    if rows_s:
        groups.append(('/structural', rows_s))
    if rows_sd:
        groups.append((None, rows_sd))
    dv = M.observed[0] if e['cmd'] == 'dsgenl' and M.observed else ''
    note = None
    if md['solve_only']:
        note = ('Note: Skipped identification check.\n' if not md['idcheck'] and e['cmd'] == 'dsgenl' else '') + \
            'Note: Model solved at specified parameters; maximization options ignored.'
    elif not md['conv']:
        note = 'Warning: convergence not achieved.'
    _table(ip, None, groups, vtype=e['macros'].get('vcetype', ''), depvar=dv, note=note)


def _check_replay(ip, cmdname):
    e = ip.est
    if not e or e.get('cmd') != cmdname:
        raise StataError('last estimates not found', 301)
    if e.get('prefix') == 'bayes':
        return e['replay'](ip)
    _replay(ip)


@command('dsge')
def cmd_dsge(ip, cmd, rest, by):
    if not rest.strip() or rest.strip().startswith(','):
        return _check_replay(ip, 'dsge')
    p = parse_command(rest)
    M = _parse_dsge(p.body)
    _estimate(ip, p, M, 'dsge', rest)


@command('dsgenl')
def cmd_dsgenl(ip, cmd, rest, by):
    if not rest.strip() or rest.strip().startswith(','):
        return _check_replay(ip, 'dsgenl')
    p = parse_command(rest)
    M = _parse_dsgenl(p.body, p)
    _estimate(ip, p, M, 'dsgenl', rest)


# ================================================================ postestimation
def _delta(ip, fn):
    """Value and delta-method standard errors of fn(theta_free); zero-gradient entries get missing SE."""
    md = ip.est['dsge']
    th = md['th']
    base = fn(th)
    if md['solve_only'] or not md['free']:
        return base, np.full(base.shape, np.nan), np.zeros(base.shape, bool)
    try:
        _, J = _num_jac(fn, th, base)
    except Unsolvable:
        return base, np.full(base.shape, np.nan), np.zeros(base.shape, bool)
    var = np.einsum('ij,jk,ik->i', J, md['V'], J)
    se = np.sqrt(np.maximum(var, 0))
    scale = np.maximum(1.0, np.abs(th)).max()
    zerog = np.max(np.abs(J), axis=1) * scale < 1e-8 * np.maximum(1.0, np.abs(base))
    se = np.where(zerog, np.nan, se)
    return base, se, zerog


def _matrix_table(ip, title, mat_fn, rownames, colnames, what):
    vals, se, zerog = _delta(ip, lambda th: mat_fn(ip.est['dsge']['sol'](th)).ravel())
    nr, nc = len(rownames), len(colnames)
    vals, se, zerog = vals.reshape(nr, nc), se.reshape(nr, nc), zerog.reshape(nr, nc)
    groups, anymiss = [], False
    for i, rn in enumerate(rownames):
        rows = []
        for j, cn in enumerate(colnames):
            v = vals[i, j]
            if zerog[i, j] and abs(v) < 1e-12:
                rows.append((cn, 0.0, None, 'omitted'))
            elif not np.isfinite(se[i, j]):
                anymiss = anymiss or not ip.est['dsge']['solve_only']
                rows.append((cn, v, None, 'missing'))
            else:
                rows.append((cn, v, se[i, j], None))
        groups.append((rn, rows))
    note = None
    if anymiss:
        note = f'Note: Standard errors reported as missing for constrained {what}\n      values.'
    _table(ip, title, groups, 'Delta-method', note=note)
    return vals


def _estat(ip, sub, p):
    e = ip.est
    md = e['dsge']
    M = md['M']
    S = md['S']
    from .expr import Matrix as Mx
    if sub and 'policy'.startswith(sub) and len(sub) >= 3:
        v = _matrix_table(ip, 'Policy matrix', lambda s: s.G, M.controls, M.states, 'policy matrix')
        ip.set_r(matrices={'policy': Mx(v, M.controls, M.states)})
        return
    if sub and 'transition'.startswith(sub) and len(sub) >= 5:
        rn = [f'F.{s}' for s in M.states]
        v = _matrix_table(ip, 'Transition matrix of state variables', lambda s: s.H, rn, M.states,
                          'transition matrix')
        ip.set_r(matrices={'transition': Mx(v, rn, M.states)})
        return
    if sub and 'stable'.startswith(sub) and len(sub) >= 4:
        return _estat_stable(ip, S, M)
    if sub and 'steady'.startswith(sub) and len(sub) >= 4:
        if e['cmd'] != 'dsgenl':
            raise StataError('estat steady is only available after dsgenl; the variables of a linear dsge model '
                             'are deviations from a steady state of zero', 198)
        vals, se, zerog = _delta(ip, lambda th: md['sol'](th).ss.copy())
        rows = [(v, vals[i], se[i] if np.isfinite(se[i]) else None, None if np.isfinite(se[i]) else 'missing')
                for i, v in enumerate(M.vars)]
        miss = any(r[3] == 'missing' for r in rows) and not md['solve_only']
        _table(ip, 'Location of model steady-state', [(None, rows)], 'Delta-method',
               note='Note: Standard errors reported as missing for constrained steady-state values.' if miss
               else None)
        ip.set_r(matrices={'steady': Mx(vals.reshape(1, -1), ['steady'], M.vars)})
        return
    if sub and 'covariance'.startswith(sub) and len(sub) >= 3:
        return _estat_cov(ip, p, md, M)
    raise StataError(f'estat {sub} not valid after {e["cmd"]}', 321)


def _estat_stable(ip, S, M):
    lam = np.asarray(S.lam)
    order = np.argsort(np.where(np.isfinite(lam), -np.abs(lam), -np.inf))
    lam = lam[order]
    nx = len(M.states)
    ip.txt('\nStability results\n\n')
    ip.txt('   +----------------------------------------------+\n')
    ip.txt('   |        Eigenvalue           |     Modulus    |\n')
    ip.txt('   |-----------------------------+----------------|\n')
    for z in lam:
        if not np.isfinite(z):
            ip.txt('   |')
            ip.res(f'{"(infinite)":>22}')
            ip.txt(f'{"":7}|')
            ip.res(f'{".":>12}')
            ip.txt('    |\n')
            continue
        if abs(z.imag) > 1e-12:
            s = f'{g_fmt(z.real, 9).strip()} {"-" if z.imag < 0 else "+"} {g_fmt(abs(z.imag), 9).strip()}i'
        else:
            s = g_fmt(z.real, 9).strip()
        ip.txt('   |')
        ip.res(f'{s:>22}')
        ip.txt(f'{"":7}|')
        ip.res(f'{g_fmt(abs(z), 9):>12}')
        ip.txt('    |\n')
    ip.txt('   +----------------------------------------------+\n')
    nst = int(np.sum(np.abs(lam[np.isfinite(lam)]) < 1))
    ip.txt(f'   {nst} stable eigenvalue{"s" if nst != 1 else ""} (modulus < 1); {nx} state '
           f'variable{"s" if nx != 1 else ""}.\n')
    ip.txt('   The model is saddle-path stable.\n')
    ip.set_r(matrices={'eigenvalues': Matrix(np.abs(np.where(np.isfinite(lam), lam, np.nan)).reshape(1, -1))},
             scalars={'stable': 1})


def _uncond_cov(S):
    P = sla.solve_discrete_lyapunov(S.H, S.M @ S.M.T)
    return P


def _estat_cov(ip, p, md, M):
    vl = p.body.split()[1:]
    ctrl = M.controls
    if vl:
        bad = [v for v in vl if v not in M.vars]
        if bad:
            raise StataError(f'{bad[0]} is not a model variable', 111)
        vars_ = vl
    else:
        vars_ = list(ctrl)
    nocov = p.opts.has('nocovariance', 5)
    pairs = []
    for i, a in enumerate(vars_):
        for b_ in vars_[i:]:
            if nocov and a != b_:
                continue
            pairs.append((a, b_))
    allv = M.vars

    def fn(th):
        S = md['sol'](th)
        P = _uncond_cov(S)
        nx = len(M.states)
        T = np.vstack([np.eye(nx), S.G])        # all variables as functions of the states
        C = T @ P @ T.T
        return np.array([C[allv.index(a), allv.index(b_)] for a, b_ in pairs])
    vals, se, zerog = _delta(ip, fn)
    groups, cur, rows, names = [], None, [], []
    for (a, b_), v, s in zip(pairs, vals, se):
        if a != cur:
            if rows:
                groups.append((cur, rows))
            cur, rows = a, []
        lab = f'var({a})' if a == b_ else f'cov({a},{b_})'
        names.append(f'{a}:{lab}')
        rows.append((lab, v, s if np.isfinite(s) else None, None if np.isfinite(s) else 'missing'))
    if rows:
        groups.append((cur, rows))
    _table(ip, 'Estimated covariances of model variables', groups, 'Delta-method')
    _, J = _num_jac(fn, md['th']) if md['free'] and not md['solve_only'] else (None, None)
    Vp = J @ md['V'] @ J.T if J is not None else np.zeros((vals.size, vals.size))
    ip.set_r(matrices={'b': Matrix(vals.reshape(1, -1), ['y1'], names), 'V': Matrix(Vp, names, names)})
    if p.opts.has('post'):
        ip.set_estimation({'names': names, 'b': vals, 'V': Vp, 'colinfo': None, 'df_r': None, 'cmd': 'estat',
                           'scalars': {'N': ip.est['scalars']['N']},
                           'macros': {'cmd': 'estat covariance'}})


def _names_from(toks, n, what):
    names = []
    for t in toks:
        if t.endswith('*'):
            stub = t[:-1]
            names += [f'{stub}{k + 1}' for k in range(len(names), n)]
        else:
            names.append(t)
    if len(names) > n:
        raise StataError(f'too many variables specified; the model has {n} {what}'
                         f'{"s" if n != 1 else ""}', 103)
    return names


def _predict(ip, pp, typ, toks):
    """predict after dsge/dsgenl: one-step (default) or dynamic predictions of the observed controls or
    of the states, over the estimation sample and later periods in the data (e.g. after tsappend)."""
    e = ip.est
    md = e['dsge']
    M = md['M']
    d = ip.data
    if e.get('prefix') == 'bayes':
        raise StataError('predict after bayes: dsge is not available in Stata Web; use bayesirf or bayesstats', 198)
    states = pp.opts.has('states', 5)
    targets = M.states if states else M.observed
    what = 'state variable' if states else 'observed control variable'
    names = _names_from(toks, len(targets), what)
    if not names:
        raise StataError('varlist required', 100)
    rm = pp.opts.get('rmse', 2)
    rnames = _names_from(rm.split(), len(targets), what) if rm else []
    if rm is not None and len(rnames) != len(names):
        raise StataError('rmse() must specify as many variables as are being predicted', 198)
    for nm in names + rnames:
        if nm in d.cols:
            raise StataError(f'variable {nm} already defined', 110)
    smeth = (pp.opts.get('smethod', 2) or 'onestep').strip()
    if smeth not in ('onestep', 'filter'):
        raise StataError('smethod() must be onestep or filter', 198)
    tvar = d.ts['time'] if d.ts else None
    if not tvar:
        raise StataError('time variable not set, use tsset varname ...', 111)
    if d.sortedby[:1] != [tvar]:
        d.sort([tvar])
    tv = d.cols[tvar].astype(float)
    delta = d.ts.get('delta', 1) or 1
    t_first = float(e['scalars']['tmin'])
    ok = ~np.isnan(tv) & (tv >= t_first - 1e-9)
    if not ok.any():
        raise StataError('no observations', 2000)
    t_last = float(np.nanmax(tv[ok]))
    G = int(round((t_last - t_first) / delta)) + 1
    pos = np.round((tv - t_first) / delta).astype(int)
    inr = ok & (pos >= 0) & (pos < G)
    Yg = np.full((G, len(M.observed)), np.nan)
    for k, v in enumerate(M.observed):
        col = d.cols[d.resolve(v)].astype(float)
        Yg[pos[inr], k] = col[inr] - md['means'][k]
    grid_t = t_first + delta * np.arange(G)
    dyn = pp.opts.get('dynamic', 3)
    if dyn not in (None, ''):
        from . import expr as E
        t0 = float(E.eval_expr(dyn, E.Ctx(ip, d)))
        if not np.isfinite(t0):
            raise StataError('dynamic() must specify a time value', 198)
        Yg[grid_t >= t0 - 1e-9] = np.nan
    ll_, out = kalman(md['S'], M, Yg, want=True)
    if out is None:
        raise StataError('predictions cannot be computed at the estimated parameters', 498)
    xp, xf, D, Pp, Pf = out
    for k, nm in enumerate(names):
        g = np.full(G, np.nan)
        r = np.full(G, np.nan)
        if states:
            src, Ps = (xf, Pf) if smeth == 'filter' else (xp, Pp)
            g = src[:, k]
            r = np.sqrt(np.maximum(Ps[:, k, k], 0))
            lab = f'{targets[k]}, ' + ('filtered' if smeth == 'filter' else 'onestep')
        else:
            g = xp @ D[k] + md['means'][k]
            r = np.sqrt(np.maximum(np.einsum('i,tij,j->t', D[k], Pp, D[k]), 0))
            lab = f'{targets[k]}, onestep'
        if dyn not in (None, ''):
            lab = lab.replace('onestep', 'dynamic').replace('filtered', 'filtered/dynamic')
        col = np.full(d.n, np.nan)
        col[inr] = g[pos[inr]]
        d.add_var(nm, col, typ or 'float')
        d.varlab[nm] = lab
        if rnames:
            rc = np.full(d.n, np.nan)
            rc[inr] = r[pos[inr]]
            d.add_var(rnames[k], rc, 'float')
            d.varlab[rnames[k]] = f'RMSE of {targets[k]}'
    nmiss = int(np.isnan(d.cols[names[0]]).sum())
    if nmiss:
        ip.txt(f'({comma_int(nmiss)} missing value{"s" if nmiss != 1 else ""} generated)\n')


# ================================================================ irf
def irf_create(ip, p, name, step):
    """IRFs of all model variables to one-standard-deviation shocks, with delta-method standard errors."""
    from . import tsirf as TI
    e = ip.est
    md = e['dsge']
    M = md['M']
    nx = len(M.states)
    order = M.controls + M.states
    imps = [s for s, k in zip(M.states, M.shock) if k]
    n = len(order)

    def fn(th):
        S = md['sol'](th)
        out = np.full((step + 1, n, n), np.nan)
        for k, s in enumerate(imps):
            x = S.M[:, k].copy()
            for t in range(step + 1):
                resp = np.concatenate([S.G @ x, x])
                out[t, :, order.index(s)] = resp
                x = S.H @ x
        return out
    base = fn(md['th'])
    shape = base.shape
    cols = [order.index(s) for s in imps]
    std = {}
    if not md['solve_only'] and md['free']:
        def flat(th):
            return fn(th)[:, :, cols].ravel()
        _, J = _num_jac(flat, md['th'])
        var = np.einsum('ij,jk,ik->i', J, md['V'], J)
        sd = np.full(shape, np.nan)
        sd[:, :, cols] = np.sqrt(np.maximum(var, 0)).reshape(step + 1, n, len(cols))
        std['irf'] = sd
    tm = e['macros']
    return {'order': order, 'impulses': imps, 'step': step, 'stats': {'irf': base}, 'std': std,
            'model': e['cmd'], 'endog': order, 'tmins': tm['tmins'], 'tmaxs': tm['tmaxs'], 'lags': '',
            'stderr': 'delta' if std else 'none', 'nx': nx}
