"""bayes: dsge and bayes: dsgenl, with bayesstats summary/ess, bayesgraph and bayesirf.

Sampler: random-walk Metropolis-Hastings with Stata's documented adaptation (bayesmh): every 100 iterations
during burn-in, acceptance-rate target 0.234 (0.44 for one parameter), scale
rho_k = rho_{k-1} exp(beta_k [invnormal(AR_k/2) - invnormal(TAR/2)]), proposal covariance
Sigma_k = (1 - beta_k) Sigma_{k-1} + beta_k Sigma_hat_k with beta_k = 0.8, AR_k = 0.25 AR_{k-1} + 0.75 AR_hat_k.
Default priors: igamma(.01,.01) for shock standard deviations, normal(0,10000) for other parameters.
Effective sample size from autocorrelations summed until they drop below 0.01 (max lag 500);
log marginal likelihood by the Laplace-Metropolis approximation at the posterior mean."""
import math
import re

import numpy as np
from scipy import stats as sps
from scipy.special import betaln, gammaln

from .errors import StataError
from .expr import Matrix
from .fmt import g_fmt, comma_int
from .interp import command
from .syntax import Options, parse_command, split_top
from . import dsge as DS

PRIORS = {'normal': 2, 'lognormal': 2, 'uniform': 2, 'beta': 2, 'gamma': 2, 'igamma': 2, 'exponential': 1,
          'chi2': 1, 'cauchy': 2, 'laplace': 2, 'flat': 0, 'jeffreys': 0}


class Prior:
    def __init__(self, spec):
        spec = spec.strip()
        m = re.match(r'^([A-Za-z0-9]+)\s*(?:\((.*)\))?$', spec)
        if not m or m.group(1).lower() not in PRIORS:
            raise StataError(f'prior distribution {spec} not supported; use normal(), lognormal(), uniform(), '
                             f'beta(), gamma(), igamma(), exponential(), chi2(), cauchy(), laplace(), flat, '
                             f'or jeffreys', 198)
        self.kind = m.group(1).lower()
        args = [a for a in (m.group(2) or '').split(',') if a.strip()]
        try:
            self.a = [float(eval(a, {'__builtins__': {}}, {'sqrt': math.sqrt})) for a in args]  # noqa: S307
        except Exception:  # noqa: BLE001
            raise StataError(f'invalid prior {spec}', 198) from None
        if len(self.a) != PRIORS[self.kind]:
            raise StataError(f'{self.kind}() requires {PRIORS[self.kind]} argument'
                             f'{"s" if PRIORS[self.kind] != 1 else ""}', 198)
        k, a = self.kind, self.a
        if k in ('beta', 'gamma', 'igamma') and min(a) <= 0 or k in ('normal', 'lognormal') and a[1] <= 0 \
                or k == 'uniform' and a[1] <= a[0] or k in ('exponential', 'chi2') and a[0] <= 0 \
                or k in ('cauchy', 'laplace') and a[1] <= 0:
            raise StataError(f'invalid parameters in prior {spec}', 198)
        self.text = k + (f'({",".join(g_fmt(v, 9).strip() for v in a)})' if a else '')

    def logpdf(self, x):
        k, a = self.kind, self.a
        if k == 'normal':
            return -0.5 * math.log(2 * math.pi * a[1]) - (x - a[0]) ** 2 / (2 * a[1])
        if k == 'flat':
            return 0.0
        if k == 'uniform':
            return -math.log(a[1] - a[0]) if a[0] <= x <= a[1] else -math.inf
        if k == 'laplace':
            return -math.log(2 * a[1]) - abs(x - a[0]) / a[1]
        if k == 'cauchy':
            return -math.log(math.pi * a[1] * (1 + ((x - a[0]) / a[1]) ** 2))
        if x <= 0:
            return -math.inf
        if k == 'beta':
            return (a[0] - 1) * math.log(x) + (a[1] - 1) * math.log1p(-x) - betaln(a[0], a[1]) if x < 1 else -math.inf
        if k == 'gamma':
            return (a[0] - 1) * math.log(x) - x / a[1] - gammaln(a[0]) - a[0] * math.log(a[1])
        if k == 'igamma':
            return a[0] * math.log(a[1]) - gammaln(a[0]) - (a[0] + 1) * math.log(x) - a[1] / x
        if k == 'lognormal':
            return -math.log(x) - 0.5 * math.log(2 * math.pi * a[1]) - (math.log(x) - a[0]) ** 2 / (2 * a[1])
        if k == 'exponential':
            return -math.log(a[0]) - x / a[0]
        if k == 'chi2':
            v = a[0] / 2
            return (v - 1) * math.log(x) - x / 2 - gammaln(v) - v * math.log(2)
        if k == 'jeffreys':
            return -math.log(x)
        return -math.inf

    def mean(self):
        k, a = self.kind, self.a
        return {'normal': a[0] if a else None, 'uniform': (sum(a) / 2) if a else None,
                'beta': a[0] / (a[0] + a[1]) if a else None, 'gamma': a[0] * a[1] if a else None,
                'igamma': a[1] / (a[0] - 1) if a and a[0] > 1 else None,
                'lognormal': math.exp(a[0] + a[1] / 2) if a else None, 'exponential': a[0] if a else None,
                'chi2': a[0] if a else None, 'laplace': a[0] if a else None}.get(k)

    def draw(self, rng):
        k, a = self.kind, self.a
        if k == 'normal':
            return rng.normal(a[0], min(math.sqrt(a[1]), 1.0))
        if k == 'beta':
            return rng.beta(a[0], a[1])
        if k == 'gamma':
            return rng.gamma(a[0], a[1])
        if k == 'uniform':
            return rng.uniform(a[0], a[1])
        if k == 'lognormal':
            return math.exp(rng.normal(a[0], math.sqrt(a[1])))
        if k in ('igamma', 'jeffreys', 'exponential', 'chi2'):
            return rng.uniform(0.1, 3.0)
        return rng.uniform(0.05, 0.95)


# ================================================================ parsing helpers
def _split_colon(s):
    depth = br = 0
    q = False
    for i, c in enumerate(s):
        if c == '"':
            q = not q
        elif q:
            continue
        elif c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
        elif c == '{':
            br += 1
        elif c == '}':
            br -= 1
        elif c == ':' and depth == 0 and br == 0:
            return s[:i], s[i + 1:]
    return s, None


def _brace_names(s):
    out = []
    for grp in re.findall(r'\{([^{}]*)\}', s):
        for nm in grp.split():
            nm = re.sub(r'^/?structural:', '', nm.strip()).strip()
            if nm:
                out.append(nm)
    return out


def _parse_priors(raws, names):
    pri = {}
    for raw in raws:
        k = None
        depth = br = 0
        for i, c in enumerate(raw):
            if c == '(':
                depth += 1
            elif c == ')':
                depth -= 1
            elif c == '{':
                br += 1
            elif c == '}':
                br -= 1
            elif c == ',' and depth == 0 and br == 0:
                k = i
        if k is None:
            raise StataError(f'prior({raw}): a distribution is required', 198)
        pn = _brace_names(raw[:k])
        if not pn:
            raise StataError(f'prior({raw}): parameters must be specified in braces, e.g. prior({{beta}}, '
                             f'beta(95,5))', 198)
        pr = Prior(raw[k + 1:])
        for n in pn:
            if n not in names:
                raise StataError(f'prior({raw}): {{{n}}} is not a parameter of the model', 111)
            pri[n] = pr
    return pri


# ================================================================ MCMC
def _ess(x, corrlag=500, corrtol=0.01):
    n = x.size
    xc = x - x.mean()
    v = xc @ xc / n
    if v <= 0:
        return float(n)
    f = np.fft.rfft(xc, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n] / (n * v)
    s = 0.0
    for k in range(1, min(corrlag, n - 1) + 1):
        if ac[k] < corrtol:
            break
        s += ac[k]
    return n / (1 + 2 * s)


def _mode_cov(lpost, th0):
    """Posterior mode (BFGS) and the inverse negative Hessian there: the starting proposal covariance."""
    from scipy import optimize as sopt
    from . import tsml

    def nf(t):
        v = lpost(t)
        return -v if np.isfinite(v) else 1e12
    try:
        with np.errstate(all='ignore'):
            r = sopt.minimize(nf, th0, method='Nelder-Mead',
                              options={'maxiter': 400 * th0.size, 'xatol': 1e-6, 'fatol': 1e-8})
        mode = r.x if np.isfinite(lpost(r.x)) else th0
        H = tsml.hessian(lpost, mode)
        C = np.linalg.inv(-H)
        C = 0.5 * (C + C.T)
        if np.all(np.isfinite(C)) and np.all(np.linalg.eigvalsh(C) > 0):
            return C
    except (np.linalg.LinAlgError, ValueError):
        pass
    return None


def _mh(lpost, th0, blocks, burnin, mcmcsize, thin, rng, Sig0=None):
    """Adaptive random-walk MH; returns draws (mcmcsize x k), acceptance rate."""
    k = th0.size
    th = th0.copy()
    lp = lpost(th)
    state = []
    for b in blocks:
        d = len(b)
        S0 = Sig0[np.ix_(b, b)] if Sig0 is not None else np.eye(d)
        state.append({'idx': np.array(b), 'rho': 2.38 / math.sqrt(d), 'Sig': S0, 'fixSig': Sig0 is not None,
                      'tar': 0.44 if d == 1 else 0.234, 'AR': 0.44 if d == 1 else 0.234,
                      'win': [], 'hist': [], 'acc': 0, 'n': 0, 'acc_post': 0, 'n_post': 0})
    total = burnin + mcmcsize * thin
    draws = np.empty((mcmcsize, k))
    j = 0
    for it in range(total):
        for st in state:
            idx = st['idx']
            try:
                L = np.linalg.cholesky(st['Sig'])
            except np.linalg.LinAlgError:
                L = np.diag(np.sqrt(np.maximum(np.diag(st['Sig']), 1e-12)))
            prop = th.copy()
            prop[idx] = th[idx] + st['rho'] * (L @ rng.standard_normal(idx.size))
            lpp = lpost(prop)
            ok = np.isfinite(lpp) and math.log(rng.random()) < lpp - lp
            if ok:
                th, lp = prop, lpp
            if it < burnin:
                st['acc'] += ok
                st['n'] += 1
                st['win'].append(th[idx].copy())
            else:
                st['acc_post'] += ok
                st['n_post'] += 1
        if it < burnin and (it + 1) % 100 == 0:
            for st in state:
                ar_hat = st['acc'] / max(st['n'], 1)
                st['AR'] = 0.25 * st['AR'] + 0.75 * ar_hat
                arc = min(max(st['AR'], 1e-4), 0.9999)
                st['rho'] *= math.exp(0.8 * (sps.norm.ppf(arc / 2) - sps.norm.ppf(st['tar'] / 2)))
                # covariance of the burn-in draws so far (the most recent half), so that the proposal learns
                # the posterior's shape rather than the short-run spread of one adaptation window
                st['hist'] += st['win']
                W = np.array(st['hist'][len(st['hist']) // 2:])
                if not st['fixSig'] and st['acc'] >= 5 and W.shape[0] > W.shape[1] + 1:
                    C = np.atleast_2d(np.cov(W.T))
                    if np.all(np.isfinite(C)) and np.all(np.diag(C) > 0):
                        st['Sig'] = 0.2 * st['Sig'] + 0.8 * (C + 1e-10 * np.eye(C.shape[0]))
                st['acc'] = st['n'] = 0
                st['win'] = []
        if it >= burnin and (it - burnin) % thin == 0:
            draws[j] = th
            j += 1
    acc = np.mean([st['acc_post'] / max(st['n_post'], 1) for st in state])
    return draws, float(acc)


# ================================================================ command
@command('bayes')
def cmd_bayes(ip, cmd, rest, by):
    left, right = _split_colon(rest)
    if right is None:
        e = ip.est
        if e and e.get('prefix') == 'bayes':
            return _replay(ip, Options(left.strip().lstrip(',')))
        raise StataError('last estimates not found', 301)
    bo = Options(left.strip().lstrip(','))
    right = right.strip()
    m = re.match(r'^(dsgenl|dsge)\b(.*)$', right, re.S)
    if not m:
        sub = right.split()[0] if right.split() else ''
        raise StataError(f'bayes: {sub} is not supported in Stata Web; the bayes prefix is available for dsge '
                         f'and dsgenl', 199)
    cmdname, mrest = m.group(1), m.group(2)
    p = parse_command(mrest)
    M = DS._parse_dsge(p.body) if cmdname == 'dsge' else DS._parse_dsgenl(p.body, p)
    if M.kind == 'dsgenl':
        M.loglin = np.full(len(M.vars), not p.opts.has('linearapprox', 4))
    nsh = sum(M.shock)
    if len(M.observed) > nsh:
        raise StataError(f'the model has {len(M.observed)} observed control variables but only {nsh} '
                         f'shock{"s" if nsh != 1 else ""}; observed controls cannot outnumber shocks', 498)
    C = DS._prep(ip, p, M)
    free, allnames, shnames, fixed = C['free'], C['allnames'], C['shnames'], C['fixed']
    if not free:
        raise StataError('all parameters are constrained; nothing to simulate', 498)
    pri = _parse_priors(bo.all('prior', 3), allnames)
    defaults = []
    for n in free:
        if n not in pri:
            pri[n] = Prior('igamma(0.01,0.01)') if n in shnames else Prior('normal(0,10000)')
            defaults.append(n)
    # initial values: initial() > from()/{p=v} > prior means
    rng = np.random.default_rng(int(float(bo.get('rseed', 2))) if bo.get('rseed', 2) else None)
    init = dict(C['init'])
    ini = bo.get('initial', 4)
    user = set(C['user_set'])
    if ini:
        for nm, v in re.findall(r'\{([^{}]+)\}\s*(-?[\d.]+(?:[eE][+-]?\d+)?)', ini):
            nm = nm.strip()
            if nm not in allnames:
                raise StataError(f'initial(): {{{nm}}} is not a parameter of the model', 111)
            init[nm] = float(v)
            user.add(nm)
    used_means = False
    for n in free:
        if n not in user:
            mu = pri[n].mean()
            if mu is not None and np.isfinite(mu):
                init[n] = mu
                used_means = True
            elif n in shnames:
                init[n] = 1.0
    th0 = np.array([init[n] for n in free], float)
    ll = C['ll']
    lpri = [pri[n] for n in free]

    def lpost(th):
        s = 0.0
        for pr, x in zip(lpri, th):
            s += pr.logpdf(x)
            if s == -math.inf:
                return -math.inf
        v = ll(th)
        return v + s if np.isfinite(v) else -math.inf
    note_init = 'note: initial parameter vector set to means of priors.' if used_means else None
    if not np.isfinite(lpost(th0)):
        found = None
        for _ in range(500):
            t = th0.copy()
            for i, n in enumerate(free):
                if n not in user:
                    t[i] = lpri[i].draw(rng)
            if np.isfinite(lpost(t)):
                found = t
                break
        if found is None:
            raise StataError('the model cannot be solved at the initial values or at random draws from the priors; '
                             'specify initial values with initial()', 498)
        th0 = found
        note_init = 'note: initial values at the means of priors could not be used; random draws from the priors ' \
                    'were used instead.'
    # blocks
    blocks, used = [], set()
    for raw in bo.all('block', 5):
        nm = _brace_names(raw.split(',')[0])
        idx = []
        for n in nm:
            if n not in free:
                raise StataError(f'block(): {{{n}}} is not a free parameter of the model', 111)
            if n in used:
                raise StataError(f'block(): {{{n}}} appears in more than one block', 198)
            used.add(n)
            idx.append(free.index(n))
        if idx:
            blocks.append(idx)
    rest_idx = [i for i, n in enumerate(free) if n not in used]
    if rest_idx:
        blocks.append(rest_idx)
    burnin = int(float(bo.get('burnin', 4) or 2500))
    mcmcsize = int(float(bo.get('mcmcsize', 4) or 10000))
    thin = int(float(bo.get('thinning', 4) or 1))
    if mcmcsize < 1 or burnin < 0 or thin < 1:
        raise StataError('invalid mcmcsize(), burnin(), or thinning()', 198)
    if note_init and not ip.quiet:
        ip.txt(note_init + '\n')
    if not ip.quiet:
        ip.txt('Burn-in ...\nSimulation ...\n')
    Sig0 = _mode_cov(lpost, th0)
    draws, acc = _mh(lpost, th0, blocks, burnin, mcmcsize, thin, rng, Sig0)
    # summaries over all parameters (constrained ones are constants)
    k = len(allnames)
    full = np.empty((mcmcsize, k))
    for j, n in enumerate(allnames):
        full[:, j] = draws[:, free.index(n)] if n in free else C['init'][n]
    mean = full.mean(axis=0)
    ess = np.array([_ess(draws[:, free.index(n)]) if n in free else np.nan for n in allnames])
    effs = ess[[allnames.index(n) for n in free]] / mcmcsize
    # Laplace-Metropolis log marginal likelihood
    thbar = draws.mean(axis=0)
    Sg = np.atleast_2d(np.cov(draws.T))
    sign, logdet = np.linalg.slogdet(Sg)
    lpb = lpost(thbar)
    lml = 0.5 * len(free) * math.log(2 * math.pi) + 0.5 * logdet + lpb if sign > 0 and np.isfinite(lpb) else np.nan
    tv = C['tv']
    d = ip.data
    from .fmt import fmt_any
    tf = d.formats.get(C['tvar'], '%9.0g')
    V = np.atleast_2d(np.cov(full.T))
    V = np.where(np.isfinite(V), V, 0)
    # model context at the posterior mean, for bayesirf
    th_free = np.array([mean[allnames.index(n)] for n in free])
    try:
        S = C['sol'](th_free)
    except DS.Unsolvable:
        S = None
    md = {'M': M, 'S': S, 'free': free, 'fixed': fixed, 'corder': C['corder'], 'init': C['init'], 'th': th_free,
          'V': np.zeros((len(free), len(free))), 'shnames': shnames, 'solve_only': True, 'Y': C['Y'],
          'means': C['means'], 'rows': C['rows'], 'unpack': C['unpack'], 'sol': C['sol'], 'cache': C['cache'],
          'idcheck': False, 'conv': 1}
    bay = {'draws': draws, 'full': full, 'free': free, 'names': allnames, 'priors': {n: pri[n] for n in free},
           'defaults': defaults, 'blocks': [[free[i] for i in b] for b in blocks], 'acc': acc, 'ess': ess,
           'eff': effs, 'lml': lml, 'burnin': burnin, 'mcmcsize': mcmcsize, 'thin': thin,
           'clevel': float(bo.get('clevel', 4) or 95), 'hpd': bo.has('hpd'), 'note_init': note_init}
    est = {'names': allnames, 'b': mean, 'V': V, 'colinfo': None, 'df_r': None, 'cmd': cmdname, 'prefix': 'bayes',
           'depvar': ' '.join(M.observed), 'sample': np.isin(np.arange(d.n), C['rows']), 'stat': 'z',
           'nomargins': True,
           'scalars': {'N': C['N'], 'mcmcsize': mcmcsize, 'burnin': burnin, 'mcmciter': burnin + mcmcsize * thin,
                       'thinning': thin, 'arate': acc, 'eff_min': float(effs.min()),
                       'eff_avg': float(effs.mean()), 'eff_max': float(effs.max()), 'lml_lm': lml, 'k': k,
                       'tmin': float(tv[0]), 'tmax': float(tv[-1])},
           'macros': {'cmd': cmdname, 'prefix': 'bayes',
                      'title': 'Bayesian linear DSGE model' if cmdname == 'dsge' else 'Bayesian first-order DSGE model',
                      'observed': ' '.join(M.observed), 'state': ' '.join(M.states),
                      'tmins': fmt_any(float(tv[0]), tf).strip(), 'tmaxs': fmt_any(float(tv[-1]), tf).strip()},
           'matrices': {'mean': Matrix(mean.reshape(1, -1), ['mean'], allnames),
                        'sd': Matrix(full.std(axis=0, ddof=1).reshape(1, -1), ['sd'], allnames),
                        'median': Matrix(np.median(full, axis=0).reshape(1, -1), ['median'], allnames),
                        'ess': Matrix(np.nan_to_num(ess, nan=0).reshape(1, -1), ['ess'], allnames)}}
    est['dsge'] = md
    est['bayes'] = bay
    est['estat'] = _estat
    est['replay'] = lambda ip_: _replay(ip_, None)
    ip.set_estimation(est)
    _replay(ip, None, summary=not bo.has('nomodelsummary', 7))


def _estat(ip, sub, p):
    if sub and 'summary'.startswith(sub) and len(sub) >= 3:
        return _summary_cmd(ip, ' '.join(p.body.split()[1:]), p.opts)
    if sub and 'ess'.startswith(sub):
        return _ess_cmd(ip, ' '.join(p.body.split()[1:]), p.opts)
    raise StataError(f'estat {sub} is not available after bayes: {ip.est["cmd"]} in Stata Web; use bayesstats '
                     f'summary, bayesstats ess, bayesgraph, or bayesirf', 198)


def _model_summary(ip, e):
    bay = e['bayes']
    M = e['dsge']['M']
    ip.txt('\nModel summary\n' + '-' * 78 + '\n')
    ip.txt('Likelihood: \n')
    ip.txt(f'  {" ".join(M.observed)} ~ {e["cmd"]}\n\nPriors: \n')
    groups = []
    for n in bay['free']:
        t = bay['priors'][n].text
        if groups and groups[-1][1] == t:
            groups[-1][0].append(n)
        else:
            groups.append(([n], t))
    labs = ['{' + ' '.join(g) + '}' for g, _ in groups]
    w = max(len(x) for x in labs)
    for lab, (_, t) in zip(labs, groups):
        ip.txt(f'  {lab:>{w}} ~ {t}\n')
    ip.txt('-' * 78 + '\n')


def _hdr(ip, left, key, val):
    ip.txt(f'{left:<49}{key:<17}= ')
    ip.res(f'{val:>10}\n')


def _replay(ip, opts, summary=False):
    e = ip.est
    bay = e['bayes']
    sc = e['scalars']
    if summary:
        _model_summary(ip, e)
    ip.txt('\n')
    _hdr(ip, e['macros']['title'], 'MCMC iterations', comma_int(int(sc['mcmciter'])))
    _hdr(ip, 'Random-walk Metropolis–Hastings sampling', 'Burn-in', comma_int(int(sc['burnin'])))
    _hdr(ip, '', 'MCMC sample size', comma_int(int(sc['mcmcsize'])))
    _hdr(ip, f"Sample: {e['macros']['tmins']} thru {e['macros']['tmaxs']}", 'Number of obs', comma_int(int(sc['N'])))
    _hdr(ip, '', 'Acceptance rate', g_fmt(sc['arate'], 9).strip())
    _hdr(ip, '', 'Efficiency:  min', g_fmt(sc['eff_min'], 9).strip())
    _hdr(ip, '', '             avg', g_fmt(sc['eff_avg'], 9).strip())
    lml = sc['lml_lm']
    _hdr(ip, f"Log marginal-likelihood = {g_fmt(lml, 10).strip() if np.isfinite(lml) else '.'}",
         '             max', g_fmt(sc['eff_max'], 9).strip())
    for k, nm, v in e['dsge']['corder']:
        ip.txt(f' ({k:>2})  [/structural]{nm} = {g_fmt(v, 9).strip()}\n')
    ip.txt('\n')
    lev = bay['clevel']
    hpd = bay['hpd'] or (opts is not None and opts.has('hpd'))
    rows_s, rows_sd = [], []
    for j, n in enumerate(bay['names']):
        x = bay['full'][:, j]
        r = (n, x, bay['ess'][j])
        (rows_sd if n.startswith('sd(') else rows_s).append(r)
    groups = []
    if rows_s:
        groups.append(('/structural', rows_s))
    if rows_sd:
        groups.append((None, rows_sd))
    _stats_table(ip, groups, lev, hpd)
    if bay['defaults']:
        ip.txt('Note: Default priors are used for some model parameters.\n')



def _interval(x, lev, hpd):
    if hpd:
        xs = np.sort(x)
        n = xs.size
        m = max(1, int(math.floor(lev / 100 * n)))
        if m >= n:
            return xs[0], xs[-1]
        w = xs[m:] - xs[:n - m]
        i = int(np.argmin(w))
        return xs[i], xs[i + m]
    a = (100 - lev) / 200
    return tuple(np.quantile(x, [a, 1 - a]))


def _stats_table(ip, groups, lev, hpd):
    ip.txt('-' * 78 + '\n')
    lab = 'HPD' if hpd else 'Equal-tailed'
    ip.txt(f'{"":>12} |{lab:>60}\n')
    ci = f'[{lev:g}% cred. interval]'
    ip.txt(f'{"":>12} |      Mean   Std. dev.     MCSE     Median  {ci}\n')
    for gt, rows in groups:
        ip.txt('-' * 13 + '+' + '-' * 64 + '\n')
        if gt:
            ip.res(f'{gt[:12]:<12}')
            ip.txt(' |\n')
        for n, x, ess in rows:
            ip.txt(f'{n[:12]:>12} |')
            sd = x.std(ddof=1) if x.size > 1 else 0.0
            if ess is not None and not np.isfinite(ess):      # constrained parameter
                ip.res(f'{g_fmt(x[0], 9):>10}')
                ip.txt('  (constrained)\n')
                continue
            if sd <= 1e-12 * max(1.0, abs(x[0])):
                ip.res(f'{g_fmt(x[0], 9):>10}{"0":>12}{"0":>9}{g_fmt(x[0], 9):>11}{g_fmt(x[0], 9):>11}'
                       f'{g_fmt(x[0], 9):>11}\n')
                continue
            lo, hi = _interval(x, lev, hpd)
            mcse = sd / math.sqrt(ess) if ess and np.isfinite(ess) and ess > 0 else np.nan
            ip.res(f'{g_fmt(x.mean(), 9):>10}{g_fmt(sd, 9):>12}{g_fmt(mcse, 8):>9}{g_fmt(np.median(x), 9):>11}'
                   f'{g_fmt(lo, 9):>11}{g_fmt(hi, 9):>11}\n')
    ip.txt('-' * 78 + '\n')


# ================================================================ bayesstats / bayesgraph
def _need_bayes(ip):
    e = ip.est
    if not e or e.get('prefix') != 'bayes':
        raise StataError('last estimates not found; run bayes: dsge or bayes: dsgenl first', 301)
    return e


def _specs(e, s):
    """Parameter specs and expressions -> list of (label, draws, ess, exprtext)."""
    bay = e['bayes']
    names = bay['names']
    s = s.strip()
    out = []
    if not s or s == '_all':
        return [(n, bay['full'][:, j], bay['ess'][j], None) for j, n in enumerate(names)]
    k = 0
    i = 0
    while i < len(s):
        c = s[i]
        if c.isspace():
            i += 1
            continue
        if c == '{':
            j = s.index('}', i)
            for n in _brace_names(s[i:j + 1]):
                if n not in names:
                    raise StataError(f'{{{n}}} is not a parameter of the model', 111)
                jj = names.index(n)
                out.append((n, bay['full'][:, jj], bay['ess'][jj], None))
            i = j + 1
            continue
        if c == '(':
            depth, j = 0, i
            while j < len(s):
                if s[j] == '(':
                    depth += 1
                elif s[j] == ')':
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            inner = s[i + 1:j].strip()
            m = re.match(r'^([A-Za-z_]\w*)\s*:\s*(.*)$', inner, re.S)
            k += 1
            lab, ex = (m.group(1), m.group(2)) if m else (f'expr{k}', inner)
            x = _eval_expr(ex, bay)
            out.append((lab, x, _ess(x) if x.std() > 0 else float(x.size), ex))
            i = j + 1
            continue
        if s.startswith('_all', i):
            out += [(n, bay['full'][:, jj], bay['ess'][jj], None) for jj, n in enumerate(names)]
            i += 4
            continue
        raise StataError(f'invalid parameter specification: {s[i:]}', 198)
    return out


def _eval_expr(ex, bay):
    names = bay['names']
    full = bay['full']

    def rep(m):
        n = re.sub(r'^/?structural:', '', m.group(1).strip())
        if n not in names:
            raise StataError(f'{{{n}}} is not a parameter of the model', 111)
        return f'P[{names.index(n)}]'
    code = re.sub(r'\{([^{}]+)\}', rep, ex)
    code = code.replace('^', '**')
    for fn, rp in (('ln', 'np.log'), ('log', 'np.log'), ('exp', 'np.exp'), ('sqrt', 'np.sqrt'), ('abs', 'np.abs')):
        code = re.sub(rf'(?<![\w.]){fn}\s*\(', rp + '(', code)
    if re.search(r'[^\sP\[\]\d.+\-*/(),np.logexpsqrtab]', code) or re.search(r'[A-Za-z_]\w*', re.sub(
            r'np\.(log|exp|sqrt|abs)|P', '', code)):
        raise StataError(f'invalid expression: {ex}', 198)
    P = [full[:, j] for j in range(full.shape[1])]
    with np.errstate(all='ignore'):
        x = eval(code, {'np': np, '__builtins__': {}}, {'P': P})  # noqa: S307 - checked above
    x = np.broadcast_to(np.asarray(x, float), (full.shape[0],)).copy()
    return x


def _summary_cmd(ip, s, opts):
    e = _need_bayes(ip)
    bay = e['bayes']
    sp = _specs(e, s)
    lev = float(opts.get('clevel', 4) or bay['clevel'])
    hpd = opts.has('hpd') or bay['hpd']
    ip.txt(f'\nPosterior summary statistics{"":21}MCMC sample size = ')
    ip.res(f'{comma_int(bay["mcmcsize"]):>10}\n\n')
    exprs = [(lab, ex) for lab, _, _, ex in sp if ex is not None]
    for lab, ex in exprs:
        ip.txt(f'{lab:>12} : {ex}\n')
    if exprs:
        ip.txt('\n')
    _stats_table(ip, [(None, [(lab, x, ess) for lab, x, ess, _ in sp])], lev, hpd)
    ip.set_r(matrices={'summary': Matrix(np.array([[x.mean(), x.std(ddof=1), x.std(ddof=1) / math.sqrt(max(ess, 1)),
                                                    np.median(x), *_interval(x, lev, hpd)] for _, x, ess, _ in sp]),
                                         [lab for lab, _, _, _ in sp],
                                         ['Mean', 'Std. dev.', 'MCSE', 'Median', 'CrI lower', 'CrI upper'])})


def _ess_cmd(ip, s, opts):
    e = _need_bayes(ip)
    bay = e['bayes']
    sp = [x for x in _specs(e, s) if np.std(x[1]) > 0]
    n = bay['mcmcsize']
    effs = [ess / n for _, _, ess, _ in sp]
    ip.txt(f'\nEfficiency summaries{"":4}MCMC sample size = ')
    ip.res(f'{comma_int(n):>10}\n')
    ip.txt(f'{"":24}Efficiency:  min = ')
    ip.res(f'{g_fmt(min(effs), 9).strip():>10}\n')
    ip.txt(f'{"":37}avg = ')
    ip.res(f'{g_fmt(float(np.mean(effs)), 9).strip():>10}\n')
    ip.txt(f'{"":37}max = ')
    ip.res(f'{g_fmt(max(effs), 9).strip():>10}\n\n')
    ip.txt('-' * 52 + '\n')
    ip.txt(f'{"":>12} |        ESS   Corr. time    Efficiency\n')
    ip.txt('-' * 13 + '+' + '-' * 38 + '\n')
    for lab, x, ess, _ in sp:
        ip.txt(f'{lab[:12]:>12} |')
        ip.res(f'{ess:11.2f}{n / ess:13.2f}{ess / n:14.4f}\n')
    ip.txt('-' * 52 + '\n')
    ip.set_r(matrices={'ess': Matrix(np.array([[ess, n / ess, ess / n] for _, _, ess, _ in sp]),
                                     [lab for lab, _, _, _ in sp], ['ESS', 'Corr. time', 'Efficiency'])})


@command('bayesstats')
def cmd_bayesstats(ip, cmd, rest, by):
    p = parse_command(rest)
    m = re.match(r'^\s*(\w+)(.*)$', p.body, re.S)
    sub, tail = (m.group(1), m.group(2)) if m else ('', '')
    if sub and 'summary'.startswith(sub) and len(sub) >= 3:
        return _summary_cmd(ip, tail, p.opts)
    if sub == 'ess':
        return _ess_cmd(ip, tail, p.opts)
    raise StataError(f'bayesstats {sub}: Stata Web supports bayesstats summary and bayesstats ess', 198)


def _autocorr(x, maxlag=40):
    xc = x - x.mean()
    n = x.size
    v = xc @ xc / n
    f = np.fft.rfft(xc, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:maxlag + 1] / (n * v) if v > 0 else np.zeros(maxlag + 1)
    return ac


@command('bayesgraph')
def cmd_bayesgraph(ip, cmd, rest, by):
    from .graphs import Figure, finish_graph, stata_color, apply_global_options, kdensity
    e = _need_bayes(ip)
    p = parse_command(rest)
    m = re.match(r'^\s*(\w+)(.*)$', p.body, re.S)
    if not m:
        raise StataError('bayesgraph graph_type required', 198)
    kind, tail = m.group(1), m.group(2)
    kinds = {'diagnostics': 'diag', 'diag': 'diag', 'trace': 'trace', 'kdensity': 'kd', 'histogram': 'hist',
             'hist': 'hist', 'ac': 'ac'}
    if kind not in kinds:
        raise StataError(f'bayesgraph {kind}: Stata Web supports diagnostics, trace, kdensity, histogram, and ac',
                         198)
    kind = kinds[kind]
    sp = [x for x in _specs(e, tail) if np.std(x[1]) > 0]
    if not sp:
        raise StataError('parameters required', 198)
    navy = stata_color('navy')
    for lab, x, _, _ in sp:
        it = np.arange(1, x.size + 1)
        if kind == 'diag':
            fig = Figure(ip, 2, 2, figsize=(9.5, 6.4))
            a1, a2, a3, a4 = fig.axes
            a1.plot(it, x, color=navy, lw=0.5)
            a1.set_title('Trace', fontsize=9.5)
            a1.set_xlabel('Iteration number', fontsize=8.5)
            a2.hist(x, bins=min(50, max(10, int(math.sqrt(x.size)))), density=True, color=navy, alpha=0.75,
                    edgecolor='white', lw=0.3)
            a2.set_title('Histogram', fontsize=9.5)
            ac = _autocorr(x, 40)
            a3.vlines(np.arange(41), 0, ac, color=navy, lw=1.2)
            a3.axhline(0, color='black', lw=0.6)
            a3.set_title('Autocorrelation', fontsize=9.5)
            a3.set_xlabel('Lag', fontsize=8.5)
            xs = x[:: max(1, x.size // 3000)]
            h = x.size // 2
            for seg, col, ls, lb in ((xs, navy, '-', 'all'), (x[:h][:: max(1, h // 1500)], stata_color('maroon'), '--',
                                                                 '1-half'),
                                     (x[h:][:: max(1, h // 1500)], stata_color('forest_green'), ':', '2-half')):
                g, f = kdensity(seg, kernel='epan')
                a4.plot(g, f, color=col, ls=ls, lw=1.2, label=lb)
            a4.set_title('Density', fontsize=9.5)
            a4.legend(fontsize=7.5, frameon=False)
            fig.titles.setdefault('title', lab)
        else:
            fig = Figure(ip)
            ax = fig.ax
            if kind == 'trace':
                ax.plot(it, x, color=navy, lw=0.5)
                fig.set_default_titles(title=f'Trace of {lab}', xtitle='Iteration number')
            elif kind == 'kd':
                g, f = kdensity(x[:: max(1, x.size // 3000)], kernel='epan')
                ax.plot(g, f, color=navy, lw=1.4)
                fig.set_default_titles(title=f'Density of {lab}', xtitle=lab)
            elif kind == 'hist':
                ax.hist(x, bins=min(50, max(10, int(math.sqrt(x.size)))), density=True, color=navy, alpha=0.75,
                        edgecolor='white', lw=0.3)
                fig.set_default_titles(title=f'Histogram of {lab}', xtitle=lab, ytitle='Density')
            else:
                ac = _autocorr(x, 40)
                ax.vlines(np.arange(41), 0, ac, color=navy, lw=1.4)
                ax.axhline(0, color='black', lw=0.6)
                fig.set_default_titles(title=f'Autocorrelation of {lab}', xtitle='Lag')
        apply_global_options(fig, p.opts)
        finish_graph(ip, fig, p.opts)


# ================================================================ bayesirf
def bayes_irf_create(ip, p, name, step):
    """Posterior mean IRFs and credible bands from the MCMC draws (one-SD shocks)."""
    e = ip.est
    md = e['dsge']
    bay = e['bayes']
    M = md['M']
    order = M.controls + M.states
    imps = [s for s, k in zip(M.states, M.shock) if k]
    n = len(order)
    cols = [order.index(s) for s in imps]
    draws = bay['draws']
    thin = p.opts.get('thinning', 4)
    thin = int(float(thin)) if thin else max(1, draws.shape[0] // 2000)
    dr = draws[::thin]
    out = np.full((dr.shape[0], step + 1, n, len(imps)), np.nan)
    for r, th in enumerate(dr):
        try:
            S = md['sol'](th)
        except DS.Unsolvable:
            continue
        for k in range(len(imps)):
            x = S.M[:, k].copy()
            for t in range(step + 1):
                out[r, t, :, k] = np.concatenate([S.G @ x, x])
                x = S.H @ x
    ok = ~np.isnan(out[:, 0, 0, 0])
    out = out[ok]
    mean = np.full((step + 1, n, n), np.nan)
    mean[:, :, cols] = out.mean(axis=0)
    tm = e['macros']
    return {'order': order, 'impulses': imps, 'step': step, 'stats': {'irf': mean}, 'std': {},
            'draws': {'irf': (cols, out.astype(np.float32))}, 'bayes': True, 'model': f'bayes {e["cmd"]}',
            'endog': order, 'tmins': tm['tmins'], 'tmaxs': tm['tmaxs'], 'lags': '', 'stderr': 'bayes'}


@command('bayesirf')
def cmd_bayesirf(ip, cmd, rest, by):
    from . import tsirf as TI
    m = re.match(r'\s*(\w*)(.*)$', rest, re.S)
    sub = m.group(1)
    if sub in ('cr', 'cre', 'crea', 'creat', 'create'):
        _need_bayes(ip)
        return TI._irf_create(ip, m.group(2))
    return TI.cmd_irf(ip, 'irf', rest, by)
