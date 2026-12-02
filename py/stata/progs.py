"""User programs (program define / args / syntax), char, and a small Mata interpreter."""
import re

import numpy as np

from .errors import StataError, ExitDo
from .interp import command
from .syntax import split_top, find_top, unquote, parse_command
from .expr import Matrix
from .fmt import num_to_macro

PROG_RE = re.compile(r'^(?:program|progra|progr|prog|pro|pr)(?:\s+(?:define|defin|defi|def|de))?\s+'
                     r'([A-Za-z_]\w*)\b(.*)$')


def program_header(t):
    m = PROG_RE.match(t)
    if not m or m.group(1) in ('drop', 'dir', 'list', 'define', 'def'):
        return None
    return m.group(1)


def call_program(ip, name, rest):
    body = ip.programs[name]
    rest = rest.strip()
    fr = {'0': rest}
    for k, tok in enumerate(split_top(rest), 1):
        fr[str(k)] = unquote(tok)
    ip.frames.append(fr)
    ip.depth = getattr(ip, 'depth', 0) + 1
    try:
        ip.exec_block(body, 0, len(body), top=False)
    except ExitDo:
        pass
    finally:
        ip.depth -= 1
        ip.frames.pop()


@command('args')
def cmd_args(ip, cmd, rest, by):
    toks = split_top(ip.locals.get('0', ''))
    names = rest.split()
    for k, nm in enumerate(names):
        ip.locals[nm] = unquote(toks[k]) if k < len(toks) else ''


# ---------------------------------------------------------------- syntax
def _opt_specs(s):
    specs = []
    for tok in split_top(s.replace('[', ' [ ').replace(']', ' ] ')):
        pass
    # walk keeping track of optional brackets
    i, n, opt = 0, len(s), False
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
            continue
        if c == '[':
            opt = True
            i += 1
            continue
        if c == ']':
            opt = False
            i += 1
            continue
        m = re.match(r'([A-Za-z_]\w*)(\(([^)]*)\))?', s[i:])
        if not m:
            i += 1
            continue
        raw = m.group(1)
        up = re.match(r'^(no)?([A-Z0-9_]*)', raw)
        full = raw.lower()
        minlen = len(up.group(0)) if up.group(2) else len(full)
        arg = (m.group(3) or '').split()
        specs.append(dict(name=full, minlen=max(minlen, 1), arg=arg, optional=opt, has=bool(m.group(2))))
        i += m.end()
    return specs


@command('syntax')
def cmd_syntax(ip, cmd, rest, by):
    spec = rest.strip()
    k = find_top(spec, ',')
    main_spec, opt_spec = (spec, '') if k < 0 else (spec[:k], spec[k + 1:])
    # optional brackets around whole options block: "[, a b]"
    m = re.match(r'^(.*)\[\s*$', main_spec)
    if m:
        main_spec = m.group(1)
        opt_spec = '[' + opt_spec
    src = ip.locals.get('0', '')
    kk = find_top(src, ',')
    main_in, opt_in = (src, '') if kk < 0 else (src[:kk], src[kk + 1:])
    p = parse_command(main_in)
    body = p.body.strip()
    for tok in re.findall(r'\[?[A-Za-z_]\w*(?:\([^)]*\))?/?\]?', main_spec):
        optional = tok.startswith('[')
        t = tok.strip('[]')
        nm = re.match(r'[A-Za-z_]\w*', t).group(0).lower()
        par = re.search(r'\(([^)]*)\)', t)
        par = par.group(1) if par else ''
        mm = re.search(r'name\s*=\s*(\w+)', par)
        if nm in ('anything', 'namelist', 'name'):
            if not body and not optional:
                raise StataError('invalid syntax', 198)
            ip.locals[mm.group(1) if mm else nm] = body
        elif nm in ('varlist', 'varname', 'newvarlist', 'newvarname'):
            if not body and not optional:
                raise StataError('varlist required', 100)
            if nm.startswith('new'):
                ip.locals[mm.group(1) if mm else nm] = body
            else:
                ip.locals[mm.group(1) if mm else nm] = ' '.join(ip.data.expand_varlist(body.split())) if body else ''
        elif nm == 'if':
            ip.locals['if'] = f'if {p.if_exp}' if p.if_exp else ''
        elif nm == 'in':
            ip.locals['in'] = f'in {p.in_range}' if p.in_range else ''
        elif nm == 'using':
            ip.locals['using'] = p.using or ''
        elif nm in ('weight', 'fweight', 'aweight', 'pweight', 'iweight', 'fw', 'aw', 'pw', 'iw'):
            if p.weight:
                ip.locals['weight'] = p.weight[0]
                ip.locals['exp'] = '= ' + p.weight[1]
            else:
                ip.locals['weight'] = ''
                ip.locals['exp'] = ''
    specs = _opt_specs(opt_spec)
    given = {}
    for tok in split_top(opt_in):
        m = re.match(r'^([A-Za-z_]\w*)(?:\((.*)\))?$', tok, re.S)
        if not m:
            raise StataError(f'option {tok} not allowed', 198)
        w = m.group(1).lower()
        hit = None
        for sp in specs:
            if sp['name'].startswith(w) and len(w) >= sp['minlen']:
                hit = sp
                break
            if sp['name'].startswith('no') and ('no' + w) == sp['name'][:len(w) + 2] and False:
                hit = sp
        if hit is None:
            raise StataError(f'option {w} not allowed', 198)
        given[hit['name']] = m.group(2)
    for sp in specs:
        nm = sp['name']
        lname = nm[2:] if nm.startswith('no') and not sp['has'] else nm
        if nm in given:
            v = given[nm]
            if sp['has']:
                v = v if v is not None else ''
                kind = sp['arg'][0].lower() if sp['arg'] else 'string'
                if kind.startswith('str') and 'asis' not in [a.lower() for a in sp['arg']]:
                    v = unquote(v)
                elif kind.startswith(('int', 'real')):
                    from .expr import eval_expr, Ctx
                    x = eval_expr(v, Ctx(ip))
                    v = num_to_macro(x)
                elif kind.startswith('var'):
                    v = ' '.join(ip.data.expand_varlist(v.split()))
                ip.locals[lname] = v
            else:
                ip.locals[lname] = nm
        else:
            if not sp['optional'] and sp['has']:
                raise StataError(f'option {nm}() required', 198)
            dflt = ''
            if sp['has'] and len(sp['arg']) >= 2 and sp['arg'][0].lower().startswith(('int', 'real')):
                dflt = sp['arg'][1]
            ip.locals[lname] = dflt


# ---------------------------------------------------------------- char
@command('char')
def cmd_char(ip, cmd, rest, by):
    s = rest.strip()
    m = re.match(r'^(?:define\s+|def\s+)?([A-Za-z_]\w*)\[([A-Za-z_]\w*)\]\s*(.*)$', s, re.S)
    if m:
        ev, cn, txt = m.group(1), m.group(2), m.group(3).strip()
        if ev != '_dta':
            ev = ip.data.resolve(ev)
        txt = unquote(txt)
        if txt:
            ip.data.chars.setdefault(ev, {})[cn] = txt
        else:
            ip.data.chars.get(ev, {}).pop(cn, None)
        return
    m = re.match(r'^(?:list|l|li|lis)\b\s*(.*)$', s)
    if m:
        for ev, dd in ip.data.chars.items():
            for cn, ct in dd.items():
                ip.txt(f'  {ev}[{cn}]:{" " * max(1, 22 - len(ev) - len(cn))}{ct}\n')
        return
    raise StataError('invalid syntax', 198)


def char_value(ip, s):
    m = re.match(r'^([A-Za-z_]\w*)\[([A-Za-z_]\w*)\]', s.strip())
    if not m:
        raise StataError('invalid syntax', 198)
    ev = m.group(1)
    if ev != '_dta':
        ev = ip.data.resolve(ev)
    return ip.data.chars.get(ev, {}).get(m.group(2), '')


# ---------------------------------------------------------------- Mata
_TOK = re.compile(r'''\s*(?:
    (?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|
    (?P<str>"[^"]*")|
    (?P<id>[A-Za-z_]\w*)|
    (?P<op>\[\||\|\]|:==|:!=|:>=|:<=|:\*|:\+|:-|:/|:\^|:>|:<|:&|:\||\+\+|--|==|!=|>=|<=|&&|\|\||[-+*/^'(),\\\[\]=<>!&|{};.:])
    )''', re.X)


def _tokenize(s):
    toks = []
    i = 0
    n = len(s)
    depth = 0
    while i < n:
        if s[i] == '\n':
            if depth <= 0:
                toks.append(('op', ';'))
            i += 1
            continue
        if s[i] in ' \t\r':
            i += 1
            continue
        m = _TOK.match(s, i)
        if not m or m.end() == i:
            raise StataError(f'mata: invalid expression near {s[i:i + 20]!r}', 3000)
        kind = m.lastgroup
        val = m.group(kind)
        if kind == 'op':
            if val in ('(', '[', '[|'):
                depth += 1
            elif val in (')', ']', '|]'):
                depth -= 1
        toks.append((kind, val))
        i = m.end()
    toks.append(('eof', None))
    return toks


class _P:
    def __init__(self, toks):
        self.t = toks
        self.i = 0

    def peek(self, k=0):
        return self.t[self.i + k]

    def next(self):
        tk = self.t[self.i]
        self.i += 1
        return tk

    def isop(self, *ops):
        tk = self.peek()
        return tk[0] == 'op' and tk[1] in ops

    def expect(self, op):
        tk = self.next()
        if tk != ('op', op):
            raise StataError(f'mata: expected {op!r}, found {tk[1]!r}', 3000)

    # statements
    def program(self):
        out = []
        while self.peek()[0] != 'eof':
            if self.isop(';'):
                self.next()
                continue
            out.append(self.stmt())
        return out

    def block(self):
        while self.isop(';'):
            self.next()
        if self.isop('{'):
            self.next()
            out = []
            while not self.isop('}'):
                if self.peek()[0] == 'eof':
                    raise StataError('mata: missing }', 3000)
                if self.isop(';'):
                    self.next()
                    continue
                out.append(self.stmt())
            self.next()
            return ('block', out)
        return self.stmt()

    def stmt(self):
        tk = self.peek()
        if tk[0] == 'id' and tk[1] == 'while':
            self.next()
            self.expect('(')
            c = self.expr()
            self.expect(')')
            return ('while', c, self.block())
        if tk[0] == 'id' and tk[1] == 'if':
            self.next()
            self.expect('(')
            c = self.expr()
            self.expect(')')
            a = self.block()
            j = self.i
            while self.isop(';'):
                self.next()
            if self.peek() == ('id', 'else'):
                self.next()
                return ('if', c, a, self.block())
            self.i = j
            return ('if', c, a, None)
        if tk[0] == 'id' and tk[1] == 'for':
            self.next()
            self.expect('(')
            a = self.expr()
            self.expect(';')
            c = self.expr()
            self.expect(';')
            inc = self.expr()
            self.expect(')')
            return ('for', a, c, inc, self.block())
        e = self.expr()
        return ('expr', e)

    # expressions
    def expr(self):
        left = self.orx()
        if self.isop('='):
            self.next()
            right = self.expr()
            return ('assign', left, right)
        return left

    def orx(self):
        a = self.andx()
        while self.isop('|', '||', ':|'):
            self.next()
            a = ('bin', '|', a, self.andx())
        return a

    def andx(self):
        a = self.cmp()
        while self.isop('&', '&&', ':&'):
            self.next()
            a = ('bin', '&', a, self.cmp())
        return a

    def cmp(self):
        a = self.add()
        while self.isop('==', '!=', '<', '>', '<=', '>=', ':==', ':!=', ':<', ':>', ':<=', ':>='):
            op = self.next()[1].lstrip(':')
            a = ('bin', op, a, self.add())
        return a

    def add(self):
        a = self.mul()
        while self.isop('+', '-', ':+', ':-'):
            op = self.next()[1]
            a = ('bin', op, a, self.mul())
        return a

    def mul(self):
        a = self.unary()
        while self.isop('*', '/', ':*', ':/'):
            op = self.next()[1]
            a = ('bin', op, a, self.unary())
        return a

    def unary(self):
        if self.isop('-'):
            self.next()
            return ('neg', self.unary())
        if self.isop('+'):
            self.next()
            return self.unary()
        if self.isop('!'):
            self.next()
            return ('not', self.unary())
        return self.power()

    def power(self):
        a = self.postfix()
        if self.isop('^', ':^'):
            self.next()
            return ('bin', ':^', a, self.unary())
        return a

    def postfix(self):
        a = self.primary()
        while True:
            if self.isop("'"):
                self.next()
                a = ('tr', a)
            elif self.isop('[|'):
                self.next()
                parts = [self.add()]
                seps = []
                while not self.isop('|]'):
                    seps.append(self.next()[1])
                    parts.append(self.add())
                self.next()
                a = ('range', a, parts)
            elif self.isop('['):
                self.next()
                r = self.add() if not self.isop(',') else None
                c = None
                two = False
                if self.isop(','):
                    self.next()
                    two = True
                    c = self.add() if not self.isop(']') else None
                self.expect(']')
                a = ('sub', a, r, c, two)
            elif self.isop('++', '--'):
                op = self.next()[1]
                a = ('incr', a, 1 if op == '++' else -1)
            else:
                return a

    def primary(self):
        tk = self.next()
        if tk[0] == 'num':
            return ('const', np.array([[float(tk[1])]]))
        if tk[0] == 'str':
            return ('const', tk[1][1:-1])
        if tk == ('op', '.'):
            return ('const', np.array([[np.nan]]))
        if tk[0] == 'id':
            if self.isop('('):
                self.next()
                args = []
                while not self.isop(')'):
                    args.append(self.expr())
                    if self.isop(','):
                        self.next()
                self.next()
                return ('call', tk[1], args)
            return ('name', tk[1])
        if tk == ('op', '('):
            rows = [[self.expr()]]
            while not self.isop(')'):
                op = self.next()[1]
                if op == ',':
                    rows[-1].append(self.expr())
                elif op == '\\':
                    rows.append([self.expr()])
                else:
                    raise StataError(f'mata: unexpected {op!r}', 3000)
            self.next()
            if len(rows) == 1 and len(rows[0]) == 1:
                return rows[0][0]
            return ('mat', rows)
        raise StataError(f'mata: unexpected {tk[1]!r}', 3000)


def _num(v):
    if isinstance(v, np.ndarray):
        return float(v.flat[0])
    return float(v)


def _a2(v):
    if isinstance(v, str):
        return np.array([[v]], dtype=object)
    return np.atleast_2d(np.asarray(v, dtype=float if not (isinstance(v, np.ndarray) and v.dtype == object) else object))


class Mata:
    def __init__(self, ip):
        self.ip = ip
        self.vars = {}

    def run(self, src):
        st = _P(_tokenize(src)).program()
        for s in st:
            self.exec(s, show=True)

    def exec(self, s, show=False):
        k = s[0]
        if k == 'block':
            for x in s[1]:
                self.exec(x)
        elif k == 'while':
            guard = 0
            while _num(self.ev(s[1])) != 0:
                self.exec(s[2])
                guard += 1
                if guard > 10_000_000:
                    raise StataError('mata: infinite loop', 3000)
        elif k == 'if':
            if _num(self.ev(s[1])) != 0:
                self.exec(s[2])
            elif s[3] is not None:
                self.exec(s[3])
        elif k == 'for':
            self.ev(s[1])
            while _num(self.ev(s[2])) != 0:
                self.exec(s[4])
                self.ev(s[3])
        elif k == 'expr':
            e = s[1]
            v = self.ev(e)
            if show and e[0] not in ('assign', 'incr', 'call') and v is not None:
                self.show(v)
            elif show and e[0] == 'call' and v is not None and e[1] not in ('st_view', 'st_local', 'st_matrix',
                                                                             'st_global', 'st_numscalar',
                                                                             'st_store', 'st_matrixrowstripe',
                                                                             'st_matrixcolstripe'):
                self.show(v)

    def show(self, v):
        if isinstance(v, str):
            self.ip.txt(f'  {v}\n')
            return
        a = _a2(v)
        for r in a:
            self.ip.txt('  ' + '  '.join(str(x) if a.dtype == object else
                                         ('.' if np.isnan(x) else f'{x:.7g}') for x in r) + '\n')

    def assign(self, lhs, val):
        if lhs[0] == 'name':
            self.vars[lhs[1]] = val.copy() if isinstance(val, np.ndarray) else val
            return
        if lhs[0] == 'range':
            X = self.vars[lhs[1][1]]
            sl = self._range(lhs[2], X)
            X[sl] = val
            return
        if lhs[0] == 'sub':
            X = self.vars[lhs[1][1]]
            X[self._sub(lhs, X)] = val
            return
        raise StataError('mata: invalid assignment', 3000)

    def _range(self, parts, X):
        v = [_num(self.ev(p)) for p in parts]
        if len(v) == 4:
            r1, c1, r2, c2 = v
            r1 = 1 if np.isnan(r1) else r1
            c1 = 1 if np.isnan(c1) else c1
            r2 = X.shape[0] if np.isnan(r2) else r2
            c2 = X.shape[1] if np.isnan(c2) else c2
            return (slice(int(r1) - 1, int(r2)), slice(int(c1) - 1, int(c2)))
        if len(v) == 2:
            if X.shape[0] == 1:
                return (slice(0, 1), slice(int(v[0]) - 1, int(v[1])))
            return (slice(int(v[0]) - 1, int(v[1])), slice(0, X.shape[1]))
        raise StataError('mata: invalid range subscript', 3000)

    def _idx(self, e, n):
        if e is None:
            return slice(0, n)
        v = self.ev(e)
        a = _a2(v).ravel()
        if a.size == 1:
            x = a[0]
            if np.isnan(x):
                return slice(0, n)
            return int(x) - 1
        return [int(x) - 1 for x in a]

    def _sub(self, node, X):
        _, _, r, c, two = node
        if not two:
            idx = self._idx(r, X.size)
            if X.shape[0] == 1:
                return (0, idx)
            return (idx, 0)
        ri = self._idx(r, X.shape[0])
        ci = self._idx(c, X.shape[1])
        if isinstance(ri, list) and isinstance(ci, list):
            return np.ix_(ri, ci)
        return (ri, ci)

    def ev(self, e):
        k = e[0]
        if k == 'const':
            return e[1]
        if k == 'name':
            if e[1] not in self.vars:
                raise StataError(f'mata: variable {e[1]} not found', 3499)
            return self.vars[e[1]]
        if k == 'assign':
            v = self.ev(e[2])
            self.assign(e[1], v)
            return v
        if k == 'incr':
            nm = e[1][1]
            old = self.vars[nm]
            self.vars[nm] = old + e[2]
            return old
        if k == 'tr':
            return _a2(self.ev(e[1])).T.copy()
        if k == 'neg':
            return -_a2(self.ev(e[1]))
        if k == 'not':
            return (_a2(self.ev(e[1])) == 0).astype(float)
        if k == 'range':
            X = _a2(self.ev(e[1]))
            return X[self._range(e[2], X)].copy()
        if k == 'sub':
            X = _a2(self.ev(e[1]))
            r = X[self._sub(e, X)]
            return np.atleast_2d(r).copy() if not (isinstance(r, str)) else r
        if k == 'mat':
            rows = []
            for row in e[1]:
                rows.append(np.hstack([_a2(self.ev(x)) for x in row]))
            return np.vstack(rows)
        if k == 'bin':
            return self.binop(e[1], self.ev(e[2]), self.ev(e[3]))
        if k == 'call':
            return self.call(e[1], e[2])
        raise StataError('mata: bad expression', 3000)

    def binop(self, op, a, b):
        if isinstance(a, str) or isinstance(b, str):
            if op in ('+', ':+'):
                return str(a) + str(b)
            if op == '==':
                return np.array([[float(a == b)]])
            if op == '!=':
                return np.array([[float(a != b)]])
            raise StataError('mata: type mismatch', 3250)
        A, B = _a2(a), _a2(b)
        if op == '*':
            if A.size == 1 or B.size == 1:
                return A * B
            if A.shape[1] != B.shape[0]:
                raise StataError('mata: *: 3200 conformability error', 3200)
            return A @ B
        if op in ('/', ':/'):
            return A / B
        if op in ('+', ':+'):
            return A + B
        if op in ('-', ':-'):
            return A - B
        if op == ':*':
            return A * B
        if op == ':^':
            return A ** B
        cmpf = {'==': np.equal, '!=': np.not_equal, '<': np.less, '>': np.greater,
                '<=': np.less_equal, '>=': np.greater_equal}
        if op in cmpf:
            return cmpf[op](A, B).astype(float)
        if op == '&':
            return ((A != 0) & (B != 0)).astype(float)
        if op == '|':
            return ((A != 0) | (B != 0)).astype(float)
        raise StataError(f'mata: operator {op} not supported', 3000)

    def _strlist(self, v):
        if isinstance(v, str):
            return v.split()
        return [str(x) for x in np.asarray(v).ravel()]

    def _data(self, varspec, rows):
        d = self.ip.data
        names = d.expand_varlist(self._strlist(varspec))
        cols = [np.asarray(d.cols[n], dtype=float) for n in names]
        M = np.column_stack(cols) if cols else np.zeros((d.n, 0))
        if rows is not None:
            r = _a2(rows).ravel()
            if not (r.size == 1 and np.isnan(r[0])):
                M = M[[int(x) - 1 for x in r]]
        return M

    def call(self, f, args):
        ip = self.ip
        if f in ('st_view', 'st_data'):
            if f == 'st_view':
                tgt = args[0][1] if args[0][0] == 'assign' else args[0]
                rows = self.ev(args[1])
                M = self._data(self.ev(args[2]), rows)
                if len(args) > 3:
                    sel = self.ev(args[3])
                    if isinstance(sel, str) and sel:
                        m = np.asarray(self.ip.data.cols[self.ip.data.resolve(sel)], dtype=float)
                        M = M[(m != 0) & ~np.isnan(m)]
                self.assign(tgt, M)
                return None
            return self._data(self.ev(args[1]), self.ev(args[0]))
        ev = [self.ev(a) for a in args]
        if f == 'st_local':
            if len(ev) == 1:
                return ip.locals.get(ev[0], '')
            v = ev[1]
            ip.locals[ev[0]] = v if isinstance(v, str) else (
                str(np.asarray(v).flat[0]) if np.asarray(v).dtype == object else num_to_macro(_num(v)))
            return None
        if f == 'st_global':
            if len(ev) == 1:
                return ip.globals.get(ev[0], '')
            v = ev[1]
            ip.globals[ev[0]] = v if isinstance(v, str) else num_to_macro(_num(v))
            return None
        if f == 'st_numscalar':
            if len(ev) == 1:
                return np.array([[ip.scalars.get(ev[0], np.nan)]])
            ip.scalars[ev[0]] = _num(ev[1])
            return None
        if f == 'st_matrix':
            if len(ev) == 1:
                try:
                    return ip.get_matrix(ev[0]).a.copy()
                except StataError:
                    return np.zeros((0, 0))
            ip.matrices[ev[0]] = Matrix(_a2(ev[1]))
            return None
        if f in ('st_matrixcolstripe', 'st_matrixrowstripe'):
            M = ip.get_matrix(ev[0])
            names = M.colnames if f == 'st_matrixcolstripe' else M.rownames
            if len(ev) == 1:
                return np.array([['', n] for n in names], dtype=object).reshape(len(names), 2)
            s = np.asarray(ev[1], dtype=object)
            new = [str(x) for x in s[:, -1]]
            if f == 'st_matrixcolstripe':
                M.colnames = new
            else:
                M.rownames = new
            return None
        if f == 'st_nobs':
            return np.array([[float(ip.data.n)]])
        if f == 'st_nvar':
            return np.array([[float(len(ip.data.vars))]])
        A = _a2(ev[0]) if ev and not isinstance(ev[0], str) else None
        if f == 'cholesky':
            try:
                return np.linalg.cholesky(A)
            except np.linalg.LinAlgError:
                return np.full(A.shape, np.nan)
        if f in ('invsym', 'luinv', 'inv', 'cholinv', 'qrinv', 'pinv'):
            try:
                return np.linalg.inv(A) if f != 'pinv' else np.linalg.pinv(A)
            except np.linalg.LinAlgError:
                return np.linalg.pinv(A)
        if f == 'rows':
            return np.array([[float(A.shape[0])]])
        if f == 'cols':
            return np.array([[float(A.shape[1])]])
        if f == 'length':
            return np.array([[float(A.size)]])
        if f == 'J':
            r, c = int(_num(ev[0])), int(_num(ev[1]))
            v = ev[2] if len(ev) > 2 else np.nan
            if isinstance(v, str):
                return np.full((r, c), v, dtype=object)
            return np.full((r, c), _num(v))
        if f == 'I':
            n = int(_num(ev[0]))
            return np.eye(n, int(_num(ev[1])) if len(ev) > 1 else n)
        if f == 'diag':
            v = A.ravel() if 1 in A.shape else np.diag(A)
            return np.diag(v)
        if f == 'diagonal':
            return np.diag(A).reshape(-1, 1)
        if f == 'sum':
            return np.array([[np.nansum(A)]])
        if f == 'colsum':
            return np.nansum(A, axis=0, keepdims=True)
        if f == 'rowsum':
            return np.nansum(A, axis=1, keepdims=True)
        if f == 'mean':
            return np.nanmean(A, axis=0, keepdims=True)
        if f == 'transposeonly':
            return A.T.copy()
        if f == 'det':
            return np.array([[np.linalg.det(A)]])
        if f == 'trace':
            return np.array([[np.trace(A)]])
        if f == 'max':
            return np.array([[np.nanmax(A)]])
        if f == 'min':
            return np.array([[np.nanmin(A)]])
        unary = {'sqrt': np.sqrt, 'abs': np.abs, 'exp': np.exp, 'ln': np.log, 'log': np.log,
                 'round': np.round, 'floor': np.floor, 'ceil': np.ceil}
        if f in unary:
            if f == 'round' and len(ev) > 1:
                u = _num(ev[1])
                return np.round(A / u) * u
            return unary[f](A)
        if f == 'missing':
            return np.array([[float(np.isnan(A).sum())]])
        if f == 'strofreal':
            return num_to_macro(_num(ev[0]))
        if f == 'strtoreal':
            try:
                return np.array([[float(ev[0])]])
            except ValueError:
                return np.array([[np.nan]])
        if f in ('display', 'printf'):
            self.show(ev[0])
            return None
        raise StataError(f'mata: function {f}() not supported in this web emulator', 3499)


def get_mata(ip):
    if getattr(ip, 'mata', None) is None:
        ip.mata = Mata(ip)
    return ip.mata


def run_mata(ip, src):
    get_mata(ip).run(src)


def mata_command(ip, rest):
    s = rest.strip()
    if s.startswith(':'):
        s = s[1:].strip()
    if not s:
        return
    if s.startswith('mata '):
        s = s[5:].strip()
    m = re.match(r'^(clear|describe|d|drop\s+.*|set\s+.*|query|mlib.*|mosave.*)$', s)
    if m:
        if s == 'clear':
            get_mata(ip).vars.clear()
        elif s.startswith('drop'):
            for nm in s.split()[1:]:
                get_mata(ip).vars.pop(nm, None)
        elif s in ('describe', 'd'):
            for nm, v in get_mata(ip).vars.items():
                shp = 'scalar' if isinstance(v, str) else f'{np.shape(v)[0]} x {np.shape(v)[1]}'
                ip.txt(f'  {nm:<20} {shp}\n')
        return
    run_mata(ip, s)


# ---------------------------------------------------------------- Stata matrix expressions
_MTOK = re.compile(r'''\s*(?:
    (?P<num>(?:\d+(?:\.(?!\.)\d*)?|\.\d+)(?:[eE][+-]?\d+)?)|
    (?P<str>"[^"]*")|
    (?P<id>[A-Za-z_]\w*(?:\([^()]*\))?)|
    (?P<op>\.\.|[-+*'(),\\\[\]./:])
    )''', re.X)


def _mtok(s):
    toks, i, n = [], 0, len(s)
    while i < n:
        if s[i].isspace():
            i += 1
            continue
        m = _MTOK.match(s, i)
        if not m or m.end() == i:
            raise StataError('invalid matrix expression', 198)
        k = m.lastgroup
        toks.append((k, m.group(k)))
        i = m.end()
    toks.append(('eof', None))
    return toks


class _MP:
    def __init__(self, ip, s):
        self.ip = ip
        self.t = _mtok(s)
        self.i = 0

    def peek(self):
        return self.t[self.i]

    def isop(self, *o):
        tk = self.t[self.i]
        return tk[0] == 'op' and tk[1] in o

    def next(self):
        tk = self.t[self.i]
        self.i += 1
        return tk

    def full(self):
        M = self.expr()
        if self.peek()[0] != 'eof':
            raise StataError('invalid matrix expression', 198)
        return M

    def expr(self):
        a = self.term()
        while self.isop('+', '-'):
            op = self.next()[1]
            b = self.term()
            a = Matrix(a.a + b.a if op == '+' else a.a - b.a, a.rownames, a.colnames)
        return a

    def term(self):
        a = self.unary()
        while self.isop('*', '/'):
            op = self.next()[1]
            b = self.unary()
            if op == '/':
                a = Matrix(a.a / b.a, a.rownames, a.colnames)
            elif a.a.size == 1:
                a = Matrix(a.a.flat[0] * b.a, b.rownames, b.colnames)
            elif b.a.size == 1:
                a = Matrix(a.a * b.a.flat[0], a.rownames, a.colnames)
            else:
                if a.a.shape[1] != b.a.shape[0]:
                    raise StataError('conformability error', 503)
                a = Matrix(a.a @ b.a, a.rownames, b.colnames)
        return a

    def unary(self):
        if self.isop('-'):
            self.next()
            a = self.unary()
            return Matrix(-a.a, a.rownames, a.colnames)
        return self.postfix()

    def _index(self, names, n):
        if self.isop(']', ','):
            return list(range(n))
        tk = self.peek()
        if tk[0] == 'str':
            self.next()
            nm = tk[1][1:-1]
            if nm not in names:
                raise StataError(f'{nm} not found', 111)
            return [names.index(nm)]
        a = self._scalar_until(('..', ',', ']'))
        if self.isop('..'):
            self.next()
            b = self._scalar_until((',', ']'))
            return list(range(int(a) - 1, int(b)))
        return [int(a) - 1]

    def _scalar_until(self, stops):
        j = self.i
        depth = 0
        while True:
            tk = self.t[j]
            if tk[0] == 'eof':
                break
            if tk[0] == 'op':
                if tk[1] in ('(', '['):
                    depth += 1
                elif tk[1] in (')', ']'):
                    if depth == 0 and ']' in stops and tk[1] == ']':
                        break
                    depth -= 1
                elif depth == 0 and tk[1] in stops:
                    break
            j += 1
        txt = ' '.join(t[1] for t in self.t[self.i:j])
        self.i = j
        return self.ip.eval_scalar(txt)

    def postfix(self):
        a = self.primary()
        while True:
            if self.isop("'"):
                self.next()
                a = Matrix(a.a.T.copy(), a.colnames, a.rownames)
            elif self.isop('['):
                self.next()
                ri = self._index(a.rownames, a.a.shape[0])
                ci = list(range(a.a.shape[1]))
                if self.isop(','):
                    self.next()
                    ci = self._index(a.colnames, a.a.shape[1])
                if not self.isop(']'):
                    raise StataError('invalid matrix subscript', 198)
                self.next()
                a = Matrix(a.a[np.ix_(ri, ci)].copy(), [a.rownames[r] for r in ri], [a.colnames[c] for c in ci])
            else:
                return a

    def primary(self):
        tk = self.next()
        ip = self.ip
        if tk[0] == 'num':
            return Matrix(np.array([[float(tk[1])]]))
        if tk == ('op', '.'):
            return Matrix(np.array([[np.nan]]))
        if tk == ('op', '('):
            rows = [[self.expr()]]
            while not self.isop(')'):
                op = self.next()[1]
                if op == ',':
                    rows[-1].append(self.expr())
                elif op == '\\':
                    rows.append([self.expr()])
                else:
                    raise StataError('invalid matrix expression', 198)
            self.next()
            out = []
            for row in rows:
                arr = np.hstack([m.a for m in row])
                cn = [c for m in row for c in m.colnames]
                out.append((arr, row[0].rownames if len(row) == 1 else
                            (row[0].rownames if all(m.a.shape[0] > 1 for m in row) else [f'r{1}'] * arr.shape[0]), cn))
            arr = np.vstack([o[0] for o in out])
            rn = [r for o in out for r in o[1]]
            cn = out[0][2]
            if len(rn) != arr.shape[0]:
                rn = None
            if len(cn) != arr.shape[1]:
                cn = None
            if len(rows) == 1 and len(rows[0]) > 1 and all(m.a.size == 1 for m in rows[0]):
                cn = None
            if len(rows) > 1 and all(len(r) > 1 and all(m.a.size == 1 for m in r) for r in rows):
                rn, cn = None, None
            return Matrix(arr, rn, cn)
        if tk[0] == 'id':
            nm = tk[1]
            fm = re.match(r'^(\w+)\((.*)\)$', nm, re.S)
            if fm:
                f, a = fm.group(1), fm.group(2)
                if f in ('e', 'r'):
                    v = ip.get_return(f, a)
                    if isinstance(v, Matrix):
                        return Matrix(v.a.copy(), v.rownames, v.colnames)
                    return Matrix(np.array([[float(v)]]))
                if f in ('inv', 'invsym', 'syminv'):
                    M = matrix_expr(ip, a)
                    return Matrix(np.linalg.pinv(M.a) if f != 'inv' else np.linalg.inv(M.a), M.colnames, M.rownames)
                if f == 'J':
                    p = split_top(a, ',')
                    return Matrix(np.full((int(ip.eval_scalar(p[0])), int(ip.eval_scalar(p[1]))),
                                          float(ip.eval_scalar(p[2]))))
                if f == 'I':
                    return Matrix(np.eye(int(ip.eval_scalar(a))))
                if f == 'diag':
                    M = matrix_expr(ip, a)
                    return Matrix(np.diag(M.a.ravel()))
                if f == 'vecdiag':
                    M = matrix_expr(ip, a)
                    return Matrix(np.diag(M.a).reshape(1, -1))
                if f == 'nullmat':
                    if a.strip() in ip.matrices:
                        M = ip.matrices[a.strip()]
                        return Matrix(M.a.copy(), M.rownames, M.colnames)
                    return Matrix(np.zeros((0, 0)))
                return Matrix(np.array([[float(ip.eval_scalar(nm))]]))
            if nm in ip.matrices:
                M = ip.matrices[nm]
                return Matrix(M.a.copy(), M.rownames, M.colnames)
            if nm in ip.scalars:
                return Matrix(np.array([[float(ip.scalars[nm])]]))
            return Matrix(np.array([[float(ip.eval_scalar(nm))]]))
        raise StataError('invalid matrix expression', 198)


def matrix_expr(ip, s):
    return _MP(ip, s).full()
