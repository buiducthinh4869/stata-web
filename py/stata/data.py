"""In-memory Stata dataset."""
import copy
import fnmatch
import re

import numpy as np

from .errors import StataError

NUM_TYPES = ('byte', 'int', 'long', 'float', 'double')


def is_str_type(t):
    return t.startswith('str')


def store_cast(arr, typ):
    """Round values to the storage precision of a Stata type."""
    if is_str_type(typ):
        return arr
    a = np.asarray(arr, dtype=float)
    if typ == 'float':
        with np.errstate(over='ignore', invalid='ignore'):
            return a.astype(np.float32).astype(np.float64)
    if typ in ('byte', 'int', 'long'):
        out = a.copy()
        ok = ~np.isnan(out)
        out[ok] = np.trunc(out[ok])
        return out
    return a


def promote_type(typ, arr):
    """Promotion used by replace: integer types become float/double if needed."""
    if is_str_type(typ):
        return typ
    a = np.asarray(arr, dtype=float)
    ok = a[~np.isnan(a)]
    if typ in ('byte', 'int', 'long'):
        if ok.size and np.any(ok != np.trunc(ok)):
            return 'float' if typ in ('byte', 'int') else 'double'
        if ok.size:
            mx, mn = ok.max(), ok.min()
            if typ == 'byte' and (mx > 100 or mn < -127):
                typ = 'int'
            if typ == 'int' and (mx > 32740 or mn < -32767):
                typ = 'long'
            if typ == 'long' and (mx > 2147483620 or mn < -2147483647):
                typ = 'double'
    return typ


class Data:
    def __init__(self):
        self.vars = []
        self.cols = {}
        self.types = {}
        self.varlab = {}
        self.vallab = {}      # var -> label name
        self.formats = {}
        self.labels = {}      # label name -> {value: text}
        self.sortedby = []
        self.notes = []
        self.label = ''
        self.chars = {}
        self.ts = None        # dict(panel=, time=, delta=1)
        self.n = 0
        self.filename = ''

    # ------------------------------------------------------------------
    def copy(self):
        d = Data()
        d.vars = list(self.vars)
        d.cols = {k: v.copy() for k, v in self.cols.items()}
        d.types = dict(self.types)
        d.varlab = dict(self.varlab)
        d.vallab = dict(self.vallab)
        d.formats = dict(self.formats)
        d.labels = copy.deepcopy(self.labels)
        d.sortedby = list(self.sortedby)
        d.notes = list(self.notes)
        d.label = self.label
        d.chars = copy.deepcopy(self.chars)
        d.ts = dict(self.ts) if self.ts else None
        d.n = self.n
        d.filename = self.filename
        return d

    @property
    def N(self):
        return self.n

    def set_obs(self, n):
        if n < self.n:
            raise StataError('observations cannot be reduced with set obs', 198)
        add = n - self.n
        for v in self.vars:
            if is_str_type(self.types[v]):
                self.cols[v] = np.concatenate([self.cols[v], np.array([''] * add, dtype=object)])
            else:
                self.cols[v] = np.concatenate([self.cols[v], np.full(add, np.nan)])
        self.n = n

    def has(self, name):
        return name in self.cols

    def isstr(self, name):
        return is_str_type(self.types[name])

    # ------------------------------------------------------------------
    def resolve(self, name, allow_abbrev=True, required=True):
        """Resolve a (possibly abbreviated or ~ wildcard) variable name."""
        if name in self.cols:
            return name
        if '~' in name:
            pat = name.replace('~', '*')
            m = [v for v in self.vars if fnmatch.fnmatchcase(v, pat)]
            if len(m) == 1:
                return m[0]
            if len(m) > 1:
                raise StataError(f'{name} ambiguous abbreviation', 111)
        elif allow_abbrev:
            m = [v for v in self.vars if v.startswith(name)]
            if len(m) == 1:
                return m[0]
            if len(m) > 1:
                raise StataError(f'{name} ambiguous abbreviation', 111)
        if required:
            raise StataError(f'variable {name} not found', 111)
        return None

    def expand_varlist(self, tokens, allow_new=False):
        out = []
        for t in tokens:
            if t in ('_all', '*') and not allow_new:
                out.extend(self.vars)
                continue
            if '-' in t and not t.startswith('-') and '*' not in t:
                a, b = t.split('-', 1)
                a, b = self.resolve(a), self.resolve(b)
                i, j = self.vars.index(a), self.vars.index(b)
                out.extend(self.vars[i:j + 1])
                continue
            if '*' in t or '?' in t:
                m = [v for v in self.vars if fnmatch.fnmatchcase(v, t)]
                if not m:
                    raise StataError(f'variable {t} not found', 111)
                out.extend(m)
                continue
            if allow_new and t not in self.cols:
                out.append(t)
            else:
                out.append(self.resolve(t))
        return out

    # ------------------------------------------------------------------
    def add_var(self, name, values, typ='float', fmt=None, label=None):
        check_name(name)
        if name in self.cols:
            raise StataError(f'variable {name} already defined', 110)
        if is_str_type(typ):
            vals = np.array(values, dtype=object)
        else:
            vals = store_cast(values, typ)
        self.vars.append(name)
        self.cols[name] = vals
        self.types[name] = typ
        self.formats[name] = fmt or default_format(typ)
        if label:
            self.varlab[name] = label

    def set_col(self, name, values):
        typ = self.types[name]
        if is_str_type(typ):
            self.cols[name] = np.array(values, dtype=object)
            mx = max((len(str(s)) for s in self.cols[name]), default=1)
            self.types[name] = 'str%d' % max(1, mx)
        else:
            self.cols[name] = store_cast(values, typ)

    def drop_vars(self, names):
        for n in names:
            self.vars.remove(n)
            for d in (self.cols, self.types, self.varlab, self.vallab, self.formats):
                d.pop(n, None)
        if self.ts and (self.ts.get('panel') in names or self.ts.get('time') in names):
            self.ts = None
        self.sortedby = [s for s in self.sortedby if s not in names]

    def keep_obs(self, mask):
        mask = np.asarray(mask, dtype=bool)
        for v in self.vars:
            self.cols[v] = self.cols[v][mask]
        self.n = int(mask.sum())

    def reorder(self, idx):
        for v in self.vars:
            self.cols[v] = self.cols[v][idx]

    def rename(self, old, new):
        check_name(new)
        if new in self.cols:
            raise StataError(f'{new} already defined', 110)
        i = self.vars.index(old)
        self.vars[i] = new
        for d in (self.cols, self.types, self.varlab, self.vallab, self.formats):
            if old in d:
                d[new] = d.pop(old)
        self.sortedby = [new if s == old else s for s in self.sortedby]
        if self.ts:
            for k in ('panel', 'time'):
                if self.ts.get(k) == old:
                    self.ts[k] = new

    def value_text(self, var, value):
        ln = self.vallab.get(var)
        if ln and ln in self.labels:
            lab = self.labels[ln]
            try:
                key = float(value)
            except (TypeError, ValueError):
                return None
            for k, t in lab.items():
                if float(k) == key:
                    return t
        return None

    def sort(self, keys, stable=True):
        if self.n == 0 or not keys:
            self.sortedby = list(keys)
            return
        arrays = []
        for k in reversed(keys):
            a = self.cols[k]
            if is_str_type(self.types[k]):
                arrays.append(np.array([str(s) for s in a], dtype=object))
            else:
                arrays.append(np.where(np.isnan(a), np.inf, a))
        idx = np.lexsort(arrays) if all(a.dtype != object for a in arrays) else _lexsort_obj(arrays)
        self.reorder(idx)
        self.sortedby = list(keys)


def _lexsort_obj(arrays):
    n = len(arrays[0])
    keys = list(zip(*reversed(arrays)))
    return np.array(sorted(range(n), key=lambda i: keys[i]), dtype=int)


_NAME_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]{0,31}$')
RESERVED = {'_all', '_b', '_coef', '_cons', '_n', '_N', '_pi', '_pred', '_rc', '_se', '_skip',
            'byte', 'double', 'float', 'if', 'in', 'int', 'long', 'using', 'with'}


def check_name(name):
    if not _NAME_RE.match(name) or name in RESERVED:
        raise StataError(f'{name} invalid name', 198)


def default_format(typ):
    if is_str_type(typ):
        try:
            w = int(typ[3:])
        except ValueError:
            w = 9
        return '%' + str(w) + 's'
    return {'byte': '%8.0g', 'int': '%8.0g', 'long': '%12.0g', 'float': '%9.0g',
            'double': '%10.0g'}[typ]


# ----------------------------------------------------------------------
_TYPEMAP = {'b': 'byte', 'h': 'int', 'l': 'long', 'f': 'float', 'd': 'double'}


READ_CHUNK = 250_000   # rows per block when reading .dta files (keeps peak memory low)


def read_dta(path, columns=None, row_filter=None):
    """Read a .dta file block by block into a Data.

    columns: optional list of variable names to keep (``use varlist using``).
    row_filter: optional callable(Data) -> bool mask, applied to each block
    (``use ... if exp using``) so that only the kept rows are ever held in memory.
    Peak memory is about the size of the final dataset plus one block, instead of
    the whole file plus two full copies.
    """
    import pandas as pd
    opts = dict(convert_categoricals=False, convert_missing=False,
                preserve_dtypes=True, convert_dates=False)
    with pd.io.stata.StataReader(path, chunksize=READ_CHUNK, **opts) as r:
        try:
            varlabels = r.variable_labels()
        except Exception:
            varlabels = {}
        typlist = list(getattr(r, '_typlist', []))
        fmtlist = list(getattr(r, '_fmtlist', []))
        lbllist = list(getattr(r, '_lbllist', []))
        allvars = list(getattr(r, '_varlist', []))
        try:
            dlabel = r.data_label
        except Exception:
            dlabel = ''
        keep = list(columns) if columns is not None else allvars
        nobs = getattr(r, '_nobs', None) if row_filter is None else None
        info = {}            # var -> (is_str, typ) decided on the first block
        parts = {c: [] for c in keep}
        strlen = {c: 0 for c in keep}
        nkept = 0
        for df in r:
            if row_filter is not None:
                blk = _frame_block(df, allvars, typlist, info)
                mask = np.asarray(row_filter(blk), dtype=bool)
                if not mask.any():
                    continue
                for c in keep:
                    a = blk.cols[c] if mask.all() else blk.cols[c][mask]
                    parts[c].append(a)
                    if blk.isstr(c) and a.size:
                        strlen[c] = max(strlen[c], max(len(s) for s in a))
                nkept += int(mask.sum())
                del blk
            else:
                m = len(df)
                for c in keep:
                    i = allvars.index(c)
                    a = _conv_col(df[c], typlist[i] if i < len(typlist) else None, info, c)
                    if info[c][0] and a.size:
                        strlen[c] = max(strlen[c], max(len(s) for s in a))
                    if nobs is not None and nkept + m <= nobs:
                        # write straight into one preallocated column (no second copy)
                        if not parts[c]:
                            parts[c].append(np.empty(nobs, dtype=object if info[c][0] else float))
                        parts[c][0][nkept:nkept + m] = a
                    else:
                        if parts[c] and nobs is not None and len(parts[c]) == 1 and len(parts[c][0]) == nobs:
                            parts[c][0] = parts[c][0][:nkept]       # drop the unused tail
                        parts[c].append(a)
                nkept += m
            del df
        try:
            vlabs = r.value_labels()
        except Exception:
            vlabs = {}
    d = Data()
    d.n = nkept
    for c in keep:
        i = allvars.index(c)
        t = typlist[i] if i < len(typlist) else None
        if c in info:
            is_str = info[c][0]
        else:   # no rows read: decide from the declared type
            is_str = isinstance(t, int) or t == 'Q'
        if parts[c]:
            vals = parts[c][0] if len(parts[c]) == 1 else np.concatenate(parts[c])
            if len(vals) != nkept:
                vals = vals[:nkept]
        else:
            vals = np.array([], dtype=object) if is_str else np.array([], dtype=float)
        parts[c] = None
        if is_str:
            typ = 'str%d' % (t if isinstance(t, int) and t > 0 else max(1, strlen[c]))
        else:
            typ = _TYPEMAP.get(t, 'double')
        d.vars.append(c)
        d.cols[c] = vals
        d.types[c] = typ
        d.formats[c] = fmtlist[i] if i < len(fmtlist) and fmtlist[i] else default_format(typ)
        if varlabels.get(c):
            d.varlab[c] = varlabels[c]
        if i < len(lbllist) and lbllist[i]:
            d.vallab[c] = lbllist[i]
    for name, mp in (vlabs or {}).items():
        d.labels[name] = {float(k): str(v) for k, v in mp.items()}
    d.label = dlabel or ''
    try:
        chars = read_dta_chars(path)
        if columns is not None:
            chars = {k: v for k, v in chars.items() if k == '_dta' or k in keep}
        d.chars = chars
    except Exception:  # noqa: BLE001
        d.chars = {}
    _restore_tsset(d)
    return d


def _stata_hexfloat(s):
    """Stata's %21x number, e.g. '+1.0000000000000X+000' -> 1.0."""
    m = re.match(r'^([+-]?)([0-9a-fA-F])\.([0-9a-fA-F]*)X([+-]\d+)$', s.strip())
    if not m:
        return float(s)
    mant = int(m.group(2), 16) + (int(m.group(3), 16) / 16 ** len(m.group(3)) if m.group(3) else 0)
    v = mant * 2.0 ** int(m.group(4))
    return -v if m.group(1) == '-' else v


def _restore_tsset(d):
    """A .dta saved after tsset/xtset keeps the settings in _dta characteristics; restore them like Stata."""
    ch = (d.chars or {}).get('_dta', {})
    tv, pv = ch.get('_TStvar'), ch.get('_TSpanel')
    if not tv and not pv:
        return
    if (tv and tv not in d.cols) or (pv and pv not in d.cols):
        return
    try:
        delta = _stata_hexfloat(ch.get('_TSdelta', '1')) if ch.get('_TSdelta') else 1.0
    except ValueError:
        delta = 1.0
    d.ts = {'panel': pv or None, 'time': tv or None, 'delta': delta or 1.0}


def read_dta_header(path):
    """Variable names of a .dta file without reading its data."""
    import pandas as pd
    with pd.io.stata.StataReader(path, chunksize=1) as r:
        r.variable_labels()      # forces the header to be read
        return list(getattr(r, '_varlist', []))


def _conv_col(col, t, info, c):
    """One block of a column -> float64 array or object array of str."""
    import pandas as pd
    if c not in info:
        info[c] = (isinstance(t, int) or col.dtype == object, t)
    if info[c][0]:
        return np.array(['' if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v) for v in col],
                        dtype=object)
    return pd.to_numeric(col, errors='coerce').to_numpy(dtype=float)


def _frame_block(df, allvars, typlist, info):
    """A block of rows as a Data (all variables), for evaluating ``use ... if``."""
    d = Data()
    d.n = len(df)
    for i, c in enumerate(allvars):
        t = typlist[i] if i < len(typlist) else None
        a = _conv_col(df[c], t, info, c)
        d.vars.append(c)
        d.cols[c] = a
        d.types[c] = 'str1' if info[c][0] else _TYPEMAP.get(t, 'double')
        d.formats[c] = default_format(d.types[c])
    return d


def read_dta_chars(path):
    """Characteristics (char _dta[x], char var[x]) from a 117/118/119 .dta."""
    import struct
    b = _read_until(path, b'</characteristics>', stop=b'<data>')
    m = re.match(rb'<stata_dta><header><release>(\d+)</release><byteorder>(\w+)</byteorder>', b)
    if not m:
        return {}
    rel = int(m.group(1))
    nl = 33 if rel == 117 else 129
    end = '<' if m.group(2) == b'LSF' else '>'
    i = b.find(b'<characteristics>')
    j = b.find(b'</characteristics>', i)
    out = {}
    if i < 0 or j < 0:
        return out
    k = i + len(b'<characteristics>')
    while k < j and b[k:k + 4] == b'<ch>':
        ln = struct.unpack(end + 'I', b[k + 4:k + 8])[0]
        body = b[k + 8:k + 8 + ln]
        vn = body[:nl].split(b'\0')[0].decode('utf-8', 'replace')
        cn = body[nl:2 * nl].split(b'\0')[0].decode('utf-8', 'replace')
        ct = body[2 * nl:].split(b'\0')[0].decode('utf-8', 'replace')
        out.setdefault(vn, {})[cn] = ct
        k = k + 8 + ln + len(b'</ch>')
    return out


def _read_until(path, marker, stop=None, block=1 << 20):
    """Read the start of a file up to (and including) marker, never the whole data section."""
    out = b''
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(block)
            if not chunk:
                return out
            out += chunk
            if marker in out or (stop is not None and stop in out) or not out.startswith(b'<stata_dta>'):
                return out


def write_dta_chars(path, chars):
    """Inject characteristics into a pandas-written 118 .dta (fixes the <map> offsets)."""
    import struct
    if not chars:
        return
    b = open(path, 'rb').read()
    m = re.match(rb'<stata_dta><header><release>(\d+)</release><byteorder>(\w+)</byteorder>', b)
    if not m:
        return
    nl = 33 if int(m.group(1)) == 117 else 129
    end = '<' if m.group(2) == b'LSF' else '>'
    payload = b''
    for vn, dd in chars.items():
        for cn, ct in dd.items():
            body = (vn.encode()[:nl - 1].ljust(nl, b'\0') + cn.encode()[:nl - 1].ljust(nl, b'\0')
                    + str(ct).encode() + b'\0')
            payload += b'<ch>' + struct.pack(end + 'I', len(body)) + body + b'</ch>'
    i = b.find(b'<characteristics>')
    j = b.find(b'</characteristics>', i)
    if i < 0 or j < 0:
        return
    k = i + len(b'<characteristics>')
    delta = len(payload) - (j - k)
    nb = b[:k] + payload + b[j:]
    mp = nb.find(b'<map>') + 5
    offs = list(struct.unpack(end + '14Q', nb[mp:mp + 112]))
    offs = [o + delta if o > i else o for o in offs]
    nb = nb[:mp] + struct.pack(end + '14Q', *offs) + nb[mp + 112:]
    open(path, 'wb').write(nb)


def write_dta(d, path):
    import pandas as pd
    cols = {}
    convert = {}
    for v in d.vars:
        if d.isstr(v):
            cols[v] = pd.Series(list(d.cols[v]), dtype=object)
        else:
            t = d.types[v]
            a = d.cols[v]
            if t in ('byte', 'int', 'long') and not np.isnan(a).any():
                dt = {'byte': 'int8', 'int': 'int16', 'long': 'int32'}[t]
                try:
                    cols[v] = pd.Series(a.astype(dt))
                except (OverflowError, ValueError):
                    cols[v] = pd.Series(a)
            elif t == 'float':
                cols[v] = pd.Series(a.astype(np.float32))
            else:
                cols[v] = pd.Series(a)
    df = pd.DataFrame(cols)
    vlabs = {}
    for v, ln in d.vallab.items():
        if ln in d.labels and not d.isstr(v):
            col = d.cols[v]
            ok = col[~np.isnan(col)]
            if ok.size and np.all(ok == np.trunc(ok)):
                vlabs[v] = {int(k): t for k, t in d.labels[ln].items()}
                df[v] = df[v].astype('float64')
    try:
        df.to_stata(path, write_index=False, version=118,
                    variable_labels={k: v[:80] for k, v in d.varlab.items() if k in d.cols},
                    value_labels=vlabs or None, data_label=(d.label or None))
    except TypeError:
        df.to_stata(path, write_index=False, version=118,
                    variable_labels={k: v[:80] for k, v in d.varlab.items() if k in d.cols})
    try:
        write_dta_chars(path, {k: v for k, v in d.chars.items() if v})
    except Exception:  # noqa: BLE001
        pass
