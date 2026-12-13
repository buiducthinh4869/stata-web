/* Web worker: runs the Python Stata emulator inside Pyodide. */
const PYODIDE_URL = 'https://cdn.jsdelivr.net/pyodide/v0.27.7/full/';
importScripts(PYODIDE_URL + 'pyodide.js');

let py = null;
let mounted = null;      // FileSystemDirectoryHandle of the user's working folder (Chrome/Edge)

/* ---- working folder and large files --------------------------------------------------
   Small files of the working folder are copied into /work (in memory) as before.
   Files larger than BIG stay on the user's disk: they are exposed read-only under
   /bigfiles through Emscripten's WORKERFS, which reads only the bytes Python asks for,
   so a 1-2 GB BACI file costs no memory until it is parsed, block by block.
   Python (interp.path) looks up /bigfiles/<same relative path> when a file is not in /work. */
const BIG = 32 * 1024 * 1024;
const BIGDIR = '/bigfiles';
const MOVE_EXT = /\.(dta|csv|tsv|xlsx|xls|zip|parquet)$/i;   // large results moved out of memory after saving
let bigFiles = new Map();   // relative path -> File
let snap = new Map();       // relative path -> 'mtime:size' of files in /work already in sync with the folder
let snapDirs = new Set();

function remountBig() {
  const FS = py.FS;
  try { FS.unmount(BIGDIR); } catch (e) { /* not mounted */ }
  try { FS.rmdir(BIGDIR); } catch (e) { /* absent */ }
  if (!bigFiles.size) return;
  FS.mkdirTree(BIGDIR);
  FS.mount(FS.filesystems.WORKERFS, { blobs: [...bigFiles].map(([name, data]) => ({ name, data })) }, BIGDIR);
}

function mtimeOf(p) { const st = py.FS.stat(p); const m = st.mtime; return (m instanceof Date ? m.getTime() : +m) + ':' + st.size; }

function walkMem(dir, rel, files, dirs) {
  for (const n of py.FS.readdir(dir)) {
    if (n === '.' || n === '..') continue;
    const p = dir + '/' + n, r = rel ? rel + '/' + n : n;
    const st = py.FS.stat(p);
    if (py.FS.isDir(st.mode)) { dirs.add(r); walkMem(p, r, files, dirs); }
    else if (py.FS.isFile(st.mode)) files.set(r, { mtime: mtimeOf(p), size: st.size });
  }
}

function rmrfMem(dir) {
  for (const n of py.FS.readdir(dir)) {
    if (n === '.' || n === '..') continue;
    const p = dir + '/' + n;
    if (py.FS.isDir(py.FS.stat(p).mode)) { rmrfMem(p); py.FS.rmdir(p); } else py.FS.unlink(p);
  }
}

async function* walkDisk(h, rel) {
  for await (const [name, e] of h.entries()) {
    const r = rel ? rel + '/' + name : name;
    if (e.kind === 'directory') {
      if (name.startsWith('.')) continue;          // .git and other hidden folders
      yield ['dir', r, e];
      yield* walkDisk(e, r);
    } else yield ['file', r, e];
  }
}

async function diskDir(rel, create) {
  let h = mounted;
  for (const part of rel.split('/').filter(Boolean)) h = await h.getDirectoryHandle(part, { create });
  return h;
}
const dirname = (r) => (r.includes('/') ? r.substring(0, r.lastIndexOf('/')) : '');
const basename = (r) => r.substring(r.lastIndexOf('/') + 1);

async function mountFolder(handle) {
  py.runPython("import os; os.chdir('/')");
  rmrfMem('/work');
  bigFiles = new Map(); snap = new Map(); snapDirs = new Set();
  mounted = handle;
  let nbig = 0;
  for await (const [kind, rel, e] of walkDisk(handle, '')) {
    const p = '/work/' + rel;
    if (kind === 'dir') { py.FS.mkdirTree(p); snapDirs.add(rel); continue; }
    const f = await e.getFile();
    if (f.size > BIG) { bigFiles.set(rel, f); nbig++; continue; }
    py.FS.mkdirTree(dirname(p));
    py.FS.writeFile(p, new Uint8Array(await f.arrayBuffer()));
    try { py.FS.utime(p, f.lastModified, f.lastModified); } catch (err) { /* keep now */ }
    snap.set(rel, mtimeOf(p));
  }
  remountBig();
  py.runPython("import os; os.chdir('/work')");
  return nbig;
}

/* Write files created or changed by the do-file back to the folder; delete the ones it erased. */
async function syncBack() {
  if (!mounted) return;
  const files = new Map(), dirs = new Set();
  walkMem('/work', '', files, dirs);
  let changedBig = false;
  for (const d of dirs) if (!snapDirs.has(d)) { await diskDir(d, true); snapDirs.add(d); }
  for (const [rel, st] of files) {
    if (snap.get(rel) === st.mtime) continue;
    const dir = await diskDir(dirname(rel), true);
    const fh = await dir.getFileHandle(basename(rel), { create: true });
    const w = await fh.createWritable();
    await w.write(py.FS.readFile('/work/' + rel));
    await w.close();
    snap.set(rel, st.mtime);
    if (bigFiles.delete(rel)) changedBig = true;      // the new version replaces the old large file
    if (st.size > BIG && MOVE_EXT.test(rel)) {
      // a large result (e.g. save baci_all.dta): keep it on disk only, to free memory
      bigFiles.set(rel, await fh.getFile());
      py.FS.unlink('/work/' + rel);
      snap.delete(rel);
      changedBig = true;
    }
  }
  for (const rel of [...snap.keys()]) {
    if (files.has(rel)) continue;
    try { await (await diskDir(dirname(rel), false)).removeEntry(basename(rel)); } catch (e) { /* already gone */ }
    snap.delete(rel);
  }
  if (changedBig) remountBig();
}

/* A file dropped on the page or chosen with "Open data" (file: File) or saved from the editor (data). */
async function addUpload(name, file, data) {
  name = name.replace(/^\/+/, '');
  if (file && file.size > BIG) {
    // large file: never copied into memory; read from the File object on demand
    let f = file;
    if (mounted) {
      const dir = await diskDir(dirname(name), true);
      const fh = await dir.getFileHandle(basename(name), { create: true });
      const w = await fh.createWritable(); await w.write(file); await w.close();
      f = await fh.getFile();
    }
    try { py.FS.unlink('/work/' + name); snap.delete(name); } catch (e) { /* none in memory */ }
    bigFiles.set(name, f);
    remountBig();
  } else {
    const target = '/work/' + name;
    py.FS.mkdirTree(target.substring(0, target.lastIndexOf('/')) || '/work');
    py.FS.writeFile(target, file ? new Uint8Array(await file.arrayBuffer()) : new Uint8Array(data));
    if (bigFiles.delete(name)) remountBig();
    if (mounted) await syncBack();
  }
}

async function deleteFile(path) {
  if (bigFiles.has(path)) {
    if (mounted) { try { await (await diskDir(dirname(path), false)).removeEntry(basename(path)); } catch (e) { /* gone */ } }
    bigFiles.delete(path); remountBig();
  } else {
    py.FS.unlink('/work/' + path);
    if (mounted) await syncBack();
  }
}

/* `erase` of a large file (Python cannot delete it from the read-only area). */
async function bigDeletes() {
  const js = py.runPython('import json; _bd = ip.big_deletes; ip.big_deletes = []; json.dumps(_bd)');
  const list = JSON.parse(js);
  if (!list.length) return;
  for (const rel of list) {
    if (mounted) { try { await (await diskDir(dirname(rel), false)).removeEntry(basename(rel)); } catch (e) { /* gone */ } }
    bigFiles.delete(rel);
  }
  remountBig();
}
let sympyLoaded = false;
let lang = 'vi';
const setLang = (l) => { lang = l === 'en' ? 'en' : 'vi'; if (py) py.runPython(`import stata.i18n as _i18n; _i18n.LANG = '${lang}'`); };

function post(type, payload) { self.postMessage(Object.assign({ type }, payload || {})); }

async function init() {
  post('status', { key: 'st_loadPy' });
  py = await loadPyodide({ indexURL: PYODIDE_URL });
  post('status', { key: 'st_loadPkgs' });
  await py.loadPackage(['numpy', 'scipy', 'pandas', 'matplotlib']);
  post('status', { key: 'st_loadEngine' });
  const z = await (await fetch('py.zip?v=' + Date.now())).arrayBuffer();
  py.unpackArchive(z, 'zip', { extractDir: '/home/pyodide/lib' });
  const ex = await (await fetch('examples/manifest.json?v=' + Date.now())).json();
  py.FS.mkdirTree('/work');
  py.FS.mkdirTree('/examples/data');
  py.FS.mkdirTree('/examples/do');
  py.FS.mkdirTree('/examples/do_en');
  // cache-bust example files with the app version so a new deploy is picked up at once
  const EXV = new URLSearchParams(self.location.search).get('v') || Date.now();
  for (const f of ex.data) {
    const b = new Uint8Array(await (await fetch('examples/data/' + encodeURIComponent(f) + '?v=' + EXV)).arrayBuffer());
    py.FS.writeFile('/examples/data/' + f, b);
  }
  for (const [dir, list] of [['do', ex.do], ['do_en', ex.do_en || []]]) {
    for (const f of list) {
      const t = await (await fetch(`examples/${dir}/` + encodeURIComponent(f) + '?v=' + EXV)).text();
      py.FS.writeFile(`/examples/${dir}/` + f, t);
    }
  }
  py.globals.set('_post', (kind, a, b) => {
    if (kind === 'out') post('out', { style: a, text: b });
    else if (kind === 'graph') post('graph', { name: a, png: b.toJs() });
  });
  await py.runPythonAsync(`
import sys
sys.path.insert(0, '/home/pyodide/lib')
import matplotlib
matplotlib.use('Agg')
from stata import Interp
ip = Interp(workdir='/work')
ip.out.listeners.append(lambda st, tx: _post('out', st, tx))
ip.graph_listeners.append(lambda nm, png: _post('graph', nm, png))
`);
  setLang(lang);
  post('ready', { examples: { vi: ex.do, en: ex.do_en || [] } });
  await sendState();
}

async function sendState() {
  const s = py.runPython(`
import json, os
d = ip.data
vars_ = [{'name': v, 'label': d.varlab.get(v, ''), 'type': d.types[v], 'format': d.formats.get(v, ''),
          'vallab': d.vallab.get(v, '')} for v in d.vars]
files = []
for root, dirs, fs in os.walk('/work'):
    dirs[:] = [x for x in dirs if not x.startswith('.')]
    for f in fs:
        p = os.path.join(root, f)
        files.append({'path': os.path.relpath(p, '/work'), 'size': os.path.getsize(p)})
_seen = {f['path'] for f in files}
if os.path.isdir('/bigfiles'):
    for root, dirs, fs in os.walk('/bigfiles'):
        for f in fs:
            p = os.path.join(root, f)
            r = os.path.relpath(p, '/bigfiles')
            if r not in _seen:
                files.append({'path': r, 'size': os.path.getsize(p), 'big': True})
json.dumps({'vars': vars_, 'N': d.n, 'files': sorted(files, key=lambda x: x['path']),
            'cwd': os.getcwd(), 'est': (ip.est or {}).get('cmd', ''), 'label': d.label})
`);
  post('state', { state: JSON.parse(s) });
}

let xlsxLoaded = false;
async function ensurePackages(code) {
  if (!xlsxLoaded && /\b(import|export)\s+excel\b/.test(code)) {
    post('status', { key: 'st_loadXlsx' });
    // openpyxl is not in the Pyodide distribution: install the pure-Python wheel from PyPI
    await py.loadPackage(['micropip']);
    await py.runPythonAsync("import micropip\nawait micropip.install(['et_xmlfile', 'openpyxl'])");
    xlsxLoaded = true;
  }
  if (!sympyLoaded && /rddensity/.test(code)) {
    post('status', { key: 'st_loadSympy' });
    await py.loadPackage(['sympy']);
    sympyLoaded = true;
  }
}

async function run(code, echo) {
  await ensurePackages(code);
  py.globals.set('_code', code);
  py.globals.set('_echo', echo);
  const t0 = performance.now();
  const rc = await py.runPythonAsync('ip.run(_code, echo=_echo)');
  await bigDeletes();
  if (mounted) { await syncBack(); }
  const browse = py.runPython(`
import json
b = getattr(ip, 'browse_request', None)
ip.browse_request = None
json.dumps(None if b is None else {'vars': b[0], 'n': int(len(b[1]))})
`);
  post('done', { rc, ms: performance.now() - t0, browse: JSON.parse(browse) });
  await sendState();
}


let initPromise = null;
self.onmessage = async (ev) => {
  const m = ev.data;
  try {
    if (m.type === 'init') { lang = m.lang === 'en' ? 'en' : 'vi'; initPromise = initPromise || init(); await initPromise; return; }
    // wait until Pyodide and the engine are ready before handling uploads/runs
    if (initPromise) await initPromise;
    if (m.type === 'init') {}
    else if (m.type === 'lang') setLang(m.lang);
    else if (m.type === 'run') await run(m.code, m.echo !== false);
    else if (m.type === 'upload') {
      await addUpload(m.name, m.file, m.data);
      await sendState();
    } else if (m.type === 'download') {
      if (bigFiles.has(m.path)) post('file', { path: m.path, data: bigFiles.get(m.path) });
      else post('file', { path: m.path, data: py.FS.readFile('/work/' + m.path) });
    } else if (m.type === 'readtext') {
      const base = m.path.startsWith('/') ? '' : '/work/';
      const data = py.FS.readFile(base + m.path, { encoding: 'utf8' });
      post('text', { path: m.path, text: data, purpose: m.purpose });
    } else if (m.type === 'zip') {
      const out = py.runPython(`
import io, zipfile, os
buf = io.BytesIO()
with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, dirs, fs in os.walk('/work'):
        for f in fs:
            p = os.path.join(root, f)
            z.write(p, os.path.relpath(p, '/work'))
buf.getvalue()`);
      post('file', { path: lang === 'en' ? 'stata_web_results.zip' : 'ket_qua_stata_web.zip', data: out.toJs() });
    } else if (m.type === 'delete') {
      await deleteFile(m.path);
      await sendState();
    } else if (m.type === 'data') {
      const js = py.runPython(`
import json, numpy as np
d = ip.data
start, cnt = ${m.start | 0}, ${m.count | 0}
cols = ${JSON.stringify(m.vars || [])} or d.vars
rows = []
for i in range(start, min(d.n, start + cnt)):
    r = []
    for v in cols:
        x = d.cols[v][i]
        if d.isstr(v):
            r.append(str(x))
        elif np.isnan(x):
            r.append('.')
        else:
            t = d.value_text(v, x)
            r.append(t if t is not None else ('%.7g' % x))
    rows.append(r)
json.dumps({'cols': cols, 'rows': rows, 'N': d.n, 'start': start})
`);
      post('data', { data: JSON.parse(js) });
    } else if (m.type === 'mount') {
      const nbig = await mountFolder(m.handle);
      post('mounted', { name: m.handle.name, big: nbig });
      await sendState();
    }
  } catch (e) {
    post('out', { style: 'err', text: '\n[web error] ' + (e && e.message ? e.message : e) + '\n' });
    post('done', { rc: -1, ms: 0 });
  }
};
