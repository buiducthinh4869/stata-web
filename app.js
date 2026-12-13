/* UI for Stata Web. All computation happens in worker.js (Pyodide). */
const $ = (s) => document.querySelector(s);
let worker, busy = false, ready = false;
let history = [], hpos = 0;
let state = { vars: [], files: [], N: 0 };
let dataStart = 0;
const DCOUNT = 200;
let mountedName = null;
const resultsEl = $('#results');
const MAXCHARS = 2_000_000;
const T = (...a) => I18N.t(...a), L = (vi, en) => I18N.L(vi, en);
const esc = (s) => String(s ?? '').replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));

function startWorker() {
  worker = new Worker('worker.js?v=' + (window.APP_V || Date.now()));
  worker.onmessage = onMsg;
  worker.postMessage({ type: 'init', lang: I18N.lang });
}

let pendingScroll = false;
function append(style, text) {
  const span = document.createElement('span');
  span.className = style;
  span.textContent = text;
  resultsEl.appendChild(span);
  if (resultsEl.textContent.length > MAXCHARS) {
    while (resultsEl.firstChild && resultsEl.textContent.length > MAXCHARS * 0.7) resultsEl.removeChild(resultsEl.firstChild);
  }
  pendingScroll = true;
}
setInterval(() => { if (pendingScroll) { resultsEl.scrollTop = resultsEl.scrollHeight; pendingScroll = false; } }, 80);

const edChan = new BroadcastChannel('stata-web');
// the status line remembers its key so it can be re-translated when the language changes
let lastStatus = ['booting'];
function setStatus(k, ...a) { lastStatus = [k, ...a]; const el = $('#status'); delete el.dataset.i18n; const t = T(k, ...a); el.textContent = t; edChan.postMessage({ type: 'status', text: t }); }

// ---------------------------------------------------------------- editor (tabs + highlighting)
const ed = $('#editor');
const D = window.DoEditor({ textarea: ed, overlay: $('#hl'), lineno: $('#lineno'), tabbar: $('#dtabs'),
  onChange: () => { clearTimeout(window._sy); window._sy = setTimeout(() => edChan.postMessage({ type: 'load', text: D.text(), name: D.name() }), 500); } });
let popWin = null;

function openInEditor(name, text, show = true) {
  D.open(name, text);
  edChan.postMessage({ type: 'load', text, name });
  if (show && !(popWin && !popWin.closed)) showTab('editor');
}
function runAll() { showTab('results'); run(D.text(), true, `do ${D.name()}`); }
function runSel() {
  let s = ed.value.substring(ed.selectionStart, ed.selectionEnd);
  if (!s.trim()) {
    const v = ed.value, p = ed.selectionStart;
    const a = v.lastIndexOf('\n', p - 1) + 1, b = v.indexOf('\n', p);
    s = v.substring(a, b < 0 ? v.length : b);
  }
  showTab('results'); run(s, true, s.split('\n')[0].slice(0, 80));
}
function saveDo(name, text) {
  name = name || D.name(); text = text ?? D.text();
  const data = new TextEncoder().encode(text);
  worker.postMessage({ type: 'upload', name, data: data.buffer }, [data.buffer]);
  if (!mountedName) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type: 'text/plain' })); a.download = name; a.click();
  }
  setStatus('saved', name);
}
ed.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && (e.key === 'd' || e.key === 'D')) { e.preventDefault(); e.shiftKey ? runSel() : runAll(); }
  if ((e.ctrlKey || e.metaKey) && e.key === 's') { e.preventDefault(); saveDo(); }
});
$('#edRunAll').onclick = runAll;
$('#edRunSel').onclick = runSel;
$('#edSave').onclick = () => saveDo();
$('#doOpen').onchange = async (e) => { const f = e.target.files[0]; if (!f) return; openInEditor(f.name, await f.text()); e.target.value = ''; };
$('#edPop').onclick = () => {
  if (popWin && !popWin.closed) { popWin.focus(); return; }
  popWin = window.open('editor.html?v=' + (window.APP_V || ''), 'stataDoEditor', 'width=920,height=720');
  showTab('results');
};
edChan.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === 'hello') edChan.postMessage({ type: 'load', text: D.text(), name: D.name() });
  else if (m.type === 'sync') { D.open(m.name, m.text); }
  else if (m.type === 'run') { showTab('results'); run(m.code, true, m.label); }
  else if (m.type === 'save') { D.open(m.name, m.text); saveDo(m.name, m.text); }
};

// ---------------------------------------------------------------- worker messages
function onMsg(ev) {
  const m = ev.data;
  switch (m.type) {
    case 'status': setStatus(m.key); break;
    case 'ready':
      ready = true;
      setStatus('ready');
      examples = m.examples;
      worker.postMessage({ type: 'lang', lang: I18N.lang });
      fillExamples();
      if (!resultsEl.textContent) welcome();
      break;
    case 'out': append(m.style, m.text); break;
    case 'graph': {
      addGraph(m.name, m.png);
      append('ginfo', T('graphShown', m.name));
      break;
    }
    case 'done':
      busy = false;
      if (m.rc === 0) setStatus('done', (m.ms / 1000).toFixed(1)); else setStatus('failed', m.rc);
      if (m.browse) { showTab('data'); dataStart = 0; requestData(); }
      break;
    case 'state': state = m.state; renderVars(); renderFiles(); if ($('#tab-data').classList.contains('active')) requestData(); break;
    case 'file': {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([m.data])); a.download = m.path.split('/').pop(); a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 4000);
      break;
    }
    case 'text': if (m.purpose === 'editor') openInEditor(m.path.split('/').pop(), m.text); break;
    case 'data': renderData(m.data); break;
    case 'mounted': mountedName = m.name; $('#cwd').textContent = '(' + m.name + ')'; append('txt', T('cwd', m.name)); if (m.big) append('txt', T('bigInFolder', m.big)); break;
  }
}

function run(code, echo = true, record = null) {
  if (!ready) { setStatus('notReady'); return; }
  if (busy) { setStatus('busy'); return; }
  busy = true;
  welcomeOnly = false;
  setStatus('running');
  if (record) { history.push(record); hpos = history.length; addReview(record); }
  worker.postMessage({ type: 'run', code, echo });
}
function addReview(c) {
  const li = document.createElement('li');
  li.textContent = c; li.title = T('reviewT');
  li.onclick = () => { $('#cmd').value = c; $('#cmd').focus(); };
  li.ondblclick = () => run(c, true, c);
  $('#review').appendChild(li);
  li.scrollIntoView({ block: 'end' });
}

// ---------------------------------------------------------------- command line
$('#cmd').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    const c = e.target.value.trim();
    if (!c) return;
    e.target.value = '';
    showTab('results');
    run(c, true, c);
  } else if (e.key === 'ArrowUp') { if (hpos > 0) { hpos--; e.target.value = history[hpos]; } e.preventDefault(); }
  else if (e.key === 'ArrowDown') { if (hpos < history.length - 1) { hpos++; e.target.value = history[hpos]; } else { hpos = history.length; e.target.value = ''; } e.preventDefault(); }
  else if (e.key === 'PageUp') { resultsEl.scrollTop -= resultsEl.clientHeight * 0.9; }
  else if (e.key === 'PageDown') { resultsEl.scrollTop += resultsEl.clientHeight * 0.9; }
});

// ---------------------------------------------------------------- tabs
function showTab(t) {
  document.querySelectorAll('.tabs button').forEach((b) => b.classList.toggle('active', b.dataset.tab === t));
  document.querySelectorAll('.tab').forEach((d) => d.classList.toggle('active', d.id === 'tab-' + t));
  if (t === 'data') requestData();
  if (t === 'editor') D.paint();
}
document.querySelectorAll('.tabs button').forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));
$('#exSel').onchange = (e) => {
  const f = e.target.value; if (!f) return;
  worker.postMessage({ type: 'readtext', path: exDir() + f, purpose: 'editor' });
  e.target.value = '';
};

// ---------------------------------------------------------------- variables
function renderVars() {
  const flt = $('#varFilter').value.toLowerCase();
  const tb = $('#vars tbody'); tb.innerHTML = '';
  for (const v of state.vars) {
    if (flt && !v.name.toLowerCase().includes(flt) && !v.label.toLowerCase().includes(flt)) continue;
    const tr = document.createElement('tr');
    tr.innerHTML = '<td></td><td></td>';
    tr.children[0].textContent = v.name; tr.children[1].textContent = v.label;
    tr.title = T('varT');
    tr.onclick = () => {
      tb.querySelectorAll('tr').forEach((r) => r.classList.remove('sel')); tr.classList.add('sel');
      delete $('#props').dataset.i18n;
      $('#props').innerHTML = `<b>${esc(v.name)}</b><br>Label: ${esc(v.label) || '—'}<br>Type: ${v.type}<br>Format: ${v.format}<br>Value label: ${esc(v.vallab) || '—'}<br><span class="muted">${state.N.toLocaleString()} obs</span>`;
    };
    tr.ondblclick = () => { const c = $('#cmd'); c.value += (c.value && !c.value.endsWith(' ') ? ' ' : '') + v.name; c.focus(); };
    tb.appendChild(tr);
  }
}
$('#varFilter').oninput = renderVars;

// ---------------------------------------------------------------- files
function renderFiles() {
  const ul = $('#files'); ul.innerHTML = '';
  for (const f of state.files) {
    const li = document.createElement('li');
    const fn = document.createElement('span'); fn.className = 'fn'; fn.textContent = f.path; fn.title = T('fileT', f.path, (f.size / 1024).toFixed(1));
    fn.onclick = () => {
      const p = f.path.toLowerCase(), q = `"${f.path}"`;
      let c = null;
      if (p.endsWith('.do')) { worker.postMessage({ type: 'readtext', path: f.path, purpose: 'editor' }); return; }
      if (p.endsWith('.dta')) c = `use ${q}, clear`;
      else if (/\.(xlsx|xls)$/.test(p)) c = `import excel using ${q}, firstrow clear`;
      else if (/\.(csv|tsv)$/.test(p)) c = `import delimited using ${q}, clear`;
      else if (/\.(txt|log|tex)$/.test(p)) c = `type ${q}`;
      if (c) { showTab('results'); run(c, true, c); } else worker.postMessage({ type: 'download', path: f.path });
    };
    const dl = document.createElement('button'); dl.textContent = '⬇'; dl.title = T('dl');
    dl.onclick = () => worker.postMessage({ type: 'download', path: f.path });
    li.append(fn, dl);
    ul.appendChild(li);
  }
  if (!state.files.length) ul.innerHTML = `<li class="muted">${T('noFiles')}</li>`;
}
const BIG_MB = 32;
async function uploadFiles(list) {
  for (const f of list) {
    // the File itself goes to the worker: large files are then read from disk on demand
    worker.postMessage({ type: 'upload', name: f.name, file: f });
    if (f.size > BIG_MB * 1024 * 1024) append('txt', T('uploadedBig', f.name, (f.size / 1048576).toFixed(0)));
    else append('txt', T('uploaded', f.name));
  }
}
$('#fileUp').onchange = (e) => { uploadFiles(e.target.files); e.target.value = ''; };
$('#btnZip').onclick = () => worker.postMessage({ type: 'zip' });
async function mountFolder() {
  if (!window.showDirectoryPicker) { alert(T('noDirPicker')); return; }
  try { const h = await window.showDirectoryPicker({ mode: 'readwrite' }); worker.postMessage({ type: 'mount', handle: h }); } catch (e) { /* cancelled */ }
}
$('#btnMount').onclick = mountFolder;
let dragN = 0;
window.addEventListener('dragenter', (e) => { e.preventDefault(); dragN++; $('#drop').classList.add('on'); });
window.addEventListener('dragleave', () => { if (--dragN <= 0) $('#drop').classList.remove('on'); });
window.addEventListener('dragover', (e) => e.preventDefault());
window.addEventListener('drop', (e) => { e.preventDefault(); dragN = 0; $('#drop').classList.remove('on'); uploadFiles(e.dataTransfer.files); });

// ---------------------------------------------------------------- data browser / editor
function requestData() { if (ready && !busy) worker.postMessage({ type: 'data', start: dataStart, count: DCOUNT }); }
function renderData(d) {
  const t = $('#dtable');
  const strCols = new Set(state.vars.filter((v) => v.type.startsWith('str')).map((v) => v.name));
  const labCols = new Set(state.vars.filter((v) => !v.type.startsWith('str') && v.vallab).map((v) => v.name));
  const cls = (c) => (strCols.has(c) ? 'str' : labCols.has(c) ? 'lab' : 'num');
  const editable = $('#dEdit').checked;
  let h = '<thead><tr><th></th>' + d.cols.map((c) => `<th>${esc(c)}</th>`).join('') + '</tr></thead><tbody>';
  d.rows.forEach((r, i) => {
    h += `<tr><th>${d.start + i + 1}</th>` + r.map((x, k) =>
      `<td class="${cls(d.cols[k])}" data-r="${d.start + i + 1}" data-c="${esc(d.cols[k])}"${editable ? ' contenteditable="true"' : ''}>${esc(x)}</td>`).join('') + '</tr>';
  });
  t.innerHTML = h + '</tbody>';
  $('#dInfo').textContent = d.N ? T('obsRange', d.start + 1, Math.min(d.N, d.start + DCOUNT), d.N.toLocaleString()) : T('noData');
  if (editable) {
    t.querySelectorAll('td[contenteditable]').forEach((td) => {
      const orig = td.textContent;
      td.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); td.blur(); } if (e.key === 'Escape') { td.textContent = orig; td.blur(); } });
      td.addEventListener('blur', () => {
        const v = td.textContent.trim();
        if (v === orig) return;
        const isStr = td.classList.contains('str');
        let val = isStr ? `"${v.replace(/"/g, "'")}"` : (v === '' ? '.' : v);
        if (!isStr && v !== '.' && v !== '' && isNaN(Number(v))) {
          const vl = state.vars.find((x) => x.name === td.dataset.c);
          if (vl && vl.vallab) val = `"${v}":${vl.vallab}`; else { td.textContent = orig; setStatus('mustNum'); return; }
        }
        const c = `replace ${td.dataset.c} = ${val} in ${td.dataset.r}`;
        run(c, true, c);
      });
    });
  }
}
$('#dPrev').onclick = () => { dataStart = Math.max(0, dataStart - DCOUNT); requestData(); };
$('#dNext').onclick = () => { if (dataStart + DCOUNT < state.N) { dataStart += DCOUNT; requestData(); } };
$('#dRefresh').onclick = requestData;
$('#dEdit').onchange = requestData;

// ---------------------------------------------------------------- graphs
// Each graph gets its own sub-tab. As in Stata, a graph drawn with name(x) replaces the tab named x;
// unnamed graphs (Stata name "Graph") are kept as separate tabs so students can compare them.
const GMAX = 40;
let gList = [], gSelId = null, gSeq = 0, gUnnamed = 0, gGridOn = false;
function addGraph(name, png) {
  const url = URL.createObjectURL(new Blob([png], { type: 'image/png' }));
  const old = name !== 'Graph' && gList.find((g) => g.name === name);
  if (old) { URL.revokeObjectURL(old.url); old.url = url; gSelId = old.id; }
  else {
    const g = { id: ++gSeq, name, url, label: name !== 'Graph' ? name : (++gUnnamed === 1 ? 'Graph' : `Graph #${gUnnamed}`) };
    gList.push(g); gSelId = g.id;
    while (gList.length > GMAX) URL.revokeObjectURL(gList.shift().url);
  }
  refreshGraphs();
}
const gLabel = (g) => g.label;
function closeGraph(id) {
  const i = gList.findIndex((g) => g.id === id); if (i < 0) return;
  URL.revokeObjectURL(gList[i].url); gList.splice(i, 1);
  if (gSelId === id) gSelId = gList.length ? gList[Math.min(i, gList.length - 1)].id : null;
  refreshGraphs();
}
function refreshGraphs() {
  const tabs = $('#gTabs'); tabs.innerHTML = '';
  for (const g of gList) {
    const t = document.createElement('div');
    t.className = 'gt' + (g.id === gSelId ? ' active' : ''); t.title = g.name;
    t.innerHTML = `<span>${esc(gLabel(g))}</span><button class="x" title="${T('close')}">×</button>`;
    t.onclick = (e) => { if (e.target.classList.contains('x')) return closeGraph(g.id); gSelId = g.id; gGridOn = false; refreshGraphs(); };
    tabs.appendChild(t);
  }
  const w = $('#gWrap'); const cur = gList.find((g) => g.id === gSelId);
  w.classList.toggle('grid', gGridOn); $('#gGrid').classList.toggle('on', gGridOn);
  if (gGridOn) {
    w.innerHTML = '';
    for (const g of gList) {
      const f = document.createElement('figure'); f.className = g.id === gSelId ? 'active' : '';
      f.innerHTML = `<img src="${g.url}" alt=""><figcaption>${esc(gLabel(g))}</figcaption>`;
      f.onclick = () => { gSelId = g.id; gGridOn = false; refreshGraphs(); };
      w.appendChild(f);
    }
  } else {
    w.innerHTML = cur ? `<img id="gImg" src="${cur.url}" alt="">` : '';
  }
  $('#gcount').textContent = gList.length ? `(${gList.length})` : '';
}
$('#gGrid').onclick = () => { gGridOn = !gGridOn; refreshGraphs(); };
$('#gClear').onclick = () => { for (const g of gList) URL.revokeObjectURL(g.url); gList = []; gSelId = null; gUnnamed = 0; refreshGraphs(); };
$('#gSave').onclick = () => { const g = gList.find((x) => x.id === gSelId); if (!g) return; const a = document.createElement('a'); a.href = g.url; a.download = gLabel(g).replace(/[^\w.-]+/g, '_') + '.png'; a.click(); };

// ---------------------------------------------------------------- menus + command dialogs
const V = '__vars__';
const DIALOGS = () => ({
  describe: { t: L('Mô tả dữ liệu (describe)', 'Describe data (describe)'), f: [['vl', L('Biến (để trống = tất cả)', 'Variables (blank = all)'), V]], b: (x) => `describe ${x.vl}` },
  summarize: { t: L('Thống kê tóm tắt (summarize)', 'Summary statistics (summarize)'), f: [['vl', L('Biến', 'Variables'), V], ['detail', L('Chi tiết (detail)', 'Detailed (detail)'), 'check'], ['by', L('Theo nhóm (bysort)', 'By group (bysort)'), 'var']],
    b: (x) => `${x.by ? `bysort ${x.by}: ` : ''}summarize ${x.vl}${x.detail ? ', detail' : ''}` },
  tab1: { t: L('Bảng tần suất một chiều', 'One-way frequency table'), f: [['v', L('Biến', 'Variable'), 'var'], ['m', L('Hiện missing', 'Show missing'), 'check']], b: (x) => `tabulate ${x.v}${x.m ? ', missing' : ''}` },
  tab2: { t: L('Bảng chéo hai chiều', 'Two-way table'), f: [['r', L('Biến hàng', 'Row variable'), 'var'], ['c', L('Biến cột', 'Column variable'), 'var'], ['row', L('Phần trăm hàng', 'Row percentages'), 'check'], ['col', L('Phần trăm cột', 'Column percentages'), 'check'], ['chi2', L('Kiểm định chi2', 'Chi-squared test'), 'check']],
    b: (x) => `tabulate ${x.r} ${x.c}${(x.row || x.col || x.chi2) ? ',' : ''}${x.row ? ' row' : ''}${x.col ? ' column' : ''}${x.chi2 ? ' chi2' : ''}` },
  tabstat: { t: 'tabstat', f: [['vl', L('Biến', 'Variables'), V], ['s', L('Thống kê', 'Statistics'), 'text:n mean sd min max'], ['by', L('Theo nhóm', 'By group'), 'var']],
    b: (x) => `tabstat ${x.vl}, statistics(${x.s})${x.by ? ` by(${x.by})` : ''}` },
  corr: { t: L('Tương quan (pwcorr)', 'Correlations (pwcorr)'), f: [['vl', L('Biến', 'Variables'), V], ['star', L('Đánh dấu p<0.05', 'Star p<0.05'), 'check']], b: (x) => `pwcorr ${x.vl}${x.star ? ', star(0.05) sig' : ''}` },
  ttest: { t: L('Kiểm định t hai nhóm', 'Two-group t test'), f: [['v', L('Biến kết quả', 'Outcome variable'), 'var'], ['g', L('Biến nhóm (2 giá trị)', 'Group variable (2 values)'), 'var']], b: (x) => `ttest ${x.v}, by(${x.g})` },
  reg: { t: L('Hồi quy tuyến tính (regress)', 'Linear regression (regress)'), f: [['y', L('Biến phụ thuộc', 'Dependent variable'), 'var'], ['x', L('Biến giải thích', 'Independent variables'), V], ['vce', L('Sai số chuẩn', 'Standard errors'), 'sel:|robust|cluster'], ['cl', L('Biến cluster', 'Cluster variable'), 'var']],
    b: (x) => `regress ${x.y} ${x.x}${x.vce === 'robust' ? ', vce(robust)' : x.vce === 'cluster' ? `, vce(cluster ${x.cl})` : ''}` },
  logit: { t: 'Logit', f: [['y', L('Biến phụ thuộc (0/1)', 'Dependent variable (0/1)'), 'var'], ['x', L('Biến giải thích', 'Independent variables'), V]], b: (x) => `logit ${x.y} ${x.x}` },
  count: { t: L('Mô hình biến đếm (poisson / nbreg)', 'Count models (poisson / nbreg)'), f: [['m', L('Mô hình', 'Model'), 'sel:poisson|nbreg'], ['y', L('Biến phụ thuộc (số đếm)', 'Dependent variable (count)'), 'var'], ['x', L('Biến giải thích', 'Independent variables'), V], ['irr', L('Hiện IRR', 'Report IRR'), 'check'], ['r', 'Robust', 'check']],
    b: (x) => `${x.m} ${x.y} ${x.x}${x.irr || x.r ? ',' : ''}${x.irr ? ' irr' : ''}${x.r ? ' vce(robust)' : ''}` },
  ppml: { t: L('Gravity PPML (ppmlhdfe)', 'Gravity PPML (ppmlhdfe)'), f: [['y', L('Kim ngạch thương mại', 'Trade flow'), 'var'], ['x', L('Biến giải thích', 'Independent variables'), V], ['fe', L('Hiệu ứng cố định (absorb)', 'Fixed effects (absorb)'), V], ['cl', L('Biến cluster (tùy chọn)', 'Cluster variable (optional)'), 'var']],
    b: (x) => `ppmlhdfe ${x.y} ${x.x}${x.fe ? `, absorb(${x.fe})` : ''}${x.cl ? `${x.fe ? '' : ','} vce(cluster ${x.cl})` : ''}` },
  xtur: { t: L('Kiểm định nghiệm đơn vị dữ liệu bảng (xtunitroot)', 'Panel unit-root tests (xtunitroot)'), f: [['y', L('Biến', 'Variable'), 'var'], ['m', L('Kiểm định', 'Test'), 'sel:llc|ips|ht|breitung|fisher|hadri'], ['tr', L('Có xu thế (trend)', 'Include trend'), 'check'], ['dm', L('Loại trung bình chéo (demean)', 'Remove cross-sectional means (demean)'), 'check'], ['l', L('Số trễ ADF (vd: 1 hoặc aic 4)', 'ADF lags (e.g. 1 or aic 4)'), 'text']],
    b: (x) => { const o = []; if (x.tr) o.push('trend'); if (x.dm) o.push('demean'); if (x.m === 'fisher') o.push('dfuller lags(' + (x.l || '1') + ')'); else if (x.l && x.m !== 'ht' && x.m !== 'hadri') o.push('lags(' + x.l + ')'); return `xtunitroot ${x.m} ${x.y}${o.length ? ', ' + o.join(' ') : ''}`; } },
  gmm: { t: L('GMM động (xtabond2)', 'Dynamic panel GMM (xtabond2)'), f: [['y', L('Biến phụ thuộc', 'Dependent variable'), 'var'], ['x', L('Biến giải thích (gồm L.y)', 'Regressors (including L.y)'), V], ['g', L('Biến GMM-style, vd: L.y', 'GMM-style variables, e.g. L.y'), 'text'], ['iv', L('Biến IV-style', 'IV-style variables'), 'text'], ['s', L('Ước lượng', 'Estimator'), 'sel:system|difference'], ['tw', 'Two-step + robust (Windmeijer)', 'check']],
    b: (x) => `xtabond2 ${x.y} ${x.x}, gmm(${x.g || 'L.' + x.y})${x.iv ? ' iv(' + x.iv + ')' : ''}${x.s === 'difference' ? ' noleveleq' : ''}${x.tw ? ' twostep robust' : ' robust'} small` },
  xtbin: { t: L('Logit/Probit/Poisson dữ liệu bảng', 'Panel logit/probit/Poisson'), f: [['c', L('Lệnh', 'Command'), 'sel:xtlogit|xtprobit|xtpoisson|xtnbreg'], ['y', L('Biến phụ thuộc', 'Dependent variable'), 'var'], ['x', L('Biến giải thích', 'Independent variables'), V], ['m', L('Mô hình', 'Model'), 'sel:re|fe']],
    b: (x) => `${x.c} ${x.y} ${x.x}${x.c === 'xtprobit' ? '' : ', ' + x.m}` },
  xtiv: { t: L('IV dữ liệu bảng (xtivreg)', 'Panel IV (xtivreg)'), f: [['y', L('Biến phụ thuộc', 'Dependent variable'), 'var'], ['x', L('Biến ngoại sinh', 'Exogenous variables'), V], ['d', L('Biến nội sinh', 'Endogenous variable'), 'var'], ['z', L('Biến công cụ', 'Instruments'), V], ['m', L('Mô hình', 'Model'), 'sel:fe|re|fd|be']],
    b: (x) => `xtivreg ${x.y} ${x.x} (${x.d} = ${x.z}), ${x.m}` },
  xtreg: { t: L('Hồi quy dữ liệu bảng (xtreg)', 'Panel regression (xtreg)'), f: [['y', L('Biến phụ thuộc', 'Dependent variable'), 'var'], ['x', L('Biến giải thích', 'Independent variables'), V], ['m', L('Mô hình', 'Model'), 'sel:fe|re|be'], ['r', L('Robust (cluster theo panel)', 'Robust (clustered by panel)'), 'check']],
    b: (x) => `xtreg ${x.y} ${x.x}, ${x.m}${x.r ? ' vce(robust)' : ''}` },
  iv: { t: '2SLS (ivregress)', f: [['y', L('Biến phụ thuộc', 'Dependent variable'), 'var'], ['d', L('Biến nội sinh', 'Endogenous variable'), 'var'], ['z', L('Biến công cụ', 'Instruments'), V], ['x', L('Biến ngoại sinh', 'Exogenous variables'), V], ['r', 'Robust', 'check']],
    b: (x) => `ivregress 2sls ${x.y} ${x.x} (${x.d} = ${x.z})${x.r ? ', vce(robust)' : ''}` },
  rd: { t: 'RDD (rdrobust)', f: [['y', L('Biến kết quả', 'Outcome variable'), 'var'], ['x', L('Biến chạy', 'Running variable'), 'var'], ['c', L('Ngưỡng', 'Cutoff'), 'text:0']], b: (x) => `rdrobust ${x.y} ${x.x}, c(${x.c})` },
  psm: { t: 'PSM (psmatch2)', f: [['t', L('Biến can thiệp', 'Treatment variable'), 'var'], ['x', L('Biến kiểm soát', 'Covariates'), V], ['y', L('Biến kết quả', 'Outcome variable'), 'var'], ['k', L('Số láng giềng', 'Number of neighbours'), 'text:1']],
    b: (x) => `psmatch2 ${x.t} ${x.x}, outcome(${x.y}) neighbor(${x.k}) common logit` },
  did: { t: 'DID (didregress)', f: [['y', L('Biến kết quả', 'Outcome variable'), 'var'], ['t', L('Biến can thiệp', 'Treatment variable'), 'var'], ['g', L('Nhóm', 'Group'), 'var'], ['tm', L('Thời gian', 'Time'), 'var']],
    b: (x) => `didregress (${x.y}) (${x.t}), group(${x.g}) time(${x.tm})` },
  hist: { t: 'Histogram', f: [['v', L('Biến', 'Variable'), 'var'], ['n', L('Đường phân phối chuẩn', 'Overlay normal density'), 'check'], ['by', L('Theo nhóm', 'By group'), 'var']],
    b: (x) => `histogram ${x.v}${(x.n || x.by) ? ',' : ''}${x.n ? ' normal' : ''}${x.by ? ` by(${x.by})` : ''}` },
  scatter: { t: L('Biểu đồ phân tán', 'Scatter plot'), f: [['y', L('Trục Y', 'Y axis'), 'var'], ['x', L('Trục X', 'X axis'), 'var'], ['fit', L('Thêm đường hồi quy', 'Add fitted line'), 'check']],
    b: (x) => x.fit ? `twoway (scatter ${x.y} ${x.x}) (lfit ${x.y} ${x.x})` : `scatter ${x.y} ${x.x}` },
  line: { t: L('Biểu đồ đường', 'Line plot'), f: [['y', L('Trục Y', 'Y axis'), V], ['x', L('Trục X', 'X axis'), 'var']], b: (x) => `twoway line ${x.y} ${x.x}, sort` },
  box: { t: 'Box plot', f: [['v', L('Biến', 'Variable'), 'var'], ['o', L('Theo nhóm', 'By group'), 'var']], b: (x) => `graph box ${x.v}${x.o ? `, over(${x.o})` : ''}` },
  bar: { t: L('Biểu đồ cột (trung bình)', 'Bar chart (means)'), f: [['v', L('Biến', 'Variable'), 'var'], ['o', L('Theo nhóm', 'By group'), 'var']], b: (x) => `graph bar (mean) ${x.v}${x.o ? `, over(${x.o})` : ''}` },
  gen: { t: L('Tạo biến mới (generate)', 'Create a new variable (generate)'), f: [['n', L('Tên biến mới', 'New variable name'), 'text:'], ['e', L('Biểu thức', 'Expression'), 'text:']], b: (x) => `generate ${x.n} = ${x.e}` },
  keepif: { t: L('Giữ quan sát theo điều kiện', 'Keep observations if'), f: [['e', L('Điều kiện (vd. year >= 2018)', 'Condition (e.g. year >= 2018)'), 'text:']], b: (x) => `keep if ${x.e}` },
  xtset: { t: L('Khai báo dữ liệu bảng (xtset)', 'Declare panel data (xtset)'), f: [['p', L('Biến panel', 'Panel variable'), 'var'], ['t', L('Biến thời gian', 'Time variable'), 'var']], b: (x) => `xtset ${x.p} ${x.t}` },
});
const MENUS = () => [
  ['File', [[L('Mở dữ liệu (.dta/.csv/.xlsx) từ máy…', 'Open data (.dta/.csv/.xlsx) from your computer…'), () => $('#fileUp').click()], [L('Mở thư mục làm việc…', 'Open working folder…'), mountFolder], ['-'],
    [L('Lưu dữ liệu hiện tại…', 'Save current data…'), () => { const n = prompt(T('fnPrompt'), 'data.dta'); if (n) run(`save "${n}", replace`, true, `save "${n}", replace`); }],
    [L('Tải tất cả kết quả (.zip)', 'Download all results (.zip)'), () => worker.postMessage({ type: 'zip' })], ['-'],
    [L('Do-file mới', 'New do-file'), () => { D.open('untitled' + (Date.now() % 1000) + '.do', ''); showTab('editor'); }], [L('Mở do-file…', 'Open do-file…'), () => $('#doOpen').click()]]],
  ['Edit', [[L('Xóa cửa sổ Results', 'Clear Results window'), () => { resultsEl.innerHTML = ''; }], [L('Sao chép Results', 'Copy Results'), () => navigator.clipboard.writeText(resultsEl.textContent)]]],
  ['Data', [['Describe data', 'describe'], [L('Data Editor (sửa)', 'Data Editor (edit)'), () => { $('#dEdit').checked = true; showTab('data'); }], [L('Data Browser (xem)', 'Data Browser (browse)'), () => { $('#dEdit').checked = false; showTab('data'); }], ['-'],
    [L('Tạo biến mới…', 'Create new variable…'), 'gen'], [L('Giữ quan sát theo điều kiện…', 'Keep observations if…'), 'keepif'], [L('Khai báo dữ liệu bảng (xtset)…', 'Declare panel data (xtset)…'), 'xtset'], ['-'],
    [L('Kiểm tra giá trị thiếu', 'Missing values'), () => run('misstable summarize', true, 'misstable summarize')], ['Codebook', () => run('codebook', true, 'codebook')]]],
  ['Graphics', [['Histogram…', 'hist'], [L('Biểu đồ phân tán…', 'Scatter plot…'), 'scatter'], [L('Biểu đồ đường…', 'Line plot…'), 'line'], ['Box plot…', 'box'], [L('Biểu đồ cột…', 'Bar chart…'), 'bar']]],
  ['Statistics', [[L('Thống kê tóm tắt…', 'Summary statistics…'), 'summarize'], [L('Bảng tần suất…', 'Frequency table…'), 'tab1'], [L('Bảng chéo…', 'Two-way table…'), 'tab2'], ['tabstat…', 'tabstat'], [L('Tương quan…', 'Correlations…'), 'corr'], [L('Kiểm định t…', 't test…'), 'ttest'], ['-'],
    [L('Hồi quy OLS…', 'OLS regression…'), 'reg'], ['Logit…', 'logit'], ['Poisson / NegBin…', 'count'], ['Gravity PPML (ppmlhdfe)…', 'ppml'], [L('Dữ liệu bảng (xtreg)…', 'Panel regression (xtreg)…'), 'xtreg'], [L('GMM động (xtabond2)…', 'Dynamic panel GMM (xtabond2)…'), 'gmm'], [L('Nghiệm đơn vị bảng (xtunitroot)…', 'Panel unit roots (xtunitroot)…'), 'xtur'], [L('Logit/Probit/Poisson bảng…', 'Panel logit/probit/Poisson…'), 'xtbin'], [L('IV dữ liệu bảng (xtivreg)…', 'Panel IV (xtivreg)…'), 'xtiv'], ['-'],
    ['IV / 2SLS…', 'iv'], ['RDD (rdrobust)…', 'rd'], ['PSM (psmatch2)…', 'psm'], ['DID (didregress)…', 'did']]],
  ['Help', [[L('Danh sách lệnh (help)', 'Command list (help)'), () => run('help', true, 'help')], [L('Hướng dẫn sử dụng web', 'How to use this site'), () => $('#helpDlg').showModal()]]],
];
function buildMenus() {
  const mb = $('#menubar'); mb.innerHTML = '';
  for (const [title, items] of MENUS()) {
    const mi = document.createElement('div'); mi.className = 'mi'; mi.textContent = title;
    const dd = document.createElement('div'); dd.className = 'dd';
    for (const [lab, act] of items) {
      if (lab === '-') { dd.appendChild(document.createElement('hr')); continue; }
      const it = document.createElement('div'); it.textContent = lab;
      it.onclick = () => {
        if (typeof act === 'function') act();
        else if (DIALOGS()[act]) openDialog(act);
        else { showTab('results'); run(act, true, act); }
      };
      dd.appendChild(it);
    }
    mi.appendChild(dd); mb.appendChild(mi);
  }
}
function openDialog(key) {
  const spec = DIALOGS()[key];
  $('#cdTitle').textContent = spec.t;
  const body = $('#cdBody'); body.innerHTML = '';
  const get = {};
  for (const [id, lab, type] of spec.f) {
    const l = document.createElement('label'); l.textContent = lab; body.appendChild(l);
    let el;
    if (type === V || type === 'var') {
      el = document.createElement('select'); if (type === V) el.multiple = true;
      if (type === 'var') el.innerHTML = '<option value=""></option>';
      for (const v of state.vars) { const o = document.createElement('option'); o.value = v.name; o.textContent = v.label ? `${v.name} — ${v.label}` : v.name; el.appendChild(o); }
      get[id] = () => [...el.selectedOptions].map((o) => o.value).filter(Boolean).join(' ');
    } else if (type === 'check') {
      el = document.createElement('input'); el.type = 'checkbox'; l.prepend(el); get[id] = () => el.checked;
      el.onchange = () => preview(); continue;
    } else if (type.startsWith('sel:')) {
      el = document.createElement('select');
      for (const o of type.slice(4).split('|')) { const op = document.createElement('option'); op.value = o; op.textContent = o || T('dflt'); el.appendChild(op); }
      get[id] = () => el.value;
    } else {
      el = document.createElement('input'); el.type = 'text'; el.value = type.split(':')[1] || ''; get[id] = () => el.value.trim();
    }
    el.oninput = el.onchange = () => preview();
    body.appendChild(el);
  }
  function build() { const x = {}; for (const k in get) x[k] = get[k](); return spec.b(x).replace(/\s+/g, ' ').trim(); }
  function preview() { $('#cdPrev').textContent = '. ' + build(); }
  preview();
  $('#cdOk').onclick = () => { const c = build(); $('#cmdDlg').close(); showTab('results'); run(c, true, c); };
  $('#cdCancel').onclick = () => $('#cmdDlg').close();
  $('#cmdDlg').showModal();
}

// ---------------------------------------------------------------- misc
$('#btnStop').onclick = () => {
  if (!busy) return;
  worker.terminate(); busy = false; ready = false;
  append('err', T('brk'));
  startWorker();
};
$('#btnHelp').onclick = (e) => { e.preventDefault(); $('#helpDlg').showModal(); };

// ---------------------------------------------------------------- language (VI / EN)
// examples = {vi: [...], en: [...]}: the example do-files shipped for each language
let examples = { vi: [], en: [] }, welcomeOnly = false;
const exDir = () => (I18N.lang === 'en' && examples.en.length ? '/examples/do_en/' : '/examples/do/');
function fillExamples() {
  const sel = $('#exSel'); sel.length = 1;
  const list = I18N.lang === 'en' && examples.en.length ? examples.en : examples.vi;
  for (const f of list) { const o = document.createElement('option'); o.value = f; o.textContent = f; sel.appendChild(o); }
}
function welcome() {
  append('txt', T('welcome')); append('err', T('welcomeWarn')); append('txt', T('welcomeHint'));
  welcomeOnly = true;
}
window.addEventListener('langchange', () => {
  buildMenus(); fillExamples(); renderFiles(); setStatus(...lastStatus);
  if ($('#tab-data').classList.contains('active')) requestData();
  if (worker && ready) worker.postMessage({ type: 'lang', lang: I18N.lang });
  if (welcomeOnly) { resultsEl.innerHTML = ''; welcome(); }
});
buildMenus();
startWorker();
