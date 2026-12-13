/* Language support (Vietnamese / English) for Stata Web.
   Static HTML uses data-i18n (text), data-i18n-html, data-i18n-title, data-i18n-ph (placeholder).
   Scripts use I18N.t(key, ...args) or I18N.L(vi, en). Choice: ?lang=en|vi > saved choice > browser language. */
(function () {
  const KEY = 'statweb_lang';
  function detect() {
    const q = new URLSearchParams(location.search).get('lang');
    if (q === 'en' || q === 'vi') return q;
    try { const s = localStorage.getItem(KEY); if (s === 'en' || s === 'vi') return s; } catch (e) { /* storage blocked */ }
    return (navigator.language || '').toLowerCase().startsWith('vi') ? 'vi' : 'en';
  }

  // key: [Vietnamese, English]. {0}, {1} … are filled from arguments.
  const S = {
    title: ['Stata Web — mô phỏng cú pháp Stata cho giảng dạy và nghiên cứu', 'Stata Web — a Stata syntax emulator for teaching and research'],
    edTitle: ['Do-file Editor — Stata Web', 'Do-file Editor — Stata Web'],
    sub: ['mô phỏng cú pháp Stata trong trình duyệt', 'Stata syntax emulator in your browser'],
    mount: ['📁 Mở thư mục làm việc', '📁 Open working folder'],
    mountT: ['Chọn một thư mục trên máy làm thư mục làm việc (Chrome/Edge)', 'Choose a folder on your computer as the working directory (Chrome/Edge)'],
    upload: ['⬆ Tải file lên', '⬆ Upload files'],
    uploadT: ['Tải file .dta / .csv / .xlsx / .do từ máy lên', 'Upload .dta / .csv / .xlsx / .do files from your computer'],
    zip: ['⬇ Tải tất cả (.zip)', '⬇ Download all (.zip)'],
    zipT: ['Tải toàn bộ file kết quả về máy', 'Download every output file'],
    examples: ['— Do-file mẫu —', '— Example do-files —'],
    stop: ['■ Dừng', '■ Stop'],
    stopT: ['Dừng lệnh đang chạy (khởi động lại engine)', 'Stop the running command (restarts the engine)'],
    help: ['Hướng dẫn', 'Guide'],
    langT: ['Ngôn ngữ / Language', 'Language / Ngôn ngữ'],
    openDo: ['Mở .do', 'Open .do'],
    newDo: ['Mới', 'New'],
    save: ['Lưu (Ctrl+S)', 'Save (Ctrl+S)'],
    runAll: ['▶ Chạy tất cả (Ctrl+D)', '▶ Run all (Ctrl+D)'],
    runSel: ['▶ Chạy phần chọn (Ctrl+Shift+D)', '▶ Run selection (Ctrl+Shift+D)'],
    pop: ['⧉ Cửa sổ riêng', '⧉ Pop out'],
    popT: ['Mở Do-file Editor thành cửa sổ riêng', 'Open the Do-file Editor in its own window'],
    edPh: ['* Viết do-file ở đây, hoặc chọn một do-file mẫu ở thanh trên', '* Write your do-file here, or pick an example do-file from the top bar'],
    edPh2: ['* Viết do-file ở đây', '* Write your do-file here'],
    refresh: ['Làm mới', 'Refresh'],
    editMode: ['Chế độ sửa (Data Editor)', 'Edit mode (Data Editor)'],
    editHint: ['Sửa ô → tự sinh lệnh <code>replace … in #</code> như Stata', 'Editing a cell issues <code>replace … in #</code>, as in Stata'],
    gGrid: ['⊞ Xem tất cả', '⊞ Show all'],
    gGridT: ['Hiện tất cả đồ thị cùng lúc', 'Show every graph at once'],
    gSave: ['⬇ Lưu PNG', '⬇ Save PNG'],
    gClear: ['Đóng tất cả', 'Close all'],
    gClearT: ['Đóng tất cả đồ thị', 'Close every graph'],
    gHint: ['Mỗi đồ thị mở một thẻ con; dùng <code>name(g1)</code> để ghi đè đúng thẻ đó như Stata.', 'Each graph opens in its own sub-tab; use <code>name(g1)</code> to overwrite that tab, as in Stata.'],
    cmdPh: ['Gõ lệnh Stata rồi Enter (↑/↓ để gọi lại lệnh cũ)', 'Type a command and press Enter (↑/↓ recalls earlier commands)'],
    booting: ['Đang khởi động…', 'Starting…'],
    varFilter: ['Lọc biến…', 'Filter variables…'],
    pickVar: ['Chọn một biến', 'Select a variable'],
    ok: ['OK (chạy)', 'OK (run)'],
    cancel: ['Hủy', 'Cancel'],
    close: ['Đóng', 'Close'],
    drop: ['Thả file vào đây để tải lên thư mục làm việc', 'Drop files here to upload them to the working folder'],
    disclaimer: ['⚠ Lưu ý: Stata Web chỉ là công cụ mô phỏng phục vụ giảng dạy và nghiên cứu, không thay thế được phần mềm Stata. Mọi kết quả chỉ mang tính tham khảo; người dùng tự chịu trách nhiệm kiểm tra lại bằng Stata trước khi đưa vào nghiên cứu, luận văn hay công bố. Stata Web không chịu trách nhiệm về việc sử dụng kết quả. Stata® là nhãn hiệu đã đăng ký của StataCorp LLC; Stata Web là dự án giáo dục độc lập, không liên kết với và không được StataCorp bảo trợ.',
      '⚠ Note: Stata Web is an emulator for teaching and research and is not a substitute for Stata. All results are for reference only; users are responsible for checking them in Stata before using them in research, theses or publications. Stata Web accepts no liability for how results are used. Stata® is a registered trademark of StataCorp LLC; Stata Web is an independent educational project, not affiliated with or endorsed by StataCorp.'],
    helpTitle: ['Hướng dẫn nhanh', 'Quick guide'],
    helpBody: [
      `<li><b>Mở thư mục làm việc</b> (Chrome/Edge): chọn thư mục trên máy. Các lệnh <code>use</code>, <code>save</code>, <code>graph export</code>, <code>esttab using</code>, <code>outreg2</code>, <code>log using</code> đọc/ghi thẳng vào thư mục đó.</li>
<li>Trình duyệt khác: kéo thả file vào trang hoặc dùng <b>Tải file lên</b>; tải kết quả bằng nút ⬇ trong Files hoặc <b>Tải tất cả</b>.</li>
<li>Đường dẫn Windows trong do-file (vd. <code>D:\\...\\data.dta</code>) tự quy về file cùng tên trong thư mục làm việc.</li>
<li>Dữ liệu chỉ xử lý trong trình duyệt của bạn, không gửi đi đâu.</li>
<li>Gõ <code>help</code> để xem danh sách lệnh được hỗ trợ: quản lý dữ liệu, thống kê mô tả, hồi quy, dữ liệu bảng, chuỗi thời gian, suy diễn nhân quả (IV, DID, PSM, RDD, SCM), bảng kết quả và đồ thị.</li>
<li>Số ngẫu nhiên (<code>rnormal</code>, <code>runiform</code>) không trùng chuỗi của Stata, nên dữ liệu mô phỏng cho kết quả gần nhưng không giống hệt Stata.</li>
<li>Đổi ngôn ngữ giao diện bằng nút <b>VI / EN</b> ở góc trên.</li>`,
      `<li><b>Open working folder</b> (Chrome/Edge): pick a folder on your computer. <code>use</code>, <code>save</code>, <code>graph export</code>, <code>esttab using</code>, <code>outreg2</code> and <code>log using</code> read and write that folder directly.</li>
<li>Other browsers: drag files onto the page or use <b>Upload files</b>; download results with the ⬇ button in Files or <b>Download all</b>.</li>
<li>Windows paths in a do-file (e.g. <code>D:\\...\\data.dta</code>) resolve to the file of the same name in the working folder.</li>
<li>Your data is processed only in your browser and is never sent anywhere.</li>
<li>Type <code>help</code> for the list of supported commands: data management, descriptive statistics, regression, panel data, time series, causal inference (IV, DID, PSM, RDD, SCM), output tables and graphs.</li>
<li>Random numbers (<code>rnormal</code>, <code>runiform</code>) do not follow Stata's sequence, so simulated data give close but not identical results.</li>
<li>Switch the interface language with the <b>VI / EN</b> button at the top.</li>`],
    // status line and messages from app.js / worker.js
    st_loadPy: ['Đang tải Python (Pyodide)…', 'Loading Python (Pyodide)…'],
    st_loadPkgs: ['Đang tải numpy, scipy, pandas, matplotlib…', 'Loading numpy, scipy, pandas, matplotlib…'],
    st_loadEngine: ['Đang cài engine…', 'Installing the engine…'],
    st_loadXlsx: ['Đang tải openpyxl cho Excel…', 'Loading openpyxl for Excel…'],
    st_loadSympy: ['Đang tải sympy cho rddensity…', 'Loading sympy for rddensity…'],
    ready: ['Sẵn sàng', 'Ready'],
    saved: ['Đã lưu {0}', 'Saved {0}'],
    done: ['Xong ({0}s)', 'Done ({0}s)'],
    failed: ['Dừng với lỗi r({0})', 'Stopped with error r({0})'],
    notReady: ['Engine chưa sẵn sàng…', 'Engine is not ready yet…'],
    busy: ['Đang chạy lệnh khác…', 'Another command is running…'],
    running: ['Đang chạy…', 'Running…'],
    welcome: ['Stata Web — mô phỏng cú pháp Stata trong trình duyệt, phục vụ giảng dạy và nghiên cứu\n\n',
      'Stata Web — a browser-based emulator of Stata syntax for teaching and research\n\n'],
    welcomeWarn: ['LƯU Ý: Đây chỉ là web mô phỏng, không thay thế được Stata. Mọi kết quả chỉ mang tính tham khảo;\nweb không chịu trách nhiệm nếu người dùng đưa kết quả vào nghiên cứu của mình. Hãy kiểm tra lại bằng Stata.\n\n',
      'NOTE: This site is only an emulator and is not a substitute for Stata. All results are for reference only;\nthe site accepts no liability if you use them in your research. Please verify them in Stata.\n\n'],
    welcomeHint: ['Gõ lệnh vào ô Command, dùng menu phía trên, hoặc mở một do-file mẫu.\nGõ  help  để xem danh sách lệnh. Đổi ngôn ngữ bằng nút VI / EN.\n\n',
      'Type commands in the Command box, use the menus above, or open an example do-file.\nType  help  for the list of commands. Switch language with the VI / EN button.\n\n'],
    graphShown: ['(đồ thị "{0}" hiển thị ở thẻ Graph)\n', '(graph "{0}" is shown in the Graph tab)\n'],
    cwd: ['\n(thư mục làm việc: {0})\n', '\n(working folder: {0})\n'],
    reviewT: ['Bấm: đưa vào ô Command · Bấm đúp: chạy lại', 'Click: copy to the Command box · Double-click: run again'],
    varT: ['Bấm đúp để chèn tên biến vào ô Command', 'Double-click to insert the variable name into the Command box'],
    fileT: ['{0} ({1} KB) — bấm để mở', '{0} ({1} KB) — click to open'],
    dl: ['Tải về máy', 'Download'],
    noFiles: ['(trống — tải file lên hoặc mở thư mục)', '(empty — upload files or open a folder)'],
    uploaded: ['(đã tải lên {0})\n', '(uploaded {0})\n'],
    uploadedBig: ['(đã mở {0}, {1} MB: file lớn được đọc trực tiếp từ máy, không chép vào bộ nhớ)\n', '(opened {0}, {1} MB: large file read directly from your computer, not copied into memory)\n'],
    bigInFolder: ['({0} file lớn (> 32 MB) được đọc trực tiếp từ ổ đĩa khi cần, không chép vào bộ nhớ)\n', '({0} large file(s) (> 32 MB) are read from disk when needed, not copied into memory)\n'],
    noDirPicker: ['Trình duyệt này chưa hỗ trợ mở thư mục. Hãy dùng Chrome hoặc Edge, hoặc dùng "Tải file lên".', 'This browser cannot open folders. Use Chrome or Edge, or use "Upload files".'],
    obsRange: [' Quan sát {0}–{1} / {2} ', ' Observations {0}–{1} of {2} '],
    noData: [' (chưa có dữ liệu) ', ' (no data in memory) '],
    mustNum: ['Giá trị phải là số', 'The value must be numeric'],
    dflt: ['(mặc định)', '(default)'],
    fnPrompt: ['Tên file (.dta):', 'File name (.dta):'],
    brk: ['\n--Break--\n(Đã dừng. Engine được khởi động lại; dữ liệu trong bộ nhớ đã bị xóa.)\n', '\n--Break--\n(Stopped. The engine was restarted and the data in memory were cleared.)\n'],
    newDoT: ['Do-file mới', 'New do-file'],
  };

  const I = {
    lang: detect(),
    t(k, ...a) {
      const e = S[k]; if (!e) return k;
      return (I.lang === 'en' ? e[1] : e[0]).replace(/\{(\d)\}/g, (_, n) => a[+n] ?? '');
    },
    L(vi, en) { return I.lang === 'en' ? en : vi; },
    apply(root) {
      root = root || document;
      document.documentElement.lang = I.lang;
      root.querySelectorAll('[data-i18n]').forEach((el) => { el.textContent = I.t(el.dataset.i18n); });
      root.querySelectorAll('[data-i18n-html]').forEach((el) => { el.innerHTML = I.t(el.dataset.i18nHtml); });
      root.querySelectorAll('[data-i18n-title]').forEach((el) => { el.title = I.t(el.dataset.i18nTitle); });
      root.querySelectorAll('[data-i18n-ph]').forEach((el) => { el.placeholder = I.t(el.dataset.i18nPh); });
      root.querySelectorAll('[data-lang]').forEach((b) => b.classList.toggle('on', b.dataset.lang === I.lang));
      const tt = document.querySelector('title[data-i18n-doc]');
      if (tt) document.title = I.t(tt.dataset.i18nDoc);
    },
    set(lang, fromOtherWindow) {
      if (lang !== 'en' && lang !== 'vi') return;
      const changed = lang !== I.lang;
      I.lang = lang;
      if (!fromOtherWindow) { try { localStorage.setItem(KEY, lang); } catch (e) { /* ignore */ } }
      I.apply();
      if (changed) window.dispatchEvent(new CustomEvent('langchange', { detail: lang }));
    },
  };
  // keep the pop-out editor and the main window in step
  window.addEventListener('storage', (e) => { if (e.key === KEY && e.newValue) I.set(e.newValue, true); });
  document.addEventListener('click', (e) => { const b = e.target.closest('[data-lang]'); if (b) I.set(b.dataset.lang); });
  window.I18N = I;
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', () => I.apply()); else I.apply();
})();
