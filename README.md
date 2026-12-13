# Stata Web

**[English](#english) · [Tiếng Việt](#tiếng-việt)** — giao diện có hai ngôn ngữ, đổi bằng nút **VI / EN** (hoặc `?lang=en` / `?lang=vi` trên URL).

> Stata® là nhãn hiệu đã đăng ký của StataCorp LLC. Stata Web là dự án giáo dục độc lập, không liên kết với và không được StataCorp bảo trợ.
> Stata® is a registered trademark of StataCorp LLC. Stata Web is an independent educational project, not affiliated with or endorsed by StataCorp.

## English

Stata Web runs Stata-style do-files entirely in the browser (Python/Pyodide), for teaching and research: data management, descriptive statistics, regression, panel data, time series, DSGE models (dsge, dsgenl, Bayesian estimation with bayes: dsge), and causal inference (RCT, IV, DID, matching, RDD, SCM).

**Try it:** https://buiducthinh4869.github.io/stata-web/?lang=en

- Open a folder on your computer (Chrome/Edge) so `use`, `save`, `graph export`, `esttab using`, `outreg2`, `log using` read and write it directly; in other browsers, drag files in and download results.
- Your data never leave your computer.
- Large files (e.g. CEPII BACI): files over 32 MB are read straight from disk when needed instead of being copied into the browser's memory; `import delimited` and `use` read them block by block. Load only what you need with `use varlist if exp using file.dta` (the `if` is applied while reading). Everything in memory is stored as double, so a year of BACI (~10 million rows) needs about 0.5 GB, and the browser allows about 2–4 GB in total.
- Eight example do-files in English (`examples/do_en`) and Vietnamese (`examples/do`), all using real data downloaded directly from GitHub. Type `help` for the list of supported commands.

**Important:** Stata Web is an emulator for teaching and research and is not a substitute for Stata. All results are for reference only; users are responsible for checking them in Stata before using them in research, theses or publications. Stata Web accepts no liability for how results are used.

## Tiếng Việt

Mô phỏng cú pháp Stata chạy hoàn toàn trong trình duyệt (Python/Pyodide), phục vụ giảng dạy và nghiên cứu, gồm các phương pháp suy diễn nhân quả: RCT, IV, DID (TWFE, didregress, csdid, sdid), matching (psmatch2, teffects psmatch, teffects nnmatch với khoảng cách Mahalanobis/ematch/biasadj, kmatch), RDD (rdrobust, rdplot, rddensity), SCM (synth2); cùng mô hình DSGE tuyến tính và phi tuyến (dsge, dsgenl, vce(robust), estat policy/transition/stable/steady/covariance, irf, predict dynamic(), ước lượng Bayes bằng bayes: dsge với bayesstats, bayesgraph, bayesirf).
Ngoài ra có các mô hình phi tuyến poisson, nbreg, ppmlhdfe, tobit, ologit/oprobit, mlogit và các lệnh dữ liệu decode, split, tsfill, fillin, contract, winsor2.

**Chuỗi thời gian:** dfuller, pperron, kpss, zandrews, arima, arch/garch/egarch/tarch, var, svar, irf, vecrank, vec, ardl (bounds test PSS/Kripfganz–Schneider).
**Dữ liệu bảng nâng cao:** xtabond2, xtabond, xtdpdsys (GMM, Hansen/Sargan, AR(1)/AR(2), Windmeijer), xtunitroot (llc, ips, ht, breitung, fisher, hadri), xtcointtest kao, xtlogit/xtprobit/xtpoisson/xtnbreg (fe/re), xtivreg (fe/fd/be/re), xthtaylor, xtmg, xtpmg, xthreg, xtqreg, qregpd, xtgls, xtpcse, xtscc, xttest0, xttest3, xtserial, xtcsd.

**Dùng ngay:** https://buiducthinh4869.github.io/stata-web/

- Mở một thư mục trên máy (Chrome/Edge) để `use`, `save`, `graph export`, `esttab using`, `outreg2`, `log using` đọc/ghi trực tiếp.
- Trình duyệt khác: kéo thả file lên, tải kết quả về (từng file hoặc .zip).
- Dữ liệu không rời khỏi máy người dùng.
- Dữ liệu lớn (ví dụ CEPII BACI): file trên 32 MB được đọc thẳng từ ổ đĩa khi cần, không chép vào bộ nhớ của trình duyệt; `import delimited` và `use` đọc từng khối. Chỉ nạp phần cần dùng bằng `use danh_sách_biến if điều_kiện using file.dta` (điều kiện `if` được áp dụng ngay khi đọc). Dữ liệu trong bộ nhớ lưu dạng double, nên một năm BACI (khoảng 10 triệu dòng) cần khoảng 0,5 GB, trong khi trình duyệt chỉ cho dùng khoảng 2–4 GB.

## Lưu ý quan trọng

Lưu ý: Stata Web chỉ là công cụ mô phỏng Stata phục vụ học tập, không thay thế được phần mềm Stata. Mọi kết quả chỉ mang tính tham khảo; người dùng tự chịu trách nhiệm kiểm tra lại bằng Stata trước khi đưa vào nghiên cứu, luận văn hay công bố. Stata Web không chịu trách nhiệm về việc sử dụng kết quả.

## Do-file mẫu
Tám do-file trong `examples/do` (bản tiếng Anh tương ứng trong `examples/do_en`), đều dùng dữ liệu thật tải trực tiếp từ GitHub (không cần mô phỏng hay tải file lên):

| File | Nội dung | Dữ liệu |
|---|---|---|
| `1_Stata_co_ban_auto.do` | Các lệnh Stata cơ bản | auto.dta |
| `2_RCT_Thornton2008_HIV.do` | RCT: cân bằng, ATE, dose-response, randomization inference | Thornton (2008, AER) |
| `3_DID_Castle_Doctrine.do` | DiD 2x2, TWFE, event study, Callaway–Sant'Anna | Cheng & Hoekstra (2013, JHR) |
| `4_IV_Card1995.do` | IV/2SLS, giai đoạn 1, Wald, kiểm định sau IV | Card (1995) |
| `5_RDD_Senate.do` | RDD: rdplot, rdrobust, băng thông, rddensity, placebo | Lee (2008); Cattaneo et al. (2015) |
| `6_SCM_California_Prop99.do` | SCM: synth2, placebo không gian/thời gian, leave-one-out | Abadie et al. (2010, JASA) |
| `7_Matching_LaLonde_PSM_MDM_DiD.do` | PSM, kernel, IPW, DR, Mahalanobis, matching + DiD | LaLonde (1986); Dehejia & Wahba (1999) |
| `8_DSGE_NewKeynesian_RBC.do` | DSGE: New Keynesian tuyến tính (dsge), RBC phi tuyến (dsgenl), ma trận chính sách, trạng thái dừng, IRF, kịch bản giả định, sai số chuẩn robust, dự báo động, ước lượng Bayes | usmacro2 (FRED); Stata [DSGE] Intro 3e |

## Giới hạn
- Hỗ trợ khoảng 210 lệnh có trong bộ do-file mẫu (thư mục `examples/do`), không phải toàn bộ Stata.
- Bộ sinh số ngẫu nhiên khác Stata: dữ liệu mô phỏng bằng `rnormal`/`runiform` cho kết quả gần nhưng không trùng từng chữ số.
- `teffects psmatch`: sai số chuẩn theo Abadie–Imbens (2006), chưa hiệu chỉnh cho propensity score ước lượng (AI 2016).
- `teffects nnmatch`: đã đối chiếu với output của Stata trên cattaneo2 (hệ số và sai số chuẩn AI robust khớp đến mọi chữ số với ví dụ trong manual và Stata blog, kể cả ematch và biasadj); chưa có `osample()`, `generate()`, `dtolerance()`.
- `kmatch`: băng thông theo quy tắc pair-matching, sai số chuẩn coi trọng số là cố định.
- `ppmlhdfe`: chưa hỗ trợ `d()`/`predict`; `margins` chưa hỗ trợ sau poisson, nbreg, tobit, ologit, mlogit.
- `synth2`: tối ưu hóa V bằng Nelder–Mead; trọng số có thể lệch nhẹ so với Stata.

- `xtabond2` với difference GMM in ra Wald chi2 đúng thay vì `chi2(0) = .` như bản gốc; `xtdpdsys` one-step không robust có thể lệch nhẹ sai số chuẩn so với `xtdpd`.
- `xtunitroot breitung, robust` chưa hỗ trợ; `xtcointtest` mới có `kao` (pedroni/westerlund của Stata nằm trong thư viện Mata biên dịch).
- `xthreg`: thuật toán theo Hansen (1999) (bản gốc là thư viện Mata biên dịch) nên lưới ngưỡng/bootstrap có thể lệch nhẹ; `qregpd` chưa có `optimize(mcmc)`; `xtmg, robust` chưa hỗ trợ; RE logit/probit dùng Gauss–Hermite thích nghi 12 điểm.

## Phát triển
- Engine: `py/stata/` (thông dịch do-file, quản lý dữ liệu, ước lượng, đồ thị). `py/rdpkg/`: phần tính toán của gói rdrobust/rddensity (GPL-3.0, Calonico, Cattaneo, Farrell, Titiunik; Cattaneo, Jansson, Ma).
- Chạy thử một do-file trên máy: `python3 tests/run_do.py examples/do/5_RDD_Senate.do /tmp/work`
- Sau khi sửa engine hoặc do-file mẫu: `python3 tools_build.py` để tạo lại `py.zip` và `examples/manifest.json`.
- Song ngữ: chữ giao diện nằm trong `i18n.js` (mỗi khóa có bản [vi, en]); thông báo của engine dùng `stata.i18n.tr(vi, en)`.
