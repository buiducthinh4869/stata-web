* ==============================================================================
* DO-FILE 8: MÔ HÌNH DSGE (dsge VÀ dsgenl)
* Nguồn: Stata Blog, Schenck (2017) "Estimating the parameters of DSGE models";
*        sách hướng dẫn Stata [DSGE] Intro 3e "Nonlinear New Classical model"
*        (King & Rebelo 1999).
* Dữ liệu: usmacro2.dta (dữ liệu quý của Mỹ từ FRED, 1955q1-2015q4), tải trực
*          tiếp từ GitHub. Các biến chính:
*            p = lạm phát (tăng trưởng chỉ số giảm phát GDP), r = lãi suất quỹ liên bang,
*            y = tăng trưởng GDP thực.
* Nội dung:
*   Phần A. Mô hình New Keynesian tuyến tính (dsge)
*     1. Dữ liệu           3. Ma trận chính sách, ma trận chuyển trạng thái, tính ổn định
*     2. Ước lượng         4. Hàm phản ứng xung với cú sốc chính sách tiền tệ
*   Phần B. Mô hình chu kỳ kinh doanh thực (RBC) phi tuyến (dsgenl)
*     5. Hiệu chỉnh tham số bằng ràng buộc, ước lượng
*     6. Trạng thái dừng, hiệp phương sai theo mô hình, ma trận chính sách
*     7. Hàm phản ứng xung với cú sốc năng suất
*     8. Kịch bản giả định: năng suất bền vững hơn (from() + solve)
* Lưu ý: biến trong DSGE là độ lệch so với trạng thái dừng, nên dsge và dsgenl
*        tự trừ trung bình của các biến quan sát trước khi ước lượng.
* ==============================================================================
clear all
global url "https://raw.githubusercontent.com/JamelSaadaoui/EconMacroBlog/main/Estimating%20a%20nonlinear%20DSGE%20model%20with%20Stata"

* ------------------------------------------------------------------------------
* 1. DỮ LIỆU
* ------------------------------------------------------------------------------
use "$url/usmacro2.dta", clear
tsset dateq
describe y p r
summarize y p r

* ==============================================================================
* PHẦN A. MÔ HÌNH NEW KEYNESIAN TUYẾN TÍNH
*   x(t) = E x(t+1) - (r(t) - E p(t+1) - z(t))    cầu (chênh lệch sản lượng x, không quan sát)
*   p(t) = beta E p(t+1) + kappa x(t)              đường Phillips (định giá)
*   r(t) = (1/beta) p(t) + u(t)                     ngân hàng trung ương (quy tắc Taylor)
*   z(t+1) = rhoz z(t) + e.z(t+1)                   lãi suất tự nhiên
*   u(t+1) = rhou u(t) + e.u(t+1)                   cú sốc chính sách tiền tệ
* Quy tắc: mỗi phương trình trong ngoặc tròn, tham số trong ngoặc nhọn, E(F.x) là
* kỳ vọng của x ở kỳ sau; phương trình trạng thái viết cho F.biến_trạng_thái.
* ==============================================================================

* ------------------------------------------------------------------------------
* 2. ƯỚC LƯỢNG (hợp lý cực đại, bộ lọc Kalman)
* Có hai cú sốc nên được dùng tối đa hai biến điều khiển quan sát: p và r.
* ------------------------------------------------------------------------------
dsge (x = E(F.x) - (r - E(F.p) - z), unobserved) ///
     (p = {beta}*E(F.p) + {kappa}*x)             ///
     (r = 1/{beta}*p + u)                        ///
     (F.z = {rhoz}*z, state)                     ///
     (F.u = {rhou}*u, state)
* kappa > 0: giữ nguyên lạm phát kỳ vọng, chênh lệch sản lượng cao hơn 1 điểm làm
* lạm phát tăng khoảng 0,17 điểm. 1/beta ≈ 1,9: ngân hàng trung ương tăng lãi suất
* khoảng gấp đôi mức tăng của lạm phát.
display "Phản ứng của lãi suất với lạm phát (1/beta) = " 1/_b[beta]
estimates store nk

* ------------------------------------------------------------------------------
* 3. MA TRẬN CHÍNH SÁCH, MA TRẬN CHUYỂN TRẠNG THÁI, TÍNH ỔN ĐỊNH
* Nghiệm của mô hình: biến điều khiển = G * trạng thái;
*                     trạng thái(t+1) = H * trạng thái(t) + cú sốc
* ------------------------------------------------------------------------------
estat policy        // ma trận G: tác động của từng trạng thái lên từng biến điều khiển
estat transition    // ma trận H: trạng thái thay đổi theo thời gian thế nào
estat stable        // ổn định theo đường yên ngựa (điều kiện Blanchard-Kahn)

* ------------------------------------------------------------------------------
* 4. HÀM PHẢN ỨNG XUNG: lãi suất tăng bất ngờ (cú sốc u)
* Xung là một cú sốc bằng một độ lệch chuẩn.
* ------------------------------------------------------------------------------
irf set dsgeirf, replace
irf create model1, replace
irf graph irf, impulse(u) response(x p r u) byopts(yrescale)
irf table irf, impulse(u) response(x p r)
* Lãi suất tăng, lạm phát và chênh lệch sản lượng giảm, rồi tất cả trở về trạng
* thái dừng với tốc độ do rhou quyết định.

* Dự báo một bước của các biến quan sát
predict p_hat r_hat
twoway (line p dateq) (line p_hat dateq, lpattern(dash)), ///
       legend(order(1 "Lạm phát" 2 "Dự báo một bước")) ///
       title("Lạm phát và dự báo một bước từ DSGE") xtitle("") ytitle("Phần trăm")

* ==============================================================================
* PHẦN B. MÔ HÌNH CHU KỲ KINH DOANH THỰC PHI TUYẾN (dsgenl)
*   1/c(t)   = beta E[(1/c(t+1)) (1 + r(t+1) - delta)]   phương trình Euler tiêu dùng
*   chi h(t) = w(t)/c(t)                                 cung lao động
*   y(t) = c(t) + i(t)                                   ràng buộc nguồn lực
*   y(t) = z(t) k(t)^alpha h(t)^(1-alpha)                hàm sản xuất
*   r(t) = alpha y(t)/k(t);   w(t) = (1-alpha) y(t)/h(t)  cầu vốn và cầu lao động
*   k(t+1) = i(t) + (1-delta) k(t)                       tích lũy vốn
*   ln z(t+1) = rho ln z(t) + e(t+1)                     năng suất
* dsgenl tìm trạng thái dừng rồi tuyến tính hóa log quanh trạng thái đó.
* ==============================================================================

* ------------------------------------------------------------------------------
* 5. HIỆU CHỈNH + ƯỚC LƯỢNG
* Cố định alpha, beta, delta, chi ở giá trị chuẩn (King & Rebelo 1999) và ước
* lượng độ bền rho cùng độ lớn cú sốc từ tăng trưởng sản lượng y.
* ------------------------------------------------------------------------------
constraint 1 _b[alpha] = 0.33
constraint 2 _b[beta]  = 0.99
constraint 3 _b[delta] = 0.025
constraint 4 _b[chi]   = 2
dsgenl (1/c = {beta}*(1/F.c)*(1+F.r-{delta}))  ///
       ({chi}*h = w/c)                         ///
       (y   = c + i)                           ///
       (y   = z*k^{alpha}*h^(1-{alpha}))       ///
       (r   = {alpha}*y/k)                     ///
       (w   = (1-{alpha})*y/h)                 ///
       (F.k = i + (1-{delta})*k)               ///
       (ln(F.z) = {rho}*ln(z))                 ///
       , observed(y) unobserved(c i r w h) exostate(z) endostate(k) constraint(1/4)
estimates store rbc

* ------------------------------------------------------------------------------
* 6. TRẠNG THÁI DỪNG, HIỆP PHƯƠNG SAI, MA TRẬN CHÍNH SÁCH
* Sai số chuẩn của trạng thái dừng để trống: trạng thái dừng chỉ phụ thuộc vào các
* tham số đã cố định (bị ràng buộc).
* ------------------------------------------------------------------------------
estat steady
estat covariance
estat policy
estat transition
* Độ biến động của đầu tư so với sản lượng theo mô hình
* (r(b) chứa var(i), cov(i,y), var(y))
estat covariance i y
matrix B = r(b)
display "sd(i)/sd(y) = " sqrt(B[1,1]/B[1,3])

* ------------------------------------------------------------------------------
* 7. HÀM PHẢN ỨNG XUNG VỚI CÚ SỐC NĂNG SUẤT
* ------------------------------------------------------------------------------
irf set rbcirf, replace
irf create est, step(20) replace
irf graph irf, impulse(z) response(y c i h w z) byopts(yrescale)

* ------------------------------------------------------------------------------
* 8. KỊCH BẢN GIẢ ĐỊNH: rho = 0,6 thay cho giá trị ước lượng (khoảng 0,31)
* from() đưa vào bộ tham số, solve giải mô hình mà không ước lượng.
* ------------------------------------------------------------------------------
matrix b = e(b)
matrix b[1,5] = 0.6
dsgenl (1/c = {beta}*(1/F.c)*(1+F.r-{delta}))  ///
       ({chi}*h = w/c)                         ///
       (y   = c + i)                           ///
       (y   = z*k^{alpha}*h^(1-{alpha}))       ///
       (r   = {alpha}*y/k)                     ///
       (w   = (1-{alpha})*y/h)                 ///
       (F.k = i + (1-{delta})*k)               ///
       (ln(F.z) = {rho}*ln(z))                 ///
       , observed(y) unobserved(c i r w h) exostate(z) endostate(k) from(b) solve noidencheck
irf create alt, step(20) replace
irf ograph (est z y irf) (alt z y irf), title("Phản ứng của sản lượng với cú sốc năng suất")

* ------------------------------------------------------------------------------
* GHI CHÚ DIỄN GIẢI
* - Mô hình New Keynesian cho đúng kết quả Stata đã công bố (log likelihood
*   -753.57131, kappa ≈ 0,166, 1/beta ≈ 1,94).
* - Trong mô hình RBC, năng suất chỉ bền vững vừa phải (rho ≈ 0,31); mọi biến đều
*   tăng sau cú sốc năng suất, đầu tư tăng mạnh nhất; tiêu dùng tăng từ từ và trở
*   về chậm (làm trơn tiêu dùng).
* - Khi năng suất bền vững hơn, sản lượng tăng nhiều hơn và lâu hơn.
* - Kết quả DSGE phụ thuộc vào cấu trúc mô hình và các giá trị hiệu chỉnh: hãy
*   báo cáo các ràng buộc và kiểm tra độ vững với giá trị khác.
* ==============================================================================

* ==============================================================================
* PHẦN C. SAI SỐ CHUẨN ROBUST, DỰ BÁO ĐỘNG, ƯỚC LƯỢNG BAYES
* ==============================================================================
* 9. Sai số chuẩn robust (sandwich) cho mô hình New Keynesian
dsge (x = E(F.x) - (r - E(F.p) - z), unobserved) ///
     (p = {beta}*E(F.p) + {kappa}*x)             ///
     (r = 1/{beta}*p + u)                        ///
     (F.z = {rhoz}*z, state)                     ///
     (F.u = {rhou}*u, state), vce(robust) nolog

* 10. Dự báo động: từ 2010q1 mô hình chỉ dùng dự báo của chính nó;
*     tsappend thêm 8 quý tương lai để dự báo ngoài mẫu
predict p_dyn r_dyn, dynamic(tq(2010q1)) rmse(p_rmse r_rmse)
tsappend, add(8)
predict p_fc r_fc, dynamic(tq(2016q1)) rmse(p_fse r_fse)
generate p_lo = p_fc - 1.96*p_fse
generate p_hi = p_fc + 1.96*p_fse
twoway (rarea p_lo p_hi dateq if dateq >= tq(2016q1), color(gs13)) ///
       (line p dateq if dateq >= tq(2008q1)) (line p_fc dateq if dateq >= tq(2008q1), lpattern(dash)), ///
       legend(order(2 "Lạm phát" 3 "Dự báo DSGE" 1 "Khoảng 95%")) ///
       title("Dự báo lạm phát từ mô hình DSGE") xtitle("") ytitle("Phần trăm")

* 11. Ước lượng Bayes (sách hướng dẫn Stata [DSGE] Intro 9a): prior khai báo trong
*     prior(); độ lệch chuẩn cú sốc dùng prior mặc định igamma(0.01,0.01)
bayes, prior({beta}, beta(95,5)) prior({kappa}, beta(30,70)) prior({psi}, beta(67,33)) ///
       prior({rhou rhog}, beta(75,20)) rseed(17):                                       ///
  dsge (p = {beta}*F.p + {kappa}*x)                ///
       (x = F.x - (r - F.p - g), unobserved)       ///
       (r = 1/{psi}*p + u)                         ///
       (F.u = {rhou}*u, state)                     ///
       (F.g = {rhog}*g, state)
bayesstats summary (taylor: 1/{psi})     // phân phối hậu nghiệm của phản ứng lãi suất với lạm phát
bayesstats ess                           // hiệu quả của mẫu MCMC
bayesgraph diagnostics {kappa}           // trace, histogram, tự tương quan, mật độ
bayesirf create bayes_irf, set(bayesirf) step(8)
bayesirf graph irf, impulse(u) response(x p r u) byopts(yrescale)
* Lưu ý: Metropolis-Hastings bước ngẫu nhiên cần khoảng 12.500 lần tính hàm hợp lý;
* bước này chạy hơi lâu trong trình duyệt.
* ==============================================================================
