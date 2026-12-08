* ==============================================================================
* DO-FILE 5: HỒI QUY GIÁN ĐOẠN (REGRESSION DISCONTINUITY DESIGN - RDD)
* Bài báo: Lee, D. (2008). "Randomized Experiments from Non-random Selection in U.S.
*          House Elections." Journal of Econometrics 142(2): 675-697.
*          Dữ liệu Thượng viện của Cattaneo, Frandsen & Titiunik (2015), J. Causal Inference.
* Câu hỏi: đảng đang nắm ghế (incumbent) có lợi thế ở lần bầu cử sau không?
* Ý tưởng: ở bang mà đảng Dân chủ thắng sát nút (+0,1%) và bang thua sát nút (-0,1%),
*   kết quả thắng/thua gần như ngẫu nhiên => so sánh hai bên ngưỡng 0 cho tác động
*   nhân quả của việc nắm ghế.
* Dữ liệu: rdrobust_senate.dta, tải trực tiếp từ GitHub của gói rdrobust.
*   margin = biên độ thắng của đảng Dân chủ ở kỳ bầu cử t (biến chạy, ngưỡng = 0)
*   vote   = tỷ lệ phiếu của đảng Dân chủ ở kỳ bầu cử t+1 cho cùng ghế (biến kết quả)
* Nội dung:
*   1. Dữ liệu                          5. Độ nhạy theo băng thông
*   2. Biểu đồ RD                        6. Kiểm định thao túng biến chạy (mật độ)
*   3. Ước lượng bằng rdrobust            7. Kiểm định giả (placebo): biến trước, ngưỡng giả
*   4. Hồi quy tuyến tính cục bộ bằng tay
* ==============================================================================
clear all
set seed 2026

* ------------------------------------------------------------------------------
* 1. DỮ LIỆU
* ------------------------------------------------------------------------------
use "https://raw.githubusercontent.com/rdpackages/rdrobust/master/stata/rdrobust_senate.dta", clear
label variable margin            "Biên độ thắng của Dân chủ kỳ t (điểm %)"
label variable vote              "Tỷ lệ phiếu của Dân chủ kỳ t+1 (%)"
label variable demvoteshlag1     "Tỷ lệ phiếu Dân chủ kỳ trước (t-1)"
label variable demvoteshlag2     "Tỷ lệ phiếu Dân chủ hai kỳ trước (t-2)"
label variable population        "Dân số bang"
label variable dopen             "Ghế không có người đương nhiệm (1 = có)"
label variable presdemvoteshlag1 "Tỷ lệ phiếu Dân chủ bầu tổng thống kỳ trước"
gen treat = (margin >= 0) if !missing(margin)
label variable treat "Dân chủ thắng kỳ t (1 = có)"
label define treatlb 0 "Thua" 1 "Thắng"
label values treat treatlb
summarize margin vote
tabulate treat

histogram margin, width(2) title("Phân phối biến chạy: biên độ thắng") ///
    xline(0, lcolor(red)) xtitle("Biên độ thắng của Dân chủ (điểm %)")

* ------------------------------------------------------------------------------
* 2. BIỂU ĐỒ RD: trung bình theo khoảng (bin) và đường khớp mỗi bên ngưỡng
* ------------------------------------------------------------------------------
rdplot vote margin, graph_options(title("Lợi thế của đảng nắm ghế") ///
    xtitle("Biên độ thắng kỳ t") ytitle("Tỷ lệ phiếu kỳ t+1"))
* Chỉ nhìn gần ngưỡng
rdplot vote margin if abs(margin) <= 30, p(1) graph_options(title("Gần ngưỡng: |biên độ| ≤ 30") ///
    xtitle("Biên độ thắng kỳ t") ytitle("Tỷ lệ phiếu kỳ t+1"))

* ------------------------------------------------------------------------------
* 3. ƯỚC LƯỢNG BẰNG rdrobust (Calonico, Cattaneo & Titiunik 2014)
* Tuyến tính cục bộ, kernel tam giác, băng thông tối ưu MSE, khoảng tin cậy vững
* có hiệu chỉnh chệch (robust bias-corrected).
* ------------------------------------------------------------------------------
rdrobust vote margin
local tau = e(tau_cl)
local h   = e(h_l)
display "Tác động ước lượng = " %5.2f `tau' " điểm %, băng thông h = " %5.2f `h'
rdbwselect vote margin, all           // các cách chọn băng thông khác nhau
rdrobust vote margin, kernel(uniform) // kernel đều
rdrobust vote margin, p(2)            // đa thức bậc 2 cục bộ
rdrobust vote margin, covs(demvoteshlag1 demvoteshlag2)   // thêm biến kiểm soát

* ------------------------------------------------------------------------------
* 4. HỒI QUY TUYẾN TÍNH CỤC BỘ BẰNG TAY (để hiểu rdrobust làm gì)
* Trong cửa sổ |margin| < h: vote = a + tau*treat + b1*margin + b2*treat*margin
* (kernel đều nên hệ số khác chút so với rdrobust dùng kernel tam giác)
* ------------------------------------------------------------------------------
reg vote i.treat##c.margin if abs(margin) < `h', robust
* Với trọng số kernel tam giác: giống hệ số "Conventional" của rdrobust
gen w_tri = max(0, 1 - abs(margin) / `h')
label variable w_tri "Trọng số kernel tam giác"
reg vote i.treat##c.margin [aweight = w_tri] if abs(margin) < `h', robust

* ------------------------------------------------------------------------------
* 5. ĐỘ NHẠY THEO BĂNG THÔNG
* ------------------------------------------------------------------------------
foreach hh in 5 10 15 20 25 30 40 {
    quietly rdrobust vote margin, h(`hh')
    mat BW = nullmat(BW) \ (`hh', e(tau_cl), e(se_tau_cl))
}
preserve
clear
svmat BW, names(col)
rename (c1 c2 c3) (h tau se)
gen lo = tau - 1.96 * se
gen hi = tau + 1.96 * se
list
twoway (rcap lo hi h, lcolor(navy)) (scatter tau h, mcolor(navy)), ///
       yline(0, lcolor(gs10)) xline(`h', lpattern(dash) lcolor(red)) legend(off) ///
       title("Độ nhạy của ước lượng theo băng thông") ///
       xtitle("Băng thông h (đường đỏ = h tối ưu)") ytitle("Tác động và KTC 95%")
restore

* ------------------------------------------------------------------------------
* 6. KIỂM ĐỊNH THAO TÚNG BIẾN CHẠY (McCrary / Cattaneo-Jansson-Ma)
* Nếu ứng viên có thể "đẩy" mình qua ngưỡng, mật độ quan sát sẽ nhảy tại 0.
* ------------------------------------------------------------------------------
rddensity margin

* ------------------------------------------------------------------------------
* 7. KIỂM ĐỊNH GIẢ (PLACEBO)
* (a) Biến xác định TRƯỚC bầu cử không được nhảy tại ngưỡng
* ------------------------------------------------------------------------------
foreach v in demvoteshlag1 demvoteshlag2 presdemvoteshlag1 population dopen {
    quietly rdrobust `v' margin
    display "`v'" _col(22) ": tác động = " %9.3f e(tau_cl) "   p (robust) = " %5.3f e(pv_rb)
}
rdplot demvoteshlag1 margin, graph_options(title("Placebo: tỷ lệ phiếu kỳ TRƯỚC") ///
    xtitle("Biên độ thắng kỳ t") ytitle("Tỷ lệ phiếu kỳ t-1"))

* Lưu ý: dopen (ghế trống) nhảy tại ngưỡng (p ≈ 0,02): ghế mà Dân chủ thắng sát nút
* ít khi là ghế trống ở kỳ sau, vì người thắng thường tái tranh cử. Đây là một phần
* của "lợi thế nắm ghế" chứ không phải dấu hiệu thao túng, nhưng cần được bàn luận.

* (b) Ngưỡng giả: không được có gián đoạn ở nơi không có ngưỡng thật
*     (chỉ dùng một bên ngưỡng thật để tránh lẫn tác động thật). Cố định h = 10:
*     để băng thông tự chọn ở đây cho h rất nhỏ (≈1,7) và ước lượng rất nhiễu.
rdrobust vote margin if margin < 0, c(-10) h(10)
rdrobust vote margin if margin >= 0, c(10) h(10)

* ------------------------------------------------------------------------------
* GHI CHÚ DIỄN GIẢI
* - Thắng sát nút ở kỳ t làm tỷ lệ phiếu kỳ t+1 tăng khoảng 7-8 điểm %: lợi thế của
*   đảng đang nắm ghế là có thật và lớn.
* - Giả định cốt lõi: mọi yếu tố khác thay đổi liên tục qua ngưỡng. Kiểm định mật độ
*   và các biến placebo không nhảy là bằng chứng ủng hộ (không phải chứng minh).
* - RDD chỉ cho tác động TẠI NGƯỠNG (các cuộc bầu cử sát nút), không phải mọi cuộc bầu cử.
* - Nên báo cáo: biểu đồ RD, ước lượng rdrobust, độ nhạy băng thông, kiểm định mật độ,
*   placebo. Tránh đa thức bậc cao toàn cục (Gelman & Imbens 2019).
* ==============================================================================
