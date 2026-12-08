* ==============================================================================
* DO-FILE 3: KHÁC BIỆT TRONG KHÁC BIỆT (DiD), CAN THIỆP SO LE THEO THỜI GIAN
* Bài báo: Cheng, C. & Hoekstra, M. (2013). "Does Strengthening Self-Defense Law
*          Deter Crime or Escalate Violence? Evidence from Expansions to Castle
*          Doctrine." Journal of Human Resources 48(3): 821-854.
* Bối cảnh: từ 2005 đến 2009, 21 bang của Mỹ lần lượt mở rộng luật "Castle Doctrine"
*   (được dùng vũ lực gây chết người để tự vệ mà không cần rút lui). Các bang khác
*   không đổi luật. Câu hỏi: luật này có làm tăng số vụ giết người không?
* Dữ liệu: castle.dta (50 bang x 11 năm, 2000-2010), tải trực tiếp từ GitHub của Mixtape.
* Nội dung:
*   1. Dữ liệu và thời điểm can thiệp    4. TWFE
*   2. Xu hướng thô                       5. Event study (kiểm tra xu hướng song song)
*   3. DiD 2x2 cổ điển                     6. Callaway & Sant'Anna (2021)
* Lưu ý: bài báo gốc dùng trọng số dân số; ở đây ước lượng không trọng số để các
*        phương pháp so sánh được với nhau.
* ==============================================================================
clear all
set seed 2026
global url "https://raw.githubusercontent.com/scunning1975/mixtape/master"

* ------------------------------------------------------------------------------
* 1. DỮ LIỆU VÀ THỜI ĐIỂM CAN THIỆP
* ------------------------------------------------------------------------------
use "$url/castle.dta", clear
keep state sid year l_homicide homicide post effyear l_police unemployrt poverty ///
     l_income l_prisoner l_lagprisoner l_exp_subsidy l_exp_pubwelfare blackm_15_24 whitem_15_24 popwt
label variable sid        "Mã bang"
label variable year       "Năm"
label variable homicide   "Số vụ giết người trên 100.000 dân"
label variable l_homicide "Log số vụ giết người trên 100.000 dân"
label variable post       "Luật đã có hiệu lực (1 = có)"
label variable effyear    "Năm luật có hiệu lực (trống = không đổi luật)"
label variable unemployrt "Tỷ lệ thất nghiệp"
label variable poverty    "Tỷ lệ nghèo"
label variable l_police   "Log số cảnh sát trên 100.000 dân"
label variable l_income   "Log thu nhập trung vị"
label variable popwt      "Trọng số dân số"
xtset sid year

* Nhóm (cohort) theo năm có hiệu lực; 0 = chưa bao giờ đổi luật
gen gvar = effyear
replace gvar = 0 if missing(gvar)
label variable gvar "Nhóm theo năm can thiệp (0 = không bao giờ)"
gen ever = (gvar > 0)
label variable ever "Bang có đổi luật (1 = có)"
label define everlb 0 "Không đổi luật" 1 "Đổi luật"
label values ever everlb

* Số bang trong từng nhóm can thiệp
tabulate gvar if year == 2000
* Đặc điểm hai nhóm bang năm 2000 (trước mọi can thiệp)
tabstat homicide unemployrt poverty l_income if year == 2000, by(ever) stat(mean)

* ------------------------------------------------------------------------------
* 2. XU HƯỚNG THÔ THEO NHÓM
* ------------------------------------------------------------------------------
preserve
collapse (mean) l_homicide, by(year gvar)
twoway (connected l_homicide year if gvar == 0, lcolor(black) mcolor(black) lwidth(thick)) ///
       (connected l_homicide year if gvar == 2006, lcolor(red) mcolor(red)) ///
       (connected l_homicide year if gvar == 2007, lcolor(blue) mcolor(blue)) ///
       (connected l_homicide year if gvar == 2008, lcolor(green) mcolor(green)), ///
       xline(2005.5 2006.5 2007.5, lpattern(dot) lcolor(gs10)) ///
       legend(order(1 "Không đổi luật" 2 "Đổi luật 2006" 3 "Đổi luật 2007" 4 "Đổi luật 2008")) ///
       title("Log tỷ lệ giết người theo nhóm bang") xtitle("Năm") ytitle("Log số vụ / 100.000 dân")
restore

* ------------------------------------------------------------------------------
* 3. DiD 2x2 CỔ ĐIỂN: nhóm đổi luật năm 2006 so với nhóm không đổi luật
* ------------------------------------------------------------------------------
preserve
keep if gvar == 2006 | gvar == 0
gen treat = (gvar == 2006)
gen after = (year >= 2006)
label variable treat "Bang đổi luật năm 2006"
label variable after "Từ năm 2006 trở đi"
* Bảng 4 ô trung bình
tabulate treat after, summarize(l_homicide) means
* Tính DiD bằng tay từ 4 trung bình
quietly sum l_homicide if treat == 1 & after == 1
local a = r(mean)
quietly sum l_homicide if treat == 1 & after == 0
local b = r(mean)
quietly sum l_homicide if treat == 0 & after == 1
local c = r(mean)
quietly sum l_homicide if treat == 0 & after == 0
local d = r(mean)
display "DiD = (" %6.3f `a' " - " %6.3f `b' ") - (" %6.3f `c' " - " %6.3f `d' ") = " %6.3f (`a' - `b') - (`c' - `d')
* Cùng kết quả bằng hồi quy
reg l_homicide i.treat##i.after, vce(cluster sid)
restore

* ------------------------------------------------------------------------------
* 4. TWO-WAY FIXED EFFECTS (TWFE) CHO TOÀN BỘ CÁC NHÓM
* ------------------------------------------------------------------------------
eststo clear
eststo t1: xtreg l_homicide post i.year, fe vce(cluster sid)
eststo t2: xtreg l_homicide post i.year unemployrt poverty l_income l_police l_prisoner, fe vce(cluster sid)
* Như bài báo gốc: hồi quy có trọng số dân số (bang đông dân có trọng số lớn hơn)
eststo t3: reg l_homicide post i.year i.sid [aweight = popwt], vce(cluster sid)
esttab t1 t2 t3, se star(* 0.10 ** 0.05 *** 0.01) keep(post) ///
    mtitles("TWFE" "TWFE + kiểm soát" "TWFE trọng số dân số")
* Hệ số post ≈ 0,07-0,08: luật làm số vụ giết người tăng khoảng 7-8%.
* Không trọng số thì sai số chuẩn lớn (không có ý nghĩa thống kê); có trọng số dân số
* thì có ý nghĩa ở mức 5%, đúng như bài báo.
* Cảnh báo: khi can thiệp so le và tác động thay đổi theo thời gian, TWFE dùng cả
* các bang đã đổi luật làm nhóm đối chứng => có thể chệch (Goodman-Bacon 2021).

* ------------------------------------------------------------------------------
* 5. EVENT STUDY: tác động theo số năm trước/sau khi đổi luật
* ------------------------------------------------------------------------------
gen rel = year - effyear              // số năm so với năm đổi luật (trống = không đổi)
label variable rel "Số năm so với năm đổi luật"
* Gộp các mốc xa: từ -5 trở về trước và từ +3 trở về sau (ít bang)
replace rel = -5 if rel < -5 & !missing(rel)
replace rel = 3  if rel > 3  & !missing(rel)
* Tạo biến giả cho từng mốc, bỏ mốc -1 làm mốc so sánh
forvalues k = 5(-1)2 {
    gen lead`k' = (rel == -`k')
    label variable lead`k' "`k' năm trước khi đổi luật"
}
forvalues k = 0/3 {
    gen lag`k' = (rel == `k')
    label variable lag`k' "`k' năm sau khi đổi luật"
}
xtreg l_homicide lead5 lead4 lead3 lead2 lag0 lag1 lag2 lag3 i.year, fe vce(cluster sid)
* Kiểm định đồng thời các hệ số trước can thiệp (pre-trends)
test lead5 lead4 lead3 lead2

* Lưu hệ số vào ma trận để vẽ
local k = 0
foreach v in lead5 lead4 lead3 lead2 base lag0 lag1 lag2 lag3 {
    local ++k
    if "`v'" == "base" {
        mat ES = nullmat(ES) \ (-1, 0, 0)
    }
    else {
        mat ES = nullmat(ES) \ (`k' - 6, _b[`v'], _se[`v'])
    }
}
preserve
clear
svmat ES, names(col)
rename (c1 c2 c3) (e b se)
gen lo = b - 1.96 * se
gen hi = b + 1.96 * se
twoway (rcap lo hi e, lcolor(navy)) (connected b e, mcolor(navy) lcolor(navy)), ///
       yline(0, lcolor(black)) xline(-0.5, lpattern(dash) lcolor(red)) ///
       xlabel(-5 "≤-5" -4 -3 -2 -1 0 1 2 3 "≥3") legend(off) ///
       title("Event study (TWFE): tác động theo thời gian") ///
       xtitle("Số năm so với năm đổi luật") ytitle("Hệ số và KTC 95%")
restore

* ------------------------------------------------------------------------------
* 6. CALLAWAY & SANT'ANNA (2021): chỉ so sánh với bang CHƯA BAO GIỜ đổi luật
* Tránh vấn đề "so sánh bị cấm" của TWFE. Mỗi ATT(g,t) là một DiD 2x2 sạch,
* sau đó gộp lại theo nhóm hoặc theo thời gian tương đối.
* ------------------------------------------------------------------------------
csdid l_homicide, ivar(sid) time(year) gvar(gvar)
estat simple       // ATT tổng hợp
estat group        // ATT theo từng nhóm năm đổi luật
estat event, window(-5 3)   // ATT theo số năm trước/sau (cửa sổ -5 đến +3)
csdid_plot, title("Callaway & Sant'Anna: event study") xtitle("Số năm so với năm đổi luật") ytitle("ATT và KTC 95%")

* ------------------------------------------------------------------------------
* GHI CHÚ DIỄN GIẢI
* - DiD dựa trên giả định xu hướng song song: nếu không đổi luật, tỷ lệ giết người
*   của hai nhóm bang sẽ thay đổi như nhau. Hệ số "trước can thiệp" gần 0 trong
*   event study là bằng chứng (không phải chứng minh) cho giả định này.
* - Các ước lượng đều cho thấy luật làm tăng khoảng 7-11% số vụ giết người,
*   không có bằng chứng luật giúp răn đe tội phạm.
* - Độ chính xác phụ thuộc vào lựa chọn: cùng một tác động ~0,07 có thể có hoặc không
*   có ý nghĩa thống kê tùy trọng số. Callaway & Sant'Anna cho ATT ≈ 0,11.
* - Với can thiệp so le, nên báo cáo cả TWFE lẫn một ước lượng "sạch" như
*   Callaway & Sant'Anna để người đọc thấy kết quả không phụ thuộc vào cách ước lượng.
* ==============================================================================
