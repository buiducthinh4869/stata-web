* ==============================================================================
* DO-FILE 6: KIỂM SOÁT TỔNG HỢP (SYNTHETIC CONTROL METHOD - SCM)
* Bài báo: Abadie, A., Diamond, A. & Hainmueller, J. (2010). "Synthetic Control
*          Methods for Comparative Case Studies: Estimating the Effect of California's
*          Tobacco Control Program." JASA 105(490): 493-505.
* Bối cảnh: năm 1988 California thông qua Proposition 99 (tăng thuế thuốc lá 25 cent
*   mỗi bao, có hiệu lực từ 1989). Chỉ có MỘT đơn vị được can thiệp, nên không thể
*   so sánh với "trung bình các bang khác". SCM tạo một "California tổng hợp" là tổ
*   hợp có trọng số của các bang khác, khớp với California trước 1989.
* Dữ liệu: synth_smoking.dta (39 bang x 1970-2000), tải trực tiếp từ GitHub.
* Nội dung:
*   1. Dữ liệu và xu hướng thô           4. Placebo theo không gian (in-space)
*   2. Ước lượng SCM                       5. Placebo theo thời gian (in-time)
*   3. Trọng số, cân bằng và khoảng cách    6. Bỏ từng bang (leave-one-out)
* ==============================================================================
clear all
set seed 2026

* ------------------------------------------------------------------------------
* 1. DỮ LIỆU VÀ XU HƯỚNG THÔ
* ------------------------------------------------------------------------------
use "https://raw.githubusercontent.com/quarcs-lab/data-open/master/synth/synth_smoking.dta", clear
label variable cigsale   "Tiêu thụ thuốc lá (bao/người/năm)"
label variable lnincome  "Log thu nhập bình quân"
label variable beer      "Tiêu thụ bia bình quân"
label variable age15to24 "Tỷ lệ dân số 15-24 tuổi"
label variable retprice  "Giá bán lẻ thuốc lá (cent/bao)"
tsset state year
describe
* California là bang số 3
gen ca = (state == 3)
label variable ca "California (1 = có)"

* So sánh California với trung bình 38 bang còn lại
preserve
collapse (mean) cigsale, by(ca year)
twoway (line cigsale year if ca == 1, lcolor(red) lwidth(thick)) ///
       (line cigsale year if ca == 0, lcolor(navy) lpattern(dash)), ///
       xline(1988.5, lpattern(dot) lcolor(black)) ///
       legend(order(1 "California" 2 "Trung bình 38 bang khác")) ///
       title("Tiêu thụ thuốc lá: California và các bang khác") ///
       xtitle("Năm") ytitle("Bao/người/năm")
restore
* => Trước 1989 hai đường đã không song song: DiD đơn giản không đáng tin

* ------------------------------------------------------------------------------
* 2. ƯỚC LƯỢNG SCM
* Biến dự báo: thu nhập, tỷ lệ thanh niên, giá thuốc lá, bia (trung bình trước 1989)
* và tiêu thụ thuốc lá ở 3 năm 1975, 1980, 1988.
* ------------------------------------------------------------------------------
synth2 cigsale lnincome age15to24 retprice beer cigsale(1988) cigsale(1980) cigsale(1975), ///
    trunit(3) trperiod(1989) xperiod(1980(1)1988) nested
* synth2 lưu kết quả trong e(): U_wt (trọng số bang), V_wt (trọng số biến dự báo),
* bal (cân bằng biến dự báo), pred (thực tế, tổng hợp, tác động theo năm)
display "RMSPE trước can thiệp = " %6.3f e(rmse) ";  tác động trung bình sau 1989 = " %6.2f e(att)
mat U    = e(U_wt)
mat BAL  = e(bal)
mat PRED = e(pred)

* ------------------------------------------------------------------------------
* 3. TRỌNG SỐ, CÂN BẰNG VÀ KHOẢNG CÁCH (GAP)
* ------------------------------------------------------------------------------
matlist U, format(%9.3f)          // bang nào tạo nên "California tổng hợp" (đa số trọng số = 0)
matlist BAL, format(%9.3f)        // California thật, tổng hợp và trung bình các bang khác

* Vẽ lại thực tế, tổng hợp và khoảng cách từ ma trận e(pred)
preserve
clear
svmat PRED, names(col)
rename (time actual synthetic effect) (year thuc_te tong_hop gap)
label variable gap "Thực tế - tổng hợp"
list year thuc_te tong_hop gap if inlist(year, 1980, 1988, 1990, 1995, 2000)
summarize gap if year >= 1989
display "Tác động trung bình 1989-2000 = " %6.2f r(mean) " bao/người/năm"
twoway (line thuc_te year, lcolor(red) lwidth(thick)) ///
       (line tong_hop year, lcolor(navy) lpattern(dash)), ///
       xline(1988.5, lpattern(dot) lcolor(black)) ///
       legend(order(1 "California thực tế" 2 "California tổng hợp")) ///
       title("California thực tế và tổng hợp") xtitle("Năm") ytitle("Bao/người/năm")
twoway (bar gap year if year >= 1989, color(maroon%70)) ///
       (line gap year, lcolor(black)), ///
       yline(0, lcolor(black)) xline(1988.5, lpattern(dot)) legend(off) ///
       title("Khoảng cách: tác động ước lượng của Proposition 99") ///
       xtitle("Năm") ytitle("Bao/người/năm")
restore

* ------------------------------------------------------------------------------
* 4. PLACEBO THEO KHÔNG GIAN (IN-SPACE)
* Lần lượt giả vờ từng bang khác là bang bị can thiệp. Nếu tác động của California
* lớn bất thường so với các bang giả thì đó là tác động thật.
* cut(2): bỏ các bang khớp kém trước can thiệp (RMSPE > 2 lần California).
* ------------------------------------------------------------------------------
synth2 cigsale lnincome age15to24 retprice beer cigsale(1988) cigsale(1980) cigsale(1975), ///
    trunit(3) trperiod(1989) xperiod(1980(1)1988) nested placebo(unit cut(2)) sigf(6)
mat PV = e(pval)
matlist PV, format(%9.3f)        // p-value theo từng năm sau can thiệp

* ------------------------------------------------------------------------------
* 5. PLACEBO THEO THỜI GIAN (IN-TIME): giả vờ luật có hiệu lực năm 1985
* Chỉ dùng dữ liệu đến 1988 (trước luật thật) và biến dự báo trước 1985.
* Nếu phương pháp đáng tin, không được thấy "tác động" nào trong 1985-1988.
* Kết quả thực tế: có khoảng cách khoảng -5 đến -8 bao. California có thể đã giảm hút
* thuốc nhanh hơn từ trước luật (các chiến dịch y tế công cộng), nên một phần tác động
* ước lượng có thể không phải do Proposition 99. Đây là điểm cần thảo luận trung thực.
* ------------------------------------------------------------------------------
preserve
keep if year <= 1988
synth2 cigsale lnincome age15to24 retprice beer cigsale(1984) cigsale(1980) cigsale(1975), ///
    trunit(3) trperiod(1985) xperiod(1980(1)1984) nested
mat PF = e(pred)
clear
svmat PF, names(col)
rename (time actual synthetic effect) (year thuc_te tong_hop gap)
twoway (line thuc_te year, lcolor(red) lwidth(thick)) ///
       (line tong_hop year, lcolor(navy) lpattern(dash)), ///
       xline(1984.5, lpattern(dot) lcolor(black)) ///
       legend(order(1 "California thực tế" 2 "Tổng hợp (năm can thiệp giả 1985)")) ///
       xlabel(1970(3)1988) title("Placebo theo thời gian: can thiệp giả năm 1985") ///
       xtitle("Năm") ytitle("Bao/người/năm")
restore

* ------------------------------------------------------------------------------
* 6. BỎ TỪNG BANG (LEAVE-ONE-OUT)
* Bỏ lần lượt từng bang có trọng số dương: kết quả không được phụ thuộc vào một bang.
* ------------------------------------------------------------------------------
synth2 cigsale lnincome age15to24 retprice beer cigsale(1988) cigsale(1980) cigsale(1975), ///
    trunit(3) trperiod(1989) xperiod(1980(1)1988) nested loo

* ------------------------------------------------------------------------------
* GHI CHÚ DIỄN GIẢI
* - California tổng hợp được tạo chủ yếu từ vài bang (Utah, Nevada, Montana,
*   Colorado, Connecticut) và khớp rất sát California trước 1989, trong khi trung bình
*   các bang khác (cột Average trong bảng cân bằng) lệch xa.
* - Sau 1989 khoảng cách lớn dần: đến năm 2000 California tiêu thụ ít hơn khoảng
*   25 bao/người/năm so với kịch bản không có luật.
* - Suy luận dựa trên placebo, không dựa trên sai số chuẩn thông thường: California
*   có tỷ số RMSPE sau/trước thuộc nhóm lớn nhất trong các bang.
* - Hạn chế: cần một nhóm đối chứng không bị ảnh hưởng (không có bang nào làm chính
*   sách tương tự) và khớp tốt trước can thiệp.
* ==============================================================================
