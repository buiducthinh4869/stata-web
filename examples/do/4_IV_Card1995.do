* ==============================================================================
* DO-FILE 4: BIẾN CÔNG CỤ (IV) VÀ HỒI QUY HAI GIAI ĐOẠN (2SLS)
* Bài báo: Card, D. (1995). "Using Geographic Variation in College Proximity to
*          Estimate the Return to Schooling." In Aspects of Labour Market Behaviour.
* Câu hỏi: đi học thêm một năm làm lương tăng bao nhiêu %?
* Vấn đề: người có năng lực cao vừa học nhiều hơn vừa lương cao hơn, nên OLS chệch.
* Biến công cụ: lớn lên gần một trường đại học 4 năm (nearc4) làm chi phí đi học thấp
*   hơn, nên người đó học nhiều hơn; giả định là bản thân khoảng cách không ảnh hưởng
*   trực tiếp đến lương.
* Dữ liệu: card.dta (NLS Young Men, 3.010 nam giới, năm 1976), tải trực tiếp từ
*          GitHub của Mixtape.
* Nội dung:
*   1. Dữ liệu                          5. 2SLS và các kiểm định sau IV
*   2. OLS                               6. Biến công cụ yếu và quá xác định
*   3. Giai đoạn 1 (relevance)           7. Bàn về điều kiện loại trừ (exclusion)
*   4. Dạng rút gọn và ước lượng Wald     8. So sánh OLS và IV
* ==============================================================================
clear all
set seed 2026
global url "https://raw.githubusercontent.com/scunning1975/mixtape/master"

* ------------------------------------------------------------------------------
* 1. DỮ LIỆU
* ------------------------------------------------------------------------------
use "$url/card.dta", clear
keep id lwage educ nearc4 nearc2 exper expersq black south smsa smsa66 ///
     reg661-reg669 IQ fatheduc motheduc KWW married
label variable lwage    "Log lương theo giờ (1976)"
label variable educ     "Số năm đi học"
label variable nearc4   "Lớn lên gần trường đại học 4 năm (1 = có)"
label variable nearc2   "Lớn lên gần trường cao đẳng 2 năm (1 = có)"
label variable exper    "Số năm kinh nghiệm"
label variable expersq  "Kinh nghiệm bình phương"
label variable black    "Người da đen (1 = có)"
label variable south    "Sống ở miền Nam năm 1976 (1 = có)"
label variable smsa     "Sống ở đô thị năm 1976 (1 = có)"
label variable smsa66   "Sống ở đô thị năm 1966 (1 = có)"
label variable IQ       "Điểm IQ"
label variable fatheduc "Số năm đi học của bố"
label variable motheduc "Số năm đi học của mẹ"
label variable KWW      "Điểm kiểm tra hiểu biết về thế giới việc làm"
label define nearlb 0 "Xa trường ĐH" 1 "Gần trường ĐH"
label values nearc4 nearlb

global X "exper expersq black south smsa smsa66 reg661 reg662 reg663 reg664 reg665 reg666 reg667 reg668"
summarize lwage educ nearc4 exper black south smsa
tabstat lwage educ, by(nearc4) stat(mean sd n)

* ------------------------------------------------------------------------------
* 2. OLS: lợi suất của giáo dục (có thể chệch do năng lực không quan sát được)
* ------------------------------------------------------------------------------
eststo clear
eststo ols: reg lwage educ $X, robust

* ------------------------------------------------------------------------------
* 3. GIAI ĐOẠN 1: công cụ có liên quan đến biến nội sinh không? (relevance)
* ------------------------------------------------------------------------------
eststo fs: reg educ nearc4 $X, robust
test nearc4                       // F của công cụ; quy tắc kinh nghiệm: F > 10
* Biểu đồ: số năm đi học trung bình theo khoảng cách đến trường
preserve
collapse (mean) educ_tb = educ (sd) sd = educ (count) n = educ, by(nearc4)
gen lo = educ_tb - 1.96 * sd / sqrt(n)
gen hi = educ_tb + 1.96 * sd / sqrt(n)
twoway (bar educ_tb nearc4, barwidth(0.6) color(navy%70)) (rcap lo hi nearc4, lcolor(black)), ///
       xlabel(0 "Xa trường ĐH" 1 "Gần trường ĐH") ylabel(12(0.5)14) yscale(range(12 14)) legend(off) ///
       title("Giai đoạn 1: số năm đi học theo khoảng cách đến trường") ///
       xtitle("") ytitle("Số năm đi học trung bình")
restore

* ------------------------------------------------------------------------------
* 4. DẠNG RÚT GỌN VÀ ƯỚC LƯỢNG WALD
* IV = (tác động của công cụ lên lương) / (tác động của công cụ lên số năm học)
* ------------------------------------------------------------------------------
eststo rf: reg lwage nearc4 $X, robust
quietly reg lwage nearc4 $X, robust
local rf = _b[nearc4]
quietly reg educ nearc4 $X, robust
local fs = _b[nearc4]
display "Dạng rút gọn = " %6.4f `rf' ";  Giai đoạn 1 = " %6.4f `fs' ";  IV = RF/FS = " %6.4f `rf'/`fs'

* ------------------------------------------------------------------------------
* 5. 2SLS VÀ CÁC KIỂM ĐỊNH SAU IV
* ------------------------------------------------------------------------------
eststo iv: ivregress 2sls lwage (educ = nearc4) $X, robust
estat firststage          // F giai đoạn 1 và kiểm định công cụ yếu
estat endogenous          // educ có thật sự nội sinh không? (Durbin-Wu-Hausman)
* Lưu ý: tự chạy 2 giai đoạn bằng tay cho hệ số ĐÚNG nhưng sai số chuẩn SAI
quietly reg educ nearc4 $X
predict educ_hat, xb
label variable educ_hat "Số năm đi học dự báo từ giai đoạn 1"
reg lwage educ_hat $X, robust

esttab ols fs rf iv, se star(* 0.10 ** 0.05 *** 0.01) keep(educ nearc4) ///
    mtitles("OLS" "Giai đoạn 1" "Rút gọn" "2SLS")

* ------------------------------------------------------------------------------
* 6. HAI CÔNG CỤ: KIỂM ĐỊNH QUÁ XÁC ĐỊNH (OVERIDENTIFICATION)
* Khi có nhiều công cụ hơn biến nội sinh, có thể kiểm định xem các công cụ có cho
* cùng một kết quả không (chỉ kiểm định được khi ít nhất một công cụ hợp lệ).
* ------------------------------------------------------------------------------
ivregress 2sls lwage (educ = nearc4 nearc2) $X, robust
estat firststage
estat overid

* ------------------------------------------------------------------------------
* 7. BÀN VỀ ĐIỀU KIỆN LOẠI TRỪ (EXCLUSION RESTRICTION)
* Không kiểm định trực tiếp được. Có thể xem công cụ có tương quan với các đặc điểm
* "trước" như năng lực, học vấn của bố mẹ không. Nếu có, gia đình sống gần trường
* có thể khác biệt theo cách ảnh hưởng trực tiếp đến lương => công cụ đáng ngờ.
* ------------------------------------------------------------------------------
foreach v in IQ KWW fatheduc motheduc {
    quietly reg `v' nearc4 $X, robust
    display "`v': chênh lệch theo nearc4 = " %7.3f _b[nearc4] " (SE " %6.3f _se[nearc4] ", p = " %5.3f 2*ttail(e(df_r), abs(_b[nearc4]/_se[nearc4])) ")"
}

* ------------------------------------------------------------------------------
* 8. SO SÁNH OLS VÀ IV
* ------------------------------------------------------------------------------
quietly reg lwage educ $X, robust
mat C = (1, _b[educ], _se[educ])
quietly ivregress 2sls lwage (educ = nearc4) $X, robust
mat C = C \ (2, _b[educ], _se[educ])
quietly ivregress 2sls lwage (educ = nearc4 nearc2) $X, robust
mat C = C \ (3, _b[educ], _se[educ])
preserve
clear
svmat C, names(col)
rename (c1 c2 c3) (pp b se)
gen lo = b - 1.96 * se
gen hi = b + 1.96 * se
label define pplb 1 "OLS" 2 "2SLS: nearc4" 3 "2SLS: nearc4 + nearc2"
label values pp pplb
twoway (rcap lo hi pp, lcolor(navy)) (scatter b pp, mcolor(navy) msymbol(D)), ///
       xlabel(1(1)3, valuelabel) xscale(range(0.5 3.5)) yline(0, lcolor(gs10)) legend(off) ///
       title("Lợi suất một năm đi học: OLS và IV") ///
       xtitle("") ytitle("Hệ số của educ và KTC 95%")
restore

* ------------------------------------------------------------------------------
* GHI CHÚ DIỄN GIẢI
* - OLS: thêm một năm học, lương tăng khoảng 7,5%. 2SLS: khoảng 13%, lớn hơn OLS.
* - IV lớn hơn OLS có thể do (i) sai số đo lường trong số năm học làm OLS chệch về 0,
*   hoặc (ii) IV đo LATE: lợi suất của những người đi học thêm CHỈ VÌ sống gần trường
*   (thường là người nghèo hơn, chi phí biên cao, lợi suất biên cao).
* - Khoảng tin cậy của IV rộng hơn nhiều: cái giá của việc dùng công cụ.
* - F giai đoạn 1 khoảng 14 (một công cụ): vượt ngưỡng 10 nhưng không thoải mái; theo
*   Lee et al. (2022) cần F khoảng 104 để kiểm định t thông thường đáng tin => nên báo cáo
*   thêm khoảng tin cậy vững với công cụ yếu (Anderson-Rubin) khi viết bài.
* - Kiểm định nội sinh (p ≈ 0,27): không bác bỏ được educ ngoại sinh, vì IV quá kém chính xác.
* ==============================================================================
