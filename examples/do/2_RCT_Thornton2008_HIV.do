* ==============================================================================
* DO-FILE 2: THỬ NGHIỆM NGẪU NHIÊN CÓ ĐỐI CHỨNG (RCT)
* Bài báo: Thornton, R. (2008). "The Demand for, and Impact of, Learning HIV Status."
*          American Economic Review 98(5): 1829-1863.
* Thiết kế: ở Malawi, người được xét nghiệm HIV tại nhà được phát NGẪU NHIÊN một
*   khoản tiền thưởng (0 đến 300 kwacha) nếu họ đến trung tâm để nhận kết quả.
*   Câu hỏi: một khoản tiền nhỏ có làm tăng tỷ lệ đi nhận kết quả xét nghiệm không?
* Dữ liệu: thornton_hiv.dta, tải trực tiếp từ GitHub của Mixtape.
* Nội dung:
*   1. Nạp dữ liệu, chọn mẫu       4. Liều lượng - phản ứng (dose-response)
*   2. Kiểm tra cân bằng            5. Tác động không đồng nhất
*   3. Ước lượng ATE                6. Suy luận ngẫu nhiên (randomization inference)
* ==============================================================================
clear all
set seed 2026
global url "https://raw.githubusercontent.com/scunning1975/mixtape/master"

* ------------------------------------------------------------------------------
* 1. NẠP DỮ LIỆU VÀ CHỌN MẪU
* ------------------------------------------------------------------------------
use "$url/thornton_hiv.dta", clear
keep if MainSample == 1            // mẫu phân tích chính của bài báo
replace hiv2004 = . if hiv2004 == -1   // -1 = kết quả không xác định

label variable got      "Đi nhận kết quả xét nghiệm HIV (1 = có)"
label variable any      "Được nhận tiền thưởng (1 = có)"
label variable Ti       "Mức tiền thưởng (kwacha)"
label variable tinc     "Mức tiền thưởng (trăm kwacha)"
label variable distvct  "Khoảng cách đến trung tâm xét nghiệm (km)"
label variable age      "Tuổi"
label variable male     "Nam giới (1 = có)"
label variable educ2004 "Số năm đi học"
label variable mar      "Đã kết hôn (1 = có)"
label variable hiv2004  "Dương tính HIV (1 = có)"
label variable land2004 "Có đất (1 = có)"
label variable tb       "Từng xét nghiệm HIV trước đây (1 = có)"
label variable villnum  "Mã làng"
label define anylb 0 "Không" 1 "Có"
label define sitelb 1 "Mchinji" 2 "Balaka" 3 "Rumphi"
label values site sitelb
label variable site "Huyện (tầng phân ngẫu nhiên)"
label values any anylb

describe got any Ti tinc distvct age male educ2004 mar hiv2004 villnum
tabulate Ti                         // 5 mức thưởng được phân ngẫu nhiên
tabulate any
* Tỷ lệ được thưởng KHÁC NHAU giữa 3 huyện (Rumphi thấp hơn hẳn)
tabulate site any, row

global X "age male educ2004 mar land2004 tb hiv2004 distvct"

* ------------------------------------------------------------------------------
* 2. KIỂM TRA CÂN BẰNG (BALANCE)
* Nếu phân ngẫu nhiên đúng, đặc điểm TRƯỚC can thiệp của hai nhóm phải giống nhau.
* Dùng hồi quy với sai số chuẩn cụm theo làng thay vì t-test đơn giản.
* ------------------------------------------------------------------------------
tabstat $X, by(any) stat(mean)

* (a) So sánh thô: một số biến lệch (tuổi, học vấn, đất đai)...
foreach v of global X {
    quietly reg `v' any, vce(cluster villnum)
    mat bal = nullmat(bal) \ (_b[_cons], _b[_cons] + _b[any], _b[any], _se[any], 2*ttail(e(df_r), abs(_b[any]/_se[any])))
}
matrix rownames bal = $X
matrix colnames bal = "TB_khong" "TB_co" "Chenh_lech" "SE" "p_value"
matlist bal, format(%9.3f)

* (b) ...vì xác suất được thưởng khác nhau giữa các huyện, mà các huyện lại khác nhau
*     về học vấn, đất đai. Phân ngẫu nhiên chỉ đúng TRONG từng huyện, nên phải so sánh
*     trong cùng huyện (thêm hiệu ứng cố định huyện i.site).
foreach v of global X {
    quietly reg `v' any i.site, vce(cluster villnum)
    mat bal2 = nullmat(bal2) \ (_b[any], _se[any], 2*ttail(e(df_r), abs(_b[any]/_se[any])))
}
matrix rownames bal2 = $X
matrix colnames bal2 = "Chenh_lech" "SE" "p_value"
matlist bal2, format(%9.3f)

* Kiểm định đồng thời: các đặc điểm có dự báo được việc nhận thưởng không?
reg any $X i.site, vce(cluster villnum)
testparm $X

* ------------------------------------------------------------------------------
* 3. ƯỚC LƯỢNG TÁC ĐỘNG TRUNG BÌNH (ATE)
* ------------------------------------------------------------------------------
* (a) So sánh trung bình đơn giản
ttest got, by(any)
* (b) Hồi quy, sai số chuẩn cụm theo làng (vì nhiều người cùng làng)
eststo clear
eststo r1: reg got any, vce(cluster villnum)
* (c) Thêm biến kiểm soát và hiệu ứng cố định huyện: hệ số gần như không đổi
eststo r2: reg got any $X i.site, vce(cluster villnum)
* (d) Mức thưởng liên tục và khoảng cách
gen tinc2 = tinc^2
label variable tinc2 "Mức thưởng bình phương"
eststo r3: reg got any tinc tinc2 $X i.site, vce(cluster villnum)
esttab r1 r2 r3, se star(* 0.10 ** 0.05 *** 0.01) keep(any tinc tinc2 distvct) ///
    mtitles("Đơn giản" "Có kiểm soát" "Mức thưởng")

* ------------------------------------------------------------------------------
* 4. LIỀU LƯỢNG - PHẢN ỨNG: tỷ lệ đi nhận kết quả theo mức thưởng
* (tái hiện Hình 4 trong bài báo)
* ------------------------------------------------------------------------------
preserve
collapse (mean) ty_le = got (sd) sd = got (count) n = got, by(Ti)
gen se = sd / sqrt(n)
gen lo = ty_le - 1.96 * se
gen hi = ty_le + 1.96 * se
list Ti ty_le n
twoway (bar ty_le Ti, barwidth(35) color(navy%70)) ///
       (rcap lo hi Ti, lcolor(black)), ///
       xlabel(0 50 100 200 300) ylabel(0(.2)1) legend(off) ///
       title("Tỷ lệ đi nhận kết quả xét nghiệm theo mức thưởng") ///
       xtitle("Mức tiền thưởng (kwacha)") ytitle("Tỷ lệ đi nhận kết quả")
restore

* Khoảng cách làm giảm việc đi nhận kết quả (khoảng cách cũng được phân ngẫu nhiên
* vì địa điểm trung tâm được đặt ngẫu nhiên)
reg got any distvct i.site, vce(cluster villnum)

* ------------------------------------------------------------------------------
* 5. TÁC ĐỘNG KHÔNG ĐỒNG NHẤT
* ------------------------------------------------------------------------------
* Theo giới tính và theo tình trạng HIV: dùng tương tác any x nhóm
reg got i.any##i.male $X i.site, vce(cluster villnum)
lincom 1.any                    // tác động với nữ
lincom 1.any + 1.any#1.male     // tác động với nam
reg got i.any##i.hiv2004 age male educ2004 mar land2004 tb distvct i.site, vce(cluster villnum)
lincom 1.any + 1.any#1.hiv2004  // tác động với người dương tính HIV

* Biểu đồ: tỷ lệ nhận kết quả theo nhóm thưởng, tách theo giới tính
preserve
collapse (mean) ty_le = got, by(any male)
gen x = any + 3 * male
twoway (bar ty_le x if any == 0, barwidth(0.8) color(gs10)) ///
       (bar ty_le x if any == 1, barwidth(0.8) color(navy)), ///
       xlabel(0.5 "Nữ" 3.5 "Nam") ylabel(0(.2)1) ///
       legend(order(1 "Không thưởng" 2 "Có thưởng")) ///
       title("Tác động của tiền thưởng theo giới tính") xtitle("") ytitle("Tỷ lệ đi nhận kết quả")
restore

* ------------------------------------------------------------------------------
* 6. SUY LUẬN NGẪU NHIÊN (RANDOMIZATION INFERENCE)
* Hoán vị ngẫu nhiên nhãn "có thưởng" nhiều lần, mỗi lần tính lại hệ số.
* p-value = tỷ lệ hệ số hoán vị lớn hơn hệ số thật (về trị tuyệt đối).
* Không cần giả định phân phối của sai số; chỉ dựa vào chính việc phân ngẫu nhiên.
* ------------------------------------------------------------------------------
* Hoán vị trong từng huyện (strata) để tôn trọng thiết kế phân ngẫu nhiên theo tầng
ritest any _b[any], reps(500) seed(2026) strata(site): reg got any i.site

* ------------------------------------------------------------------------------
* GHI CHÚ DIỄN GIẢI
* - Có thưởng làm tỷ lệ đi nhận kết quả tăng khoảng 45 điểm phần trăm (từ ~34% lên ~79%):
*   một khoản tiền rất nhỏ thay đổi hành vi rất lớn.
* - Thêm biến kiểm soát không làm hệ số thay đổi nhiều: dấu hiệu phân ngẫu nhiên tốt.
* - Bài học về cân bằng: khi xác suất được can thiệp khác nhau giữa các tầng (huyện),
*   so sánh thô có thể lệch; phải so sánh trong từng tầng (hiệu ứng cố định tầng).
* - Ngay cả mức thưởng thấp nhất cũng có tác động lớn: chuyển từ 0 sang "có" quan trọng
*   hơn là tăng số tiền.
* ==============================================================================
