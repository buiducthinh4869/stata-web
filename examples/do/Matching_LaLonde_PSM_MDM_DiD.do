* ==============================================================================
* BUỔI CUỐI: CÁC PHƯƠNG PHÁP MATCHING
*   PSM, Kernel, IPW, Doubly robust, Mahalanobis (MDM) và Matching + DiD
* Dữ liệu: LaLonde (1986) / Dehejia & Wahba (1999), bản trên GitHub của Mixtape
*   - nsw_mixtape: thí nghiệm NSW (185 được đào tạo, 260 đối chứng ngẫu nhiên)
*   - cps_mixtape: 15.992 người từ CPS (nhóm đối chứng phi thực nghiệm)
* Ý tưởng: RCT cho ta "đáp án". Ta bỏ nhóm đối chứng ngẫu nhiên, thay bằng CPS,
* rồi xem mỗi phương pháp matching đưa ta về gần đáp án đến đâu.
* Cuối file có bảng tổng hợp tất cả ước lượng (ma trận R).
* ==============================================================================
clear all
set seed 2026
global url "https://raw.githubusercontent.com/scunning1975/mixtape/master"

* Chương trình nhỏ: lưu hệ số đầu tiên, sai số chuẩn và độ lệch so với RCT ($rct)
* của lệnh ước lượng vừa chạy vào một dòng mới của ma trận kết quả R
capture program drop luu
program define luu
    mat b = e(b)
    mat V = e(V)
    mat R = nullmat(R) \ (b[1,1], sqrt(V[1,1]), b[1,1] - $rct)
end

* ------------------------------------------------------------------------------
* BƯỚC 1. ĐÁP ÁN TỪ RCT
* ------------------------------------------------------------------------------
use "$url/nsw_mixtape.dta", clear

* Gắn nhãn biến (dữ liệu gốc không có nhãn)
label variable data_id  "Nguồn mẫu (Dehejia-Wahba = NSW; CPS1 = đối chứng CPS)"
label variable treat    "Tham gia chương trình đào tạo NSW (1 = có)"
label variable age      "Tuổi (năm)"
label variable educ     "Số năm đi học"
label variable black    "Người da đen (1 = có)"
label variable hisp     "Người gốc Tây Ban Nha/Mỹ Latinh (1 = có)"
label variable marr     "Đã kết hôn (1 = có)"
label variable nodegree "Không có bằng tốt nghiệp THPT (1 = có)"
label variable re74     "Thu nhập thực năm 1974 (USD)"
label variable re75     "Thu nhập thực năm 1975 (USD)"
label variable re78     "Thu nhập thực năm 1978 (USD) - biến kết quả"
label define treatlb 0 "Đối chứng" 1 "Đào tạo"
label values treat treatlb
describe

reg re78 treat, robust
global rct = _b[treat]
luu
* -> ATT thực nghiệm ≈ 1.794 USD: con số ta muốn tái tạo

* ------------------------------------------------------------------------------
* BƯỚC 2. TẠO MẪU QUAN SÁT: NSW (được đào tạo) + CPS (đối chứng)
* ------------------------------------------------------------------------------
keep if treat == 1
append using "$url/cps_mixtape.dta"
gen age2  = age^2
gen educ2 = educ^2
gen u74   = (re74 == 0)
gen u75   = (re75 == 0)
* Nhãn cho các biến vừa tạo (biến của mẫu NSW giữ nhãn sau append)
label variable age2  "Tuổi bình phương"
label variable educ2 "Số năm đi học bình phương"
label variable u74   "Không có thu nhập năm 1974 (1 = có)"
label variable u75   "Không có thu nhập năm 1975 (1 = có)"
label values treat treatlb

* Biến cho mô hình propensity score (đặc tả của Dehejia & Wahba)
global X  "age age2 educ educ2 black hisp marr nodegree re74 re75 u74 u75"
* Biến cho MDM: biến liên tục (Xc) và biến nhị phân (Xb)
global Xc "age educ re74 re75"
global Xb "black hisp marr nodegree u74 u75"

* Hai nhóm khác nhau thế nào trước can thiệp?
tabstat age educ black marr nodegree re74 re75, by(treat) stat(mean)

* So sánh thô và OLS có kiểm soát
reg re78 treat, robust
luu
reg re78 treat $X, robust
luu

* ------------------------------------------------------------------------------
* BƯỚC 3. PROPENSITY SCORE VÀ VÙNG HỖ TRỢ CHUNG
* ------------------------------------------------------------------------------
logit treat $X
predict ps, pr
label variable ps "Propensity score: P(treat = 1 | X)"
sum ps if treat == 1
sum ps if treat == 0
* PS của CPS dồn sát 0 nên vẽ trên thang log-odds cho dễ nhìn
gen lps = ln(ps / (1 - ps))
label variable lps "Log-odds của propensity score"
twoway (kdensity lps if treat == 1, lcolor(red)) (kdensity lps if treat == 0, lcolor(blue)), ///
    legend(label(1 "NSW (được đào tạo)") label(2 "CPS (đối chứng)")) ///
    title("Phân phối propensity score (log-odds)") xtitle("ln[ps/(1-ps)]")

* ------------------------------------------------------------------------------
* BƯỚC 4A. MATCHING / REWEIGHTING DỰA TRÊN PROPENSITY SCORE
* ------------------------------------------------------------------------------
* (a) PSM 1 láng giềng gần nhất, SE Abadie–Imbens
teffects psmatch (re78) (treat $X), atet
luu

* (b) PSM 5 láng giềng
teffects psmatch (re78) (treat $X), atet nneighbor(5)
luu

* (c) PSM có caliper + common support, rồi kiểm tra cân bằng
psmatch2 treat $X, outcome(re78) logit neighbor(1) caliper(0.01) common
mat R = R \ (r(att), r(seatt), r(att) - $rct)
pstest $X, both

* (d) Kernel matching
kmatch ps treat $X (re78)
luu

* (e) IPW cho ATT: trọng số đối chứng = ps/(1-ps)
gen w_att = cond(treat == 1, 1, ps/(1 - ps))
label variable w_att "Trọng số IPW cho ATT"
reg re78 treat [pw = w_att]
luu

* (f) Doubly robust: IPW + hồi quy có biến kiểm soát
reg re78 treat $X [pw = w_att]
luu

* ------------------------------------------------------------------------------
* BƯỚC 4B. MAHALANOBIS DISTANCE MATCHING (MDM)
* Ghép trực tiếp theo X, không qua propensity score.
* Khoảng cách Mahalanobis = khoảng cách Euclid sau khi chuẩn hóa X bằng
* ma trận hiệp phương sai của X (biến có phương sai lớn như re74 không lấn át).
* ------------------------------------------------------------------------------
* (g) MDM 1 láng giềng
teffects nnmatch (re78 $Xc $Xb) (treat), atet
luu

* (h) MDM + hiệu chỉnh chệch (Abadie & Imbens 2011):
*     ghép theo nhiều biến liên tục không bao giờ khớp hoàn toàn; phần chênh lệch
*     X còn lại được hiệu chỉnh bằng hồi quy tuyến tính của re78 theo Xc
teffects nnmatch (re78 $Xc $Xb) (treat), atet biasadj($Xc)
luu

* (i) Thêm ghép chính xác (exact) trên các biến nhị phân + hiệu chỉnh chệch.
*     Ở đây kết quả trùng (h): Mahalanobis vốn đã ghép đúng các biến nhị phân,
*     ematch() chỉ biến điều đó thành một ràng buộc bắt buộc
teffects nnmatch (re78 $Xc $Xb) (treat), atet ematch($Xb) biasadj($Xc)

* (j) MDM 5 láng giềng + hiệu chỉnh chệch
teffects nnmatch (re78 $Xc $Xb) (treat), atet nneighbor(5) biasadj($Xc)
luu

* ------------------------------------------------------------------------------
* BƯỚC 5. MATCHING + DiD: matching trên THAY ĐỔI thu nhập (1975 -> 1978)
* ------------------------------------------------------------------------------
* Lấy chênh lệch loại bỏ khác biệt cố định giữa hai nhóm; Smith & Todd (2005)
gen dre = re78 - re75
label variable dre "Thay đổi thu nhập 1975 -> 1978 (USD)"
* PSM-DiD
teffects psmatch (dre) (treat $X), atet
luu
* IPW-DiD và DR-DiD
reg dre treat [pw = w_att]
luu
reg dre treat $X [pw = w_att]
luu
* MDM-DiD có hiệu chỉnh chệch
teffects nnmatch (dre $Xc $Xb) (treat), atet biasadj($Xc)
luu

* --- Cách viết dạng panel giống do-file mẫu PSM_DID: TWFE có trọng số IPW ---
preserve
gen id = _n
keep id treat w_att re74 re75 re78
reshape long re, i(id) j(year)
replace year = 1900 + year
gen post = (year == 1978)
gen treat_post = treat * post
label variable re         "Thu nhập thực (USD)"
label variable year       "Năm"
label variable post       "Sau chương trình (1 = năm 1978)"
label variable treat_post "Tương tác treat x post (hệ số DiD)"
xtset id year
* DiD thường (không trọng số) và PSM-DiD (trọng số IPW), chỉ dùng 1975 và 1978
xtreg re treat_post i.post if year != 1974, fe vce(cluster id)
luu
xtreg re treat_post i.post if year != 1974 [pw = w_att], fe vce(cluster id)

* --- Đồ thị xu hướng: NSW vs CPS gốc vs CPS sau khi gán trọng số ---
gen rew = re * w_att
bysort treat year: egen num = total(rew)
bysort treat year: egen den = total(w_att)
gen m_w = num / den
bysort treat year: egen m_raw = mean(re)
label variable m_w   "Thu nhập TB có trọng số PSM"
label variable m_raw "Thu nhập TB gốc"
collapse (mean) m_w m_raw, by(treat year)
twoway (connected m_raw year if treat == 1, lcolor(red)) ///
       (connected m_raw year if treat == 0, lcolor(gray) lpattern(dash)) ///
       (connected m_w year if treat == 0, lcolor(blue)), ///
       xline(1976.5, lpattern(dot)) xlabel(1974 1975 1978) ///
       legend(order(1 "NSW (được đào tạo)" 2 "CPS gốc" 3 "CPS có trọng số PSM")) ///
       title("Thu nhập trung bình 1974–1978") ytitle("USD") xtitle("Năm")
restore

* ------------------------------------------------------------------------------
* BƯỚC 6. BẢNG TỔNG HỢP: mỗi phương pháp cách đáp án RCT bao xa?
* ------------------------------------------------------------------------------
matrix colnames R = "Uoc_luong" "SE" "Lech_RCT"
matrix rownames R = "RCT" "So_sanh_tho" "OLS_co_X" ///
    "PSM_1NN" "PSM_5NN" "PSM_caliper" "Kernel" "IPW" "DR" ///
    "MDM_1NN" "MDM_biasadj" "MDM_5NN_bias" ///
    "PSM_DiD" "IPW_DiD" "DR_DiD" "MDM_DiD_bias" "DiD_khong_TS"
matlist R, format(%9.0f)
