* ==============================================================================
* DO-FILE 1: CÁC LỆNH STATA CƠ BẢN
* Dữ liệu: auto.dta (74 mẫu xe ô tô bán ở Mỹ năm 1978), bộ dữ liệu ví dụ kinh điển
*          của Stata, tải trực tiếp từ GitHub của Mixtape.
* Nội dung:
*   1. Nạp và xem dữ liệu        5. Gộp, đổi cấu trúc dữ liệu (collapse, merge)
*   2. Thống kê mô tả            6. Hồi quy và kiểm định
*   3. Tạo và sửa biến           7. Biểu đồ
*   4. Điều kiện if/in, by       8. Macro, vòng lặp, kết quả trả về (r(), e())
* ==============================================================================
clear all
set seed 2026
global url "https://raw.githubusercontent.com/scunning1975/mixtape/master"

* ------------------------------------------------------------------------------
* 1. NẠP VÀ XEM DỮ LIỆU
* ------------------------------------------------------------------------------
use "$url/auto.dta", clear
describe                    // danh sách biến, kiểu biến, nhãn
list make price mpg foreign in 1/5   // xem 5 dòng đầu
count                       // số quan sát
count if foreign == 1       // số xe nhập khẩu

* ------------------------------------------------------------------------------
* 2. THỐNG KÊ MÔ TẢ
* ------------------------------------------------------------------------------
summarize price mpg weight length
summarize price, detail     // phân vị, độ lệch, độ nhọn
tabulate foreign            // bảng tần suất một chiều
tabulate rep78 foreign      // bảng chéo hai chiều
tabulate rep78 foreign, row // thêm tỷ lệ % theo dòng
tabstat price mpg weight, by(foreign) stat(mean sd n)
correlate price mpg weight length

* ------------------------------------------------------------------------------
* 3. TẠO VÀ SỬA BIẾN
* ------------------------------------------------------------------------------
gen price_k   = price / 1000              // giá tính theo nghìn USD
gen lnprice   = ln(price)                 // log giá
gen heavy     = (weight > 3000)           // biến giả: xe nặng hơn 3.000 lbs
gen weight2   = weight^2
label variable price_k "Giá xe (nghìn USD)"
label variable lnprice "Log giá xe"
label variable heavy   "Xe nặng trên 3.000 lbs (1 = có)"
label define heavylb 0 "Nhẹ" 1 "Nặng"
label values heavy heavylb
tabulate heavy

* replace: sửa giá trị theo điều kiện
gen mpg_group = 1
replace mpg_group = 2 if mpg >= 20
replace mpg_group = 3 if mpg >= 25
label define mpglb 1 "Dưới 20" 2 "20-24" 3 "Từ 25"
label values mpg_group mpglb
tabulate mpg_group

* egen: hàm cho cả nhóm
egen price_mean_type = mean(price), by(foreign)   // giá TB theo loại xe
egen price_rank      = rank(price)                // thứ hạng theo giá
egen price_std       = std(price)                 // chuẩn hóa (mean 0, sd 1)
list make price price_mean_type price_rank in 1/5

* Biến thiếu (missing): rep78 có 5 giá trị thiếu
misstable summarize
count if missing(rep78)

* ------------------------------------------------------------------------------
* 4. ĐIỀU KIỆN if/in VÀ by
* ------------------------------------------------------------------------------
summarize price if foreign == 0
summarize price if foreign == 1 & mpg > 25
sort price
list make price in -3/l          // 3 xe đắt nhất
bysort foreign: summarize price mpg
bysort foreign (price): gen thu_tu = _n    // thứ tự giá trong từng nhóm
list make foreign price thu_tu if thu_tu == 1

* ------------------------------------------------------------------------------
* 5. GỘP VÀ GHÉP DỮ LIỆU
* ------------------------------------------------------------------------------
* collapse: tính trung bình theo nhóm (preserve/restore để giữ dữ liệu gốc)
preserve
collapse (mean) price mpg (count) n_xe = price, by(rep78)
list
restore

* merge: ghép bảng trung bình theo loại xe vào dữ liệu gốc
preserve
collapse (mean) price_tb_loai = price, by(foreign)
tempfile tb
save `tb'
restore
merge m:1 foreign using `tb'
tabulate _merge
drop _merge

* ------------------------------------------------------------------------------
* 6. HỒI QUY VÀ KIỂM ĐỊNH
* ------------------------------------------------------------------------------
regress price mpg weight foreign
regress price mpg weight foreign, robust     // sai số chuẩn vững
test mpg weight                              // kiểm định đồng thời
predict price_hat, xb                        // giá trị dự báo
predict resid, residuals                     // phần dư
regress lnprice mpg weight i.foreign i.rep78, robust  // biến phân loại với i.
eststo clear
eststo m1: regress price mpg, robust
eststo m2: regress price mpg weight, robust
eststo m3: regress price mpg weight foreign, robust
esttab m1 m2 m3, se r2 star(* 0.10 ** 0.05 *** 0.01)
logit foreign price mpg weight
margins, dydx(*)                             // tác động biên trung bình lên xác suất

* ------------------------------------------------------------------------------
* 7. BIỂU ĐỒ
* ------------------------------------------------------------------------------
histogram price, frequency title("Phân phối giá xe") xtitle("Giá (USD)")
twoway (scatter price weight if foreign == 0, mcolor(navy)) ///
       (scatter price weight if foreign == 1, mcolor(maroon)) ///
       (lfit price weight), ///
       legend(order(1 "Xe trong nước" 2 "Xe nhập khẩu" 3 "Đường hồi quy")) ///
       title("Giá xe và trọng lượng") xtitle("Trọng lượng (lbs)") ytitle("Giá (USD)")
graph bar (mean) price, over(foreign) title("Giá trung bình theo loại xe") ytitle("USD")
graph box mpg, over(foreign) title("Mức tiêu hao nhiên liệu theo loại xe")

* ------------------------------------------------------------------------------
* 8. MACRO, VÒNG LẶP VÀ KẾT QUẢ TRẢ VỀ
* ------------------------------------------------------------------------------
* local: chỉ tồn tại trong do-file đang chạy; global: tồn tại suốt phiên làm việc
local bien "price mpg weight"
global kiemsoat "weight foreign"

* Kết quả trả về: summarize lưu r(), hồi quy lưu e()
summarize price
return list
display "Giá trung bình = " r(mean) ", độ lệch chuẩn = " r(sd)
regress price mpg $kiemsoat
ereturn list
display "Hệ số của mpg = " _b[mpg] ", sai số chuẩn = " _se[mpg]

* foreach: lặp qua danh sách biến
foreach v of local bien {
    quietly summarize `v'
    display "`v': trung bình = " %9.2f r(mean) ", nhỏ nhất = " r(min) ", lớn nhất = " r(max)
}

* forvalues: lặp qua dãy số
forvalues k = 3/5 {
    quietly count if rep78 == `k'
    display "Số xe có rep78 = `k': " r(N)
}
