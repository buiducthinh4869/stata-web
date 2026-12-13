* ==============================================================================
* DO-FILE 1: BASIC STATA COMMANDS
* Data: auto.dta (74 cars sold in the US in 1978), the classic Stata example
*       dataset, downloaded directly from the Mixtape GitHub repository.
* Contents:
*   1. Loading and viewing data     5. Collapsing and merging data
*   2. Descriptive statistics       6. Regression and tests
*   3. Creating and editing vars    7. Graphs
*   4. if/in conditions, by         8. Macros, loops, returned results (r(), e())
* ==============================================================================
clear all
set seed 2026
global url "https://raw.githubusercontent.com/scunning1975/mixtape/master"

* ------------------------------------------------------------------------------
* 1. LOADING AND VIEWING DATA
* ------------------------------------------------------------------------------
use "$url/auto.dta", clear
describe                    // variables, storage types, labels
list make price mpg foreign in 1/5   // first 5 rows
count                       // number of observations
count if foreign == 1       // number of foreign cars

* ------------------------------------------------------------------------------
* 2. DESCRIPTIVE STATISTICS
* ------------------------------------------------------------------------------
summarize price mpg weight length
summarize price, detail     // percentiles, skewness, kurtosis
tabulate foreign            // one-way frequency table
tabulate rep78 foreign      // two-way table
tabulate rep78 foreign, row // add row percentages
tabstat price mpg weight, by(foreign) stat(mean sd n)
correlate price mpg weight length

* ------------------------------------------------------------------------------
* 3. CREATING AND EDITING VARIABLES
* ------------------------------------------------------------------------------
gen price_k   = price / 1000              // price in thousand USD
gen lnprice   = ln(price)                 // log price
gen heavy     = (weight > 3000)           // dummy: car heavier than 3,000 lbs
gen weight2   = weight^2
label variable price_k "Price (thousand USD)"
label variable lnprice "Log price"
label variable heavy   "Heavier than 3,000 lbs (1 = yes)"
label define heavylb 0 "Light" 1 "Heavy"
label values heavy heavylb
tabulate heavy

* replace: change values under a condition
gen mpg_group = 1
replace mpg_group = 2 if mpg >= 20
replace mpg_group = 3 if mpg >= 25
label define mpglb 1 "Below 20" 2 "20-24" 3 "25 and up"
label values mpg_group mpglb
tabulate mpg_group

* egen: functions over groups
egen price_mean_type = mean(price), by(foreign)   // mean price by car type
egen price_rank      = rank(price)                // rank by price
egen price_std       = std(price)                 // standardised (mean 0, sd 1)
list make price price_mean_type price_rank in 1/5

* Missing values: rep78 has 5 missing values
misstable summarize
count if missing(rep78)

* ------------------------------------------------------------------------------
* 4. if/in CONDITIONS AND by
* ------------------------------------------------------------------------------
summarize price if foreign == 0
summarize price if foreign == 1 & mpg > 25
sort price
list make price in -3/l          // 3 most expensive cars
bysort foreign: summarize price mpg
bysort foreign (price): gen order_in_group = _n    // price order within each group
list make foreign price order_in_group if order_in_group == 1

* ------------------------------------------------------------------------------
* 5. COLLAPSING AND MERGING DATA
* ------------------------------------------------------------------------------
* collapse: group means (preserve/restore keeps the original data)
preserve
collapse (mean) price mpg (count) n_cars = price, by(rep78)
list
restore

* merge: attach the mean price by car type to the original data
preserve
collapse (mean) price_mean_by_type = price, by(foreign)
tempfile tb
save `tb'
restore
merge m:1 foreign using `tb'
tabulate _merge
drop _merge

* ------------------------------------------------------------------------------
* 6. REGRESSION AND TESTS
* ------------------------------------------------------------------------------
regress price mpg weight foreign
regress price mpg weight foreign, robust     // robust standard errors
test mpg weight                              // joint test
predict price_hat, xb                        // fitted values
predict resid, residuals                     // residuals
regress lnprice mpg weight i.foreign i.rep78, robust  // factor variables with i.
eststo clear
eststo m1: regress price mpg, robust
eststo m2: regress price mpg weight, robust
eststo m3: regress price mpg weight foreign, robust
esttab m1 m2 m3, se r2 star(* 0.10 ** 0.05 *** 0.01)
logit foreign price mpg weight
margins, dydx(*)                             // average marginal effects on the probability

* ------------------------------------------------------------------------------
* 7. GRAPHS
* ------------------------------------------------------------------------------
histogram price, frequency title("Distribution of car prices") xtitle("Price (USD)")
twoway (scatter price weight if foreign == 0, mcolor(navy)) ///
       (scatter price weight if foreign == 1, mcolor(maroon)) ///
       (lfit price weight), ///
       legend(order(1 "Domestic" 2 "Foreign" 3 "Fitted line")) ///
       title("Car price and weight") xtitle("Weight (lbs)") ytitle("Price (USD)")
graph bar (mean) price, over(foreign) title("Mean price by car type") ytitle("USD")
graph box mpg, over(foreign) title("Fuel economy by car type")

* ------------------------------------------------------------------------------
* 8. MACROS, LOOPS AND RETURNED RESULTS
* ------------------------------------------------------------------------------
* local: exists only in the running do-file; global: exists for the whole session
local vars "price mpg weight"
global controls "weight foreign"

* Returned results: summarize stores r(), estimation commands store e()
summarize price
return list
display "Mean price = " r(mean) ", standard deviation = " r(sd)
regress price mpg $controls
ereturn list
display "Coefficient on mpg = " _b[mpg] ", standard error = " _se[mpg]

* foreach: loop over a list of variables
foreach v of local vars {
    quietly summarize `v'
    display "`v': mean = " %9.2f r(mean) ", min = " r(min) ", max = " r(max)
}

* forvalues: loop over a range of numbers
forvalues k = 3/5 {
    quietly count if rep78 == `k'
    display "Cars with rep78 = `k': " r(N)
}
