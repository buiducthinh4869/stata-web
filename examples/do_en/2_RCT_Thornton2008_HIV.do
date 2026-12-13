* ==============================================================================
* DO-FILE 2: RANDOMISED CONTROLLED TRIAL (RCT)
* Paper: Thornton, R. (2008). "The Demand for, and Impact of, Learning HIV Status."
*        American Economic Review 98(5): 1829-1863.
* Design: in Malawi, people tested for HIV at home were RANDOMLY offered a cash
*   incentive (0 to 300 kwacha) for going to a centre to collect their result.
*   Question: does a small amount of money raise the share who learn their status?
* Data: thornton_hiv.dta, downloaded directly from the Mixtape GitHub repository.
* Contents:
*   1. Load data, select sample     4. Dose-response
*   2. Balance checks               5. Heterogeneous effects
*   3. Estimating the ATE           6. Randomization inference
* ==============================================================================
clear all
set seed 2026
global url "https://raw.githubusercontent.com/scunning1975/mixtape/master"

* ------------------------------------------------------------------------------
* 1. LOAD DATA AND SELECT SAMPLE
* ------------------------------------------------------------------------------
use "$url/thornton_hiv.dta", clear
keep if MainSample == 1            // the paper's main analysis sample
replace hiv2004 = . if hiv2004 == -1   // -1 = indeterminate result

label variable got      "Collected HIV test result (1 = yes)"
label variable any      "Offered any incentive (1 = yes)"
label variable Ti       "Incentive amount (kwacha)"
label variable tinc     "Incentive amount (hundred kwacha)"
label variable distvct  "Distance to test centre (km)"
label variable age      "Age"
label variable male     "Male (1 = yes)"
label variable educ2004 "Years of schooling"
label variable mar      "Married (1 = yes)"
label variable hiv2004  "HIV positive (1 = yes)"
label variable land2004 "Owns land (1 = yes)"
label variable tb       "Tested for HIV before (1 = yes)"
label variable villnum  "Village ID"
label define anylb 0 "No" 1 "Yes"
label define sitelb 1 "Mchinji" 2 "Balaka" 3 "Rumphi"
label values site sitelb
label variable site "District (randomisation stratum)"
label values any anylb

describe got any Ti tinc distvct age male educ2004 mar hiv2004 villnum
tabulate Ti                         // 5 randomly assigned incentive levels
tabulate any
* The share offered an incentive DIFFERS across the 3 districts (much lower in Rumphi)
tabulate site any, row

global X "age male educ2004 mar land2004 tb hiv2004 distvct"

* ------------------------------------------------------------------------------
* 2. BALANCE CHECKS
* If randomisation worked, PRE-treatment characteristics should be similar in both groups.
* Use regressions with standard errors clustered by village rather than simple t-tests.
* ------------------------------------------------------------------------------
tabstat $X, by(any) stat(mean)

* (a) Raw comparison: some variables differ (age, schooling, land)...
foreach v of global X {
    quietly reg `v' any, vce(cluster villnum)
    mat bal = nullmat(bal) \ (_b[_cons], _b[_cons] + _b[any], _b[any], _se[any], 2*ttail(e(df_r), abs(_b[any]/_se[any])))
}
matrix rownames bal = $X
matrix colnames bal = "Mean_no" "Mean_yes" "Difference" "SE" "p_value"
matlist bal, format(%9.3f)

* (b) ...because the probability of an incentive differs across districts, and the
*     districts differ in schooling and land. Randomisation holds only WITHIN districts,
*     so compare within district (add district fixed effects i.site).
foreach v of global X {
    quietly reg `v' any i.site, vce(cluster villnum)
    mat bal2 = nullmat(bal2) \ (_b[any], _se[any], 2*ttail(e(df_r), abs(_b[any]/_se[any])))
}
matrix rownames bal2 = $X
matrix colnames bal2 = "Difference" "SE" "p_value"
matlist bal2, format(%9.3f)

* Joint test: do the characteristics predict receiving an incentive?
reg any $X i.site, vce(cluster villnum)
testparm $X

* ------------------------------------------------------------------------------
* 3. ESTIMATING THE AVERAGE TREATMENT EFFECT (ATE)
* ------------------------------------------------------------------------------
* (a) Simple difference in means
ttest got, by(any)
* (b) Regression with standard errors clustered by village (many people per village)
eststo clear
eststo r1: reg got any, vce(cluster villnum)
* (c) Add controls and district fixed effects: the coefficient barely moves
eststo r2: reg got any $X i.site, vce(cluster villnum)
* (d) Continuous incentive amount and distance
gen tinc2 = tinc^2
label variable tinc2 "Incentive amount squared"
eststo r3: reg got any tinc tinc2 $X i.site, vce(cluster villnum)
esttab r1 r2 r3, se star(* 0.10 ** 0.05 *** 0.01) keep(any tinc tinc2 distvct) ///
    mtitles("Simple" "Controls" "Amount")

* ------------------------------------------------------------------------------
* 4. DOSE-RESPONSE: share collecting results by incentive amount
* (reproduces Figure 4 of the paper)
* ------------------------------------------------------------------------------
preserve
collapse (mean) rate = got (sd) sd = got (count) n = got, by(Ti)
gen se = sd / sqrt(n)
gen lo = rate - 1.96 * se
gen hi = rate + 1.96 * se
list Ti rate n
twoway (bar rate Ti, barwidth(35) color(navy%70)) ///
       (rcap lo hi Ti, lcolor(black)), ///
       xlabel(0 50 100 200 300) ylabel(0(.2)1) legend(off) ///
       title("Share collecting HIV results by incentive amount") ///
       xtitle("Incentive amount (kwacha)") ytitle("Share collecting result")
restore

* Distance lowers collection (distance is also random, because the
* centre locations were placed at random)
reg got any distvct i.site, vce(cluster villnum)

* ------------------------------------------------------------------------------
* 5. HETEROGENEOUS EFFECTS
* ------------------------------------------------------------------------------
* By sex and by HIV status: interact any with the group indicator
reg got i.any##i.male $X i.site, vce(cluster villnum)
lincom 1.any                    // effect for women
lincom 1.any + 1.any#1.male     // effect for men
reg got i.any##i.hiv2004 age male educ2004 mar land2004 tb distvct i.site, vce(cluster villnum)
lincom 1.any + 1.any#1.hiv2004  // effect for HIV-positive people

* Graph: collection rate by incentive group, split by sex
preserve
collapse (mean) rate = got, by(any male)
gen x = any + 3 * male
twoway (bar rate x if any == 0, barwidth(0.8) color(gs10)) ///
       (bar rate x if any == 1, barwidth(0.8) color(navy)), ///
       xlabel(0.5 "Women" 3.5 "Men") ylabel(0(.2)1) ///
       legend(order(1 "No incentive" 2 "Incentive")) ///
       title("Effect of the incentive by sex") xtitle("") ytitle("Share collecting result")
restore

* ------------------------------------------------------------------------------
* 6. RANDOMIZATION INFERENCE
* Randomly permute the "incentive" label many times and re-estimate each time.
* p-value = share of permuted coefficients larger than the true one (in absolute value).
* No assumption about the error distribution; it relies only on the randomisation itself.
* ------------------------------------------------------------------------------
* Permute within districts (strata) to respect the stratified randomisation
ritest any _b[any], reps(500) seed(2026) strata(site): reg got any i.site

* ------------------------------------------------------------------------------
* INTERPRETATION NOTES
* - The incentive raises the collection rate by about 45 percentage points (from ~34%
*   to ~79%): a very small amount of money changes behaviour a great deal.
* - Adding controls barely changes the coefficient: a sign of good randomisation.
* - Lesson on balance: when the probability of treatment differs across strata
*   (districts), raw comparisons can be misleading; compare within strata (stratum FE).
* - Even the smallest incentive has a large effect: moving from zero to "some" matters
*   more than the size of the amount.
* ==============================================================================
