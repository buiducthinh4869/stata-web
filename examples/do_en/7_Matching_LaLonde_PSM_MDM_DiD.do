* ==============================================================================
* DO-FILE 7: MATCHING METHODS
*   PSM, kernel, IPW, doubly robust, Mahalanobis (MDM) and matching + DiD
* Data: LaLonde (1986) / Dehejia & Wahba (1999), versions on the Mixtape GitHub repository
*   - nsw_mixtape: the NSW experiment (185 trainees, 260 randomised controls)
*   - cps_mixtape: 15,992 people from the CPS (a non-experimental comparison group)
* Idea: the RCT gives us the "right answer". We drop the randomised controls, replace
* them with the CPS, and see how close each matching method gets to that answer.
* At the end there is a summary table of every estimate (matrix R).
* ==============================================================================
clear all
set seed 2026
global url "https://raw.githubusercontent.com/scunning1975/mixtape/master"

* Small program: store the first coefficient, its standard error and the gap from the
* RCT answer ($rct) of the last estimation command as a new row of the results matrix R
capture program drop store_est
program define store_est
    mat b = e(b)
    mat V = e(V)
    mat R = nullmat(R) \ (b[1,1], sqrt(V[1,1]), b[1,1] - $rct)
end

* ------------------------------------------------------------------------------
* STEP 1. THE ANSWER FROM THE RCT
* ------------------------------------------------------------------------------
use "$url/nsw_mixtape.dta", clear

* Variable labels (the original data have none)
label variable data_id  "Sample source (Dehejia-Wahba = NSW; CPS1 = CPS controls)"
label variable treat    "Took part in the NSW training programme (1 = yes)"
label variable age      "Age (years)"
label variable educ     "Years of schooling"
label variable black    "Black (1 = yes)"
label variable hisp     "Hispanic (1 = yes)"
label variable marr     "Married (1 = yes)"
label variable nodegree "No high-school diploma (1 = yes)"
label variable re74     "Real earnings 1974 (USD)"
label variable re75     "Real earnings 1975 (USD)"
label variable re78     "Real earnings 1978 (USD) - outcome"
label define treatlb 0 "Control" 1 "Trained"
label values treat treatlb
describe

reg re78 treat, robust
global rct = _b[treat]
store_est
* -> Experimental ATT ≈ 1,794 USD: the number we want to recover

* ------------------------------------------------------------------------------
* STEP 2. BUILD THE OBSERVATIONAL SAMPLE: NSW (trained) + CPS (controls)
* ------------------------------------------------------------------------------
keep if treat == 1
append using "$url/cps_mixtape.dta"
gen age2  = age^2
gen educ2 = educ^2
gen u74   = (re74 == 0)
gen u75   = (re75 == 0)
* Labels for the new variables (NSW variables keep their labels after append)
label variable age2  "Age squared"
label variable educ2 "Years of schooling squared"
label variable u74   "No earnings in 1974 (1 = yes)"
label variable u75   "No earnings in 1975 (1 = yes)"
label values treat treatlb

* Variables for the propensity-score model (Dehejia & Wahba specification)
global X  "age age2 educ educ2 black hisp marr nodegree re74 re75 u74 u75"
* Variables for MDM: continuous (Xc) and binary (Xb)
global Xc "age educ re74 re75"
global Xb "black hisp marr nodegree u74 u75"

* How do the two groups differ before treatment?
tabstat age educ black marr nodegree re74 re75, by(treat) stat(mean)

* Raw comparison and OLS with controls
reg re78 treat, robust
store_est
reg re78 treat $X, robust
store_est

* ------------------------------------------------------------------------------
* STEP 3. PROPENSITY SCORE AND COMMON SUPPORT
* ------------------------------------------------------------------------------
logit treat $X
predict ps, pr
label variable ps "Propensity score: P(treat = 1 | X)"
sum ps if treat == 1
sum ps if treat == 0
* CPS scores pile up near 0, so plot them on the log-odds scale
gen lps = ln(ps / (1 - ps))
label variable lps "Log-odds of the propensity score"
twoway (kdensity lps if treat == 1, lcolor(red)) (kdensity lps if treat == 0, lcolor(blue)), ///
    legend(label(1 "NSW (trained)") label(2 "CPS (controls)")) ///
    title("Distribution of the propensity score (log-odds)") xtitle("ln[ps/(1-ps)]") ytitle("Density")

* ------------------------------------------------------------------------------
* STEP 4A. MATCHING / REWEIGHTING ON THE PROPENSITY SCORE
* ------------------------------------------------------------------------------
* (a) PSM with 1 nearest neighbour, Abadie-Imbens SE
teffects psmatch (re78) (treat $X), atet
store_est

* (b) PSM with 5 neighbours
teffects psmatch (re78) (treat $X), atet nneighbor(5)
store_est

* (c) PSM with a caliper + common support, then check balance
psmatch2 treat $X, outcome(re78) logit neighbor(1) caliper(0.01) common
mat R = R \ (r(att), r(seatt), r(att) - $rct)
pstest $X, both

* --- GRAPH: common support BEFORE and AFTER PSM ---
* Green line = matched controls (psmatch2's _weight): if matching works, it should
* almost coincide with the red line of the trained group
twoway (kdensity lps if treat == 1 & _support == 1, lcolor(red)) ///
       (kdensity lps if treat == 0, lcolor(blue) lpattern(dash)) ///
       (kdensity lps if treat == 0 & _weight > 0 & _weight < . [aw = _weight], lcolor(green)), ///
       legend(order(1 "NSW (trained)" 2 "Raw CPS" 3 "CPS after PSM matching")) ///
       title("Propensity score before and after matching") xtitle("ln[ps/(1-ps)]") ytitle("Density")

* (d) Kernel matching
kmatch ps treat $X (re78)
store_est

* (e) IPW for the ATT: control weight = ps/(1-ps)
gen w_att = cond(treat == 1, 1, ps/(1 - ps))
label variable w_att "IPW weight for the ATT"
reg re78 treat [pw = w_att]
store_est

* (f) Doubly robust: IPW + regression with controls
reg re78 treat $X [pw = w_att]
store_est

* --- GRAPH: covariate balance (love plot) ---
* Standardised difference (%) = 100 x (mean trained - mean control) / pooled SD
* (the denominator uses pre-matching variances, as pstest does). Rule: |difference| < 10% is balanced.
local nv : word count $X
local k = `nv' + 1
foreach v of global X {
    local --k
    quietly sum `v' if treat == 1
    local m1 = r(mean)
    local s1 = r(Var)
    quietly sum `v' if treat == 0
    local m0 = r(mean)
    local sd = sqrt((`s1' + r(Var)) / 2)
    quietly sum `v' if treat == 1 & _support == 1
    local mt = r(mean)
    quietly sum `v' if treat == 0 & _weight > 0 & _weight < . [aw = _weight]
    local mp = r(mean)
    quietly sum `v' if treat == 0 [aw = w_att]
    local mw = r(mean)
    mat B = nullmat(B) \ (`k', 100*(`m1' - `m0')/`sd', 100*(`mt' - `mp')/`sd', 100*(`m1' - `mw')/`sd')
}
preserve
clear
svmat B, names(col)
rename (c1 c2 c3 c4) (vnum before psm ipw)
* Y-axis labels = variable names (defined after clear, since clear also drops value labels)
local k = `nv' + 1
foreach v of global X {
    local --k
    label define vnumlb `k' "`v'", add
}
label values vnum vnumlb
twoway (scatter vnum before, msymbol(O) mcolor(red)) ///
       (scatter vnum psm, msymbol(D) mcolor(green)) ///
       (scatter vnum ipw, msymbol(T) mcolor(blue)), ///
       xline(-10 10, lpattern(dash) lcolor(gray)) xline(0, lcolor(black)) ///
       ylabel(1(1)`nv', valuelabel angle(0)) ///
       legend(order(1 "Before matching" 2 "After PSM (caliper)" 3 "After IPW")) ///
       title("Covariate balance before and after adjustment") ///
       xtitle("Standardised difference (%)") ytitle("")
restore

* ------------------------------------------------------------------------------
* STEP 4B. MAHALANOBIS DISTANCE MATCHING (MDM)
* Match directly on X, without a propensity score.
* Mahalanobis distance = Euclidean distance after scaling X by its covariance
* matrix (so high-variance variables such as re74 do not dominate).
* ------------------------------------------------------------------------------
* (g) MDM with 1 neighbour
teffects nnmatch (re78 $Xc $Xb) (treat), atet
store_est

* (h) MDM + bias adjustment (Abadie & Imbens 2011):
*     matching on several continuous variables is never exact; the remaining
*     difference in X is corrected by a linear regression of re78 on Xc
teffects nnmatch (re78 $Xc $Xb) (treat), atet biasadj($Xc)
store_est

* (i) Add exact matching on the binary variables + bias adjustment.
*     Here the result equals (h): Mahalanobis already matched the binary variables
*     exactly, and ematch() only turns that into a hard constraint
teffects nnmatch (re78 $Xc $Xb) (treat), atet ematch($Xb) biasadj($Xc)

* (j) MDM with 5 neighbours + bias adjustment
teffects nnmatch (re78 $Xc $Xb) (treat), atet nneighbor(5) biasadj($Xc)
store_est

* ------------------------------------------------------------------------------
* STEP 5. MATCHING + DiD: matching on the CHANGE in earnings (1975 -> 1978)
* ------------------------------------------------------------------------------
* Differencing removes fixed differences between the groups; Smith & Todd (2005)
gen dre = re78 - re75
label variable dre "Change in earnings 1975 -> 1978 (USD)"
* PSM-DiD
teffects psmatch (dre) (treat $X), atet
store_est
* IPW-DiD and DR-DiD
reg dre treat [pw = w_att]
store_est
reg dre treat $X [pw = w_att]
store_est
* MDM-DiD with bias adjustment
teffects nnmatch (dre $Xc $Xb) (treat), atet biasadj($Xc)
store_est

* --- Panel form, as in a typical PSM-DiD do-file: TWFE with IPW weights ---
preserve
gen id = _n
keep id treat w_att re74 re75 re78
reshape long re, i(id) j(year)
replace year = 1900 + year
gen post = (year == 1978)
gen treat_post = treat * post
label variable re         "Real earnings (USD)"
label variable year       "Year"
label variable post       "After the programme (1 = 1978)"
label variable treat_post "treat x post interaction (DiD coefficient)"
xtset id year
* Plain DiD (unweighted) and PSM-DiD (IPW weights), using only 1975 and 1978
xtreg re treat_post i.post if year != 1974, fe vce(cluster id)
store_est
xtreg re treat_post i.post if year != 1974 [pw = w_att], fe vce(cluster id)

* --- Trend graph: NSW vs raw CPS vs reweighted CPS ---
gen rew = re * w_att
bysort treat year: egen num = total(rew)
bysort treat year: egen den = total(w_att)
gen m_w = num / den
bysort treat year: egen m_raw = mean(re)
label variable m_w   "Mean earnings, PSM-weighted"
label variable m_raw "Mean earnings, raw"
collapse (mean) m_w m_raw, by(treat year)
twoway (connected m_raw year if treat == 1, lcolor(red)) ///
       (connected m_raw year if treat == 0, lcolor(gray) lpattern(dash)) ///
       (connected m_w year if treat == 0, lcolor(blue)), ///
       xline(1976.5, lpattern(dot)) xlabel(1974 1975 1978) ///
       legend(order(1 "NSW (trained)" 2 "Raw CPS" 3 "PSM-weighted CPS")) ///
       title("Mean earnings 1974–1978") ytitle("USD") xtitle("Year")
restore

* ------------------------------------------------------------------------------
* STEP 6. SUMMARY TABLE: how far is each method from the RCT answer?
* ------------------------------------------------------------------------------
matrix colnames R = "Estimate" "SE" "Gap_RCT"
matrix rownames R = "RCT" "Naive_diff" "OLS_with_X" ///
    "PSM_1NN" "PSM_5NN" "PSM_caliper" "Kernel" "IPW" "DR" ///
    "MDM_1NN" "MDM_biasadj" "MDM_5NN_bias" ///
    "PSM_DiD" "IPW_DiD" "DR_DiD" "MDM_DiD_bias" "DiD_unweighted"
matlist R, format(%9.0f)

* --- GRAPH: every estimate against the RCT answer (forest plot) ---
* Each dot is an estimate, each bar a 95% confidence interval,
* the vertical red line is the RCT answer. The "naive" row (-8,498) is dropped so the axis is not stretched.
local rnames : rownames R
preserve
clear
svmat R, names(col)
rename (Estimate SE Gap_RCT) (est se gap)
gen ord = _n
drop if ord == 2
gen pp = _N - _n + 1
gen lo = est - 1.96 * se
gen hi = est + 1.96 * se
local k = 0
foreach t of local rnames {
    local ++k
    if `k' != 2 {
        quietly sum pp if ord == `k'
        label define pplb `=r(mean)' "`t'", add
    }
}
label values pp pplb
twoway (rcap lo hi pp, horizontal lcolor(gs8)) ///
       (scatter pp est if ord > 1, msymbol(O) mcolor(navy)) ///
       (scatter pp est if ord == 1, msymbol(D) mcolor(red)), ///
       xline($rct, lcolor(red) lpattern(dash)) ///
       ylabel(1(1)`=_N', valuelabel angle(0)) legend(off) ///
       title("How far is each method from the RCT answer?") ///
       xtitle("ATET estimate (USD) and 95% CI; red line = RCT") ytitle("")
restore
