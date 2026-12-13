* ==============================================================================
* DO-FILE 4: INSTRUMENTAL VARIABLES (IV) AND TWO-STAGE LEAST SQUARES (2SLS)
* Paper: Card, D. (1995). "Using Geographic Variation in College Proximity to
*        Estimate the Return to Schooling." In Aspects of Labour Market Behaviour.
* Question: by how many percent does one more year of schooling raise wages?
* Problem: high-ability people both study longer and earn more, so OLS is biased.
* Instrument: growing up near a 4-year college (nearc4) lowers the cost of schooling,
*   so people study longer; the assumption is that distance itself has no direct
*   effect on wages.
* Data: card.dta (NLS Young Men, 3,010 men, 1976), downloaded directly from the
*       Mixtape GitHub repository.
* Contents:
*   1. Data                              5. 2SLS and post-estimation tests
*   2. OLS                               6. Weak and over-identified instruments
*   3. First stage (relevance)           7. Discussing the exclusion restriction
*   4. Reduced form and Wald estimate    8. Comparing OLS and IV
* ==============================================================================
clear all
set seed 2026
global url "https://raw.githubusercontent.com/scunning1975/mixtape/master"

* ------------------------------------------------------------------------------
* 1. DATA
* ------------------------------------------------------------------------------
use "$url/card.dta", clear
keep id lwage educ nearc4 nearc2 exper expersq black south smsa smsa66 ///
     reg661-reg669 IQ fatheduc motheduc KWW married
label variable lwage    "Log hourly wage (1976)"
label variable educ     "Years of schooling"
label variable nearc4   "Grew up near a 4-year college (1 = yes)"
label variable nearc2   "Grew up near a 2-year college (1 = yes)"
label variable exper    "Years of experience"
label variable expersq  "Experience squared"
label variable black    "Black (1 = yes)"
label variable south    "Lived in the South in 1976 (1 = yes)"
label variable smsa     "Lived in a metro area in 1976 (1 = yes)"
label variable smsa66   "Lived in a metro area in 1966 (1 = yes)"
label variable IQ       "IQ score"
label variable fatheduc "Father's years of schooling"
label variable motheduc "Mother's years of schooling"
label variable KWW      "Knowledge of the World of Work score"
label define nearlb 0 "Far from college" 1 "Near college"
label values nearc4 nearlb

global X "exper expersq black south smsa smsa66 reg661 reg662 reg663 reg664 reg665 reg666 reg667 reg668"
summarize lwage educ nearc4 exper black south smsa
tabstat lwage educ, by(nearc4) stat(mean sd n)

* ------------------------------------------------------------------------------
* 2. OLS: the return to schooling (possibly biased by unobserved ability)
* ------------------------------------------------------------------------------
eststo clear
eststo ols: reg lwage educ $X, robust

* ------------------------------------------------------------------------------
* 3. FIRST STAGE: is the instrument related to the endogenous variable? (relevance)
* ------------------------------------------------------------------------------
eststo fs: reg educ nearc4 $X, robust
test nearc4                       // instrument F; rule of thumb: F > 10
* Graph: mean years of schooling by distance to college
preserve
collapse (mean) educ_mean = educ (sd) sd = educ (count) n = educ, by(nearc4)
gen lo = educ_mean - 1.96 * sd / sqrt(n)
gen hi = educ_mean + 1.96 * sd / sqrt(n)
twoway (bar educ_mean nearc4, barwidth(0.6) color(navy%70)) (rcap lo hi nearc4, lcolor(black)), ///
       xlabel(0 "Far from college" 1 "Near college") ylabel(12(0.5)14) yscale(range(12 14)) legend(off) ///
       title("First stage: years of schooling by distance to college") ///
       xtitle("") ytitle("Mean years of schooling")
restore

* ------------------------------------------------------------------------------
* 4. REDUCED FORM AND THE WALD ESTIMATE
* IV = (effect of the instrument on wages) / (effect of the instrument on schooling)
* ------------------------------------------------------------------------------
eststo rf: reg lwage nearc4 $X, robust
quietly reg lwage nearc4 $X, robust
local rf = _b[nearc4]
quietly reg educ nearc4 $X, robust
local fs = _b[nearc4]
display "Reduced form = " %6.4f `rf' ";  First stage = " %6.4f `fs' ";  IV = RF/FS = " %6.4f `rf'/`fs'

* ------------------------------------------------------------------------------
* 5. 2SLS AND POST-ESTIMATION TESTS
* ------------------------------------------------------------------------------
eststo iv: ivregress 2sls lwage (educ = nearc4) $X, robust
estat firststage          // first-stage F and weak-instrument test
estat endogenous          // is educ really endogenous? (Durbin-Wu-Hausman)
* Note: running the two stages by hand gives the RIGHT coefficient but WRONG standard errors
quietly reg educ nearc4 $X
predict educ_hat, xb
label variable educ_hat "Predicted schooling from the first stage"
reg lwage educ_hat $X, robust

esttab ols fs rf iv, se star(* 0.10 ** 0.05 *** 0.01) keep(educ nearc4) ///
    mtitles("OLS" "First stage" "Reduced form" "2SLS")

* ------------------------------------------------------------------------------
* 6. TWO INSTRUMENTS: OVERIDENTIFICATION TEST
* With more instruments than endogenous variables, we can test whether the instruments
* give the same answer (valid only if at least one instrument is valid).
* ------------------------------------------------------------------------------
ivregress 2sls lwage (educ = nearc4 nearc2) $X, robust
estat firststage
estat overid

* ------------------------------------------------------------------------------
* 7. DISCUSSING THE EXCLUSION RESTRICTION
* It cannot be tested directly. We can check whether the instrument correlates with
* "pre-determined" traits such as ability or parents' schooling. If it does, families
* living near colleges may differ in ways that affect wages directly => doubtful instrument.
* ------------------------------------------------------------------------------
foreach v in IQ KWW fatheduc motheduc {
    quietly reg `v' nearc4 $X, robust
    display "`v': difference by nearc4 = " %7.3f _b[nearc4] " (SE " %6.3f _se[nearc4] ", p = " %5.3f 2*ttail(e(df_r), abs(_b[nearc4]/_se[nearc4])) ")"
}

* ------------------------------------------------------------------------------
* 8. COMPARING OLS AND IV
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
       title("Return to a year of schooling: OLS and IV") ///
       xtitle("") ytitle("Coefficient on educ and 95% CI")
restore

* ------------------------------------------------------------------------------
* INTERPRETATION NOTES
* - OLS: one more year of schooling raises wages by about 7.5%. 2SLS: about 13%.
* - IV above OLS may reflect (i) measurement error in schooling biasing OLS toward 0,
*   or (ii) IV measuring a LATE: the return for people who study longer ONLY because
*   they live near a college (often poorer, with high marginal cost and high return).
* - The IV confidence interval is much wider: the price of using an instrument.
* - The first-stage F is about 14 (one instrument): above 10 but not comfortable;
*   Lee et al. (2022) show F of about 104 is needed for the usual t test to be reliable
*   => also report weak-instrument-robust intervals (Anderson-Rubin) in a paper.
* - Endogeneity test (p ≈ 0.27): cannot reject exogenous educ, because IV is so imprecise.
* ==============================================================================
