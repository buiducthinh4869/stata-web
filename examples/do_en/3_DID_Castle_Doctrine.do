* ==============================================================================
* DO-FILE 3: DIFFERENCE-IN-DIFFERENCES (DiD) WITH STAGGERED TREATMENT TIMING
* Paper: Cheng, C. & Hoekstra, M. (2013). "Does Strengthening Self-Defense Law
*        Deter Crime or Escalate Violence? Evidence from Expansions to Castle
*        Doctrine." Journal of Human Resources 48(3): 821-854.
* Setting: between 2005 and 2009, 21 US states expanded "Castle Doctrine" laws
*   (allowing lethal force in self-defence without a duty to retreat). The other
*   states did not change their laws. Question: did these laws raise homicides?
* Data: castle.dta (50 states x 11 years, 2000-2010), from the Mixtape GitHub repository.
* Contents:
*   1. Data and treatment timing       4. TWFE
*   2. Raw trends                      5. Event study (checking parallel trends)
*   3. Classic 2x2 DiD                 6. Callaway & Sant'Anna (2021)
* Note: the original paper uses population weights; here we estimate without weights
*       so that the methods are comparable.
* ==============================================================================
clear all
set seed 2026
global url "https://raw.githubusercontent.com/scunning1975/mixtape/master"

* ------------------------------------------------------------------------------
* 1. DATA AND TREATMENT TIMING
* ------------------------------------------------------------------------------
use "$url/castle.dta", clear
keep state sid year l_homicide homicide post effyear l_police unemployrt poverty ///
     l_income l_prisoner l_lagprisoner l_exp_subsidy l_exp_pubwelfare blackm_15_24 whitem_15_24 popwt
label variable sid        "State ID"
label variable year       "Year"
label variable homicide   "Homicides per 100,000 population"
label variable l_homicide "Log homicides per 100,000 population"
label variable post       "Law in effect (1 = yes)"
label variable effyear    "Year the law took effect (missing = never)"
label variable unemployrt "Unemployment rate"
label variable poverty    "Poverty rate"
label variable l_police   "Log police per 100,000 population"
label variable l_income   "Log median income"
label variable popwt      "Population weight"
xtset sid year

* Cohort by year of adoption; 0 = never adopted
gen gvar = effyear
replace gvar = 0 if missing(gvar)
label variable gvar "Treatment cohort (0 = never)"
gen ever = (gvar > 0)
label variable ever "State adopted the law (1 = yes)"
label define everlb 0 "Never adopted" 1 "Adopted"
label values ever everlb

* Number of states in each cohort
tabulate gvar if year == 2000
* Characteristics of the two groups of states in 2000 (before any treatment)
tabstat homicide unemployrt poverty l_income if year == 2000, by(ever) stat(mean)

* ------------------------------------------------------------------------------
* 2. RAW TRENDS BY COHORT
* ------------------------------------------------------------------------------
preserve
collapse (mean) l_homicide, by(year gvar)
twoway (connected l_homicide year if gvar == 0, lcolor(black) mcolor(black) lwidth(thick)) ///
       (connected l_homicide year if gvar == 2006, lcolor(red) mcolor(red)) ///
       (connected l_homicide year if gvar == 2007, lcolor(blue) mcolor(blue)) ///
       (connected l_homicide year if gvar == 2008, lcolor(green) mcolor(green)), ///
       xline(2005.5 2006.5 2007.5, lpattern(dot) lcolor(gs10)) ///
       legend(order(1 "Never adopted" 2 "Adopted 2006" 3 "Adopted 2007" 4 "Adopted 2008")) ///
       title("Log homicide rate by group of states") xtitle("Year") ytitle("Log homicides / 100,000")
restore

* ------------------------------------------------------------------------------
* 3. CLASSIC 2x2 DiD: the 2006 cohort versus never-adopting states
* ------------------------------------------------------------------------------
preserve
keep if gvar == 2006 | gvar == 0
gen treat = (gvar == 2006)
gen after = (year >= 2006)
label variable treat "State adopted in 2006"
label variable after "2006 onwards"
* The four cell means
tabulate treat after, summarize(l_homicide) means
* DiD by hand from the four means
quietly sum l_homicide if treat == 1 & after == 1
local a = r(mean)
quietly sum l_homicide if treat == 1 & after == 0
local b = r(mean)
quietly sum l_homicide if treat == 0 & after == 1
local c = r(mean)
quietly sum l_homicide if treat == 0 & after == 0
local d = r(mean)
display "DiD = (" %6.3f `a' " - " %6.3f `b' ") - (" %6.3f `c' " - " %6.3f `d' ") = " %6.3f (`a' - `b') - (`c' - `d')
* The same result by regression
reg l_homicide i.treat##i.after, vce(cluster sid)
restore

* ------------------------------------------------------------------------------
* 4. TWO-WAY FIXED EFFECTS (TWFE) FOR ALL COHORTS
* ------------------------------------------------------------------------------
eststo clear
eststo t1: xtreg l_homicide post i.year, fe vce(cluster sid)
eststo t2: xtreg l_homicide post i.year unemployrt poverty l_income l_police l_prisoner, fe vce(cluster sid)
* As in the original paper: population-weighted regression (larger states weigh more)
eststo t3: reg l_homicide post i.year i.sid [aweight = popwt], vce(cluster sid)
esttab t1 t2 t3, se star(* 0.10 ** 0.05 *** 0.01) keep(post) ///
    mtitles("TWFE" "TWFE + controls" "TWFE pop. weights")
* The post coefficient is about 0.07-0.08: the law raises homicides by roughly 7-8%.
* Unweighted, the standard error is large (not significant); with population weights
* it is significant at 5%, as in the paper.
* Warning: with staggered adoption and effects that change over time, TWFE also uses
* already-treated states as controls => possible bias (Goodman-Bacon 2021).

* ------------------------------------------------------------------------------
* 5. EVENT STUDY: effects by years before/after adoption
* ------------------------------------------------------------------------------
gen rel = year - effyear              // years relative to adoption (missing = never)
label variable rel "Years relative to adoption"
* Bin distant periods: -5 and earlier, +3 and later (few states)
replace rel = -5 if rel < -5 & !missing(rel)
replace rel = 3  if rel > 3  & !missing(rel)
* Dummies for each period, omitting -1 as the reference period
forvalues k = 5(-1)2 {
    gen lead`k' = (rel == -`k')
    label variable lead`k' "`k' years before adoption"
}
forvalues k = 0/3 {
    gen lag`k' = (rel == `k')
    label variable lag`k' "`k' years after adoption"
}
xtreg l_homicide lead5 lead4 lead3 lead2 lag0 lag1 lag2 lag3 i.year, fe vce(cluster sid)
* Joint test of the pre-treatment coefficients (pre-trends)
test lead5 lead4 lead3 lead2

* Store the coefficients in a matrix for plotting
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
       title("Event study (TWFE): effects over time") ///
       xtitle("Years relative to adoption") ytitle("Coefficient and 95% CI")
restore

* ------------------------------------------------------------------------------
* 6. CALLAWAY & SANT'ANNA (2021): compare only with NEVER-treated states
* Avoids the "forbidden comparisons" of TWFE. Each ATT(g,t) is a clean 2x2 DiD,
* then aggregated by cohort or by relative time.
* ------------------------------------------------------------------------------
csdid l_homicide, ivar(sid) time(year) gvar(gvar)
estat simple       // overall ATT
estat group        // ATT by adoption cohort
estat event, window(-5 3)   // ATT by years before/after (window -5 to +3)
csdid_plot, title("Callaway & Sant'Anna: event study") xtitle("Years relative to adoption") ytitle("ATT and 95% CI")

* ------------------------------------------------------------------------------
* INTERPRETATION NOTES
* - DiD rests on parallel trends: without the law, homicide rates in both groups of
*   states would have moved together. Pre-treatment coefficients near zero in the
*   event study are evidence for (not proof of) this assumption.
* - All estimates suggest the law raised homicides by about 7-11%; there is no
*   evidence that it deterred crime.
* - Precision depends on choices: the same ~0.07 effect can be significant or not
*   depending on weighting. Callaway & Sant'Anna give an ATT of about 0.11.
* - With staggered adoption, report both TWFE and a "clean" estimator such as
*   Callaway & Sant'Anna so readers can see the result does not hinge on the method.
* ==============================================================================
