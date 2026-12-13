* ==============================================================================
* DO-FILE 6: SYNTHETIC CONTROL METHOD (SCM)
* Paper: Abadie, A., Diamond, A. & Hainmueller, J. (2010). "Synthetic Control
*        Methods for Comparative Case Studies: Estimating the Effect of California's
*        Tobacco Control Program." JASA 105(490): 493-505.
* Setting: in 1988 California passed Proposition 99 (a 25-cent tax per pack of
*   cigarettes, in force from 1989). There is only ONE treated unit, so we cannot
*   compare it with "the average of other states". SCM builds a "synthetic California",
*   a weighted combination of other states that matches California before 1989.
* Data: synth_smoking.dta (39 states x 1970-2000), downloaded directly from GitHub.
* Contents:
*   1. Data and raw trends                  4. In-space placebos
*   2. SCM estimation                       5. In-time placebo
*   3. Weights, balance and the gap         6. Leave-one-out
* ==============================================================================
clear all
set seed 2026

* ------------------------------------------------------------------------------
* 1. DATA AND RAW TRENDS
* ------------------------------------------------------------------------------
use "https://raw.githubusercontent.com/quarcs-lab/data-open/master/synth/synth_smoking.dta", clear
label variable cigsale   "Cigarette sales (packs per capita per year)"
label variable lnincome  "Log income per capita"
label variable beer      "Beer consumption per capita"
label variable age15to24 "Share of population aged 15-24"
label variable retprice  "Retail cigarette price (cents per pack)"
tsset state year
describe
* California is state number 3
gen ca = (state == 3)
label variable ca "California (1 = yes)"

* California versus the average of the other 38 states
preserve
collapse (mean) cigsale, by(ca year)
twoway (line cigsale year if ca == 1, lcolor(red) lwidth(thick)) ///
       (line cigsale year if ca == 0, lcolor(navy) lpattern(dash)), ///
       xline(1988.5, lpattern(dot) lcolor(black)) ///
       legend(order(1 "California" 2 "Average of 38 other states")) ///
       title("Cigarette sales: California and other states") ///
       xtitle("Year") ytitle("Packs per capita per year")
restore
* => The two lines were not parallel before 1989: a simple DiD is not credible

* ------------------------------------------------------------------------------
* 2. SCM ESTIMATION
* Predictors: income, youth share, cigarette price, beer (pre-1989 averages)
* and cigarette sales in 1975, 1980 and 1988.
* ------------------------------------------------------------------------------
synth2 cigsale lnincome age15to24 retprice beer cigsale(1988) cigsale(1980) cigsale(1975), ///
    trunit(3) trperiod(1989) xperiod(1980(1)1988) nested
* synth2 stores results in e(): U_wt (state weights), V_wt (predictor weights),
* bal (predictor balance), pred (actual, synthetic and effect by year)
display "Pre-treatment RMSPE = " %6.3f e(rmse) ";  mean effect after 1989 = " %6.2f e(att)
mat U    = e(U_wt)
mat BAL  = e(bal)
mat PRED = e(pred)

* ------------------------------------------------------------------------------
* 3. WEIGHTS, BALANCE AND THE GAP
* ------------------------------------------------------------------------------
matlist U, format(%9.3f)          // which states make up "synthetic California" (most weights = 0)
matlist BAL, format(%9.3f)        // actual California, synthetic, and the average of other states

* Redraw actual, synthetic and the gap from the e(pred) matrix
preserve
clear
svmat PRED, names(col)
rename (time synthetic effect) (year synth gap)
label variable gap "Actual - synthetic"
list year actual synth gap if inlist(year, 1980, 1988, 1990, 1995, 2000)
summarize gap if year >= 1989
display "Mean effect 1989-2000 = " %6.2f r(mean) " packs per capita per year"
twoway (line actual year, lcolor(red) lwidth(thick)) ///
       (line synth year, lcolor(navy) lpattern(dash)), ///
       xline(1988.5, lpattern(dot) lcolor(black)) ///
       legend(order(1 "Actual California" 2 "Synthetic California")) ///
       title("Actual and synthetic California") xtitle("Year") ytitle("Packs per capita per year")
twoway (bar gap year if year >= 1989, color(maroon%70)) ///
       (line gap year, lcolor(black)), ///
       yline(0, lcolor(black)) xline(1988.5, lpattern(dot)) legend(off) ///
       title("Gap: estimated effect of Proposition 99") ///
       xtitle("Year") ytitle("Packs per capita per year")
restore

* ------------------------------------------------------------------------------
* 4. IN-SPACE PLACEBOS
* Pretend, in turn, that each other state was treated. If California's effect is
* unusually large compared with the fake ones, it is a real effect.
* cut(2): drop states with poor pre-treatment fit (RMSPE > 2 times California's).
* ------------------------------------------------------------------------------
synth2 cigsale lnincome age15to24 retprice beer cigsale(1988) cigsale(1980) cigsale(1975), ///
    trunit(3) trperiod(1989) xperiod(1980(1)1988) nested placebo(unit cut(2)) sigf(6)
mat PV = e(pval)
matlist PV, format(%9.3f)        // p-values for each post-treatment year

* ------------------------------------------------------------------------------
* 5. IN-TIME PLACEBO: pretend the law took effect in 1985
* Use only data up to 1988 (before the real law) and predictors before 1985.
* If the method is credible, there should be no "effect" in 1985-1988.
* Actual result: a gap of about -5 to -8 packs. California may already have been cutting
* smoking faster before the law (public-health campaigns), so part of the estimated
* effect may not be due to Proposition 99. This deserves honest discussion.
* ------------------------------------------------------------------------------
preserve
keep if year <= 1988
synth2 cigsale lnincome age15to24 retprice beer cigsale(1984) cigsale(1980) cigsale(1975), ///
    trunit(3) trperiod(1985) xperiod(1980(1)1984) nested
mat PF = e(pred)
clear
svmat PF, names(col)
rename (time synthetic effect) (year synth gap)
twoway (line actual year, lcolor(red) lwidth(thick)) ///
       (line synth year, lcolor(navy) lpattern(dash)), ///
       xline(1984.5, lpattern(dot) lcolor(black)) ///
       legend(order(1 "Actual California" 2 "Synthetic (fake treatment year 1985)")) ///
       xlabel(1970(3)1988) title("In-time placebo: fake treatment in 1985") ///
       xtitle("Year") ytitle("Packs per capita per year")
restore

* ------------------------------------------------------------------------------
* 6. LEAVE-ONE-OUT
* Drop, in turn, each state with positive weight: the result should not hinge on one state.
* ------------------------------------------------------------------------------
synth2 cigsale lnincome age15to24 retprice beer cigsale(1988) cigsale(1980) cigsale(1975), ///
    trunit(3) trperiod(1989) xperiod(1980(1)1988) nested loo

* ------------------------------------------------------------------------------
* INTERPRETATION NOTES
* - Synthetic California is built mainly from a few states (Utah, Nevada, Montana,
*   Colorado, Connecticut) and tracks California closely before 1989, whereas the
*   average of other states (the Average column in the balance table) is far off.
* - After 1989 the gap widens: by 2000 California smokes about 25 fewer packs per
*   capita per year than in the no-law scenario.
* - Inference relies on placebos, not on conventional standard errors: California's
*   post/pre RMSPE ratio is among the largest of all states.
* - Limits: requires a donor pool that was not affected (no state with a similar
*   policy) and a good pre-treatment fit.
* ==============================================================================
