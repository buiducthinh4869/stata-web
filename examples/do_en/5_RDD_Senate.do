* ==============================================================================
* DO-FILE 5: REGRESSION DISCONTINUITY DESIGN (RDD)
* Paper: Lee, D. (2008). "Randomized Experiments from Non-random Selection in U.S.
*        House Elections." Journal of Econometrics 142(2): 675-697.
*        Senate data from Cattaneo, Frandsen & Titiunik (2015), J. Causal Inference.
* Question: does the party holding a seat (the incumbent) have an edge at the next election?
* Idea: where the Democrats barely won (+0.1%) or barely lost (-0.1%), winning or losing
*   is close to random => comparing the two sides of the 0 cutoff gives the causal
*   effect of holding the seat.
* Data: rdrobust_senate.dta, downloaded directly from the rdrobust package GitHub repository.
*   margin = Democratic winning margin at election t (running variable, cutoff = 0)
*   vote   = Democratic vote share at election t+1 for the same seat (outcome)
* Contents:
*   1. Data                              5. Bandwidth sensitivity
*   2. RD plots                          6. Manipulation test of the running variable (density)
*   3. Estimation with rdrobust          7. Placebo tests: pre-determined variables, fake cutoffs
*   4. Local linear regression by hand
* ==============================================================================
clear all
set seed 2026

* ------------------------------------------------------------------------------
* 1. DATA
* ------------------------------------------------------------------------------
use "https://raw.githubusercontent.com/rdpackages/rdrobust/master/stata/rdrobust_senate.dta", clear
label variable margin            "Democratic winning margin at t (pct. points)"
label variable vote              "Democratic vote share at t+1 (%)"
label variable demvoteshlag1     "Democratic vote share, previous election (t-1)"
label variable demvoteshlag2     "Democratic vote share, two elections before (t-2)"
label variable population        "State population"
label variable dopen             "Open seat (1 = yes)"
label variable presdemvoteshlag1 "Democratic presidential vote share, previous election"
gen treat = (margin >= 0) if !missing(margin)
label variable treat "Democrats won at t (1 = yes)"
label define treatlb 0 "Lost" 1 "Won"
label values treat treatlb
summarize margin vote
tabulate treat

histogram margin, width(2) title("Distribution of the running variable: winning margin") ///
    xline(0, lcolor(red)) xtitle("Democratic winning margin (pct. points)")

* ------------------------------------------------------------------------------
* 2. RD PLOTS: binned means and fitted curves on each side of the cutoff
* ------------------------------------------------------------------------------
rdplot vote margin, graph_options(title("Incumbency advantage") ///
    xtitle("Winning margin at t") ytitle("Vote share at t+1"))
* Zoom in near the cutoff
rdplot vote margin if abs(margin) <= 30, p(1) graph_options(title("Near the cutoff: |margin| ≤ 30") ///
    xtitle("Winning margin at t") ytitle("Vote share at t+1"))

* ------------------------------------------------------------------------------
* 3. ESTIMATION WITH rdrobust (Calonico, Cattaneo & Titiunik 2014)
* Local linear, triangular kernel, MSE-optimal bandwidth, robust bias-corrected
* confidence intervals.
* ------------------------------------------------------------------------------
rdrobust vote margin
local tau = e(tau_cl)
local h   = e(h_l)
display "Estimated effect = " %5.2f `tau' " pct. points, bandwidth h = " %5.2f `h'
rdbwselect vote margin, all           // alternative bandwidth selectors
rdrobust vote margin, kernel(uniform) // uniform kernel
rdrobust vote margin, p(2)            // local quadratic
rdrobust vote margin, covs(demvoteshlag1 demvoteshlag2)   // with covariates

* ------------------------------------------------------------------------------
* 4. LOCAL LINEAR REGRESSION BY HAND (to see what rdrobust does)
* Within |margin| < h: vote = a + tau*treat + b1*margin + b2*treat*margin
* (a uniform kernel, so the coefficient differs slightly from rdrobust's triangular one)
* ------------------------------------------------------------------------------
reg vote i.treat##c.margin if abs(margin) < `h', robust
* With triangular kernel weights: matches rdrobust's "Conventional" coefficient
gen w_tri = max(0, 1 - abs(margin) / `h')
label variable w_tri "Triangular kernel weight"
reg vote i.treat##c.margin [aweight = w_tri] if abs(margin) < `h', robust

* ------------------------------------------------------------------------------
* 5. BANDWIDTH SENSITIVITY
* ------------------------------------------------------------------------------
foreach hh in 5 10 15 20 25 30 40 {
    quietly rdrobust vote margin, h(`hh')
    mat BW = nullmat(BW) \ (`hh', e(tau_cl), e(se_tau_cl))
}
preserve
clear
svmat BW, names(col)
rename (c1 c2 c3) (h tau se)
gen lo = tau - 1.96 * se
gen hi = tau + 1.96 * se
list
twoway (rcap lo hi h, lcolor(navy)) (scatter tau h, mcolor(navy)), ///
       yline(0, lcolor(gs10)) xline(`h', lpattern(dash) lcolor(red)) legend(off) ///
       title("Sensitivity of the estimate to the bandwidth") ///
       xtitle("Bandwidth h (red line = optimal h)") ytitle("Effect and 95% CI")
restore

* ------------------------------------------------------------------------------
* 6. MANIPULATION TEST OF THE RUNNING VARIABLE (McCrary / Cattaneo-Jansson-Ma)
* If candidates could "push" themselves over the cutoff, the density would jump at 0.
* ------------------------------------------------------------------------------
rddensity margin

* ------------------------------------------------------------------------------
* 7. PLACEBO TESTS
* (a) Variables determined BEFORE the election must not jump at the cutoff
* ------------------------------------------------------------------------------
foreach v in demvoteshlag1 demvoteshlag2 presdemvoteshlag1 population dopen {
    quietly rdrobust `v' margin
    display "`v'" _col(22) ": effect = " %9.3f e(tau_cl) "   p (robust) = " %5.3f e(pv_rb)
}
rdplot demvoteshlag1 margin, graph_options(title("Placebo: vote share at the PREVIOUS election") ///
    xtitle("Winning margin at t") ytitle("Vote share at t-1"))

* Note: dopen (open seat) jumps at the cutoff (p ≈ 0.02): seats the Democrats barely won
* are rarely open at the next election, because winners usually run again. This is part
* of the incumbency advantage rather than a sign of manipulation, but it should be discussed.

* (b) Fake cutoffs: there should be no discontinuity where there is no real cutoff
*     (use only one side of the true cutoff so the real effect does not leak in). Fix h = 10:
*     the data-driven bandwidth here is very small (≈1.7) and the estimate very noisy.
rdrobust vote margin if margin < 0, c(-10) h(10)
rdrobust vote margin if margin >= 0, c(10) h(10)

* ------------------------------------------------------------------------------
* INTERPRETATION NOTES
* - Barely winning at t raises the vote share at t+1 by about 7-8 percentage points:
*   the incumbency advantage is real and large.
* - Key assumption: everything else changes smoothly through the cutoff. A flat density
*   and placebo variables that do not jump are supporting evidence (not proof).
* - RDD gives the effect AT THE CUTOFF (close elections), not for every election.
* - Report: RD plot, rdrobust estimate, bandwidth sensitivity, density test, placebos.
*   Avoid high-order global polynomials (Gelman & Imbens 2019).
* ==============================================================================
