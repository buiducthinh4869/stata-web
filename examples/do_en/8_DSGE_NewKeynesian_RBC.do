* ==============================================================================
* DO-FILE 8: DSGE MODELS (dsge AND dsgenl)
* Sources: Stata Blog, Schenck (2017) "Estimating the parameters of DSGE models";
*          Stata manual [DSGE] Intro 3e "Nonlinear New Classical model"
*          (King & Rebelo 1999).
* Data: usmacro2.dta (US quarterly data from FRED, 1955q1-2015q4), downloaded
*       directly from GitHub. Main variables:
*         p = inflation (growth rate of GDP deflator), r = federal funds rate,
*         y = growth rate of real GDP.
* Contents:
*   Part A. Linear New Keynesian model (dsge)
*     1. Data              3. Policy and transition matrices, stability
*     2. Estimation        4. Impulse responses to a monetary policy shock
*   Part B. Nonlinear real business cycle model (dsgenl)
*     5. Calibration with constraints, estimation
*     6. Steady state, model-implied covariances, policy matrix
*     7. Impulse responses to a productivity shock
*     8. Counterfactual: more persistent productivity (from() + solve)
* Note: DSGE variables are deviations from steady state, so dsge and dsgenl
*       demean the observed variables before estimation.
* ==============================================================================
clear all
global url "https://raw.githubusercontent.com/JamelSaadaoui/EconMacroBlog/main/Estimating%20a%20nonlinear%20DSGE%20model%20with%20Stata"

* ------------------------------------------------------------------------------
* 1. DATA
* ------------------------------------------------------------------------------
use "$url/usmacro2.dta", clear
tsset dateq
describe y p r
summarize y p r

* ==============================================================================
* PART A. LINEAR NEW KEYNESIAN MODEL
*   x(t) = E x(t+1) - (r(t) - E p(t+1) - z(t))    demand (output gap x, unobserved)
*   p(t) = beta E p(t+1) + kappa x(t)              Phillips curve (pricing)
*   r(t) = (1/beta) p(t) + u(t)                     central bank (Taylor rule)
*   z(t+1) = rhoz z(t) + e.z(t+1)                   natural rate of interest
*   u(t+1) = rhou u(t) + e.u(t+1)                   monetary policy shock
* Rules: each equation in parentheses, parameters in braces, E(F.x) is the
* expectation of x next period; state equations are written for F.state.
* ==============================================================================

* ------------------------------------------------------------------------------
* 2. ESTIMATION (maximum likelihood, Kalman filter)
* Two shocks, so at most two observed control variables: p and r.
* ------------------------------------------------------------------------------
dsge (x = E(F.x) - (r - E(F.p) - z), unobserved) ///
     (p = {beta}*E(F.p) + {kappa}*x)             ///
     (r = 1/{beta}*p + u)                        ///
     (F.z = {rhoz}*z, state)                     ///
     (F.u = {rhou}*u, state)
* kappa > 0: holding expected inflation fixed, a 1 point higher output gap raises
* inflation by about 0.17 points. 1/beta ≈ 1.9: the central bank raises the
* interest rate about two for one when inflation rises.
display "Response of the interest rate to inflation (1/beta) = " 1/_b[beta]
estimates store nk

* ------------------------------------------------------------------------------
* 3. POLICY AND TRANSITION MATRICES, STABILITY
* Solution of the model: controls = G * states;  states(t+1) = H * states(t) + shocks
* ------------------------------------------------------------------------------
estat policy        // matrix G: effect of each state on each control variable
estat transition    // matrix H: how the states evolve
estat stable        // saddle-path stability (Blanchard-Kahn condition)

* ------------------------------------------------------------------------------
* 4. IMPULSE RESPONSES: an unexpected interest rate increase (shock to u)
* The impulse is a one-standard-deviation shock.
* ------------------------------------------------------------------------------
irf set dsgeirf, replace
irf create model1, replace
irf graph irf, impulse(u) response(x p r u) byopts(yrescale)
irf table irf, impulse(u) response(x p r)
* The rate rises, inflation and the output gap fall, then everything returns to
* steady state at the speed set by rhou.

* One-step predictions of the observed variables
predict p_hat r_hat
twoway (line p dateq) (line p_hat dateq, lpattern(dash)), ///
       legend(order(1 "Inflation" 2 "One-step prediction")) ///
       title("Inflation and its one-step DSGE prediction") xtitle("") ytitle("Percent")

* ==============================================================================
* PART B. NONLINEAR REAL BUSINESS CYCLE MODEL (dsgenl)
*   1/c(t)   = beta E[(1/c(t+1)) (1 + r(t+1) - delta)]   consumption Euler equation
*   chi h(t) = w(t)/c(t)                                 labor supply
*   y(t) = c(t) + i(t)                                   resource constraint
*   y(t) = z(t) k(t)^alpha h(t)^(1-alpha)                production
*   r(t) = alpha y(t)/k(t);   w(t) = (1-alpha) y(t)/h(t)  factor demands
*   k(t+1) = i(t) + (1-delta) k(t)                       capital accumulation
*   ln z(t+1) = rho ln z(t) + e(t+1)                     productivity
* dsgenl finds the steady state and log-linearizes around it.
* ==============================================================================

* ------------------------------------------------------------------------------
* 5. CALIBRATION + ESTIMATION
* Fix alpha, beta, delta, chi at standard values (King & Rebelo 1999) and
* estimate the persistence rho and the shock size from output growth y.
* ------------------------------------------------------------------------------
constraint 1 _b[alpha] = 0.33
constraint 2 _b[beta]  = 0.99
constraint 3 _b[delta] = 0.025
constraint 4 _b[chi]   = 2
dsgenl (1/c = {beta}*(1/F.c)*(1+F.r-{delta}))  ///
       ({chi}*h = w/c)                         ///
       (y   = c + i)                           ///
       (y   = z*k^{alpha}*h^(1-{alpha}))       ///
       (r   = {alpha}*y/k)                     ///
       (w   = (1-{alpha})*y/h)                 ///
       (F.k = i + (1-{delta})*k)               ///
       (ln(F.z) = {rho}*ln(z))                 ///
       , observed(y) unobserved(c i r w h) exostate(z) endostate(k) constraint(1/4)
estimates store rbc

* ------------------------------------------------------------------------------
* 6. STEADY STATE, COVARIANCES, POLICY MATRIX
* Steady-state standard errors are missing: the steady state depends only on
* the calibrated (constrained) parameters.
* ------------------------------------------------------------------------------
estat steady
estat covariance
estat policy
estat transition
* Relative volatility of investment to output implied by the model
* (r(b) holds var(i), cov(i,y), var(y))
estat covariance i y
matrix B = r(b)
display "sd(i)/sd(y) = " sqrt(B[1,1]/B[1,3])

* ------------------------------------------------------------------------------
* 7. IMPULSE RESPONSES TO A PRODUCTIVITY SHOCK
* ------------------------------------------------------------------------------
irf set rbcirf, replace
irf create est, step(20) replace
irf graph irf, impulse(z) response(y c i h w z) byopts(yrescale)

* ------------------------------------------------------------------------------
* 8. COUNTERFACTUAL: rho = 0.6 instead of the estimate (about 0.31)
* from() supplies the parameters, solve solves the model without estimating.
* ------------------------------------------------------------------------------
matrix b = e(b)
matrix b[1,5] = 0.6
dsgenl (1/c = {beta}*(1/F.c)*(1+F.r-{delta}))  ///
       ({chi}*h = w/c)                         ///
       (y   = c + i)                           ///
       (y   = z*k^{alpha}*h^(1-{alpha}))       ///
       (r   = {alpha}*y/k)                     ///
       (w   = (1-{alpha})*y/h)                 ///
       (F.k = i + (1-{delta})*k)               ///
       (ln(F.z) = {rho}*ln(z))                 ///
       , observed(y) unobserved(c i r w h) exostate(z) endostate(k) from(b) solve noidencheck
irf create alt, step(20) replace
irf ograph (est z y irf) (alt z y irf), title("Output response to a productivity shock")

* ------------------------------------------------------------------------------
* INTERPRETATION NOTES
* - The New Keynesian model reproduces Stata's published estimates (log
*   likelihood -753.57131, kappa ≈ 0.166, 1/beta ≈ 1.94).
* - In the RBC model, productivity is only mildly persistent (rho ≈ 0.31); all
*   variables rise after a productivity shock, investment by far the most;
*   consumption rises smoothly and returns slowly (consumption smoothing).
* - With more persistent productivity, output rises more and stays up longer.
* - DSGE results depend on the model structure and the calibrated values:
*   report the constraints and check robustness to other values.
* ==============================================================================

* ==============================================================================
* PART C. ROBUST STANDARD ERRORS, DYNAMIC FORECASTS, BAYESIAN ESTIMATION
* ==============================================================================
* 9. Robust (sandwich) standard errors for the New Keynesian model
dsge (x = E(F.x) - (r - E(F.p) - z), unobserved) ///
     (p = {beta}*E(F.p) + {kappa}*x)             ///
     (r = 1/{beta}*p + u)                        ///
     (F.z = {rhoz}*z, state)                     ///
     (F.u = {rhou}*u, state), vce(robust) nolog

* 10. Dynamic forecasts: from 2010q1 the model uses only its own predictions;
*     tsappend adds 8 future quarters for an out-of-sample forecast
predict p_dyn r_dyn, dynamic(tq(2010q1)) rmse(p_rmse r_rmse)
tsappend, add(8)
predict p_fc r_fc, dynamic(tq(2016q1)) rmse(p_fse r_fse)
generate p_lo = p_fc - 1.96*p_fse
generate p_hi = p_fc + 1.96*p_fse
twoway (rarea p_lo p_hi dateq if dateq >= tq(2016q1), color(gs13)) ///
       (line p dateq if dateq >= tq(2008q1)) (line p_fc dateq if dateq >= tq(2008q1), lpattern(dash)), ///
       legend(order(2 "Inflation" 3 "DSGE forecast" 1 "95% band")) ///
       title("Inflation forecast from the DSGE model") xtitle("") ytitle("Percent")

* 11. Bayesian estimation (Stata manual [DSGE] Intro 9a): priors in prior(),
*     shock standard deviations get the default igamma(0.01,0.01) prior
bayes, prior({beta}, beta(95,5)) prior({kappa}, beta(30,70)) prior({psi}, beta(67,33)) ///
       prior({rhou rhog}, beta(75,20)) rseed(17):                                       ///
  dsge (p = {beta}*F.p + {kappa}*x)                ///
       (x = F.x - (r - F.p - g), unobserved)       ///
       (r = 1/{psi}*p + u)                         ///
       (F.u = {rhou}*u, state)                     ///
       (F.g = {rhog}*g, state)
bayesstats summary (taylor: 1/{psi})     // posterior of the response of r to inflation
bayesstats ess                           // efficiency of the MCMC sample
bayesgraph diagnostics {kappa}           // trace, histogram, autocorrelation, density
bayesirf create bayes_irf, set(bayesirf) step(8)
bayesirf graph irf, impulse(u) response(x p r u) byopts(yrescale)
* Note: random-walk Metropolis-Hastings needs about 12,500 likelihood evaluations;
* this step takes a little while in the browser.
* ==============================================================================
