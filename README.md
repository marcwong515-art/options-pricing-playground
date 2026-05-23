# Options Pricing Playground

An end-to-end quantitative finance toolkit built from first principles.
Three pricing models, five first-order Greeks, three second-order Greeks,
real options data, and a fully interactive visualisation notebook.

No external options libraries (no QuantLib, no py_vollib).
Everything is implemented here.

---

## What are options, and why do Greeks matter?

An **option** is a contract that gives the holder the right (not the obligation)
to buy (call) or sell (put) an asset at a fixed price (the strike K)
by a fixed date (the expiry T).

The **Black-Scholes-Merton (BSM)** model gives a closed-form price assuming
the underlying follows Geometric Brownian Motion:

```
dS = (r - q) S dt + sigma S dW
```

where S is spot, r the risk-free rate, q the dividend yield, sigma the volatility,
and dW a Wiener increment.

The closed-form European call price is:

```
C = S * e^{-qT} * N(d1) - K * e^{-rT} * N(d2)

d1 = [ln(S/K) + (r - q + sigma^2/2) * T] / (sigma * sqrt(T))
d2 = d1 - sigma * sqrt(T)
```

**Greeks** are partial derivatives of the option price with respect to market inputs.
They tell a trader *how much* the option price moves when a parameter shifts by one unit.
Risk desks use them to hedge: a delta-neutral book does not change value when spot moves.

| Greek | Derivative | What it answers |
|-------|------------|----------------|
| Delta | dV/dS | How much does price change per $1 move in spot? |
| Gamma | d2V/dS2 | How fast does delta itself change? |
| Vega | dV/d(sigma) | How much does price change per 1-unit rise in vol? |
| Theta | dV/dt | How much value decays each day? |
| Rho | dV/dr | Sensitivity to interest rate? |
| Vanna | d2V/(dS dsigma) | Delta change as vol moves |
| Volga | d2V/dsigma^2 | Vega change as vol moves |
| Charm | d2V/(dS dt) | Delta decay per day |

---

## Why three models?

| Model | Strengths | Limitations |
|-------|-----------|-------------|
| **Black-Scholes (BS)** | Instantaneous; exact (within the model) | European only; constant vol |
| **Binomial CRR** | American early exercise; intuitive lattice | Slow for many steps |
| **Monte Carlo (MC)** | Any payoff; path-dependent exotics; confidence intervals | High variance without reduction techniques |

---

## Cross-Validation Results

Benchmark contract: S=100, K=100, T=1yr, r=5%, sigma=20%, q=0%
(Hull "Options Futures & Other Derivatives" 11e Table 19.1: expected 10.4506)

| Model | Price | Error vs BS | Time |
|-------|-------|------------|------|
| Black-Scholes (analytical) | 10.450584 | 0 (reference) | 0.30 ms |
| Binomial CRR (N=1000) | 10.448584 | -0.0020 | 2.96 ms |
| Monte Carlo (500k paths, AV+CV) | 10.454355 | +0.0038 | 31.19 ms |

All three agree to within 0.04%. Test suite: **70 passed, 0 failed**.

---

## CRR Parameterisation

Cox-Ross-Rubinstein (1979) use:

```
dt = T / N
u  = exp(sigma * sqrt(dt))      (up factor)
d  = 1 / u                      (down factor; ensures recombining tree)
p  = (exp((r-q)*dt) - d) / (u - d)   (risk-neutral up probability)
```

At maturity, node (N, j) has value S * u^j * d^(N-j).
Backward induction discounts: V_n = disc * (p * V_{n+1,up} + (1-p) * V_{n+1,dn}).
American options additionally check early exercise at each node.

---

## Monte Carlo Variance Reduction

**Antithetic variates:** for each path z ~ N(0,1), also simulate -z.
The payoffs f(z) and f(-z) are negatively correlated, so their average has
roughly half the variance of a single draw.

**Control variates:** use the Black-Scholes price as a control.
The asset price itself E[e^{-rT} S_T] = S * e^{-qT} is a known quantity;
we regress the payoff on it and subtract the regression residual,
reducing variance proportionally to R^2.

MC estimator for a European call:
```
V_hat = e^{-rT} * mean(max(S_T^i - K, 0))   i = 1..N
SE    = std(payoffs) / sqrt(N)
95% CI: [V_hat - 1.96 * SE, V_hat + 1.96 * SE]
```

The CI contains the true BS price in >=95% of runs (tested over 100 trials).

---

## Implied Volatility Solvers

Newton-Raphson (primary):
```
sigma_{n+1} = sigma_n - (BSM(sigma_n) - market_price) / vega(sigma_n)
```
Quadratic convergence near the solution.

Brent's method (fallback): guaranteed convergence on bracket [1e-6, 2000%].
Combines bisection, secant, and inverse quadratic interpolation.

Initial guess: Brenner-Subrahmanyam (1988) ATM approximation:
```
sigma_0 = sqrt(2*pi / T) * price / F   where F = S * e^{(r-q)*T}
```

---

## Repo Structure

```
options-pricing-playground/
  src/
    black_scholes.py    BSM price + all Greeks (analytical + FD)
    binomial.py         CRR tree, European + American, Greeks from tree
    monte_carlo.py      GBM paths, European/Asian/Barrier/Lookback, variance reduction
    implied_vol.py      Newton-Raphson + Brent, vectorised API
    greeks.py           Unified interface across all three models
    surface.py          IV smile, term structure, 3D surface (Plotly)
    data_loader.py      yfinance chain fetcher with local disk cache
  notebooks/
    01_pricing_models.ipynb     Cross-validation: BS vs CRR vs MC
    02_greeks_explorer.ipynb    Interactive sliders (ipywidgets showpiece)
    03_vol_surface.ipynb        Real options data: smile + term structure + 3D
    04_exotic_options.ipynb     Asian, barrier, lookback via MC
  tests/
    test_black_scholes.py   31 tests: parity, Greeks vs FD, boundary cases
    test_binomial.py        14 tests: convergence, American premium, Greeks
    test_monte_carlo.py     15 tests: CI coverage, variance reduction, exotics
    test_implied_vol.py     10 tests: round-trip, NR vs Brent, edge cases
```

---

## How to Run

```bash
# 1. Clone and create a virtual environment
git clone <repo-url>
cd options-pricing-playground
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the test suite
python3 -m pytest tests/ -v

# 4. Start Jupyter and open any notebook
jupyter lab notebooks/
```

Start with **02_greeks_explorer.ipynb** -- use the sliders to build intuition.
Then **01_pricing_models.ipynb** for the cross-validation table.
Notebooks 03 and 04 require network access (for yfinance) on first run.

---

## Testing

```
70 passed, 0 failed, 1 warning
```

| Test file | Coverage |
|-----------|----------|
| test_black_scholes.py | Put-call parity, Greeks vs FD to 4dp, boundary prices, Hull reference value |
| test_binomial.py | CRR converges to BS, American >= European, Greeks from tree nodes |
| test_monte_carlo.py | 95% CI coverage test (100 runs), antithetic variance reduction, KI+KO=vanilla |
| test_implied_vol.py | IV round-trip (BSM(IV) == input price), NR and Brent agree, edge cases |

---

## License

MIT. See LICENSE.
