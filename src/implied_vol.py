"""
Implied volatility solvers: Newton-Raphson (primary) with Brent fallback.

Implied volatility (IV) is the sigma that, when plugged into the BSM formula,
reproduces a given market option price:

    BSM(S, K, T, r, sigma_IV, q) = market_price

There is no closed-form inverse, so we use root-finding.

Newton-Raphson iteration:
  sigma_{n+1} = sigma_n - [BSM(sigma_n) - market_price] / vega(sigma_n)
  Quadratic convergence when starting close to the solution.
  May fail near zero vega (deep ITM/OTM, very short expiry) -- fall back to Brent.

Brent's method:
  Guaranteed to converge for a bracketed root.
  Combines bisection, secant, and inverse quadratic interpolation.
  We bracket with sigma in (SIGMA_LOW, SIGMA_HIGH).

Initial guess:
  Brenner & Subrahmanyam (1988) ATM approximation:
    sigma_0 = sqrt(2*pi/T) * (price / S)
  Good for near-ATM; adjusted up for OTM options.

References:
  Brenner, M. & Subrahmanyam, M. G. (1988). "A Simple Formula to Compute
    the Implied Standard Deviation." Financial Analysts Journal.
  Brent, R. (1973). Algorithms for Minimization Without Derivatives. Ch. 4.
"""

import numpy as np
from scipy.optimize import brentq
from typing import Optional
from black_scholes import price as bs_price, vega as bs_vega


SIGMA_LOW  = 1e-6     # lower bracket for Brent
SIGMA_HIGH = 20.0     # upper bracket (2000% vol -- handles any real option)
MAX_ITER   = 100
TOL        = 1e-8


def _initial_guess(market_price: float, S: float, K: float,
                    T: float, r: float, q: float) -> float:
    """
    Brenner-Subrahmanyam ATM approximation as Newton-Raphson starting point.

    sigma_0 = sqrt(2*pi / T) * C / (S * e^{-qT})

    Clamped to [0.01, 5.0] to avoid degenerate starting points.
    """
    F = S * np.exp((r - q) * T)           # forward price
    # Avoid divide-by-zero for deep ITM/OTM where the approximation breaks down
    if F <= 0 or T <= 0:
        return 0.30
    sigma_0 = np.sqrt(2 * np.pi / T) * market_price / F
    return float(np.clip(sigma_0, 0.01, 5.0))


def newton_raphson(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
    option_type: str = "call",
    sigma_init: Optional[float] = None,
    tol: float = TOL,
    max_iter: int = MAX_ITER,
) -> Optional[float]:
    """
    Solve for IV using Newton-Raphson with vega as the derivative.

    sigma_{n+1} = sigma_n - (BSM(sigma_n) - market_price) / vega(sigma_n)

    Returns None if convergence fails (caller should use Brent fallback).
    """
    sigma = sigma_init if sigma_init is not None else _initial_guess(
        market_price, S, K, T, r, q
    )

    for _ in range(max_iter):
        price = bs_price(S, K, T, r, sigma, q, option_type)
        v     = bs_vega(S, K, T, r, sigma, q)

        if abs(v) < 1e-10:
            return None    # near-zero vega: NR undefined, fall back to Brent

        sigma_new = sigma - (price - market_price) / v

        # Keep sigma in physically meaningful range
        sigma_new = float(np.clip(sigma_new, SIGMA_LOW, SIGMA_HIGH))

        if abs(sigma_new - sigma) < tol:
            return sigma_new
        sigma = sigma_new

    return None   # did not converge within max_iter


def brent_solve(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
    option_type: str = "call",
    tol: float = TOL,
) -> Optional[float]:
    """
    Solve for IV using Brent's method with bracket [SIGMA_LOW, SIGMA_HIGH].

    Guaranteed to converge if a root exists in the bracket.
    Returns None if no sign change is found (option price inconsistent with model).
    """
    def objective(sigma):
        return bs_price(S, K, T, r, sigma, q, option_type) - market_price

    lo = objective(SIGMA_LOW)
    hi = objective(SIGMA_HIGH)

    if lo * hi > 0:
        # No sign change -- market price outside model range
        return None

    try:
        return float(brentq(objective, SIGMA_LOW, SIGMA_HIGH, xtol=tol, maxiter=500))
    except ValueError:
        return None


def implied_vol(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
    option_type: str = "call",
    tol: float = TOL,
) -> Optional[float]:
    """
    Compute implied volatility.  Newton-Raphson first; Brent fallback.

    Returns None if the market_price is inconsistent with the model
    (e.g. below intrinsic value, or above the upper arbitrage bound).

    Parameters
    ----------
    market_price : observed option mid price
    S, K, T, r, q : standard BSM parameters
    option_type : 'call' or 'put'

    Returns
    -------
    float or None : implied volatility (annualised, as a decimal)
    """
    # Quick sanity check: price must be above intrinsic and below upper bound
    if option_type == "call":
        intrinsic = max(0.0, S * np.exp(-q * T) - K * np.exp(-r * T))
        upper     = S * np.exp(-q * T)
    else:
        intrinsic = max(0.0, K * np.exp(-r * T) - S * np.exp(-q * T))
        upper     = K * np.exp(-r * T)

    if market_price <= intrinsic - tol or market_price >= upper + tol:
        return None

    sigma_0 = _initial_guess(market_price, S, K, T, r, q)
    result  = newton_raphson(market_price, S, K, T, r, q, option_type,
                              sigma_init=sigma_0, tol=tol)
    if result is None:
        result = brent_solve(market_price, S, K, T, r, q, option_type, tol=tol)
    return result


# --- vectorised API ----------------------------------------------------------

def implied_vol_surface(
    market_prices: np.ndarray,
    S: float,
    strikes: np.ndarray,
    expiries: np.ndarray,
    r: float,
    q: float = 0.0,
    option_type: str = "call",
    tol: float = TOL,
) -> np.ndarray:
    """
    Compute a 2-D array of implied vols for a grid of strikes and expiries.

    Parameters
    ----------
    market_prices : shape (len(expiries), len(strikes))
    strikes       : 1-D array of strike prices
    expiries      : 1-D array of times to expiry (years)

    Returns
    -------
    iv_surface : shape (len(expiries), len(strikes)), NaN where IV not found
    """
    n_T, n_K = len(expiries), len(strikes)
    assert market_prices.shape == (n_T, n_K), (
        f"market_prices shape {market_prices.shape} != ({n_T}, {n_K})"
    )
    iv_surface = np.full((n_T, n_K), np.nan)
    for i, T in enumerate(expiries):
        for j, K in enumerate(strikes):
            iv_surface[i, j] = implied_vol(
                market_prices[i, j], S, K, T, r, q, option_type, tol
            ) or np.nan
    return iv_surface


def implied_vol_vector(
    market_prices: np.ndarray,
    S: float,
    strikes: np.ndarray,
    T: float,
    r: float,
    q: float = 0.0,
    option_type: str = "call",
    tol: float = TOL,
) -> np.ndarray:
    """
    Vectorised IV for a single expiry, array of strikes and prices.

    Returns 1-D array of IVs, NaN where not found.
    """
    return np.array([
        implied_vol(p, S, K, T, r, q, option_type, tol) or np.nan
        for p, K in zip(market_prices, strikes)
    ])
