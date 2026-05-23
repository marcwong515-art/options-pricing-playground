"""
Black-Scholes-Merton analytical option pricing and Greeks.

All formulas reference:
  Black, F. & Scholes, M. (1973). "The Pricing of Options and Corporate Liabilities."
  Journal of Political Economy, 81(3), 637–654.
  Merton, R. C. (1973). "Theory of Rational Option Pricing."
  Bell Journal of Economics, 4(1), 141–183.

Notation throughout:
  S  – current spot price
  K  – strike price
  T  – time to expiry in years
  r  – continuously-compounded risk-free rate
  q  – continuously-compounded dividend yield
  σ  – implied / realised volatility (annualised)
  N  – standard normal CDF
  n  – standard normal PDF
  d1 = [ln(S/K) + (r - q + σ²/2)T] / (σ√T)
  d2 = d1 - σ√T
"""

import numpy as np
from scipy.stats import norm


# ─── helpers ──────────────────────────────────────────────────────────────────

def _d1_d2(S: float, K: float, T: float, r: float, sigma: float,
           q: float = 0.0):
    """
    Compute d1 and d2 from the Black-Scholes-Merton formula.

    d1 = [ln(S/K) + (r - q + σ²/2)·T] / (σ·√T)
    d2 = d1 - σ·√T
    """
    if T <= 0:
        raise ValueError("Time to expiry T must be positive.")
    if sigma <= 0:
        raise ValueError("Volatility sigma must be positive.")
    if S <= 0 or K <= 0:
        raise ValueError("Spot S and strike K must be positive.")

    log_moneyness = np.log(S / K)
    drift = (r - q + 0.5 * sigma ** 2) * T
    vol_sqrt_T = sigma * np.sqrt(T)

    d1 = (log_moneyness + drift) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T
    return d1, d2


# ─── prices ───────────────────────────────────────────────────────────────────

def call_price(S: float, K: float, T: float, r: float, sigma: float,
               q: float = 0.0) -> float:
    """
    BSM European call price.

    C = S·e^{-qT}·N(d1) - K·e^{-rT}·N(d2)
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    return (S * np.exp(-q * T) * norm.cdf(d1)
            - K * np.exp(-r * T) * norm.cdf(d2))


def put_price(S: float, K: float, T: float, r: float, sigma: float,
              q: float = 0.0) -> float:
    """
    BSM European put price.

    P = K·e^{-rT}·N(-d2) - S·e^{-qT}·N(-d1)
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    return (K * np.exp(-r * T) * norm.cdf(-d2)
            - S * np.exp(-q * T) * norm.cdf(-d1))


def price(S: float, K: float, T: float, r: float, sigma: float,
          q: float = 0.0, option_type: str = "call") -> float:
    """Dispatch to call_price or put_price by option_type ('call' | 'put')."""
    if option_type.lower() == "call":
        return call_price(S, K, T, r, sigma, q)
    elif option_type.lower() == "put":
        return put_price(S, K, T, r, sigma, q)
    else:
        raise ValueError(f"Unknown option_type: {option_type!r}. Use 'call' or 'put'.")


# ─── put-call parity ──────────────────────────────────────────────────────────

def put_call_parity_check(S: float, K: float, T: float, r: float,
                          sigma: float, q: float = 0.0,
                          tol: float = 1e-8) -> bool:
    """
    Verify put-call parity: C - P = S·e^{-qT} - K·e^{-rT}.

    Returns True if satisfied within tolerance.
    """
    C = call_price(S, K, T, r, sigma, q)
    P = put_price(S, K, T, r, sigma, q)
    lhs = C - P
    rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
    return abs(lhs - rhs) < tol


# ─── first-order Greeks ───────────────────────────────────────────────────────

def delta(S: float, K: float, T: float, r: float, sigma: float,
          q: float = 0.0, option_type: str = "call") -> float:
    """
    Delta: ∂V/∂S - sensitivity of option price to spot.

    Call:  Δ = e^{-qT}·N(d1)
    Put:   Δ = -e^{-qT}·N(-d1)
    """
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    disc = np.exp(-q * T)
    if option_type.lower() == "call":
        return disc * norm.cdf(d1)
    else:
        return -disc * norm.cdf(-d1)


def gamma(S: float, K: float, T: float, r: float, sigma: float,
          q: float = 0.0) -> float:
    """
    Gamma: ∂²V/∂S² - rate of change of delta (identical for calls and puts).

    Γ = e^{-qT}·n(d1) / (S·σ·√T)
    """
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    return np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))


def vega(S: float, K: float, T: float, r: float, sigma: float,
         q: float = 0.0) -> float:
    """
    Vega: ∂V/∂σ - sensitivity to volatility (identical for calls and puts).

    ν = S·e^{-qT}·n(d1)·√T

    Returned per 1-unit move in σ (i.e. divide by 100 for per-percentage-point).
    """
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def theta(S: float, K: float, T: float, r: float, sigma: float,
          q: float = 0.0, option_type: str = "call") -> float:
    """
    Theta: ∂V/∂t - time decay (per year; divide by 365 for per-day).

    Call: Θ = -[S·e^{-qT}·n(d1)·σ/(2√T)] - r·K·e^{-rT}·N(d2) + q·S·e^{-qT}·N(d1)
    Put:  Θ = -[S·e^{-qT}·n(d1)·σ/(2√T)] + r·K·e^{-rT}·N(-d2) - q·S·e^{-qT}·N(-d1)
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    common = -(S * np.exp(-q * T) * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
    if option_type.lower() == "call":
        return (common
                - r * K * np.exp(-r * T) * norm.cdf(d2)
                + q * S * np.exp(-q * T) * norm.cdf(d1))
    else:
        return (common
                + r * K * np.exp(-r * T) * norm.cdf(-d2)
                - q * S * np.exp(-q * T) * norm.cdf(-d1))


def rho(S: float, K: float, T: float, r: float, sigma: float,
        q: float = 0.0, option_type: str = "call") -> float:
    """
    Rho: ∂V/∂r - sensitivity to risk-free rate.

    Call: ρ = K·T·e^{-rT}·N(d2)
    Put:  ρ = -K·T·e^{-rT}·N(-d2)
    """
    _, d2 = _d1_d2(S, K, T, r, sigma, q)
    disc = K * T * np.exp(-r * T)
    if option_type.lower() == "call":
        return disc * norm.cdf(d2)
    else:
        return -disc * norm.cdf(-d2)


# ─── second-order Greeks ──────────────────────────────────────────────────────

def vanna(S: float, K: float, T: float, r: float, sigma: float,
          q: float = 0.0) -> float:
    """
    Vanna: ∂²V/(∂S·∂σ) = ∂Δ/∂σ = ∂ν/∂S.

    Vanna = -e^{-qT}·n(d1)·d2/σ
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    return -np.exp(-q * T) * norm.pdf(d1) * d2 / sigma


def volga(S: float, K: float, T: float, r: float, sigma: float,
          q: float = 0.0) -> float:
    """
    Volga (Vomma): ∂²V/∂σ² - rate of change of vega with respect to vol.

    Volga = ν · d1·d2/σ  where ν = vega(S,K,T,r,σ,q)
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    v = vega(S, K, T, r, sigma, q)
    return v * d1 * d2 / sigma


def charm(S: float, K: float, T: float, r: float, sigma: float,
          q: float = 0.0, option_type: str = "call") -> float:
    """
    Charm (delta decay): ∂²V/(∂S·∂t) = ∂Δ/∂t.

    Call: charm = q·e^{-qT}·N(d1) - e^{-qT}·n(d1)·[2(r-q)T - d2·σ√T] / (2T·σ√T)
    Put:  charm = -q·e^{-qT}·N(-d1) - e^{-qT}·n(d1)·[2(r-q)T - d2·σ√T] / (2T·σ√T)

    Reported per year; divide by 365 for per-day delta decay.
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    disc = np.exp(-q * T)
    vol_sqrt_T = sigma * np.sqrt(T)
    # bracket term in the second part
    bracket = (2 * (r - q) * T - d2 * vol_sqrt_T) / (2 * T * vol_sqrt_T)
    pdf_part = disc * norm.pdf(d1) * bracket
    if option_type.lower() == "call":
        return q * disc * norm.cdf(d1) - pdf_part
    else:
        return -q * disc * norm.cdf(-d1) - pdf_part


# ─── unified Greeks dict ──────────────────────────────────────────────────────

def all_greeks(S: float, K: float, T: float, r: float, sigma: float,
               q: float = 0.0, option_type: str = "call") -> dict:
    """
    Return all analytical Greeks in a single dict.

    Keys: price, delta, gamma, vega, theta, rho, vanna, volga, charm
    """
    return {
        "price":  price(S, K, T, r, sigma, q, option_type),
        "delta":  delta(S, K, T, r, sigma, q, option_type),
        "gamma":  gamma(S, K, T, r, sigma, q),
        "vega":   vega(S, K, T, r, sigma, q),
        "theta":  theta(S, K, T, r, sigma, q, option_type),
        "rho":    rho(S, K, T, r, sigma, q, option_type),
        "vanna":  vanna(S, K, T, r, sigma, q),
        "volga":  volga(S, K, T, r, sigma, q),
        "charm":  charm(S, K, T, r, sigma, q, option_type),
    }


# ─── finite-difference Greeks (for validation) ────────────────────────────────

def fd_delta(S, K, T, r, sigma, q=0.0, option_type="call", dS=0.01):
    """Central-difference approximation of delta: [V(S+dS) - V(S-dS)] / (2dS)."""
    up = price(S + dS, K, T, r, sigma, q, option_type)
    dn = price(S - dS, K, T, r, sigma, q, option_type)
    return (up - dn) / (2 * dS)


def fd_gamma(S, K, T, r, sigma, q=0.0, option_type="call", dS=0.01):
    """Central-difference approximation of gamma: [V(S+dS) - 2V(S) + V(S-dS)] / dS²."""
    mid = price(S, K, T, r, sigma, q, option_type)
    up = price(S + dS, K, T, r, sigma, q, option_type)
    dn = price(S - dS, K, T, r, sigma, q, option_type)
    return (up - 2 * mid + dn) / (dS ** 2)


def fd_vega(S, K, T, r, sigma, q=0.0, option_type="call", dsigma=1e-4):
    """Central-difference approximation of vega."""
    up = price(S, K, T, r, sigma + dsigma, q, option_type)
    dn = price(S, K, T, r, sigma - dsigma, q, option_type)
    return (up - dn) / (2 * dsigma)


def fd_theta(S, K, T, r, sigma, q=0.0, option_type="call", dT=1e-5):
    """Forward-difference approximation of theta (note: θ = -∂V/∂T when T decreases)."""
    up = price(S, K, T + dT, r, sigma, q, option_type)
    dn = price(S, K, T - dT, r, sigma, q, option_type)
    return -(up - dn) / (2 * dT)


def fd_rho(S, K, T, r, sigma, q=0.0, option_type="call", dr=1e-4):
    """Central-difference approximation of rho."""
    up = price(S, K, T, r + dr, sigma, q, option_type)
    dn = price(S, K, T, r - dr, sigma, q, option_type)
    return (up - dn) / (2 * dr)
