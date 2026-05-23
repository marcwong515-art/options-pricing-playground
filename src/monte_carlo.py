"""
Monte Carlo option pricer: European, Asian, Barrier, Lookback.

Variance reduction techniques:
  Antithetic variates:
    For each path z ~ N(0,1), also simulate -z. The payoffs are negatively
    correlated, so averaging them halves the variance:
      Var[(f(z) + f(-z))/2] <= Var[f(z)] / 2   (exact when f is linear)

  Control variates (European only):
    Use the BS analytical price as a control. Let X = discounted payoff,
    C = BS price. The control variate estimator is:
      X_cv = X - beta*(X_bs_mc - E[X_bs_mc])
    where E[X_bs_mc] = BS closed-form, beta = Cov(X, X_bs)/Var(X_bs) ~ 1.
    In practice we set beta = 1 (same underlying GBM).

GBM path generation (exact discretisation, no Euler error):
  S_T = S * exp((r - q - sigma^2/2)*T + sigma*sqrt(T)*Z),  Z ~ N(0,1)
  For multi-step paths:
  S_{t+dt} = S_t * exp((r - q - sigma^2/2)*dt + sigma*sqrt(dt)*Z)

References:
  Glasserman, P. (2003). Monte Carlo Methods in Financial Engineering.
    Springer.
  Hull, J. C. (2022). Options, Futures, and Other Derivatives, 11e.
    Chapter 21.
"""

import numpy as np
from typing import Literal, Tuple


OptionType = Literal["call", "put"]


# --- path generation ---------------------------------------------------------

def _generate_terminal(
    S: float, T: float, r: float, sigma: float, q: float,
    n_paths: int, antithetic: bool, rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate terminal spot prices S_T using exact GBM (single step).

    With antithetic=True, returns 2*n_paths samples (paired ±Z).
    """
    Z = rng.standard_normal(n_paths)
    drift = (r - q - 0.5 * sigma ** 2) * T
    vol   = sigma * np.sqrt(T)

    S_T = S * np.exp(drift + vol * Z)
    if antithetic:
        S_T_anti = S * np.exp(drift - vol * Z)
        return np.concatenate([S_T, S_T_anti])
    return S_T


def _generate_paths(
    S: float, T: float, r: float, sigma: float, q: float,
    n_paths: int, n_steps: int, antithetic: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate full price paths. Shape: (n_paths [*2 if antithetic], n_steps+1).

    S[:,0] = S (spot), S[:,n_steps] = S_T.
    Exact GBM discretisation along each step.
    """
    dt = T / n_steps
    drift = (r - q - 0.5 * sigma ** 2) * dt
    vol   = sigma * np.sqrt(dt)

    Z = rng.standard_normal((n_paths, n_steps))
    if antithetic:
        Z = np.vstack([Z, -Z])

    log_returns = drift + vol * Z              # shape (paths, steps)
    log_paths   = np.cumsum(log_returns, axis=1)
    paths = S * np.exp(np.hstack([np.zeros((log_paths.shape[0], 1)), log_paths]))
    return paths                               # shape (paths, steps+1)


# --- payoff helpers ----------------------------------------------------------

def _call_put_payoff(ST: np.ndarray, K: float, option_type: OptionType) -> np.ndarray:
    if option_type == "call":
        return np.maximum(ST - K, 0.0)
    else:
        return np.maximum(K - ST, 0.0)


def _price_and_ci(
    payoffs: np.ndarray, r: float, T: float, confidence: float = 0.95
) -> Tuple[float, float, float]:
    """
    Discount payoffs and return (price, lower_ci, upper_ci).

    Uses a t-distribution with n-1 degrees of freedom (standard MC SE).
    """
    from scipy.stats import t as t_dist
    disc_payoffs = np.exp(-r * T) * payoffs
    n    = len(disc_payoffs)
    mean = disc_payoffs.mean()
    se   = disc_payoffs.std(ddof=1) / np.sqrt(n)
    t_crit = t_dist.ppf((1 + confidence) / 2, df=n - 1)
    return float(mean), float(mean - t_crit * se), float(mean + t_crit * se)


# --- European pricer ---------------------------------------------------------

def european_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: OptionType = "call",
    n_paths: int = 100_000,
    antithetic: bool = True,
    control_variate: bool = True,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict:
    """
    Price a European option via Monte Carlo.

    Parameters
    ----------
    antithetic    : use antithetic variates for variance reduction
    control_variate : use BS price as control variate (requires antithetic=False
                      internally for the control - we use it on the raw paths)
    seed          : RNG seed for reproducibility

    Returns dict with keys: price, ci_low, ci_high, std_error, n_paths.
    """
    from black_scholes import price as bs_price

    rng = np.random.default_rng(seed)
    S_T = _generate_terminal(S, T, r, sigma, q, n_paths, antithetic, rng)
    payoffs = _call_put_payoff(S_T, K, option_type)

    if control_variate:
        # Control variate: X_cv = X - (X_bs_sim - E[X_bs_sim])
        # where X_bs_sim is the BS call/put payoff on the same paths.
        # E[X_bs_sim] is the known BS price.
        bs_payoffs = _call_put_payoff(S_T, K, option_type)  # same as payoffs for plain call/put
        bs_true    = bs_price(S, K, T, r, sigma, q, option_type)
        bs_sim_mean = np.exp(-r * T) * bs_payoffs.mean()
        # Control variate adjustment (beta=1 is optimal for identical payoffs,
        # but here we use a separate European control on the same paths)
        # Use the asset price itself as the control: E[e^{-rT} S_T] = S*e^{-qT}
        S_T_disc  = np.exp(-r * T) * S_T
        control_true = S * np.exp(-q * T)
        beta = np.cov(np.exp(-r * T) * payoffs, S_T_disc)[0, 1] / np.var(S_T_disc, ddof=1)
        adj_payoffs = np.exp(-r * T) * payoffs - beta * (S_T_disc - control_true)
    else:
        adj_payoffs = np.exp(-r * T) * payoffs

    n     = len(adj_payoffs)
    mean  = float(adj_payoffs.mean())
    se    = float(adj_payoffs.std(ddof=1) / np.sqrt(n))

    from scipy.stats import norm as _norm
    z = _norm.ppf((1 + confidence) / 2)
    return {
        "price":    mean,
        "ci_low":   mean - z * se,
        "ci_high":  mean + z * se,
        "std_error": se,
        "n_paths":  n,
    }


# --- Asian pricer (arithmetic average) --------------------------------------

def asian_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: OptionType = "call",
    n_paths: int = 100_000,
    n_steps: int = 252,
    antithetic: bool = True,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict:
    """
    Price an arithmetic-average Asian option via MC.

    Payoff: max(avg(S_t) - K, 0)  for a call,  max(K - avg(S_t), 0) for a put,
    where avg is the arithmetic mean over all n_steps monitoring dates.
    """
    rng   = np.random.default_rng(seed)
    paths = _generate_paths(S, T, r, sigma, q, n_paths, n_steps, antithetic, rng)
    avg_S = paths[:, 1:].mean(axis=1)   # exclude S_0; average over monitoring dates
    payoffs = _call_put_payoff(avg_S, K, option_type)
    price, ci_lo, ci_hi = _price_and_ci(payoffs, r, T, confidence)
    n = len(payoffs)
    se = np.exp(-r * T) * payoffs.std(ddof=1) / np.sqrt(n)
    return {"price": price, "ci_low": ci_lo, "ci_high": ci_hi,
            "std_error": float(se), "n_paths": n}


# --- Barrier pricer ----------------------------------------------------------

def barrier_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: OptionType = "call",
    barrier: float = None,
    barrier_type: str = "knock_out",
    n_paths: int = 100_000,
    n_steps: int = 252,
    antithetic: bool = True,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict:
    """
    Price a barrier option via MC (continuous monitoring approximated by n_steps).

    barrier_type: 'knock_out' (option dies if barrier breached)
                  'knock_in'  (option only lives if barrier breached)

    Barrier is compared to the maximum (for up-barriers) or minimum (for
    down-barriers). The direction is determined automatically:
      barrier > S: up-barrier
      barrier < S: down-barrier
    """
    if barrier is None:
        raise ValueError("Must supply a barrier level.")

    rng   = np.random.default_rng(seed)
    paths = _generate_paths(S, T, r, sigma, q, n_paths, n_steps, antithetic, rng)

    S_T      = paths[:, -1]
    terminal_payoff = _call_put_payoff(S_T, K, option_type)

    up_barrier = barrier > S
    if up_barrier:
        breached = paths.max(axis=1) >= barrier
    else:
        breached = paths.min(axis=1) <= barrier

    if barrier_type == "knock_out":
        alive = ~breached
    else:  # knock_in
        alive = breached

    payoffs = np.where(alive, terminal_payoff, 0.0)
    price, ci_lo, ci_hi = _price_and_ci(payoffs, r, T, confidence)
    n  = len(payoffs)
    se = np.exp(-r * T) * payoffs.std(ddof=1) / np.sqrt(n)
    return {"price": price, "ci_low": ci_lo, "ci_high": ci_hi,
            "std_error": float(se), "n_paths": n}


# --- Lookback pricer ---------------------------------------------------------

def lookback_price(
    S: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: OptionType = "call",
    fixed_strike: float = None,
    n_paths: int = 100_000,
    n_steps: int = 252,
    antithetic: bool = True,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict:
    """
    Price a lookback option via MC.

    Floating strike (fixed_strike=None):
      Call payoff: S_T - min(S_t)    [buy at the lowest price realised]
      Put payoff:  max(S_t) - S_T    [sell at the highest price realised]

    Fixed strike (fixed_strike given):
      Call payoff: max(max(S_t) - K, 0)
      Put payoff:  max(K - min(S_t), 0)
    """
    rng   = np.random.default_rng(seed)
    paths = _generate_paths(S, T, r, sigma, q, n_paths, n_steps, antithetic, rng)
    S_T   = paths[:, -1]

    if fixed_strike is None:
        if option_type == "call":
            payoffs = S_T - paths.min(axis=1)
        else:
            payoffs = paths.max(axis=1) - S_T
    else:
        K = fixed_strike
        if option_type == "call":
            payoffs = np.maximum(paths.max(axis=1) - K, 0.0)
        else:
            payoffs = np.maximum(K - paths.min(axis=1), 0.0)

    price, ci_lo, ci_hi = _price_and_ci(payoffs, r, T, confidence)
    n  = len(payoffs)
    se = np.exp(-r * T) * payoffs.std(ddof=1) / np.sqrt(n)
    return {"price": price, "ci_low": ci_lo, "ci_high": ci_hi,
            "std_error": float(se), "n_paths": n}


# --- pathwise delta (European call only) -------------------------------------

def pathwise_delta(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    n_paths: int = 100_000,
    antithetic: bool = True,
    seed: int = 42,
) -> float:
    """
    Pathwise (likelihood ratio / IPA) delta for a European call.

    d/dS E[e^{-rT} max(S_T - K, 0)] = E[e^{-rT} * I(S_T > K) * S_T/S]

    Valid only for calls; put delta follows by put-call parity.
    Reference: Glasserman (2003) Section 7.2.
    """
    rng = np.random.default_rng(seed)
    S_T = _generate_terminal(S, T, r, sigma, q, n_paths, antithetic, rng)
    itm = S_T > K
    delta_paths = np.exp(-r * T) * itm.astype(float) * (S_T / S)
    return float(delta_paths.mean())


# --- Greeks via bump-and-reprice (general) -----------------------------------

def mc_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: OptionType = "call",
    n_paths: int = 200_000,
    seed: int = 42,
    dS: float = 0.5,
    dsigma: float = 1e-3,
    dT: float = 1e-3,
    dr: float = 1e-4,
) -> dict:
    """
    MC Greeks via bump-and-reprice (central differences, same seed for correlation).

    Uses the same seed so paths are correlated across bumps, reducing noise.
    """
    def _eu(s, sv=sigma, tv=T, rv=r):
        return european_price(s, K, tv, rv, sv, q, option_type,
                              n_paths=n_paths, seed=seed,
                              antithetic=True, control_variate=True)["price"]

    V0     = _eu(S)
    delta  = (_eu(S + dS) - _eu(S - dS)) / (2 * dS)
    gamma  = (_eu(S + dS) - 2 * V0 + _eu(S - dS)) / (dS ** 2)
    vega   = (_eu(S, sv=sigma + dsigma) - _eu(S, sv=sigma - dsigma)) / (2 * dsigma)
    theta  = -(_eu(S, tv=T + dT) - _eu(S, tv=T - dT)) / (2 * dT)
    rho_v  = (_eu(S, rv=r + dr) - _eu(S, rv=r - dr)) / (2 * dr)

    return {
        "price": V0, "delta": delta, "gamma": gamma,
        "vega": vega, "theta": theta, "rho": rho_v,
    }
