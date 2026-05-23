"""
Unified Greeks interface across Black-Scholes, Binomial, and Monte Carlo pricers.

All three models expose the same dict schema:
  {price, delta, gamma, vega, theta, rho}

Black-Scholes gives analytical values (exact).
Binomial extracts delta/gamma from the tree structure; vega/theta/rho via FD.
Monte Carlo uses bump-and-reprice central differences.

This module is the single import point for notebooks and cross-validation.
"""

import numpy as np
from typing import Optional
import black_scholes as bs
import binomial as crr
import monte_carlo as mc


GREEK_KEYS = ("price", "delta", "gamma", "vega", "theta", "rho")


def bs_greeks(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, option_type: str = "call",
) -> dict:
    """Black-Scholes analytical Greeks (+ 2nd-order: vanna, volga, charm)."""
    return bs.all_greeks(S, K, T, r, sigma, q, option_type)


def binomial_greeks(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, option_type: str = "call",
    exercise: str = "european", N: int = 500,
) -> dict:
    """CRR binomial-tree Greeks (delta/gamma from tree nodes; rest via FD)."""
    return crr.crr_greeks(S, K, T, r, sigma, q, N=N,
                           option_type=option_type, exercise=exercise)


def mc_greeks(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, option_type: str = "call",
    n_paths: int = 200_000, seed: int = 42,
) -> dict:
    """Monte Carlo Greeks via bump-and-reprice (same seed for path correlation)."""
    return mc.mc_greeks(S, K, T, r, sigma, q, option_type,
                         n_paths=n_paths, seed=seed)


def compare_greeks(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, option_type: str = "call",
    binomial_N: int = 500, mc_paths: int = 200_000, mc_seed: int = 42,
) -> dict:
    """
    Compute Greeks from all three models and return a comparison dict.

    Returns
    -------
    dict with keys 'bs', 'binomial', 'mc', each mapping to a Greeks dict.
    Also includes 'diff_binomial_bs' and 'diff_mc_bs' for easy comparison.
    """
    g_bs  = bs_greeks(S, K, T, r, sigma, q, option_type)
    g_crr = binomial_greeks(S, K, T, r, sigma, q, option_type, N=binomial_N)
    g_mc  = mc_greeks(S, K, T, r, sigma, q, option_type,
                       n_paths=mc_paths, seed=mc_seed)

    def _diff(g1, g2):
        return {k: g1.get(k, np.nan) - g2.get(k, np.nan) for k in GREEK_KEYS}

    return {
        "bs":              g_bs,
        "binomial":        g_crr,
        "mc":              g_mc,
        "diff_binomial_bs": _diff(g_crr, g_bs),
        "diff_mc_bs":       _diff(g_mc,  g_bs),
    }


def greeks_vs_spot(
    spot_range: np.ndarray,
    K: float, T: float, r: float, sigma: float,
    q: float = 0.0, option_type: str = "call",
    model: str = "bs", **model_kwargs,
) -> dict:
    """
    Compute all Greeks over a range of spot prices (for plotting).

    Parameters
    ----------
    spot_range : 1-D array of spot prices
    model      : 'bs' | 'binomial' | 'mc'

    Returns
    -------
    dict mapping Greek name -> np.ndarray aligned with spot_range
    """
    dispatch = {"bs": bs_greeks, "binomial": binomial_greeks, "mc": mc_greeks}
    fn = dispatch[model]

    results = {k: np.empty(len(spot_range)) for k in GREEK_KEYS}
    for i, S in enumerate(spot_range):
        g = fn(S, K, T, r, sigma, q, option_type, **model_kwargs)
        for k in GREEK_KEYS:
            results[k][i] = g.get(k, np.nan)
    return results
