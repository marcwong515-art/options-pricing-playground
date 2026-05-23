"""
Cox-Ross-Rubinstein (CRR) binomial tree pricer.

Reference:
  Cox, J. C., Ross, S. A., & Rubinstein, M. (1979). "Option Pricing: A Simplified
  Approach." Journal of Financial Economics, 7(3), 229–263.

CRR parameterisation (risk-neutral):
  Δt = T / N              (length of one time step)
  u  = exp(σ·√Δt)        (up factor)
  d  = 1 / u             (down factor, ensures recombining tree)
  p  = (exp((r-q)·Δt) - d) / (u - d)   (risk-neutral up probability)

The tree recombines: after j ups and (n-j) downs the node value is
  S_node = S · u^j · d^(n-j)

For American options we check at each node whether early exercise is optimal:
  V_node = max(continuation_value, intrinsic_value)
"""

import numpy as np
from typing import Literal, Optional, List


OptionType = Literal["call", "put"]
ExerciseStyle = Literal["european", "american"]


def _intrinsic(F: np.ndarray, K: float, option_type: OptionType) -> np.ndarray:
    """Intrinsic value at a set of terminal (or interior) nodes."""
    if option_type == "call":
        return np.maximum(F - K, 0.0)
    else:
        return np.maximum(K - F, 0.0)


def crr_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    N: int = 500,
    option_type: OptionType = "call",
    exercise: ExerciseStyle = "european",
) -> float:
    """
    Price a European or American option using the CRR binomial tree.

    Parameters
    ----------
    S, K, T, r, sigma, q : standard BSM parameters
    N       : number of time steps (higher → more accurate)
    option_type : 'call' or 'put'
    exercise    : 'european' or 'american'

    Returns
    -------
    float : option price
    """
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))           # up factor
    d = 1.0 / u                               # down factor (recombining)
    disc = np.exp(-r * dt)                    # one-step discount factor
    p = (np.exp((r - q) * dt) - d) / (u - d) # risk-neutral up probability

    if not (0 < p < 1):
        raise ValueError(
            f"Risk-neutral probability p={p:.4f} out of (0,1). "
            "Check parameters: very low σ or extreme r/q ratios."
        )

    # Terminal asset prices at step N.
    # Node (N, j) has j ups and (N-j) downs:  S · u^j · d^(N-j)
    # Equivalently: S · u^(2j-N) since d=1/u
    j = np.arange(N + 1)
    S_T = S * (u ** (2 * j - N))             # shape (N+1,)

    # Terminal option values
    V = _intrinsic(S_T, K, option_type)

    # Backward induction through the tree
    for i in range(N - 1, -1, -1):
        # Continuation value at each node at step i
        V = disc * (p * V[1:] + (1 - p) * V[:-1])

        if exercise == "american":
            # Asset prices at step i: S · u^(2j - i) for j=0..i
            j_i = np.arange(i + 1)
            S_i = S * (u ** (2 * j_i - i))
            V = np.maximum(V, _intrinsic(S_i, K, option_type))

    return float(V[0])


def _crr_tree_values(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float, N: int, option_type: OptionType, exercise: ExerciseStyle,
) -> tuple:
    """
    Run the backward induction and return (V_root, node_values_step1,
    node_values_step2, u, d, dt) needed for delta/gamma extraction.

    Delta and gamma are read directly from the tree structure rather than
    by finite-differencing separate trees, which avoids discretisation noise.

      delta = (V_u - V_d) / (S*u - S*d)                at step 1
      gamma = [(V_uu - V_ud)/(S*u^2 - S) - (V_ud - V_dd)/(S - S*d^2)]
              / [(S*u^2 - S*d^2) / 2]                  at step 2
    """
    dt = T / N
    u  = np.exp(sigma * np.sqrt(dt))
    d  = 1.0 / u
    disc = np.exp(-r * dt)
    p_up = (np.exp((r - q) * dt) - d) / (u - d)

    if not (0 < p_up < 1):
        raise ValueError(
            f"Risk-neutral probability p={p_up:.4f} out of (0,1). "
            "Check parameters."
        )

    j = np.arange(N + 1)
    S_T = S * (u ** (2 * j - N))
    V = _intrinsic(S_T, K, option_type)

    # Backward induction, storing last 3 layers
    V_hist = [None, None, None]
    for i in range(N - 1, -1, -1):
        V = disc * (p_up * V[1:] + (1 - p_up) * V[:-1])
        if exercise == "american":
            j_i = np.arange(i + 1)
            S_i = S * (u ** (2 * j_i - i))
            V = np.maximum(V, _intrinsic(S_i, K, option_type))
        if i <= 2:
            V_hist[i] = V.copy()

    V_root = float(V[0])
    return V_root, V_hist, u, d, dt


def crr_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    N: int = 500,
    option_type: OptionType = "call",
    exercise: ExerciseStyle = "european",
    dsigma: float = 1e-3,
    dT: float = 1e-4,
    dr: float = 1e-4,
    dS: float = 0.5,
) -> dict:
    """
    Compute Greeks for a binomial-tree option.

    Delta and gamma are extracted directly from the tree's first two steps
    (avoids noise from finite-differencing across separate trees).
    Vega, theta, rho use central differences on separate tree evaluations.

    Returns dict with keys: price, delta, gamma, vega, theta, rho.
    """
    V0, V_hist, u, d, _ = _crr_tree_values(
        S, K, T, r, sigma, q, N, option_type, exercise
    )

    # Delta from step-1 nodes: (V_u - V_d) / (Su - Sd)
    V_step1 = V_hist[1]  # [V_d, V_u]
    S_u1 = S * u
    S_d1 = S * d
    delta_v = (V_step1[1] - V_step1[0]) / (S_u1 - S_d1)

    # Gamma from step-2 nodes: [V_dd, V_ud, V_uu]
    V_step2 = V_hist[2]
    S_uu = S * u * u
    S_ud = S              # u*d = 1 in CRR
    S_dd = S * d * d
    delta_hi = (V_step2[2] - V_step2[1]) / (S_uu - S_ud)
    delta_lo = (V_step2[1] - V_step2[0]) / (S_ud - S_dd)
    gamma_v  = (delta_hi - delta_lo) / ((S_uu - S_dd) / 2)

    # FD for vega, theta, rho (central differences on separate trees)
    def _p(sv=sigma, tv=T, rv=r):
        return crr_price(S, K, tv, rv, sv, q, N, option_type, exercise)

    vega_v  = (_p(sv=sigma + dsigma) - _p(sv=sigma - dsigma)) / (2 * dsigma)
    theta_v = -(_p(tv=T + dT) - _p(tv=max(T - dT, 1e-6))) / (2 * dT)
    rho_v   = (_p(rv=r + dr) - _p(rv=r - dr)) / (2 * dr)

    return {
        "price": V0,
        "delta": delta_v,
        "gamma": gamma_v,
        "vega":  vega_v,
        "theta": theta_v,
        "rho":   rho_v,
    }


def convergence_table(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: OptionType = "call",
    steps: Optional[List[int]] = None,
) -> list[dict]:
    """
    Show convergence of CRR European price toward the BS closed-form as N grows.

    Returns a list of dicts with keys: N, crr_price, bs_price, error.
    """
    from black_scholes import price as bs_price

    if steps is None:
        steps = [10, 25, 50, 100, 200, 500, 1000]

    bs = bs_price(S, K, T, r, sigma, q, option_type)
    rows = []
    for n in steps:
        p = crr_price(S, K, T, r, sigma, q, N=n,
                      option_type=option_type, exercise="european")
        rows.append({"N": n, "crr_price": p, "bs_price": bs, "error": abs(p - bs)})
    return rows
