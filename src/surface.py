"""
Volatility surface construction from options chain data.

Steps:
  1. For each (expiry, strike) pair, compute IV using our NR/Brent solver.
  2. Plot the volatility smile (IV vs strike) for a fixed expiry.
  3. Plot the term structure (ATM IV vs expiry) across all expirations.
  4. Plot a 3-D surface (strike, expiry, IV) via Plotly.

All IV computation uses our own implied_vol.py solver (no QuantLib).
"""

import numpy as np
import pandas as pd
from typing import Optional, List


def build_smile(
    chain_df: pd.DataFrame,
    spot: float,
    T: float,
    r: float,
    q: float = 0.0,
    option_type: str = "call",
    price_col: str = "mid",
    min_mid: float = 0.05,
    moneyness_clip: tuple = (0.7, 1.5),
) -> pd.DataFrame:
    """
    Compute the IV smile for a single expiry.

    Parameters
    ----------
    chain_df    : cleaned options DataFrame for one expiry
    spot        : current spot price
    T           : time to expiry (years)
    r           : risk-free rate
    q           : dividend yield
    option_type : 'call' or 'put'
    price_col   : which price column to use ('mid', 'lastprice', 'bid', 'ask')
    min_mid     : drop options with mid price below this (junk quotes)
    moneyness_clip : (low, high) clip on K/S ratio

    Returns
    -------
    pd.DataFrame with columns: strike, moneyness, mid, iv
    """
    from implied_vol import implied_vol

    df = chain_df.copy()
    df = df[df[price_col] >= min_mid]
    df = df[df["strike"] > 0]

    # Moneyness filter
    K_lo = spot * moneyness_clip[0]
    K_hi = spot * moneyness_clip[1]
    df   = df[(df["strike"] >= K_lo) & (df["strike"] <= K_hi)]

    ivs = []
    for _, row in df.iterrows():
        iv = implied_vol(
            market_price=row[price_col],
            S=spot, K=row["strike"], T=T, r=r, q=q,
            option_type=option_type,
        )
        ivs.append(iv)

    df = df.copy()
    df["iv"]         = ivs
    df["moneyness"]  = df["strike"] / spot
    df = df.dropna(subset=["iv"])
    df = df[df["iv"] > 0.01]     # discard IV < 1% (numerical noise)
    df = df[df["iv"] < 3.00]     # discard IV > 300% (data errors)
    return df[["strike", "moneyness", price_col, "iv"]].reset_index(drop=True)


def build_term_structure(
    chain: dict,
    r: float,
    q: float = 0.0,
    option_type: str = "call",
) -> pd.DataFrame:
    """
    Compute ATM implied volatility for each available expiry.

    Parameters
    ----------
    chain : result from data_loader.fetch_options_chain()

    Returns
    -------
    pd.DataFrame with columns: expiry, T_years, atm_iv, n_strikes
    """
    from data_loader import expiry_to_years
    from implied_vol import implied_vol

    spot = chain["spot"]
    rows = []

    for exp in chain["expiries"]:
        T = expiry_to_years(exp)
        if T < 0.01 or T > 3.0:
            continue

        df = chain[option_type + "s"].get(exp)
        if df is None or df.empty:
            continue

        # Find the ATM option (strike closest to spot)
        df = df.copy()
        df["moneyness_dist"] = abs(df["strike"] - spot)
        atm_row = df.nsmallest(1, "moneyness_dist").iloc[0]

        iv = implied_vol(
            market_price=atm_row["mid"],
            S=spot, K=atm_row["strike"], T=T, r=r, q=q,
            option_type=option_type,
        )
        if iv and 0.01 < iv < 3.0:
            rows.append({
                "expiry":    exp,
                "T_years":   round(T, 4),
                "atm_iv":    round(iv, 4),
                "n_strikes": len(df),
            })

    return pd.DataFrame(rows)


def build_surface_data(
    chain: dict,
    r: float,
    q: float = 0.0,
    option_type: str = "call",
    max_expiries: int = 12,
    moneyness_clip: tuple = (0.80, 1.20),
) -> pd.DataFrame:
    """
    Build a tidy DataFrame of (expiry, strike, T_years, moneyness, iv) for the 3D surface.

    Filters to a manageable number of expiries and sensible moneyness range.
    """
    from data_loader import expiry_to_years

    spot     = chain["spot"]
    expiries = chain["expiries"]

    # Pick expiries with at least 1 week, at most 2 years, spaced out
    valid = [(e, expiry_to_years(e)) for e in expiries
             if 0.02 <= expiry_to_years(e) <= 2.0]
    # Thin to max_expiries evenly
    step  = max(1, len(valid) // max_expiries)
    valid = valid[::step][:max_expiries]

    all_rows = []
    for exp, T in valid:
        df = chain[option_type + "s"].get(exp)
        if df is None or df.empty:
            continue
        smile = build_smile(df, spot, T, r, q, option_type,
                             moneyness_clip=moneyness_clip)
        smile["T_years"] = T
        smile["expiry"]  = exp
        all_rows.append(smile)

    if not all_rows:
        return pd.DataFrame()
    return pd.concat(all_rows, ignore_index=True)


# --- Plotting helpers --------------------------------------------------------

def plot_smile(
    smile_df: pd.DataFrame,
    spot: float,
    expiry: str,
    option_type: str = "call",
    ax=None,
):
    """Plot IV smile (IV vs strike) for a single expiry."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(smile_df["strike"], smile_df["iv"] * 100, "o-", ms=5, lw=1.5, color="#2196F3")
    ax.axvline(spot, color="gray", ls="--", lw=1, label=f"Spot={spot:.1f}")
    ax.set_xlabel("Strike")
    ax.set_ylabel("Implied Volatility (%)")
    ax.set_title(f"Volatility Smile -- {option_type.title()}  Expiry: {expiry}")
    ax.legend()
    ax.grid(alpha=0.3)
    return ax


def plot_term_structure(
    term_df: pd.DataFrame,
    ticker: str,
    ax=None,
):
    """Plot ATM IV term structure."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(term_df["T_years"], term_df["atm_iv"] * 100, "o-", ms=6, lw=1.8, color="#E91E63")
    ax.set_xlabel("Time to Expiry (years)")
    ax.set_ylabel("ATM Implied Volatility (%)")
    ax.set_title(f"ATM Vol Term Structure -- {ticker}")
    ax.grid(alpha=0.3)
    return ax


def plot_surface_3d(surface_df: pd.DataFrame, ticker: str):
    """
    3D volatility surface plot via Plotly.

    Returns a plotly Figure object (call .show() to render).
    """
    import plotly.graph_objects as go

    if surface_df.empty:
        raise ValueError("Surface DataFrame is empty. Check data fetch.")

    pivot = (
        surface_df
        .pivot_table(index="T_years", columns="moneyness", values="iv", aggfunc="mean")
    )
    Z = pivot.values * 100     # convert to percent
    X = pivot.columns.values   # moneyness
    Y = pivot.index.values     # T_years

    fig = go.Figure(data=[go.Surface(
        z=Z, x=X, y=Y,
        colorscale="Viridis",
        colorbar=dict(title="IV (%)"),
    )])
    fig.update_layout(
        title=f"{ticker} Implied Volatility Surface",
        scene=dict(
            xaxis_title="Moneyness (K/S)",
            yaxis_title="Time to Expiry (years)",
            zaxis_title="Implied Vol (%)",
            camera=dict(eye=dict(x=1.5, y=-1.5, z=1.2)),
        ),
        width=900, height=650,
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig
