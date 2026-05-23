"""
yfinance options chain fetcher with local disk caching.

Fetches live (or cached) options chains from Yahoo Finance.
Applies light cleaning: remove zero-volume/bid contracts, clip
absurd IVs, compute mid-price from bid/ask.

Caching: data is written to <repo>/data/<ticker>_<date>.pkl to avoid
hammering the API on repeated runs. Cache expires after 8 hours.
"""

import os
import pickle
import time
import warnings
from datetime import datetime, timedelta
from typing import Optional
import numpy as np
import pandas as pd

# yfinance may emit DeprecationWarnings for old APIs
warnings.filterwarnings("ignore", category=DeprecationWarning)


CACHE_DIR      = os.path.join(os.path.dirname(__file__), "..", "data")
CACHE_HOURS    = 8          # hours before cache is considered stale
MIN_VOLUME     = 0          # include even zero-volume contracts (filter in notebook)
MIN_OI         = 0


def _cache_path(ticker: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{ticker.upper()}_chain.pkl")


def _is_fresh(path: str, hours: int) -> bool:
    if not os.path.exists(path):
        return False
    age = time.time() - os.path.getmtime(path)
    return age < hours * 3600


def fetch_options_chain(
    ticker: str = "SPY",
    use_cache: bool = True,
    cache_hours: int = CACHE_HOURS,
) -> dict:
    """
    Fetch all available options expiries for a ticker.

    Returns
    -------
    dict with keys:
      'ticker'    : str
      'spot'      : float   (last close)
      'expiries'  : list[str] of expiry date strings
      'calls'     : dict[expiry_str -> pd.DataFrame]
      'puts'      : dict[expiry_str -> pd.DataFrame]
      'fetch_time': float (unix timestamp)

    Each DataFrame has columns:
      strike, lastPrice, bid, ask, mid, volume, openInterest,
      impliedVolatility (from yfinance -- unreliable, use our own IV),
      inTheMoney
    """
    import yfinance as yf

    path = _cache_path(ticker)
    if use_cache and _is_fresh(path, cache_hours):
        with open(path, "rb") as f:
            return pickle.load(f)

    tk  = yf.Ticker(ticker)
    info = tk.fast_info
    spot = float(info.get("last_price", info.get("regularMarketPrice", np.nan)))

    expiries = tk.options     # tuple of date strings

    calls_by_exp = {}
    puts_by_exp  = {}
    for exp in expiries:
        try:
            chain = tk.option_chain(exp)
            calls_by_exp[exp] = _clean_chain(chain.calls)
            puts_by_exp[exp]  = _clean_chain(chain.puts)
        except Exception:
            continue

    result = {
        "ticker":     ticker.upper(),
        "spot":       spot,
        "expiries":   list(expiries),
        "calls":      calls_by_exp,
        "puts":       puts_by_exp,
        "fetch_time": time.time(),
    }

    with open(path, "wb") as f:
        pickle.dump(result, f)

    return result


def _clean_chain(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise a raw yfinance options DataFrame.

    Adds 'mid' column = (bid + ask) / 2.
    Drops rows where both bid and ask are 0 (no market).
    """
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]

    # Ensure expected columns exist
    for col in ("bid", "ask", "lastprice", "volume", "openinterest", "strike"):
        if col not in df.columns:
            df[col] = np.nan

    df["mid"] = (df["bid"] + df["ask"]) / 2.0
    # Fill missing mid with lastPrice
    df["mid"] = df["mid"].fillna(df["lastprice"])

    # Drop rows with no tradeable market
    df = df[(df["bid"] > 0) | (df["ask"] > 0) | (df["lastprice"] > 0)]
    df = df.dropna(subset=["strike", "mid"])
    df = df.reset_index(drop=True)
    return df


def get_spot_and_rate(ticker: str = "SPY") -> tuple:
    """
    Return (spot_price, risk_free_rate) for a ticker.

    Risk-free rate approximated by the 3-month T-bill (^IRX from yfinance).
    """
    import yfinance as yf

    spot = yf.Ticker(ticker).fast_info.get("last_price", np.nan)
    try:
        irx = yf.Ticker("^IRX").fast_info.get("last_price", 5.0)
        r   = irx / 100.0
    except Exception:
        r = 0.05    # default 5%
    return float(spot), float(r)


def expiry_to_years(expiry_str: str) -> float:
    """
    Convert an expiry date string 'YYYY-MM-DD' to years from today.
    """
    today  = datetime.today()
    expiry = datetime.strptime(expiry_str, "%Y-%m-%d")
    delta  = expiry - today
    return max(delta.days / 365.25, 1e-6)
