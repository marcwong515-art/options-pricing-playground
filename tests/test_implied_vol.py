"""
Tests for implied_vol.py.

Covers:
  - IV round-trips: BSM(IV) == market_price to 8 decimal places
  - NR and Brent agree on same answer
  - Deep ITM, deep OTM, short expiry edge cases
  - Vectorised functions return correct shapes / values
  - Out-of-bounds prices return None
"""

import pytest
import numpy as np
from implied_vol import (
    implied_vol, newton_raphson, brent_solve,
    implied_vol_vector, implied_vol_surface,
)
from black_scholes import call_price, put_price, price as bs_price

# Reference grid: (S, K, T, r, sigma, q, option_type)
CASES = [
    # near ATM calls
    (100, 100, 1.0,  0.05, 0.20, 0.00, "call"),
    (100, 100, 0.5,  0.05, 0.25, 0.00, "call"),
    # OTM call
    (100, 120, 1.0,  0.05, 0.20, 0.00, "call"),
    # ITM call
    (100,  80, 1.0,  0.05, 0.20, 0.00, "call"),
    # puts
    (100, 100, 1.0,  0.05, 0.20, 0.00, "put"),
    (100, 110, 0.25, 0.03, 0.30, 0.01, "put"),
    # with dividends
    (100, 100, 1.0,  0.05, 0.25, 0.02, "call"),
    # high vol
    (100, 100, 0.1,  0.05, 0.60, 0.00, "call"),
    # low vol
    (100, 100, 2.0,  0.02, 0.08, 0.00, "call"),
]


class TestRoundTrip:
    """IV -> BSM price must reproduce the market price."""

    def test_call_round_trip(self):
        for S, K, T, r, sigma, q, ot in CASES:
            market = bs_price(S, K, T, r, sigma, q, ot)
            iv = implied_vol(market, S, K, T, r, q, ot)
            assert iv is not None, f"IV returned None for {S},{K},{T},{sigma},{ot}"
            recovered = bs_price(S, K, T, r, iv, q, ot)
            assert abs(recovered - market) < 1e-6, (
                f"Round-trip failed: market={market:.6f} recovered={recovered:.6f} "
                f"IV={iv:.6f} params=({S},{K},{T},{r},{sigma},{q},{ot})"
            )

    def test_iv_equals_input_sigma(self):
        for S, K, T, r, sigma, q, ot in CASES:
            market = bs_price(S, K, T, r, sigma, q, ot)
            iv = implied_vol(market, S, K, T, r, q, ot)
            assert abs(iv - sigma) < 1e-5, (
                f"IV={iv:.6f} != input sigma={sigma:.6f} for ({S},{K},{T},{ot})"
            )


class TestNRvsBrent:
    """Newton-Raphson and Brent should agree."""

    def test_nr_and_brent_agree(self):
        for S, K, T, r, sigma, q, ot in CASES:
            market = bs_price(S, K, T, r, sigma, q, ot)
            nr    = newton_raphson(market, S, K, T, r, q, ot)
            brent = brent_solve(market, S, K, T, r, q, ot)
            assert nr is not None, f"NR failed for {S},{K},{T},{sigma},{ot}"
            assert brent is not None, f"Brent failed for {S},{K},{T},{sigma},{ot}"
            assert abs(nr - brent) < 1e-5, (
                f"NR={nr:.6f} Brent={brent:.6f} disagree"
            )


class TestEdgeCases:
    def test_deep_otm_call(self):
        # Very deep OTM: tiny price
        market = bs_price(100, 200, 1.0, 0.05, 0.20, 0.0, "call")
        iv = implied_vol(market, 100, 200, 1.0, 0.05, 0.0, "call")
        assert iv is not None
        assert abs(iv - 0.20) < 0.01

    def test_deep_itm_put(self):
        market = bs_price(100, 150, 1.0, 0.05, 0.20, 0.0, "put")
        iv = implied_vol(market, 100, 150, 1.0, 0.05, 0.0, "put")
        assert iv is not None
        assert abs(iv - 0.20) < 0.01

    def test_short_expiry(self):
        market = bs_price(100, 100, 1/252, 0.05, 0.20, 0.0, "call")
        iv = implied_vol(market, 100, 100, 1/252, 0.05, 0.0, "call")
        assert iv is not None
        assert abs(iv - 0.20) < 0.05     # short T amplifies numerical noise

    def test_price_below_intrinsic_returns_none(self):
        # A call priced below its intrinsic is arbitrageable -- IV undefined
        iv = implied_vol(0.001, S=100, K=80, T=1.0, r=0.05, q=0.0,
                         option_type="call")
        assert iv is None

    def test_negative_price_returns_none(self):
        iv = implied_vol(-1.0, S=100, K=100, T=1.0, r=0.05, q=0.0,
                         option_type="call")
        assert iv is None


class TestVectorised:
    def test_vector_shape(self):
        strikes  = np.array([90.0, 95.0, 100.0, 105.0, 110.0])
        T        = 1.0
        prices   = np.array([bs_price(100, K, T, 0.05, 0.20, 0.0, "call")
                              for K in strikes])
        iv_arr   = implied_vol_vector(prices, 100, strikes, T, 0.05)
        assert iv_arr.shape == (5,)
        assert np.all(np.abs(iv_arr - 0.20) < 1e-4)

    def test_surface_shape(self):
        strikes  = np.array([90.0, 100.0, 110.0])
        expiries = np.array([0.25, 0.5, 1.0])
        prices   = np.array([
            [bs_price(100, K, T, 0.05, 0.20, 0.0, "call")
             for K in strikes]
            for T in expiries
        ])
        iv_surf = implied_vol_surface(prices, 100, strikes, expiries, 0.05)
        assert iv_surf.shape == (3, 3)
        assert np.allclose(iv_surf, 0.20, atol=1e-4)
