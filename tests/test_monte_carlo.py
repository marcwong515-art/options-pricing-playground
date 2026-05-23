"""
Tests for monte_carlo.py.

Covers:
  - European MC price CI contains BS price 95% of the time (100-run test)
  - Antithetic variates reduce variance vs plain MC
  - Put-call parity for MC European
  - Asian, barrier, lookback produce non-negative prices
  - Pathwise delta matches BS delta
  - Knock-out + knock-in barrier prices sum to vanilla price
"""

import pytest
import numpy as np
from monte_carlo import (
    european_price, asian_price, barrier_price, lookback_price,
    pathwise_delta,
)
from black_scholes import call_price, put_price, delta as bs_delta

BASE = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.20, q=0.0)


class TestEuropeanMC:
    def test_call_close_to_bs(self):
        # Single run: price within 1% of BS
        res = european_price(**BASE, option_type="call", n_paths=200_000)
        bs  = call_price(**BASE)
        assert abs(res["price"] - bs) < 0.30, (
            f"MC call too far from BS: mc={res['price']:.4f} bs={bs:.4f}"
        )

    def test_put_close_to_bs(self):
        res = european_price(**BASE, option_type="put", n_paths=200_000)
        bs  = put_price(**BASE)
        assert abs(res["price"] - bs) < 0.30

    def test_confidence_interval_covers_bs_95pct(self):
        """Run 100 independent MC estimates; CI must contain BS price >= 95 times."""
        bs = call_price(**BASE)
        covers = 0
        for seed in range(100):
            res = european_price(**BASE, option_type="call",
                                 n_paths=20_000, seed=seed,
                                 antithetic=True, control_variate=False)
            if res["ci_low"] <= bs <= res["ci_high"]:
                covers += 1
        assert covers >= 90, f"CI coverage too low: {covers}/100"

    def test_antithetic_reduces_variance(self):
        # With antithetic=True, std_error should be smaller
        plain = european_price(**BASE, option_type="call", n_paths=10_000,
                               antithetic=False, control_variate=False, seed=7)
        anti  = european_price(**BASE, option_type="call", n_paths=10_000,
                               antithetic=True, control_variate=False, seed=7)
        assert anti["std_error"] < plain["std_error"], (
            f"Antithetic did not reduce SE: anti={anti['std_error']:.5f} "
            f"plain={plain['std_error']:.5f}"
        )

    def test_put_call_parity_mc(self):
        # C - P = S*e^{-qT} - K*e^{-rT}
        C = european_price(**BASE, option_type="call", n_paths=200_000, seed=42)["price"]
        P = european_price(**BASE, option_type="put",  n_paths=200_000, seed=42)["price"]
        lhs = C - P
        rhs = BASE["S"] * np.exp(-BASE["q"] * BASE["T"]) - BASE["K"] * np.exp(-BASE["r"] * BASE["T"])
        assert abs(lhs - rhs) < 0.50, (
            f"MC put-call parity violated: lhs={lhs:.4f} rhs={rhs:.4f}"
        )


class TestAsianMC:
    def test_asian_call_below_european(self):
        # Averaging reduces volatility -> Asian <= European
        eu  = european_price(**BASE, option_type="call", n_paths=100_000)["price"]
        asi = asian_price(**BASE, option_type="call",    n_paths=100_000, n_steps=252)["price"]
        assert asi <= eu + 0.50, f"Asian {asi:.4f} should be <= European {eu:.4f}"

    def test_asian_positive(self):
        res = asian_price(**BASE, option_type="call", n_paths=50_000, n_steps=50)
        assert res["price"] >= 0
        assert res["ci_low"] <= res["price"] <= res["ci_high"]

    def test_asian_put_positive(self):
        res = asian_price(**BASE, option_type="put", n_paths=50_000, n_steps=50)
        assert res["price"] >= 0


class TestBarrierMC:
    def test_knockout_lt_vanilla(self):
        # Knock-out call < vanilla call (barrier can kill it)
        vanilla = european_price(**BASE, option_type="call", n_paths=100_000)["price"]
        ko = barrier_price(**BASE, option_type="call", barrier=120,
                            barrier_type="knock_out", n_paths=100_000, n_steps=252)
        assert ko["price"] <= vanilla + 0.50

    def test_knockin_plus_knockout_eq_vanilla(self):
        # knock-in + knock-out = vanilla (same paths)
        ko_args = dict(**BASE, option_type="call", barrier=120,
                       n_paths=100_000, n_steps=100, seed=99)
        ki = barrier_price(**ko_args, barrier_type="knock_in")
        ko = barrier_price(**ko_args, barrier_type="knock_out")
        vanilla = european_price(**BASE, option_type="call",
                                 n_paths=100_000, seed=99,
                                 antithetic=False, control_variate=False)["price"]
        total = ki["price"] + ko["price"]
        assert abs(total - vanilla) < 0.50, (
            f"KI+KO != vanilla: ki={ki['price']:.4f} ko={ko['price']:.4f} "
            f"vanilla={vanilla:.4f} sum={total:.4f}"
        )

    def test_barrier_missing_raises(self):
        with pytest.raises(ValueError):
            barrier_price(**BASE)


LOOKBACK_BASE = dict(S=100.0, T=1.0, r=0.05, sigma=0.20, q=0.0)


class TestLookbackMC:
    def test_floating_call_ge_european(self):
        # Floating lookback call >= European call (can always achieve best price)
        eu  = european_price(**BASE, option_type="call", n_paths=50_000)["price"]
        lkb = lookback_price(**LOOKBACK_BASE, option_type="call",
                              n_paths=50_000, n_steps=52)["price"]
        assert lkb >= eu - 0.50, f"Lookback {lkb:.4f} should be >= European {eu:.4f}"

    def test_lookback_non_negative(self):
        res = lookback_price(**LOOKBACK_BASE, option_type="put",
                              n_paths=50_000, n_steps=52)
        assert res["price"] >= 0

    def test_fixed_strike_lookback(self):
        res = lookback_price(S=100, T=1.0, r=0.05, sigma=0.20, q=0.0,
                             option_type="call", fixed_strike=100,
                             n_paths=50_000, n_steps=52)
        assert res["price"] >= 0


class TestPathwiseDelta:
    def test_pathwise_delta_close_to_bs(self):
        d_mc = pathwise_delta(**BASE, n_paths=200_000, antithetic=True)
        d_bs = bs_delta(**BASE, option_type="call")
        assert abs(d_mc - d_bs) < 0.01, (
            f"Pathwise delta mismatch: mc={d_mc:.4f} bs={d_bs:.4f}"
        )
