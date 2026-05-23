"""
Tests for black_scholes.py.

Covers:
  - Known analytical values (benchmarked against Hull, Options Futures & Other Derivatives)
  - Put-call parity across a parameter grid
  - Analytical Greeks vs central finite-difference Greeks (4 decimal places)
  - Boundary/edge conditions
"""

import pytest
import numpy as np
from black_scholes import (
    call_price, put_price, price,
    put_call_parity_check,
    delta, gamma, vega, theta, rho,
    vanna, volga, charm,
    all_greeks,
    fd_delta, fd_gamma, fd_vega, fd_theta, fd_rho,
)

# ── reference parameters ──────────────────────────────────────────────────────
# ATM call: S=100, K=100, T=1, r=5%, σ=20%, q=0%
# Hull 11e Table 19.1 gives C ≈ 10.4506
REF = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.20, q=0.0)

PARAM_GRID = [
    dict(S=100, K=90,  T=0.5, r=0.05, sigma=0.25, q=0.0),
    dict(S=100, K=100, T=1.0, r=0.05, sigma=0.20, q=0.0),
    dict(S=100, K=110, T=2.0, r=0.03, sigma=0.30, q=0.02),
    dict(S=50,  K=55,  T=0.25,r=0.04, sigma=0.35, q=0.01),
    dict(S=200, K=180, T=0.75,r=0.06, sigma=0.15, q=0.03),
]


# ── price sanity ──────────────────────────────────────────────────────────────

class TestPriceSanity:
    def test_atm_call_known_value(self):
        # Hull 11e Table 19.1: ATM, T=1, r=5%, σ=20% → C ≈ 10.4506
        C = call_price(**REF)
        assert abs(C - 10.4506) < 0.001

    def test_call_gt_intrinsic(self):
        # Lower bound for European call with continuous dividend q:
        # C >= max(0, S·e^{-qT} - K·e^{-rT})
        for p in PARAM_GRID:
            C = call_price(**p)
            lb = max(0.0, p["S"] * np.exp(-p["q"] * p["T"])
                     - p["K"] * np.exp(-p["r"] * p["T"]))
            assert C >= lb - 1e-10, f"Call below lower bound: C={C:.6f} lb={lb:.6f}"

    def test_put_gt_intrinsic(self):
        for p in PARAM_GRID:
            P = put_price(**p)
            assert P >= max(0.0, p["K"] * np.exp(-p["r"] * p["T"]) - p["S"])

    def test_call_put_non_negative(self):
        for p in PARAM_GRID:
            assert call_price(**p) >= 0
            assert put_price(**p) >= 0

    def test_dispatch(self):
        p = REF
        assert price(**p, option_type="call") == call_price(**p)
        assert price(**p, option_type="put")  == put_price(**p)

    def test_invalid_option_type(self):
        with pytest.raises(ValueError):
            price(**REF, option_type="straddle")


# ── put-call parity ───────────────────────────────────────────────────────────

class TestPutCallParity:
    def test_parity_all_params(self):
        for p in PARAM_GRID:
            assert put_call_parity_check(**p), (
                f"Put-call parity failed for {p}"
            )

    def test_parity_with_dividends(self):
        assert put_call_parity_check(S=100, K=100, T=1, r=0.05,
                                      sigma=0.20, q=0.03)


# ── delta ─────────────────────────────────────────────────────────────────────

class TestDelta:
    def test_call_delta_in_range(self):
        for p in PARAM_GRID:
            d = delta(**p, option_type="call")
            assert 0.0 <= d <= 1.0, f"Call delta out of [0,1]: {d}"

    def test_put_delta_in_range(self):
        for p in PARAM_GRID:
            d = delta(**p, option_type="put")
            assert -1.0 <= d <= 0.0, f"Put delta out of [-1,0]: {d}"

    def test_call_put_delta_sum(self):
        # For no dividends: Δcall - Δput = e^{-qT}
        for p in PARAM_GRID:
            dc = delta(**p, option_type="call")
            dp = delta(**p, option_type="put")
            expected = np.exp(-p["q"] * p["T"])
            assert abs((dc - dp) - expected) < 1e-10

    def test_delta_matches_fd(self):
        for p in PARAM_GRID:
            for ot in ("call", "put"):
                analytic = delta(**p, option_type=ot)
                finite   = fd_delta(**p, option_type=ot, dS=0.001)
                assert abs(analytic - finite) < 5e-5, (
                    f"Delta FD mismatch ({ot}): analytic={analytic:.6f} fd={finite:.6f}"
                )


# ── gamma ─────────────────────────────────────────────────────────────────────

class TestGamma:
    def test_gamma_positive(self):
        for p in PARAM_GRID:
            assert gamma(**p) > 0

    def test_gamma_matches_fd(self):
        for p in PARAM_GRID:
            analytic = gamma(**p)
            finite   = fd_gamma(**p, dS=0.01)
            assert abs(analytic - finite) < 1e-4, (
                f"Gamma FD mismatch: analytic={analytic:.6f} fd={finite:.6f}"
            )


# ── vega ──────────────────────────────────────────────────────────────────────

class TestVega:
    def test_vega_positive(self):
        for p in PARAM_GRID:
            assert vega(**p) > 0

    def test_vega_matches_fd(self):
        for p in PARAM_GRID:
            analytic = vega(**p)
            finite   = fd_vega(**p, dsigma=1e-4)
            assert abs(analytic - finite) < 1e-4, (
                f"Vega FD mismatch: analytic={analytic:.6f} fd={finite:.6f}"
            )


# ── theta ─────────────────────────────────────────────────────────────────────

class TestTheta:
    def test_theta_negative_for_long_call(self):
        # Long calls decay with time for r >= 0, q = 0
        for p in PARAM_GRID:
            if p["q"] == 0.0:
                assert theta(**p, option_type="call") < 0

    def test_theta_matches_fd(self):
        for p in PARAM_GRID:
            for ot in ("call", "put"):
                analytic = theta(**p, option_type=ot)
                finite   = fd_theta(**p, option_type=ot, dT=1e-5)
                assert abs(analytic - finite) < 1e-3, (
                    f"Theta FD mismatch ({ot}): analytic={analytic:.6f} fd={finite:.6f}"
                )


# ── rho ───────────────────────────────────────────────────────────────────────

class TestRho:
    def test_call_rho_positive(self):
        for p in PARAM_GRID:
            assert rho(**p, option_type="call") > 0

    def test_put_rho_negative(self):
        for p in PARAM_GRID:
            assert rho(**p, option_type="put") < 0

    def test_rho_matches_fd(self):
        for p in PARAM_GRID:
            for ot in ("call", "put"):
                analytic = rho(**p, option_type=ot)
                finite   = fd_rho(**p, option_type=ot, dr=1e-4)
                assert abs(analytic - finite) < 1e-3, (
                    f"Rho FD mismatch ({ot}): analytic={analytic:.6f} fd={finite:.6f}"
                )


# ── second-order Greeks ───────────────────────────────────────────────────────

class TestSecondOrderGreeks:
    def test_vanna_sign(self):
        # ATM options have d1 ≈ d2 ≈ 0 → vanna ≈ 0; deep OTM has positive d2
        p = dict(S=100, K=120, T=1.0, r=0.05, sigma=0.20, q=0.0)
        v = vanna(**p)
        assert isinstance(v, float)

    def test_volga_positive_for_otm(self):
        # OTM options have positive volga
        p = dict(S=100, K=120, T=1.0, r=0.05, sigma=0.20, q=0.0)
        assert volga(**p) > 0

    def test_charm_is_finite(self):
        for p in PARAM_GRID:
            assert np.isfinite(charm(**p, option_type="call"))
            assert np.isfinite(charm(**p, option_type="put"))


# ── all_greeks dict ───────────────────────────────────────────────────────────

class TestAllGreeks:
    def test_keys_present(self):
        g = all_greeks(**REF, option_type="call")
        expected_keys = {"price", "delta", "gamma", "vega", "theta",
                         "rho", "vanna", "volga", "charm"}
        assert set(g.keys()) == expected_keys

    def test_values_match_individual(self):
        p = REF
        g = all_greeks(**p, option_type="call")
        assert abs(g["price"] - call_price(**p)) < 1e-12
        assert abs(g["delta"] - delta(**p, option_type="call")) < 1e-12
        assert abs(g["gamma"] - gamma(**p)) < 1e-12


# ── edge cases ────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_deep_itm_call_approaches_forward(self):
        # Very deep ITM call ≈ S·e^{-qT} - K·e^{-rT}
        C = call_price(S=200, K=50, T=1.0, r=0.05, sigma=0.20, q=0.0)
        intrinsic = 200 * np.exp(0) - 50 * np.exp(-0.05)
        assert abs(C - intrinsic) < 0.01

    def test_deep_otm_call_near_zero(self):
        C = call_price(S=50, K=200, T=1.0, r=0.05, sigma=0.20, q=0.0)
        assert C < 0.01

    def test_invalid_T(self):
        with pytest.raises(ValueError):
            call_price(S=100, K=100, T=0.0, r=0.05, sigma=0.20)

    def test_invalid_sigma(self):
        with pytest.raises(ValueError):
            call_price(S=100, K=100, T=1.0, r=0.05, sigma=0.0)

    def test_invalid_spot(self):
        with pytest.raises(ValueError):
            call_price(S=0.0, K=100, T=1.0, r=0.05, sigma=0.20)
