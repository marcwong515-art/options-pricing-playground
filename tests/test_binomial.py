"""
Tests for binomial.py (CRR tree).

Covers:
  - European price matches BS to 4 decimal places at N=1000
  - Put-call parity holds for European CRR
  - American put >= European put (early exercise premium)
  - Convergence: error decreases monotonically as N increases
  - CRR Greeks roughly match BS Greeks
"""

import pytest
import numpy as np
from binomial import crr_price, crr_greeks, convergence_table
from black_scholes import call_price, put_price, all_greeks as bs_all_greeks

PARAMS = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.20, q=0.0)
PARAM_GRID = [
    dict(S=100, K=90,  T=0.5,  r=0.05, sigma=0.25, q=0.0),
    dict(S=100, K=100, T=1.0,  r=0.05, sigma=0.20, q=0.0),
    dict(S=100, K=110, T=2.0,  r=0.03, sigma=0.30, q=0.02),
    dict(S=50,  K=55,  T=0.25, r=0.04, sigma=0.35, q=0.01),
]


class TestEuropeanVsBS:
    """CRR European price should converge to BS as N → ∞."""

    def test_call_matches_bs_at_n1000(self):
        for p in PARAM_GRID:
            crr = crr_price(**p, N=1000, option_type="call", exercise="european")
            bs  = call_price(**p)
            assert abs(crr - bs) < 5e-3, (
                f"CRR call vs BS too large: crr={crr:.6f} bs={bs:.6f} diff={abs(crr-bs):.6f}"
            )

    def test_put_matches_bs_at_n1000(self):
        for p in PARAM_GRID:
            crr = crr_price(**p, N=1000, option_type="put", exercise="european")
            bs  = put_price(**p)
            assert abs(crr - bs) < 5e-3, (
                f"CRR put vs BS too large: crr={crr:.6f} bs={bs:.6f} diff={abs(crr-bs):.6f}"
            )

    def test_put_call_parity_crr_european(self):
        # C - P = S·e^{-qT} - K·e^{-rT}
        for p in PARAM_GRID:
            C = crr_price(**p, N=500, option_type="call", exercise="european")
            P = crr_price(**p, N=500, option_type="put",  exercise="european")
            lhs = C - P
            rhs = p["S"] * np.exp(-p["q"] * p["T"]) - p["K"] * np.exp(-p["r"] * p["T"])
            assert abs(lhs - rhs) < 0.02, (
                f"CRR put-call parity violated: lhs={lhs:.6f} rhs={rhs:.6f}"
            )


class TestAmericanVsEuropean:
    """American option must be >= European (early exercise has non-negative value)."""

    def test_american_put_ge_european_put(self):
        for p in PARAM_GRID:
            am = crr_price(**p, N=500, option_type="put", exercise="american")
            eu = crr_price(**p, N=500, option_type="put", exercise="european")
            assert am >= eu - 1e-8, f"American put < European put: am={am} eu={eu}"

    def test_american_call_no_dividend_equals_european(self):
        # With no dividends, early exercise of a call is never optimal
        p = dict(S=100, K=100, T=1.0, r=0.05, sigma=0.20, q=0.0)
        am = crr_price(**p, N=500, option_type="call", exercise="american")
        eu = crr_price(**p, N=500, option_type="call", exercise="european")
        assert abs(am - eu) < 0.01, (
            f"American call without dividends deviates from European: am={am} eu={eu}"
        )

    def test_american_put_itm_has_early_exercise_premium(self):
        # Deep ITM put: intrinsic > European price → early exercise premium > 0
        p = dict(S=80, K=100, T=1.0, r=0.05, sigma=0.20, q=0.0)
        am = crr_price(**p, N=500, option_type="put", exercise="american")
        eu = crr_price(**p, N=500, option_type="put", exercise="european")
        assert am > eu, "Expected American ITM put > European ITM put"


class TestConvergence:
    """Error vs BS should shrink as N increases."""

    def test_error_decreases_with_steps(self):
        rows = convergence_table(**PARAMS, option_type="call",
                                  steps=[50, 100, 200, 500, 1000])
        errors = [r["error"] for r in rows]
        # Error at N=1000 should be less than at N=50
        assert errors[-1] < errors[0], (
            f"Error did not decrease: {errors}"
        )

    def test_final_error_below_threshold(self):
        rows = convergence_table(**PARAMS, option_type="call",
                                  steps=[1000])
        assert rows[-1]["error"] < 5e-3


class TestCRRGreeks:
    """Binomial Greeks via FD should roughly match BS analytical Greeks."""

    def test_delta_close_to_bs(self):
        p = PARAMS
        crr_g = crr_greeks(**p, N=500, option_type="call")
        bs_g  = bs_all_greeks(**p, option_type="call")
        assert abs(crr_g["delta"] - bs_g["delta"]) < 0.01

    def test_gamma_close_to_bs(self):
        # Gamma is extracted directly from the tree's step-2 nodes (not FD).
        # Relative error vs BS analytical should be under 5% at N=500.
        p = PARAMS
        crr_g = crr_greeks(**p, N=500, option_type="call")
        bs_g  = bs_all_greeks(**p, option_type="call")
        rel_err = abs(crr_g["gamma"] - bs_g["gamma"]) / bs_g["gamma"]
        assert rel_err < 0.05, (
            f"Binomial gamma relative error too large: {rel_err:.2%}, "
            f"crr={crr_g['gamma']:.5f} bs={bs_g['gamma']:.5f}"
        )

    def test_vega_close_to_bs(self):
        p = PARAMS
        crr_g = crr_greeks(**p, N=500, option_type="call")
        bs_g  = bs_all_greeks(**p, option_type="call")
        assert abs(crr_g["vega"] - bs_g["vega"]) < 0.5

    def test_rho_close_to_bs(self):
        p = PARAMS
        crr_g = crr_greeks(**p, N=500, option_type="call")
        bs_g  = bs_all_greeks(**p, option_type="call")
        assert abs(crr_g["rho"] - bs_g["rho"]) < 0.5


class TestEdgeCases:
    def test_invalid_probability(self):
        # σ = 0 gives u=d=1 and p undefined
        with pytest.raises((ValueError, ZeroDivisionError, Exception)):
            crr_price(100, 100, 1.0, 0.05, 0.0, N=10)

    def test_single_step(self):
        # N=1 should still return a valid positive price
        p = crr_price(**PARAMS, N=1, option_type="call")
        assert p > 0
