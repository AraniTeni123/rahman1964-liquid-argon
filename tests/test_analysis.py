"""
tests/test_analysis.py — Unit tests for rahman_analysis.py
Run with: pytest tests/
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "analysis"))
from rahman_analysis import analyse_rdf, analyse_msd, analyse_vacf, compute_errors


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic data fixtures
# ─────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def synthetic_rdf():
    """Minimal RDF: single Gaussian peak at 3.69 Å, height 2.84."""
    r = np.linspace(0.03, 12.0, 400)
    g = np.zeros_like(r)
    g += 2.84 * np.exp(-3.0 * (r - 3.69)**2)
    g += 0.52 * np.exp(-2.0 * (r - 7.23)**2)
    g += np.where(r > 2.0, 1.0, 0.0)
    g = np.clip(g, 0, None)
    coord = np.zeros_like(r)
    return r, g, coord


@pytest.fixture
def synthetic_msd():
    """Linear MSD starting from 20 ps with slope 1.4805 Å²/ps."""
    time_ps = np.linspace(0, 200, 2001)
    msd = 1.4805 * time_ps + 0.5 * np.random.default_rng(42).normal(0, 0.3, len(time_ps))
    msd = np.clip(msd, 0, None)
    return time_ps, msd


@pytest.fixture
def synthetic_vacf():
    """Damped oscillatory VACF with negative lobe (cage effect)."""
    t = np.linspace(0, 3.5, 700)
    cv = np.exp(-3.5 * t) * (np.cos(12 * t) - 0.18 * np.sin(8 * t))
    cv = np.clip(cv, -0.15, 1.0)
    return t, cv


# ─────────────────────────────────────────────────────────────────────────────
# RDF tests
# ─────────────────────────────────────────────────────────────────────────────
class TestRDF:
    def test_peak_position_close_to_rahman(self, synthetic_rdf):
        r, g, coord = synthetic_rdf
        result = analyse_rdf(r, g, coord)
        assert abs(result["peak_r"] - 3.69) < 0.1, f"Peak at {result['peak_r']:.3f} Å"

    def test_peak_height_positive(self, synthetic_rdf):
        r, g, coord = synthetic_rdf
        result = analyse_rdf(r, g, coord)
        assert result["peak_g"] > 1.0

    def test_coordination_positive(self, synthetic_rdf):
        r, g, coord = synthetic_rdf
        result = analyse_rdf(r, g, coord)
        assert result["coordination"] > 0

    def test_r_max_after_peak(self, synthetic_rdf):
        r, g, coord = synthetic_rdf
        result = analyse_rdf(r, g, coord)
        assert result["r_max"] > result["peak_r"]

    def test_output_keys(self, synthetic_rdf):
        r, g, coord = synthetic_rdf
        result = analyse_rdf(r, g, coord)
        assert {"peak_r", "peak_g", "r_min", "r_max", "coordination"} <= result.keys()


# ─────────────────────────────────────────────────────────────────────────────
# MSD tests
# ─────────────────────────────────────────────────────────────────────────────
class TestMSD:
    def test_einstein_diffusion_reasonable(self, synthetic_msd):
        t, msd = synthetic_msd
        result = analyse_msd(t, msd)
        D = result["D_einstein_cm2_s"]
        assert 1e-6 < D < 1e-4, f"D = {D:.3e} out of reasonable range"

    def test_slope_positive(self, synthetic_msd):
        t, msd = synthetic_msd
        result = analyse_msd(t, msd)
        assert result["slope_ang2_per_ps"] > 0

    def test_r2_good_for_linear_msd(self, synthetic_msd):
        t, msd = synthetic_msd
        result = analyse_msd(t, msd)
        assert result["R2"] > 0.99, f"R² = {result['R2']:.4f} for near-linear MSD"

    def test_fit_window_respected(self, synthetic_msd):
        t, msd = synthetic_msd
        result = analyse_msd(t, msd, fit_start_ps=50.0, fit_end_ps=150.0)
        assert result["fit_start_ps"] == 50.0
        assert result["fit_end_ps"]   == 150.0

    def test_einstein_close_to_rahman(self, synthetic_msd):
        t, msd = synthetic_msd
        result = analyse_msd(t, msd)
        D_err = abs(result["D_einstein_cm2_s"] - 2.43e-5) / 2.43e-5
        assert D_err < 0.05, f"D error = {D_err*100:.1f}% for idealised MSD"


# ─────────────────────────────────────────────────────────────────────────────
# VACF tests
# ─────────────────────────────────────────────────────────────────────────────
class TestVACF:
    def test_zero_crossing_detected(self, synthetic_vacf):
        t, cv = synthetic_vacf
        result = analyse_vacf(t, cv)
        assert 0.1 < result["zero_cross_ps"] < 0.6, \
            f"Zero crossing at {result['zero_cross_ps']:.3f} ps outside expected range"

    def test_negative_minimum(self, synthetic_vacf):
        t, cv = synthetic_vacf
        result = analyse_vacf(t, cv)
        assert result["cv_min"] < 0, "VACF minimum should be negative (cage effect)"

    def test_minimum_after_zero_crossing(self, synthetic_vacf):
        t, cv = synthetic_vacf
        result = analyse_vacf(t, cv)
        assert result["cv_min_time_ps"] > result["zero_cross_ps"]

    def test_d_gk_positive(self, synthetic_vacf):
        t, cv = synthetic_vacf
        result = analyse_vacf(t, cv)
        assert result["D_greenkubo_cm2_s"] > 0

    def test_running_integral_length(self, synthetic_vacf):
        t, cv = synthetic_vacf
        result = analyse_vacf(t, cv)
        assert len(result["running_integral"]) == len(t) - 1


# ─────────────────────────────────────────────────────────────────────────────
# Error computation tests
# ─────────────────────────────────────────────────────────────────────────────
class TestErrors:
    def test_error_keys_present(self, synthetic_rdf, synthetic_msd, synthetic_vacf):
        r, g, coord = synthetic_rdf
        t_msd, msd  = synthetic_msd
        t_v, cv     = synthetic_vacf
        results = {
            "rdf":  analyse_rdf(r, g, coord),
            "msd":  analyse_msd(t_msd, msd),
            "vacf": analyse_vacf(t_v, cv),
        }
        errors = compute_errors(results)
        expected = {"rdf_peak_r", "rdf_peak_g", "coordination_n",
                    "D_einstein", "D_greenkubo", "vacf_zero_cross",
                    "vacf_min_cv", "vacf_min_time"}
        assert expected <= errors.keys()

    def test_einstein_error_lt_5_pct_for_ideal_data(self, synthetic_msd):
        """For synthetic data built with the Rahman slope, error should be <5%."""
        t, msd = synthetic_msd
        results = {
            "rdf":  {"peak_r": 3.69, "peak_g": 2.84, "coordination": 10.2},
            "msd":  analyse_msd(t, msd),
            "vacf": {"zero_cross_ps": 0.25, "cv_min": -0.08,
                     "cv_min_time_ps": 0.30, "D_greenkubo_cm2_s": 2.43e-5},
        }
        errors = compute_errors(results)
        assert abs(errors["D_einstein"]) < 5.0
