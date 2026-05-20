#!/usr/bin/env python3
"""
rahman_analysis.py — Post-processing pipeline for liquid argon MD (Rahman 1964)
IISc Bangalore, Maiti Group

Usage:
    python rahman_analysis.py [--data-dir DATA_DIR] [--out-dir OUT_DIR] [--plot]

Reads: rdf.dat, msd.dat, vacf.dat  (LAMMPS output files)
Outputs:
    results/summary.json        — all computed observables + errors vs Rahman
    results/figures/*.png       — publication-quality plots
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import linregress
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ─────────────────────────────────────────────────────────────────────────────
# Rahman (1964) reference values
# ─────────────────────────────────────────────────────────────────────────────
RAHMAN = {
    "rdf_peak_r":       3.74,    # Å
    "rdf_peak_g":       2.9,     # dimensionless
    "coordination_n":   10.2,    # dimensionless
    "D_einstein":       2.43e-5, # cm²/s
    "D_greenkubo":      2.43e-5, # cm²/s
    "vacf_zero_cross":  0.25,    # ps
    "vacf_min_cv":     -0.08,    # dimensionless
    "vacf_min_time":    0.30,    # ps
}

# Physical constants for argon
RHO    = 1.374    # g/cm³
SIGMA  = 3.405    # Å
EPSILON_KB = 119.8  # K (ε/k_B)
N_ATOMS = 864


# ─────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────────────────────────────────────
def load_rdf(path: Path):
    """Load LAMMPS rdf.dat.  Returns (r, g_r, coord) arrays."""
    data = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("#") or not line:
                continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    data.append([float(p) for p in parts[:4]])
                except ValueError:
                    continue
    data = np.array(data)
    r, g_r, coord = data[:, 1], data[:, 2], data[:, 3]
    return r, g_r, coord


def load_msd(path: Path):
    """Load LAMMPS msd.dat. Returns (time_ps, msd_ang2) arrays."""
    data = np.loadtxt(path, comments="#")
    time_steps = data[:, 0]
    msd_ang2   = data[:, 1]
    DT_FS = 2.16          # fs per LAMMPS step
    SAMPLE_EVERY = 10     # ave/time Nevery
    time_ps = time_steps * DT_FS * SAMPLE_EVERY / 1000.0
    return time_ps, msd_ang2


def load_vacf(path: Path):
    """Load LAMMPS ave/correlate output. Returns (time_ps, cv) arrays."""
    data = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 4:
                try:
                    data.append([float(p) for p in parts[:4]])
                except ValueError:
                    continue
    data = np.array(data)
    lag     = data[:, 0]
    v_auto  = data[:, 1] + data[:, 2] + data[:, 3]  # sum x+y+z components
    DT_FS = 2.16
    time_ps = lag * DT_FS / 1000.0
    # Normalise
    cv = v_auto / v_auto[0] if v_auto[0] != 0 else v_auto
    return time_ps, cv


# ─────────────────────────────────────────────────────────────────────────────
# Analysis functions
# ─────────────────────────────────────────────────────────────────────────────
def analyse_rdf(r, g_r, coord, rho=RHO):
    """Extract first peak, coordination number, compare to Rahman."""
    # Convert number density to Å⁻³
    rho_inv_ang3 = rho / 39.948 * 6.022e23 / 1e24  # atoms/Å³

    peaks, props = find_peaks(g_r, height=1.5, prominence=0.5)
    peak_idx  = peaks[0]
    peak_r    = r[peak_idx]
    peak_g    = g_r[peak_idx]

    # First minimum after first peak
    troughs, _ = find_peaks(-g_r)
    first_min_idx = troughs[troughs > peak_idx][0]
    r_max = r[first_min_idx]

    # First minimum before first peak (lower integration bound)
    r_min_idx = np.argmin(g_r[:peak_idx])
    r_min = r[r_min_idx]

    mask = (r >= r_min) & (r <= r_max)
    coord_n = 4 * np.pi * rho_inv_ang3 * np.trapz(g_r[mask] * r[mask]**2, r[mask])

    return {
        "peak_r":       float(peak_r),
        "peak_g":       float(peak_g),
        "r_min":        float(r_min),
        "r_max":        float(r_max),
        "coordination": float(coord_n),
    }


def analyse_msd(time_ps, msd_ang2, fit_start_ps=20.0, fit_end_ps=200.0):
    """Extract Einstein diffusion coefficient from linear MSD regime."""
    mask = (time_ps >= fit_start_ps) & (time_ps <= fit_end_ps)
    slope, intercept, r_value, p_value, std_err = linregress(
        time_ps[mask], msd_ang2[mask]
    )
    # slope in Å²/ps → D in cm²/s:  (Å²/ps) * 1e-16 / 6
    D_einstein = slope / 6 * 1e-16 * 1e12  # → cm²/s
    return {
        "slope_ang2_per_ps": float(slope),
        "D_einstein_cm2_s":  float(D_einstein),
        "R2":                float(r_value**2),
        "fit_start_ps":      fit_start_ps,
        "fit_end_ps":        fit_end_ps,
    }


def analyse_vacf(time_ps, cv):
    """Extract VACF features and Green-Kubo diffusion coefficient."""
    # Zero crossing
    sign_changes = np.where(np.diff(np.sign(cv)))[0]
    zero_cross_ps = float(time_ps[sign_changes[0]]) if len(sign_changes) > 0 else float("nan")

    # Minimum (backscattering lobe)
    min_idx = np.argmin(cv)
    cv_min      = float(cv[min_idx])
    cv_min_time = float(time_ps[min_idx])

    # Green-Kubo integral (trapezoidal)
    # D_GK = (1/3) * integral of <v(t).v(0)> dt
    # cv is normalised; need to multiply by <v²> = 3 k_B T / m
    # In reduced units, for argon at T*=1.069:
    # <v²> = 3 * k_B * T / m  →  use SI-consistent prefactor
    KB = 1.380649e-23  # J/K
    T  = 94.4          # K
    M  = 39.948 * 1.66054e-27  # kg
    v2_avg = 3 * KB * T / M    # m²/s²

    # Integrate cv(t) dt in ps, then convert to cm²/s
    dt_ps  = np.diff(time_ps)
    integrand = 0.5 * (cv[:-1] + cv[1:]) * v2_avg  # m²/s (unnormalised)
    running_integral = np.cumsum(integrand * dt_ps * 1e-12)  # m²/s → m²
    D_gk_running = running_integral / 3 * 1e4  # m²/s → cm²/s

    # Plateau: median over 2–4 ps window
    plateau_mask = (time_ps[1:] >= 2.0) & (time_ps[1:] <= 4.0)
    D_gk = float(np.median(D_gk_running[plateau_mask])) if plateau_mask.any() else float("nan")

    return {
        "zero_cross_ps":     zero_cross_ps,
        "cv_min":            cv_min,
        "cv_min_time_ps":    cv_min_time,
        "D_greenkubo_cm2_s": D_gk,
        "running_integral":  D_gk_running.tolist(),
        "running_time":      time_ps[1:].tolist(),
    }


def compute_errors(results):
    """Compute % errors vs Rahman (1964) reference values."""
    def pct(val, ref):
        if ref == 0:
            return float("nan")
        return round((val - ref) / abs(ref) * 100, 2)

    rdf  = results["rdf"]
    msd  = results["msd"]
    vacf = results["vacf"]

    return {
        "rdf_peak_r":       pct(rdf["peak_r"],       RAHMAN["rdf_peak_r"]),
        "rdf_peak_g":       pct(rdf["peak_g"],       RAHMAN["rdf_peak_g"]),
        "coordination_n":   pct(rdf["coordination"],  RAHMAN["coordination_n"]),
        "D_einstein":       pct(msd["D_einstein_cm2_s"], RAHMAN["D_einstein"]),
        "D_greenkubo":      pct(vacf["D_greenkubo_cm2_s"], RAHMAN["D_greenkubo"]),
        "vacf_zero_cross":  pct(vacf["zero_cross_ps"],  RAHMAN["vacf_zero_cross"]),
        "vacf_min_cv":      pct(vacf["cv_min"],          RAHMAN["vacf_min_cv"]),
        "vacf_min_time":    pct(vacf["cv_min_time_ps"],  RAHMAN["vacf_min_time"]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────
def make_summary_figure(r, g_r, time_ps, msd, t_vacf, cv, results, out_dir):
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("Liquid Argon MD — Rahman (1964) Reproduction · IISc Bangalore",
                 fontsize=13, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    ax6 = fig.add_subplot(gs[1, 2])

    # RDF
    ax1.plot(r, g_r, color="#3266ad", lw=1.8, label="This work")
    ax1.axhline(1, color="#aaa", lw=0.7, ls="--")
    ax1.axvline(results["rdf"]["peak_r"], color="#D85A30", lw=0.8, ls=":")
    ax1.axvline(results["rdf"]["r_max"],  color="#D85A30", lw=0.8, ls=":")
    ax1.set_xlabel("r (Å)"); ax1.set_ylabel("g(r)"); ax1.set_title("Radial distribution function")
    ax1.set_xlim(0, 12); ax1.set_ylim(0, 3.2)

    # RDF total correlation h(r)
    h = g_r - 1
    ax2.fill_between(r, h, 0, where=(h >= 0), alpha=0.4, color="#3266ad", label="h > 0 (preferred)")
    ax2.fill_between(r, h, 0, where=(h < 0),  alpha=0.4, color="#D85A30", label="h < 0 (depleted)")
    ax2.plot(r, h, color="#3266ad", lw=1.2)
    ax2.axhline(0, color="#aaa", lw=0.7)
    ax2.set_xlabel("r (Å)"); ax2.set_ylabel("h(r) = g(r) − 1"); ax2.set_title("Total correlation function")

    # MSD linear
    mask = time_ps > 0
    ax3.plot(time_ps[mask], msd[mask], color="#3266ad", lw=1.5, label="MD")
    fit = results["msd"]
    m, b = fit["slope_ang2_per_ps"], -fit["slope_ang2_per_ps"] * fit["fit_start_ps"]
    t_fit = np.linspace(fit["fit_start_ps"], fit["fit_end_ps"], 100)
    ax3.plot(t_fit, m * t_fit + b, color="#1D9E75", lw=1.5, ls="--",
             label=f"D = {fit['D_einstein_cm2_s']:.3e} cm²/s")
    ax3.set_xlabel("time (ps)"); ax3.set_ylabel("MSD (Å²)"); ax3.set_title("Mean square displacement")
    ax3.legend(fontsize=8)

    # MSD log-log
    t_pos = time_ps[mask & (time_ps > 0.005)]
    m_pos = msd[mask & (time_ps > 0.005)]
    ax4.loglog(t_pos, m_pos, color="#3266ad", lw=1.5, label="MD")
    ax4.loglog(t_pos[:20], 3 * t_pos[:20]**2, color="#888", lw=1, ls="--", label="t²")
    ax4.loglog(t_pos[-50:], m * t_pos[-50:], color="#D85A30", lw=1, ls="--", label="t¹")
    ax4.set_xlabel("time (ps)"); ax4.set_ylabel("MSD (Å²)"); ax4.set_title("MSD — log–log")
    ax4.legend(fontsize=8)

    # VACF
    ax5.plot(t_vacf, cv, color="#3266ad", lw=1.8, label="C_v(t)")
    ax5.axhline(0, color="#aaa", lw=0.7)
    ax5.axvline(results["vacf"]["zero_cross_ps"], color="#D85A30", lw=0.8, ls=":", label=f"t₀ = {results['vacf']['zero_cross_ps']:.3f} ps")
    ax5.fill_between(t_vacf, cv, 0, where=(cv < 0), alpha=0.25, color="#D85A30")
    ax5.set_xlabel("time (ps)"); ax5.set_ylabel("C_v(t)"); ax5.set_title("Velocity autocorrelation")
    ax5.set_xlim(0, 3.5); ax5.legend(fontsize=8)

    # Error bar chart
    errors = results["errors"]
    labels = list(errors.keys())
    vals   = [abs(v) for v in errors.values()]
    colors = ["#1D9E75" if abs(v) < 5 else "#BA7517" if abs(v) < 20 else "#E24B4A"
              for v in errors.values()]
    ax6.barh(labels, vals, color=colors)
    ax6.axvline(5,  color="#1D9E75", lw=0.8, ls="--")
    ax6.axvline(20, color="#BA7517", lw=0.8, ls="--")
    ax6.set_xlabel("Error (%)"); ax6.set_title("Errors vs Rahman (1964)")

    out_path = out_dir / "summary_figure.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def print_report(results):
    print("\n" + "="*64)
    print("  Liquid Argon MD — Post-processing summary")
    print("  Reproducing Rahman (1964) — IISc Bangalore, Maiti Group")
    print("="*64)

    rdf = results["rdf"]
    print(f"\n[1] Radial Distribution Function")
    print(f"    First peak position : {rdf['peak_r']:.3f} Å  (Rahman: {RAHMAN['rdf_peak_r']} Å)")
    print(f"    First peak height   : {rdf['peak_g']:.4f}   (Rahman: {RAHMAN['rdf_peak_g']})")
    print(f"    Integration range   : {rdf['r_min']:.3f} – {rdf['r_max']:.3f} Å")
    print(f"    Coordination number : {rdf['coordination']:.2f}   (Rahman: {RAHMAN['coordination_n']})")

    msd = results["msd"]
    print(f"\n[2] Mean Square Displacement — Einstein Diffusion")
    print(f"    Fit range           : {msd['fit_start_ps']} – {msd['fit_end_ps']} ps")
    print(f"    Slope               : {msd['slope_ang2_per_ps']:.4f} Å²/ps")
    print(f"    R²                  : {msd['R2']:.6f}")
    print(f"    D_Einstein          : {msd['D_einstein_cm2_s']:.3e} cm²/s  (Rahman: {RAHMAN['D_einstein']:.3e})")

    vacf = results["vacf"]
    print(f"\n[3] Velocity Autocorrelation Function + Green–Kubo")
    print(f"    Zero crossing       : {vacf['zero_cross_ps']:.3f} ps  (Rahman: ~{RAHMAN['vacf_zero_cross']} ps)")
    print(f"    VACF minimum C_v    : {vacf['cv_min']:.4f}  (Rahman: ~{RAHMAN['vacf_min_cv']})")
    print(f"    Minimum time        : {vacf['cv_min_time_ps']:.3f} ps  (Rahman: ~{RAHMAN['vacf_min_time']} ps)")
    print(f"    D_Green–Kubo        : {vacf['D_greenkubo_cm2_s']:.3e} cm²/s  (Rahman: {RAHMAN['D_greenkubo']:.3e})")

    print(f"\n[4] Error Summary")
    for k, v in results["errors"].items():
        flag = "✓" if abs(v) < 5 else "△" if abs(v) < 20 else "✗"
        print(f"    {flag}  {k:25s}: {v:+.1f}%")
    print()


def main():
    parser = argparse.ArgumentParser(description="Rahman (1964) post-processing pipeline")
    parser.add_argument("--data-dir", default=".", help="Directory containing rdf.dat, msd.dat, vacf.dat")
    parser.add_argument("--out-dir",  default="results", help="Output directory for JSON and figures")
    parser.add_argument("--plot",     action="store_true", help="Generate and save figures")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)

    # Load data
    print("[load] Reading LAMMPS output files...")
    r, g_r, coord = load_rdf(data_dir / "rdf.dat")
    time_ps, msd   = load_msd(data_dir / "msd.dat")
    t_vacf, cv      = load_vacf(data_dir / "vacf.dat")

    # Analyse
    rdf_res  = analyse_rdf(r, g_r, coord)
    msd_res  = analyse_msd(time_ps, msd)
    vacf_res = analyse_vacf(t_vacf, cv)

    results = {"rdf": rdf_res, "msd": msd_res, "vacf": vacf_res}
    results["errors"] = compute_errors(results)
    results["rahman_reference"] = RAHMAN

    # Report
    print_report(results)

    # Save JSON (exclude large arrays to keep file small)
    json_results = {k: v for k, v in results.items() if k != "vacf" or "running_integral" not in v}
    with open(out_dir / "summary.json", "w") as f:
        json.dump(json_results, f, indent=2)
    print(f"[save] Wrote {out_dir / 'summary.json'}")

    if args.plot:
        print("[plot] Generating figures...")
        make_summary_figure(r, g_r, time_ps, msd, t_vacf, cv, results, out_dir / "figures")

    return 0


if __name__ == "__main__":
    sys.exit(main())
