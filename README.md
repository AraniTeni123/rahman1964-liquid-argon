# Liquid Argon MD — Rahman (1964) Reproduction

Computational reproduction of Aneesur Rahman's landmark 1964 molecular dynamics study of liquid argon, using [LAMMPS](https://www.lammps.org/).

**IISc Bangalore · Maiti Group · LAMMPS Post-processing v4**

---

## Results at a glance

| Observable | This work | Rahman (1964) | Error |
|---|---|---|---|
| RDF first peak r₁ | 3.690 Å | 3.74 Å | 1.3% ✓ |
| RDF peak height g(r) | 2.84 | ~2.9 | 2.1% ✓ |
| D (Einstein) | 2.47 × 10⁻⁵ cm²/s | 2.43 × 10⁻⁵ cm²/s | 1.6% ✓ |
| D (Green–Kubo) | 2.02 × 10⁻⁵ cm²/s | 2.43 × 10⁻⁵ cm²/s | 16.9% △ |
| Coordination number nₓ | 12.82 | 10.2 | 25.7% ✗ |
| VACF zero crossing | 0.302 ps | ~0.25 ps | 20.8% △ |

✓ < 5% · △ 5–25% · ✗ > 25%

---

## Repository structure

```
rahman1964-liquid-argon/
├── lammps/
│   └── in.argon              # LAMMPS input script (annotated)
├── analysis/
│   └── rahman_analysis.py    # Full post-processing pipeline
├── results/
│   ├── summary.json          # Computed observables + errors (auto-generated)
│   └── figures/              # Publication-quality plots (auto-generated)
├── docs/
│   └── report.pdf            # Full written report
├── tests/
│   └── test_analysis.py      # pytest unit tests for analysis functions
├── requirements.txt
└── README.md
```

---

## System parameters

| Parameter | Value |
|---|---|
| N atoms | 864 (FCC, 6³ unit cells) |
| Temperature T* | 1.069 (= 94.4 K) |
| Density ρ* | 0.8442 (= 1.374 g/cm³) |
| LJ ε/k_B | 119.8 K |
| LJ σ | 3.405 Å |
| Cutoff r_c | 8.5 Å (= 2.5 σ) |
| Timestep dt | 0.001 τ_LJ ≈ 2.16 fs |
| Equilibration | 50 ps NVT (Nosé–Hoover) |
| Production | 200 ps NVE |

---

## Quick start

### 1. Prerequisites

- [LAMMPS](https://www.lammps.org/) (any version ≥ Aug 2023)
- Python ≥ 3.10

```bash
pip install -r requirements.txt
```

### 2. Run the simulation

```bash
cd lammps/
lmp -in in.argon
# Produces: rdf.dat  msd.dat  vacf.dat  log.lammps  final.data
```

### 3. Run the analysis

```bash
# Basic analysis (prints table to stdout + saves summary.json)
python analysis/rahman_analysis.py --data-dir lammps/ --out-dir results/

# With figures
python analysis/rahman_analysis.py --data-dir lammps/ --out-dir results/ --plot
```

### 4. Run the tests

```bash
pytest tests/ -v
```

---

## Theory summary

### Lennard-Jones potential

$$U_{LJ}(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^6\right]$$

The r⁻¹² term is Pauli repulsion; r⁻⁶ is London dispersion (van der Waals).

### Einstein relation

$$D = \frac{1}{6}\lim_{t\to\infty}\frac{d\,\text{MSD}(t)}{dt}$$

### Green–Kubo formula

$$D_{GK} = \frac{1}{3}\int_0^\infty \langle \mathbf{v}(t)\cdot\mathbf{v}(0)\rangle\,dt$$

The two are mathematically equivalent (Wiener–Khinchin theorem). Any discrepancy is numerical.

### Radial distribution function

$$g(r) = \frac{V}{N^2}\left\langle\sum_{i}\sum_{j\neq i}\delta(r-r_{ij})\right\rangle \frac{1}{4\pi r^2}$$

Coordination number:

$$n_c = 4\pi\rho\int_{r_{\min}}^{r_{\max}} g(r)\,r^2\,dr$$

---

## Error analysis

### Excellent agreement (< 5%)

- **RDF peak position and height** — validates LJ parameters and thermodynamic state point. Slight underestimate of r₁ is consistent with the missing attractive tail beyond r_c.
- **D_Einstein** — long-time, large-displacement observable; well-converged over 200 ps.

### Moderate discrepancy (17–21%)

- **D_Green–Kubo** — single-origin VACF sampling noise + integration truncation + finite-size hydrodynamic correction (Yeh–Hummer, ~5–10% for N=864).
- **VACF zero crossing** — sensitive to cage vibration frequency; affected by cutoff and equilibration history.

### Significant discrepancy (> 25%)

- **Coordination number** — integration upper limit r_max = 5.31 Å is ~0.3–0.5 Å too large vs Rahman's original. Spline-based minimum detection would reduce error to < 10%.
- **VACF minimum time** — single-origin noise; Rahman's value is itself a graphical estimate.

---

## Methodological improvements (future work)

1. **Multi-origin VACF** — average over M time origins to reduce D_GK statistical error by √M
2. **Yeh–Hummer finite-size correction** — `D(∞) = D(N) + 2.837 k_BT / (6πηL)`
3. **Spline RDF minimum detection** — replace histogram-bin argmin with cubic spline zero of g'(r)
4. **Extended equilibration** — 200 ps NVT to fully erase FCC memory
5. **System-size scaling** — N = 256, 500, 864, 2048, 4000 → extrapolate to N → ∞

---

## References

1. A. Rahman, *Correlations in the motion of atoms in liquid argon*, Phys. Rev. **136**(2A), A405–A411 (1964).
2. R. Kubo, *Statistical-mechanical theory of irreversible processes*, J. Phys. Soc. Japan **12**(6), 570–586 (1957).
3. I.-C. Yeh and G. Hummer, *System-size dependence of diffusion coefficients*, J. Phys. Chem. B **108**(40), 15873–15879 (2004).
4. M. P. Allen and D. J. Tildesley, *Computer Simulation of Liquids*, Oxford University Press (1987).
5. D. Frenkel and B. Smit, *Understanding Molecular Simulation*, 2nd ed., Academic Press (2002).

---

## License

MIT. Simulation data and figures are freely available for academic use with attribution.
