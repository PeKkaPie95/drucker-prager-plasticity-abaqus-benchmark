# Constitutive Modeling of Frictional Materials: Non-Associated Drucker-Prager Stress Integration & Abaqus FEA Benchmark

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![FEA Solver](https://img.shields.io/badge/FEA-Abaqus%20Standard-orange.svg)](https://www.3ds.com/products-services/simulia/products/abaqus/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end computational geomechanics and plasticity framework implementing **non-associated elastoplastic stress integration with shear hardening** for frictional materials (Drucker-Prager plasticity). The standalone continuum algorithm is benchmarked and verified against non-linear 2D plane-strain finite element simulations (strip footing settlement) performed in **Abaqus/Standard**.

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Theoretical Formulation](#-theoretical-formulation)
  - [Yield Criterion & Hardening Law](#1-yield-criterion--hardening-law)
  - [Non-Associated Plastic Potential](#2-non-associated-plastic-potential)
  - [Plastic Multiplier & Consistency Condition](#3-plastic-multiplier--consistency-condition)
- [Numerical Stress Integration Scheme](#-numerical-stress-integration-scheme)
- [Abaqus FEA Benchmark Model](#-abaqus-fea-benchmark-model)
  - [Boundary Value Problem (Strip Footing)](#boundary-value-problem-strip-footing)
  - [Calibrated Material Properties](#calibrated-material-properties)
- [Results & Verification](#-results--verification)
  - [1. Load–Displacement Curve](#1-loaddisplacement-curve)
  - [2. Deviatoric & Volumetric Stress–Strain Responses](#2-deviatoric--volumetric-stressstrain-responses)
  - [3. Stress Path in $p\text{--}q$ Space](#3-stress-path-in-pq-space)
  - [4. Numerical Error & Convergence](#4-numerical-error--convergence)
  - [5. Full-Field Finite Element Contours](#5-full-field-finite-element-contours)
- [Repository Structure & File Breakdown](#-repository-structure--file-breakdown)
  - [Directory Tree](#directory-tree)
  - [Detailed File Descriptions](#detailed-file-descriptions)
- [Getting Started](#-getting-started)
- [References](#-references)

---

## 🔬 Overview

Constitutive modeling of granular soils and frictional aggregates requires accounting for pressure-dependent shear strength, irreversible plastic dilatancy, and work hardening. This repository contains:
1. **Analytical & Numerical Stress Integration**: An explicit Forward-Euler integration driver with automatic adaptive sub-stepping and yield-surface drift correction.
2. **Abaqus FEA Verification**: A 2D plane-strain strip footing settlement model (`CPE4R` elements with non-linear geometric effects).
3. **Automated ODB Extraction**: Abaqus Python scripts to extract Gauss-point strain histories ($\boldsymbol{\varepsilon}(t)$) and boundary reaction forces.
4. **Error & Convergence Analysis**: Quantitative pointwise error tracking ($|\Delta q|$, $|\Delta p|$) validating the standalone Python implementation against Abaqus' implicit integration engine.

---

## 📐 Theoretical Formulation

### 1. Yield Criterion & Hardening Law

The linear **Drucker-Prager (DP)** yield criterion in the invariant stress space is defined as:

$$F(\boldsymbol{\sigma}, \bar{\varepsilon}^p) = q - p \tan\beta - d(\bar{\varepsilon}^p) = 0$$

where:
- $p = -\frac{1}{3} \text{tr}(\boldsymbol{\sigma}) = -\frac{1}{3}(\sigma_{11} + \sigma_{22} + \sigma_{33})$ is the **mean effective hydrostatic stress** (positive in compression).
- $q = \sqrt{\frac{3}{2}\boldsymbol{S}:\boldsymbol{S}}$ is the **von Mises equivalent deviatoric stress**, with deviatoric stress tensor $\boldsymbol{S} = \boldsymbol{\sigma} + p\boldsymbol{I}$.
- $\beta$ is the friction angle of the material in $p\text{--}q$ space.
- $d(\bar{\varepsilon}^p)$ is the cohesion parameter (intercept on the $q$-axis) related to the uniaxial compressive yield stress $\sigma_c(\bar{\varepsilon}^p)$ by:

$$d(\bar{\varepsilon}^p) = \sigma_c(\bar{\varepsilon}^p)\left(1 - \frac{1}{3}\tan\beta\right)$$

### 2. Non-Associated Plastic Potential

To capture realistic frictional dilatancy without overestimating plastic volumetric expansion, a **non-associated flow rule** is employed:

$$G(\boldsymbol{\sigma}) = q - p \tan\psi$$

where $\psi$ is the **dilation angle** ($\psi < \beta$).

The plastic strain increment is orthogonal to $G$:

$$\mathrm{d}\boldsymbol{\varepsilon}^p = \mathrm{d}\lambda \frac{\partial G}{\partial \boldsymbol{\sigma}} = \mathrm{d}\lambda \, \boldsymbol{n}_G$$

The flow direction $\boldsymbol{n}_G$ and yield normal $\boldsymbol{n}_F$ are evaluated as:

$$\boldsymbol{n}_G = \frac{\partial G}{\partial \boldsymbol{\sigma}} = \frac{3}{2q}\boldsymbol{S} + \frac{1}{3}\tan\psi\,\boldsymbol{I}$$

$$\boldsymbol{n}_F = \frac{\partial F}{\partial \boldsymbol{\sigma}} = \frac{3}{2q}\boldsymbol{S} + \frac{1}{3}\tan\beta\,\boldsymbol{I}$$

### 3. Plastic Multiplier & Consistency Condition

From the consistency condition $\mathrm{d}F = 0$:

$$\mathrm{d}F = \boldsymbol{n}_F : \mathrm{d}\boldsymbol{\sigma} - \frac{\partial d}{\partial \bar{\varepsilon}^p}\mathrm{d}\bar{\varepsilon}^p = 0$$

Using Hooke's law $\mathrm{d}\boldsymbol{\sigma} = \mathbb{C} : (\mathrm{d}\boldsymbol{\varepsilon} - \mathrm{d}\boldsymbol{\varepsilon}^p)$ and the equivalent plastic strain evolution $\mathrm{d}\bar{\varepsilon}^p = \mathrm{d}\lambda\left(1 - \frac{1}{3}\tan\psi\right)$, the plastic multiplier is:

$$\mathrm{d}\lambda = \frac{\boldsymbol{n}_F : \mathbb{C} : \mathrm{d}\boldsymbol{\varepsilon}}{\boldsymbol{n}_F : \mathbb{C} : \boldsymbol{n}_G + H}$$

where the plastic hardening modulus $H$ is:

$$H = \frac{\mathrm{d}\sigma_c}{\mathrm{d}\bar{\varepsilon}^p}\left(1 - \frac{1}{3}\tan\beta\right)\left(1 - \frac{1}{3}\tan\psi\right)$$

---

## ⚙️ Numerical Stress Integration Scheme

The continuum point is subjected to the extracted total strain increments $\Delta\boldsymbol{\varepsilon}$ over discrete time steps:

```text
┌─────────────────────────────────────────────────────────────┐
│ 1. Elastic Trial State:                                     │
│    σ_tr = σ_n + C : Δε                                      │
│    Evaluate Yield: F_tr = F(σ_tr, ε̄^p_n)                    │
└──────────────────────────────┬──────────────────────────────┘
                               │
                ┌──────────────┴──────────────┐
          [F_tr ≤ 0]                    [F_tr > 0]
                │                             │
        (Elastic Step)                (Plastic Step)
        σ_{n+1} = σ_tr                Adaptive Sub-stepping:
        ε̄^p_{n+1} = ε̄^p_n             Δε_sub = Δε / N_sub
                                              │
                                              ▼
                                      Compute n_F, n_G, H
                                      Compute dλ
                                      σ = σ + C:Δε_sub - dλ(C:n_G)
                                      ε̄^p = ε̄^p + dλ(1 - 1/3 tan ψ)
                                              │
                                              ▼
                                      Yield Surface Drift Correction:
                                      dλ_corr = F(σ, ε̄^p) / Denom
                                      σ = σ - dλ_corr(C:n_G)
```

---

## 🏗️ Abaqus FEA Benchmark Model

### Boundary Value Problem (Strip Footing)
- **Domain Dimensions**: $15\text{ m}$ (width) $\times 12\text{ m}$ (depth) modeling a semi-infinite half-space using symmetry.
- **Element Formulation**: `CPE4R` (4-node plane-strain bilinear quadrilateral, reduced integration with hourglass control).
- **Footing Loading**: Rigid strip footing of width $B = 2.5\text{ m}$ (half-width $b = 1.25\text{ m}$ along symmetry boundary). Prescribed vertical settlement $\Delta U_2 = -0.15\text{ m}$ with geometric non-linearity (`NLGEOM=YES`).
- **Boundary Conditions**:
  - Left edge ($x = 0$): Symmetry plane ($u_x = 0$).
  - Right edge ($x = 15\text{ m}$): Roller boundary ($u_x = 0$).
  - Bottom edge ($y = 0$): Fixed base ($u_x = u_y = 0$).

### Calibrated Material Properties
Based on unbound granular material (UGM) experimental data (Rondon et al., 2009):

| Parameter | Symbol | Value | Unit |
| :--- | :--- | :--- | :--- |
| Young's Modulus | $E$ | $60$ | $\text{MPa}$ |
| Poisson's Ratio | $\nu$ | $0.30$ | — |
| DP Friction Angle | $\beta$ | $54.0^\circ$ | deg |
| Dilation Angle | $\psi$ | $15.0^\circ$ | deg |
| Flow Stress Ratio | $K$ | $1.0$ | — |
| Initial Cohesion Intercept | $d_0$ | $86$ | $\text{kPa}$ |

**Isotropic Shear Hardening Table:**
$$\begin{array}{c|c}
\hline
\text{Yield Stress } \sigma_c\text{ (kPa)} & \text{Plastic Strain } \bar{\varepsilon}^p \\
\hline
86.0 & 0.000 \\
140.0 & 0.005 \\
250.0 & 0.020 \\
400.0 & 0.060 \\
500.0 & 0.120 \\
520.0 & 0.200 \\
\hline
\end{array}$$

---

## 📊 Results & Verification

### 1. Load–Displacement Curve
The load-settlement response at the footing centreline demonstrates initial elastic stiffness transitioning smoothly into plastic yielding and hardening as the soil shear zone develops under the footing edge.

![Load Displacement Curve](assets/Fig1_LoadDisplacement.png)

---

### 2. Deviatoric & Volumetric Stress–Strain Responses
Comparison between the explicit Euler stress integration driver and Abaqus FEA results at a representative integration point directly beneath the footing:

| Deviatoric Response ($q\text{ vs }\varepsilon_q$) | Volumetric Response ($p\text{ vs }\varepsilon_v$) |
| :---: | :---: |
| ![Deviatoric Stress-Strain](assets/Fig2_DeviatoricStressStrain.png) | ![Volumetric Stress-Strain](assets/Fig3_VolumetricStressStrain.png) |

---

### 3. Stress Path in $p\text{--}q$ Space
The stress trajectory moves through the elastic domain until intersecting the initial yield surface ($d_0 = 86\text{ kPa}, \beta = 54^\circ$) and subsequently expands outward toward the ultimate failure envelope.

![Stress Path in p-q space](assets/Fig4_StressPath_pq.png)

---

### 4. Numerical Error & Convergence
Pointwise discrepancy between Abaqus (implicit return mapping) and the standalone Python implementation (forward Euler with drift correction):

![Error Plots](assets/Fig5_ErrorPlots.png)

---

### 5. Full-Field Finite Element Contours

| von Mises Stress Field ($\sigma_{vm}$) | Equivalent Plastic Strain ($\text{PEEQ}$) |
| :---: | :---: |
| ![Mises Stress Contour](assets/Mises_Contour.png) | ![PEEQ Contour](assets/PEEQ_Contour.png) |

---

## 📂 Repository Structure & File Breakdown

### Directory Tree
```text
.
├── src/                               # Core Python numerical algorithms & post-processing
│   ├── stress_integration.py          # Standalone Drucker-Prager stress integration driver
│   ├── generate_plots.py              # Automated benchmark & comparison plotting suite
│   └── extract_results.py             # Abaqus Python API script for ODB extraction
├── data/                              # Extracted FEA data & strain histories
│   ├── load_displacement.txt          # Footing vertical settlement (U2) and reaction force (RF2)
│   └── strain_history.txt             # Time-series Gauss-point strain tensor (E11, E22, E33, E12)
├── abaqus/                            # FEA model databases and input definitions
│   ├── Job-1.inp                      # Complete Abaqus FE input deck (mesh, steps, boundary conditions)
│   ├── Job-1.odb                      # Abaqus binary output database (simulation results)
│   └── Ce637_Final.cae                # Abaqus/CAE complete geometric model & mesh database
├── assets/                            # High-resolution benchmark figures and contour plots
│   ├── Fig1_LoadDisplacement.png      # Boundary load-displacement plot
│   ├── Fig2_DeviatoricStressStrain.png# Deviatoric stress-strain comparison (Abaqus vs Python)
│   ├── Fig3_VolumetricStressStrain.png# Volumetric stress-strain comparison (Abaqus vs Python)
│   ├── Fig4_StressPath_pq.png         # p-q invariant stress path diagram
│   ├── Fig5_ErrorPlots.png            # Pointwise stress error convergence history
│   ├── Mises_Contour.png              # Abaqus von Mises stress field contour
│   └── PEEQ_Contour.png               # Abaqus equivalent plastic strain (PEEQ) contour
├── docs/                              # Comprehensive documentation & reports
│   └── CE637_Project_Report.pdf       # Full academic project report / term paper
├── .gitignore                         # Git exclusion rules for Python & Abaqus temp files
├── requirements.txt                   # Minimal Python package dependencies
├── LICENSE                            # MIT License
└── README.md                          # Main project documentation
```

---

### Detailed File Descriptions

| Directory / File | Description & Purpose |
| :--- | :--- |
| **`src/stress_integration.py`** | Standalone Python module that receives arbitrary strain histories and integrates the elastoplastic constitutive relations using Forward Euler with adaptive sub-stepping and consistency drift correction. |
| **`src/generate_plots.py`** | Script that loads extracted FEA data, executes the Python stress integration driver, compares both datasets, calculates error metrics, and outputs all verification figures into `assets/`. |
| **`src/extract_results.py`** | Abaqus Python API script that inspects `abaqus/Job-1.odb`, identifies the critical integration point under the footing, and writes `strain_history.txt` and `load_displacement.txt` into `data/`. |
| **`data/strain_history.txt`** | Tabular CSV file storing the full history of the strain tensor ($\varepsilon_{11}, \varepsilon_{22}, \varepsilon_{33}, \varepsilon_{12}$) and Abaqus stress components at Gauss Point 1 of the representative soil element. |
| **`data/load_displacement.txt`** | Tabular CSV file containing pseudo-time, footing centreline settlement ($U_2$ in meters), and half-width reaction force ($RF_2$ in Newtons). |
| **`abaqus/Job-1.inp`** | Text-based Abaqus input deck specifying the geometry, 4-node plane strain mesh (`CPE4R`), material definitions (`*DRUCKER PRAGER`, `*DRUCKER PRAGER HARDENING`), and boundary loading. |
| **`abaqus/Job-1.odb`** | Abaqus binary output database generated after executing the non-linear simulation. |
| **`abaqus/Ce637_Final.cae`** | Complete Abaqus/CAE model database for interactive GUI inspection, geometry modifications, and meshing. |
| **`docs/CE637_Project_Report.pdf`** | Comprehensive academic report detailing the continuum mechanics theory, literature review, finite element formulation, calibration, and numerical findings. |
| **`assets/*.png`** | Publication-quality verification plots (300 DPI) generated for the report and README visualization. |

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.8+ installed with standard scientific packages:
```bash
pip install -r requirements.txt
```

### 2. Run Standalone Stress Integration
To execute the numerical stress integration driver over the strain history:
```bash
python src/stress_integration.py
```
This generates `python_stress_results.csv` and outputs stress comparison metrics.

### 3. Generate Benchmark Plots
To reproduce all 5 publication-ready verification figures:
```bash
python src/generate_plots.py
```
Figures will be saved directly to the `assets/` directory.

### 4. (Optional) Re-extract Data from Abaqus ODB
If you rerun the Abaqus finite element analysis and generate a new `.odb`:
```bash
abaqus python src/extract_results.py
```

---

## 📚 References
1. **Rondon, O., et al. (2009)**. *Constitutive Modeling of Unbound Granular Materials under Cyclic Triaxial Loading*.
2. **Drucker, D. C., & Prager, W. (1952)**. *Soil mechanics and plastic analysis or limit design*. Quarterly of Applied Mathematics, 10(2), 157-165.
3. **Simo, J. C., & Hughes, T. J. (2006)**. *Computational Inelasticity*. Springer Science & Business Media.
4. **Dassault Systèmes (2024)**. *Abaqus Theory Guide: Extended Drucker-Prager Plasticity Models*.

---

## 📄 License
This project is open-source under the [MIT License](LICENSE).
